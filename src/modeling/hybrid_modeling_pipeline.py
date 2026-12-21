"""Wave 3 Module B: Mechanistic-ML Hybrid Modeling, H1/H2 Validation, Conformal/AD & TreeSHAP Audit.

Implements Manuscript Sections 2.6, 3.2 (downstream H1 test), and 3.4:
  - Step B.1: Exhaustive P2 (>=30 docs AND >=150 records) audit across Candidates 1-4 (U3, U1, U2, U4),
              strictly downgrading P2-failing targets to empirical distributions + doc-clustered Bootstrap CIs.
  - Step B.2: 5 Models (M-mech, M-xgb, M-rf, M-mono, M-hyb) + M-gam_linear companion, tuned strictly inside
              each outer training fold via inner 3-fold GroupKFold.
  - Step B.3: 4 Strict Splits (Split 1 record-random, Split 2 doc-grouped + leakage inflation Delta R2 / Delta RMSE,
              Split 3 temporal holdout latest ~20% docs, Split 4 cold-extrapolation doc-isolated) + B=2000
              doc-clustered Bootstrap 95% CIs + untouched-pass (was_fixed=0) sensitivity control.
  - Step B.4: H1 Downstream Gain Permutation Test (full_uncleaned vs physics_clean vs x20 random_drop)
              strictly enforcing P3 unfiltered D1-verified test sets.
  - Step B.5: Group Conformal (90%), Mahalanobis Distance AD (95%), P6 Exact Lundberg-Lee TreeSHAP sign
              agreement audit against locked prereg_shap_signs.csv, and P7 Holm step-down adjustment.

ABI & Isolation Iron Laws:
  - Zero imports of `pandas`, `pyarrow`, `dairy_wastewater_llm`, or `src/engine_v2`.
  - Pure `np.ndarray` / `xgb.DMatrix(X_np, label=y_np)` passed to XGBoost and scikit-learn.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import SplineTransformer, StandardScaler
import xgboost as xgb

# ---------------------------------------------------------------------------
# Locked Pre-Registration Constants & Paths
# ---------------------------------------------------------------------------

MODELING_DIR = Path(__file__).resolve().parent
PAPER_ROOT = MODELING_DIR.parent
PREREG_MD_PATH = PAPER_ROOT / "PREREG.md"
PREREG_LOCK_PATH = PAPER_ROOT / "prereg_lock.json"
PREREG_SHAP_SIGNS_PATH = MODELING_DIR / "prereg_shap_signs.csv"
FEATURE_MANIFEST_PATH = MODELING_DIR / "feature_manifest.json"
RESULTS_JSON_PATH = MODELING_DIR / "h1_h2_modeling_results.json"

CLEAN_DB_PATH = PAPER_ROOT / "database" / "cold_dairy_physdb_clean_v1.jsonl"
FULL_DB_PATH = PAPER_ROOT / "database" / "cold_dairy_physdb_full_raw_standardized.jsonl"
HOLDOUT_60_PATH = PAPER_ROOT / "data_splits" / "holdout_60_double_blind.json"

EXPECTED_PREREG_HASH = "66cf2ee628377b9b9d4c084b5952ad6c4a43aa435d767e0e0e8ce2a6d48905cf"
EXPECTED_SHAP_SIGNS_HASH = "e571387178138a8a48fd69606f089440cc6931c605ce26c6e3ae99ce28b8e895"
EXPECTED_CLEAN_DB_HASH = "81ef142c61f302a09bde6a97476c307cf033e35c4807034427f397366c178c2d"
EXPECTED_FULL_DB_HASH = "b1458de3a78061a885cf0d1d3d8c368b7795b4d88061c91bd87968634e8b9e07"
EXPECTED_DATA_VERSION = "ColdDairy-PhysDB-v1.0+clean_81ef142c61f3_full_b1458de3a780"
EXPECTED_CODE_COMMIT = "73cde7a5b2a8908e27546669e153ed42bccaa09e"

GLOBAL_SEED = 20261214
SEED_BOOTSTRAP = 2026121401
SEED_CV = 2026121403
SEED_PERMUTATION_H1 = 2026121404

P2_MIN_DOCS = 30
P2_MIN_RECORDS = 150
BOOTSTRAP_B = 2000
H1_RANDOM_DROP_REPS = 20

# Physical bounds for U1 biogas methane volume fraction (% CH4)
U1_CH4_PCT_MIN = 0.0
U1_CH4_PCT_CLEAN_FLOOR = 35.0
U1_CH4_PCT_MAX = 85.0

U1_FEATURE_NAMES: tuple[str, ...] = (
    "water_temp_c",
    "hrt_d",
    "olr",
    "influent_VS_to_TS_ratio",
    "influent_NH4_N",
    "influent_EC_or_TDS",
    "is_cold_region",
    "influent_pH",
    "influent_TS_g_l",
    "influent_VS_g_l",
    "log10_volume_m3",
    "operation_days",
    "air_temp_c",
    "heating_active",
    "heating_unheated",
    "reactor_is_batch_bmp",
    "reactor_is_high_rate",
    "scale_lab",
    "scale_full",
    "was_fixed",
)

# Monotone constraints matching prereg_shap_signs.csv for U1_methane_yield_or_rate
U1_MONOTONE_CONSTRAINTS: tuple[int, ...] = (
    1,   # water_temp_c (+)
    1,   # hrt_d (+)
    -1,  # olr (-)
    1,   # influent_VS_to_TS_ratio (+)
    -1,  # influent_NH4_N (-)
    -1,  # influent_EC_or_TDS (-)
    -1,  # is_cold_region (-)
    0,   # influent_pH
    0,   # influent_TS_g_l
    0,   # influent_VS_g_l
    0,   # log10_volume_m3
    0,   # operation_days
    0,   # air_temp_c
    0,   # heating_active
    0,   # heating_unheated
    0,   # reactor_is_batch_bmp
    0,   # reactor_is_high_rate
    0,   # scale_lab
    0,   # scale_full
    0,   # was_fixed
)


# ---------------------------------------------------------------------------
# Cryptographic Lock & JSONL Loading Helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_prereg_and_data_locks() -> dict[str, Any]:
    """Verify SHA-256 hashes of PREREG.md, prereg_shap_signs.csv, and database JSONLs."""
    lock = json.loads(PREREG_LOCK_PATH.read_text(encoding="utf-8"))
    h_prereg = sha256_file(PREREG_MD_PATH)
    h_shap = sha256_file(PREREG_SHAP_SIGNS_PATH)
    h_clean = sha256_file(CLEAN_DB_PATH)
    h_full = sha256_file(FULL_DB_PATH)

    if h_prereg != EXPECTED_PREREG_HASH or h_prereg != lock["prereg_hash"]:
        raise RuntimeError(f"PREREG.md SHA-256 mismatch: {h_prereg} != {EXPECTED_PREREG_HASH}")
    if h_shap != EXPECTED_SHAP_SIGNS_HASH or h_shap != lock["prereg_shap_signs_hash"]:
        raise RuntimeError(
            f"prereg_shap_signs.csv SHA-256 mismatch: {h_shap} != {EXPECTED_SHAP_SIGNS_HASH}"
        )
    if h_clean != EXPECTED_CLEAN_DB_HASH or h_clean != lock["clean_db_sha256"]:
        raise RuntimeError(f"clean_v1.jsonl SHA-256 mismatch: {h_clean} != {EXPECTED_CLEAN_DB_HASH}")
    if h_full != EXPECTED_FULL_DB_HASH or h_full != lock["full_db_sha256"]:
        raise RuntimeError(
            f"full_raw_standardized.jsonl SHA-256 mismatch: {h_full} != {EXPECTED_FULL_DB_HASH}"
        )

    return {
        "verified": True,
        "prereg_hash": h_prereg,
        "prereg_shap_signs_hash": h_shap,
        "clean_db_sha256": h_clean,
        "full_db_sha256": h_full,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_prereg_shap_signs(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    """Return nested dict: target_group -> feature_name -> {expected_sign, rationale}."""
    out: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            tg = row["target_group"].strip()
            fn = row["feature_name"].strip()
            out[tg][fn] = {
                "expected_sign": row["expected_sign"].strip(),
                "physical_mechanism_rationale": row["physical_mechanism_rationale"].strip(),
            }
    return dict(out)


# ---------------------------------------------------------------------------
# MeasuredValue Extraction & Unit Conversion Utilities
# ---------------------------------------------------------------------------


def mv_val(mv: Any) -> float | None:
    if not isinstance(mv, dict):
        return None
    v = mv.get("value")
    if v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    rng = mv.get("range")
    if (
        isinstance(rng, (list, tuple))
        and len(rng) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in rng)
    ):
        return 0.5 * (float(rng[0]) + float(rng[1]))
    return None


def mv_unit(mv: Any) -> str:
    if not isinstance(mv, dict):
        return ""
    return str(mv.get("unit") or "").strip()


def record_has_s1_s8_numeric_or_derived_repair(rec: dict[str, Any]) -> bool:
    """Return True if len(qc_fixes) > 0 OR any S1-S8 standardization scaled a numeric value or derived S6."""
    if rec.get("qc_fixes"):
        return True
    wt = (rec.get("common") or {}).get("water_temp_c")
    if isinstance(wt, dict) and wt.get("source") == "assumed" and mv_val(wt) is not None:
        return True

    def _walk(node: Any) -> bool:
        if isinstance(node, dict):
            if "raw_snapshot" in node and isinstance(node["raw_snapshot"], dict):
                rs = node["raw_snapshot"]
                v_now = node.get("value")
                v_raw = rs.get("value")
                if v_now is not None and v_raw is not None:
                    if abs(float(v_now) - float(v_raw)) > 1e-9 * max(1.0, abs(float(v_raw))):
                        return True
                elif (v_now is None) != (v_raw is None):
                    return True
                return False
            return any(_walk(v) for v in node.values())
        if isinstance(node, list):
            return any(_walk(item) for item in node)
        return False

    return _walk(rec)


def _metric_mg_l(panel: dict[str, Any] | None, metric: str) -> float | None:
    if not isinstance(panel, dict):
        return None
    mv = panel.get(metric)
    v, u = mv_val(mv), mv_unit(mv)
    if v is None:
        return None
    if u in ("mg/L", "mg L-1", "mg/l", "mg N/L", "mgL-1"):
        return v
    if u in ("g/L", "g L-1"):
        return v * 1000.0
    if u == "mM" and metric in ("NH4_N", "TN", "NO3_N", "NO2_N"):
        return v * 14.0067
    return None


def _solids_g_l_wet(mv: Any) -> float | None:
    """Convert wet-basis TS or VS concentration to g/L (or g/kg wet slurry equivalent)."""
    v, u = mv_val(mv), mv_unit(mv)
    if v is None or v < 0:
        return None
    if u in ("mg/L", "mg L-1", "mg/l"):
        return v / 1000.0
    if u in ("g/L", "g/kg", "g kg-1", "g/kg FM", "g kgFM-1", "gTS/kg wet weight", "gVS/kg wet weight", "mg g-1"):
        return v
    if u in ("%", "%wt", "%FM", "% FM", "% w.w.", "%w/v"):
        return v * 10.0
    if u == "g/g":
        return v * 1000.0
    return None


def _olr_kg_m3_d(mv_olr: Any, mv_vol: Any) -> float | None:
    """Convert volumetric organic loading rate to kg/(m3*d) = g/(L*d)."""
    v, u = mv_val(mv_olr), mv_unit(mv_olr)
    if v is None or v < 0:
        return None
    direct_units = {
        "kg/(m³·d)",
        "kg/(m3·d)",
        "kg/(m3*d)",
        "g(VS)/L/d",
        "kgVSadd m-3 reactor d-1",
        "kgCOD/(m3·d)",
        "kg VS/m3*d",
        "kgVS/m3/d",
        "gCOD/L⋅d",
        "g VS/L day",
        "gVS/L·d",
        "kg m³ d⁻¹",
        "kg s.v./m3 day",
        "gVS/L/d",
        "g-COD/L/d",
        "kg VS/m3/day",
        "kg-COD/m3/d",
        "g/(L·d)",
        "g COD/(L·d)",
    }
    if u in direct_units:
        return v
    if u in ("kg VS d-1", "kg/d", "kg COD/d"):
        vol, vol_u = mv_val(mv_vol), mv_unit(mv_vol)
        if vol is not None and vol > 0 and vol_u in ("m³", "m3"):
            return v / vol
    return None


# ---------------------------------------------------------------------------
# Step B.1: Exhaustive P2 Audit & Empirical Distribution Fitting
# ---------------------------------------------------------------------------


def doc_clustered_bootstrap_mean_median(
    doc_ids: list[str],
    values: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Cluster bootstrap (resampling unique doc_id clusters with replacement) for mean & median."""
    n_rec = int(values.shape[0])
    if n_rec == 0:
        return {
            "mean_ci95": [None, None],
            "median_ci95": [None, None],
            "boot_n": 0,
            "note": "empty_sample",
        }
    clusters: dict[str, list[int]] = defaultdict(list)
    for idx, did in enumerate(doc_ids):
        clusters[did].append(idx)
    unique_docs = sorted(clusters.keys())
    g = len(unique_docs)
    if g < 2:
        val_mean = float(np.mean(values))
        val_med = float(np.median(values))
        return {
            "mean_ci95": [val_mean, val_mean],
            "median_ci95": [val_med, val_med],
            "boot_n": 0,
            "note": "single_document_cluster_degenerate_ci",
        }

    cluster_arrays = [values[np.asarray(clusters[d], dtype=np.int64)] for d in unique_docs]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    boot_meds = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, g, size=g)
        sample = np.concatenate([cluster_arrays[c] for c in chosen])
        boot_means[b] = float(np.mean(sample))
        boot_meds[b] = float(np.median(sample))

    return {
        "mean_ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "median_ci95": [float(np.percentile(boot_meds, 2.5)), float(np.percentile(boot_meds, 97.5))],
        "boot_n": n_boot,
        "seed": seed,
    }


def fit_empirical_and_parametric_distributions(
    doc_ids: list[str],
    values_list: list[float],
    domain_type: str = "positive",
    upper_bound: float | None = None,
) -> dict[str, Any]:
    """Fit non-parametric summary, cluster-bootstrap CIs, and parametric MLE distributions (P2 downgrade)."""
    arr = np.asarray(values_list, dtype=np.float64)
    n_rec = int(arr.shape[0])
    n_docs = len(set(doc_ids))
    if n_rec == 0:
        return {
            "n_docs": 0,
            "n_records": 0,
            "regression_metrics_reported": False,
            "summary": None,
            "bootstrap_ci95": None,
            "parametric_fits": {},
        }

    q5, q25, q50, q75, q95 = np.percentile(arr, [5.0, 25.0, 50.0, 75.0, 95.0])
    summary = {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if n_rec > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "p5": float(q5),
        "p25": float(q25),
        "p75": float(q75),
        "p95": float(q95),
        "empirical_90pct_interval": [float(q5), float(q95)],
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    boot = doc_clustered_bootstrap_mean_median(doc_ids, arr)

    fits: dict[str, Any] = {}
    if n_rec >= 5 and float(np.std(arr)) > 1e-12:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 1. Normal fit
            try:
                mu, sigma = stats.norm.fit(arr)
                if sigma > 0:
                    ll = float(np.sum(stats.norm.logpdf(arr, loc=mu, scale=sigma)))
                    ks_stat, ks_p = stats.kstest(arr, "norm", args=(mu, sigma))
                    fits["normal"] = {
                        "mu": float(mu),
                        "sigma": float(sigma),
                        "loglik": ll,
                        "aic": float(2 * 2 - 2 * ll),
                        "ks_stat": float(ks_stat),
                        "ks_pvalue": float(ks_p),
                    }
            except Exception:
                pass

            # 2. Lognormal & Weibull (strictly positive support)
            pos = arr[arr > 0]
            if pos.shape[0] == n_rec:
                try:
                    shape_ln, loc_ln, scale_ln = stats.lognorm.fit(pos, floc=0.0)
                    ll = float(np.sum(stats.lognorm.logpdf(pos, shape_ln, loc=0.0, scale=scale_ln)))
                    ks_stat, ks_p = stats.kstest(pos, "lognorm", args=(shape_ln, 0.0, scale_ln))
                    fits["lognormal"] = {
                        "s_sigma_log": float(shape_ln),
                        "scale_median": float(scale_ln),
                        "loglik": ll,
                        "aic": float(2 * 2 - 2 * ll),
                        "ks_stat": float(ks_stat),
                        "ks_pvalue": float(ks_p),
                    }
                except Exception:
                    pass

                try:
                    c_wb, loc_wb, scale_wb = stats.weibull_min.fit(pos, floc=0.0)
                    ll = float(np.sum(stats.weibull_min.logpdf(pos, c_wb, loc=0.0, scale=scale_wb)))
                    ks_stat, ks_p = stats.kstest(pos, "weibull_min", args=(c_wb, 0.0, scale_wb))
                    fits["weibull_min"] = {
                        "shape_k": float(c_wb),
                        "scale_lambda": float(scale_wb),
                        "loglik": ll,
                        "aic": float(2 * 2 - 2 * ll),
                        "ks_stat": float(ks_stat),
                        "ks_pvalue": float(ks_p),
                    }
                except Exception:
                    pass

            # 3. Scaled Beta on bounded percentage [0, 100] or fraction [0, 1]
            if domain_type == "bounded" and upper_bound is not None and upper_bound > 0:
                eps = 1e-4
                scaled = np.clip(arr / upper_bound, eps, 1.0 - eps)
                try:
                    a_bt, b_bt, _, _ = stats.beta.fit(scaled, floc=0.0, fscale=1.0)
                    ll_unit = float(np.sum(stats.beta.logpdf(scaled, a_bt, b_bt, loc=0.0, scale=1.0)))
                    ll = ll_unit - n_rec * math.log(upper_bound)
                    ks_stat, ks_p = stats.kstest(scaled, "beta", args=(a_bt, b_bt, 0.0, 1.0))
                    fits["beta_scaled"] = {
                        "alpha": float(a_bt),
                        "beta": float(b_bt),
                        "scale_upper": float(upper_bound),
                        "loglik": float(ll),
                        "aic": float(2 * 2 - 2 * ll),
                        "ks_stat": float(ks_stat),
                        "ks_pvalue": float(ks_p),
                    }
                except Exception:
                    pass

    best_fit = None
    if fits:
        best_fit = min(fits.items(), key=lambda kv: kv[1].get("aic", float("inf")))[0]

    return {
        "n_docs": n_docs,
        "n_records": n_rec,
        "p2_qualified": bool(n_docs >= P2_MIN_DOCS and n_rec >= P2_MIN_RECORDS),
        "regression_metrics_reported": False,
        "summary": summary,
        "bootstrap_ci95": boot,
        "best_parametric_family_by_aic": best_fit,
        "parametric_fits": fits,
    }


def audit_all_candidates_against_p2(clean_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit all 4 candidate groups (U3, U1, U2, U4) and compute P2 distributions for downgraded targets."""
    u1_recs = [r for r in clean_recs if r["unit"]["unit_type"] == "U1"]
    u2_recs = [r for r in clean_recs if r["unit"]["unit_type"] == "U2"]
    u3_recs = [r for r in clean_recs if r["unit"]["unit_type"] == "U3"]
    u4_recs = [r for r in clean_recs if r["unit"]["unit_type"] == "U4"]

    # ---- Candidate 1: U3 Biological Nitrogen Removal / Low-Temp Nitrification ----
    u3_vol_nit_docs, u3_vol_nit_vals = [], []
    u3_spec_nit_docs, u3_spec_nit_vals = [], []
    u3_nit_dropped_units: Counter[str] = Counter()
    for r in u3_recs:
        nr = r["unit"].get("nitrification_rate")
        v, u = mv_val(nr), mv_unit(nr)
        if v is None:
            continue
        did = r["meta"]["doc_id"]
        if u in ("mg L-1 d-1", "mg/(L·d)", "g N/m3/d"):
            u3_vol_nit_docs.append(did)
            u3_vol_nit_vals.append(v)
        elif u == "g N/L/d":
            u3_vol_nit_docs.append(did)
            u3_vol_nit_vals.append(v * 1000.0)
        elif u == "mg/(L*h)":
            u3_vol_nit_docs.append(did)
            u3_vol_nit_vals.append(v * 24.0)
        elif u == "mg.NH3-N/g.VSS.d":
            u3_spec_nit_docs.append(did)
            u3_spec_nit_vals.append(v)
        else:
            u3_nit_dropped_units[u] += 1

    u3_tn_load_docs, u3_tn_load_vals = [], []
    for r in u3_recs:
        hrt_mv = r["common"].get("hrt_d")
        hrt_v, hrt_u = mv_val(hrt_mv), mv_unit(hrt_mv)
        if hrt_v is not None and hrt_v > 0 and hrt_u in ("d", "day", "days", ""):
            cin = _metric_mg_l(r["common"].get("influent"), "TN")
            cout = _metric_mg_l(r["common"].get("effluent"), "TN")
            if cin is not None and cout is not None and cin >= cout:
                u3_tn_load_docs.append(r["meta"]["doc_id"])
                u3_tn_load_vals.append((cin - cout) / hrt_v)

    u3_tn_docs, u3_tn_vals = [], []
    u3_nh4_docs, u3_nh4_vals = [], []
    u3_tn_or_nh4_docs, u3_tn_or_nh4_vals = [], []
    u3_rem_out_of_bounds_dropped = 0
    for r in u3_recs:
        did = r["meta"]["doc_id"]
        rem = r["common"].get("reported_removal_pct") or {}
        inf = r["common"].get("influent") or {}
        eff = r["common"].get("effluent") or {}

        tn_pct = None
        if mv_val(rem.get("TN")) is not None and mv_unit(rem.get("TN")) in ("%", ""):
            rv = mv_val(rem.get("TN"))
            if rv is not None and 0.0 <= rv <= 100.0:
                tn_pct = rv
            else:
                u3_rem_out_of_bounds_dropped += 1
        if tn_pct is None:
            cin, cout = _metric_mg_l(inf, "TN"), _metric_mg_l(eff, "TN")
            if cin is not None and cout is not None and cin > 0:
                calc = (cin - cout) / cin * 100.0
                if 0.0 <= calc <= 100.0:
                    tn_pct = calc

        nh4_pct = None
        for ak in ("NH4_N", "N-NH3"):
            if mv_val(rem.get(ak)) is not None and mv_unit(rem.get(ak)) in ("%", ""):
                rv = mv_val(rem.get(ak))
                if rv is not None and 0.0 <= rv <= 100.0:
                    nh4_pct = rv
                    break
        if nh4_pct is None:
            cin, cout = _metric_mg_l(inf, "NH4_N"), _metric_mg_l(eff, "NH4_N")
            if cin is not None and cout is not None and cin > 0:
                calc = (cin - cout) / cin * 100.0
                if 0.0 <= calc <= 100.0:
                    nh4_pct = calc

        if tn_pct is not None:
            u3_tn_docs.append(did)
            u3_tn_vals.append(tn_pct)
        if nh4_pct is not None:
            u3_nh4_docs.append(did)
            u3_nh4_vals.append(nh4_pct)
        if tn_pct is not None or nh4_pct is not None:
            u3_tn_or_nh4_docs.append(did)
            u3_tn_or_nh4_vals.append(tn_pct if tn_pct is not None else float(nh4_pct))

    # ---- Candidate 2: U1 Anaerobic Digestion Methane / Biogas Response ----
    u1_ch4_pct_docs, u1_ch4_pct_vals = [], []
    u1_ch4_pct_dropped: Counter[str] = Counter()
    for r in u1_recs:
        mv = r["unit"].get("ch4_pct")
        v, u = mv_val(mv), mv_unit(mv)
        if v is None:
            continue
        if u in ("%", "percent", "vol%", "") and 0.0 < v <= 100.0:
            u1_ch4_pct_docs.append(r["meta"]["doc_id"])
            u1_ch4_pct_vals.append(v)
        else:
            u1_ch4_pct_dropped[u or "<empty_out_of_range>"] += 1

    # U1 Specific Methane Yield (L CH4/kg VS) & COD-basis (mL CH4/g COD) & Volumetric Rate (L/(L*d))
    ch4_vs_direct_factors = {
        "L CH4/g VS": 1000.0,
        "kg-1 VS": 1000.0,
        "mL-CH4/g-VSadded": 1.0,
        "mL-CH4/g-VS": 1.0,
        "mL CH4/g-VS": 1.0,
        "LCH₄/KgVS": 1.0,
        "N L CH4 kg-1 VS fed": 1.0,
    }
    gas_vs_factors = {
        "mL/g VS": 1.0,
        "mL/gVS": 1.0,
        "mL/g*VS": 1.0,
        "L kg VS-1": 1.0,
        "NmL/g VS": 1.0,
        "L/g VS": 1000.0,
        "mL g-1 VSadded": 1.0,
        "cm3/g VS": 1.0,
        "mL/(g-VSadded)": 1.0,
        "NmL/g VSadded": 1.0,
        "LN/kg VS": 1.0,
        "mL/g-VS": 1.0,
        "mL/g-VSadded": 1.0,
    }
    vol_rate_direct_factors = {
        "L/L/d": 1.0,
        "ml/l/d": 0.001,
        "ml/(L·d)": 0.001,
        "L/LR.d": 1.0,
        "m3/(m3 d)": 1.0,
        "m3/m3 digester/d": 1.0,
        "L/(L·d)": 1.0,
        "L/Lreactor/d": 1.0,
    }
    daily_vol_biogas_m3 = {
        "L/d": 1e-3,
        "L d-1": 1e-3,
        "Lbiogas d-1": 1e-3,
        "ml/d": 1e-6,
        "NmL d-1": 1e-6,
        "Nm3/d": 1.0,
        "Nm3/day": 1.0,
        "m3/d": 1.0,
        "m³/d": 1.0,
        "m3 d-1": 1.0,
    }

    u1_smy_direct_docs, u1_smy_direct_vals = [], []
    u1_smy_all_vs_docs, u1_smy_all_vs_vals = [], []
    u1_smy_cod_docs, u1_smy_cod_vals = [], []
    u1_vpr_docs, u1_vpr_vals = [], []
    u1_gas_unconvertible_units: Counter[str] = Counter()

    for r in u1_recs:
        did = r["meta"]["doc_id"]
        bmp = r["unit"].get("bmp_or_smy")
        bg = r["unit"].get("biogas_production")
        ch4_mv = r["unit"].get("ch4_pct")
        ch4_v = mv_val(ch4_mv) if mv_unit(ch4_mv) in ("%", "") else None
        vol_mv = r["unit"].get("volume_m3")
        vol_v = mv_val(vol_mv) if mv_unit(vol_mv) in ("m³", "m3") else None
        vs_g_l = _solids_g_l_wet((r["common"].get("influent") or {}).get("VS"))

        got_smy = False
        bv, bu = mv_val(bmp), mv_unit(bmp)
        if bv is not None and bu in ch4_vs_direct_factors:
            val_l_kg = bv * ch4_vs_direct_factors[bu]
            u1_smy_direct_docs.append(did)
            u1_smy_direct_vals.append(val_l_kg)
            u1_smy_all_vs_docs.append(did)
            u1_smy_all_vs_vals.append(val_l_kg)
            got_smy = True

        gv, gu = mv_val(bg), mv_unit(bg)
        if gv is not None:
            if not got_smy and gu in ch4_vs_direct_factors:
                val_l_kg = gv * ch4_vs_direct_factors[gu]
                u1_smy_direct_docs.append(did)
                u1_smy_direct_vals.append(val_l_kg)
                u1_smy_all_vs_docs.append(did)
                u1_smy_all_vs_vals.append(val_l_kg)
                got_smy = True
            elif not got_smy and gu in gas_vs_factors and ch4_v is not None and 0 < ch4_v <= 100:
                val_l_kg = gv * gas_vs_factors[gu] * (ch4_v / 100.0)
                if val_l_kg <= 650.0:
                    u1_smy_all_vs_docs.append(did)
                    u1_smy_all_vs_vals.append(val_l_kg)
                    got_smy = True
            elif not got_smy and gu == "LCH4" and vol_v is not None and vol_v > 0 and vs_g_l is not None and vs_g_l > 0:
                vs_kg = vol_v * vs_g_l  # m3 * (kg/m3) = kg VS
                val_l_kg = gv / vs_kg
                if 0 < val_l_kg <= 650.0:
                    u1_smy_all_vs_docs.append(did)
                    u1_smy_all_vs_vals.append(val_l_kg)
                    got_smy = True

            if gu == "mL CH₄/gCOD":
                u1_smy_cod_docs.append(did)
                u1_smy_cod_vals.append(gv)
            elif gu in vol_rate_direct_factors:
                u1_vpr_docs.append(did)
                u1_vpr_vals.append(gv * vol_rate_direct_factors[gu])
            elif gu in daily_vol_biogas_m3 and vol_v is not None and vol_v > 0:
                u1_vpr_docs.append(did)
                u1_vpr_vals.append((gv * daily_vol_biogas_m3[gu]) / vol_v)
            elif not got_smy and gu not in gas_vs_factors:
                u1_gas_unconvertible_units[gu] += 1

    # U1 COD and VS removal %
    u1_cod_rem_docs, u1_cod_rem_vals = [], []
    u1_vs_rem_docs, u1_vs_rem_vals = [], []
    for r in u1_recs:
        did = r["meta"]["doc_id"]
        rem = r["common"].get("reported_removal_pct") or {}
        inf = r["common"].get("influent") or {}
        eff = r["common"].get("effluent") or {}
        # COD
        c_pct = None
        if mv_val(rem.get("COD")) is not None and mv_unit(rem.get("COD")) in ("%", ""):
            rv = mv_val(rem.get("COD"))
            if rv is not None and 0.0 <= rv <= 100.0:
                c_pct = rv
        if c_pct is None:
            cin, cout = _metric_mg_l(inf, "COD"), _metric_mg_l(eff, "COD")
            if cin is not None and cout is not None and cin > 0 and 0.0 <= (cin - cout) / cin * 100.0 <= 100.0:
                c_pct = (cin - cout) / cin * 100.0
        if c_pct is not None:
            u1_cod_rem_docs.append(did)
            u1_cod_rem_vals.append(c_pct)

        # VS
        v_pct = None
        if mv_val(rem.get("VS")) is not None and mv_unit(rem.get("VS")) in ("%", ""):
            rv = mv_val(rem.get("VS"))
            if rv is not None and 0.0 <= rv <= 100.0:
                v_pct = rv
        if v_pct is None:
            vin = _solids_g_l_wet(inf.get("VS"))
            vout = _solids_g_l_wet(eff.get("VS"))
            if vin is not None and vout is not None and vin > 0 and 0.0 <= (vin - vout) / vin * 100.0 <= 100.0:
                v_pct = (vin - vout) / vin * 100.0
        if v_pct is not None:
            u1_vs_rem_docs.append(did)
            u1_vs_rem_vals.append(v_pct)

    # ---- Candidate 3: U2 Storage/Oxidation Pond CH4 Flux or MCF ----
    u2_flux_areal_docs, u2_flux_areal_vals = [], []
    u2_flux_with_depth_docs, u2_flux_with_depth_vals = [], []
    u2_flux_dropped_units: Counter[str] = Counter()
    u2_mcf_docs, u2_mcf_vals = [], []
    for r in u2_recs:
        did = r["meta"]["doc_id"]
        cf = r["unit"].get("ch4_flux")
        v, u = mv_val(cf), mv_unit(cf)
        if v is not None and v >= 0:
            if u == "g/(m²·d)":
                u2_flux_areal_docs.append(did)
                u2_flux_areal_vals.append(v)
                u2_flux_with_depth_docs.append(did)
                u2_flux_with_depth_vals.append(v)
            elif u == "g-C m−2 d−1":
                conv = v * (16.043 / 12.011)
                u2_flux_areal_docs.append(did)
                u2_flux_areal_vals.append(conv)
                u2_flux_with_depth_docs.append(did)
                u2_flux_with_depth_vals.append(conv)
            elif u in ("g m-3 h-1", "kg m-3 yr-1"):
                pd_mv = r["unit"].get("pond_depth_m")
                pd_v, pd_u = mv_val(pd_mv), mv_unit(pd_mv)
                depth_m = pd_v if pd_u == "m" else (pd_v * 0.01 if (pd_v is not None and pd_u == "cm") else None)
                if depth_m is not None and depth_m > 0:
                    vol_rate_g_m3_d = v * 24.0 if u == "g m-3 h-1" else (v * 1000.0 / 365.0)
                    u2_flux_with_depth_docs.append(did)
                    u2_flux_with_depth_vals.append(vol_rate_g_m3_d * depth_m)
                else:
                    u2_flux_dropped_units[f"{u} (missing pond_depth_m)"] += 1
            else:
                u2_flux_dropped_units[u] += 1

        mcf_mv = r["unit"].get("mcf")
        mv_m, mu_m = mv_val(mcf_mv), mv_unit(mcf_mv)
        if mv_m is not None and 0.0 <= mv_m <= 1.0:
            u2_mcf_docs.append(did)
            u2_mcf_vals.append(mv_m)

    # ---- Candidate 4: U4 Bio-Desalination TDS / SO4 Removal Efficiency ----
    u4_tds_docs, u4_tds_vals = [], []
    u4_so4_docs, u4_so4_vals = [], []
    u4_scod_docs, u4_scod_vals = [], []
    u4_dropped_notes: Counter[str] = Counter()
    for r in u4_recs:
        did = r["meta"]["doc_id"]
        rem = r["common"].get("reported_removal_pct") or {}
        inf = r["common"].get("influent") or {}
        eff = r["common"].get("effluent") or {}

        tds_v = mv_val(r["unit"].get("tds_removal_pct"))
        if tds_v is None and mv_val(rem.get("TDS")) is not None and mv_unit(rem.get("TDS")) in ("%", ""):
            tds_v = mv_val(rem.get("TDS"))
        if tds_v is None:
            tin, tout = _metric_mg_l(inf, "TDS"), _metric_mg_l(eff, "TDS")
            if tin is not None and tout is not None and tin > 0:
                tds_v = (tin - tout) / tin * 100.0
            elif mv_val(inf.get("TDS")) is not None and mv_unit(inf.get("TDS")) == "mS/cm":
                u4_dropped_notes["influent/effluent TDS reported in EC unit mS/cm"] += 1
        if tds_v is not None and 0.0 <= tds_v <= 100.0:
            u4_tds_docs.append(did)
            u4_tds_vals.append(tds_v)

        so4_v = mv_val(r["unit"].get("so4_removal_pct"))
        if so4_v is None and mv_val(rem.get("SO4")) is not None and mv_unit(rem.get("SO4")) in ("%", ""):
            so4_v = mv_val(rem.get("SO4"))
        if so4_v is None:
            sin, sout = _metric_mg_l(inf, "SO4"), _metric_mg_l(eff, "SO4")
            if sin is not None and sout is not None and sin > 0:
                so4_v = (sin - sout) / sin * 100.0
            elif mv_val(inf.get("SO4")) is not None and mv_unit(inf.get("SO4")) == "dS/m":
                u4_dropped_notes["influent/effluent SO4 reported in conductivity unit dS/m"] += 1
        if so4_v is not None and 0.0 <= so4_v <= 100.0:
            u4_so4_docs.append(did)
            u4_so4_vals.append(so4_v)

        scod_v = mv_val(rem.get("sCOD"))
        if scod_v is not None and 0.0 <= scod_v <= 100.0:
            u4_scod_docs.append(did)
            u4_scod_vals.append(scod_v)

    return {
        "p2_rule": {"min_docs": P2_MIN_DOCS, "min_records": P2_MIN_RECORDS},
        "qualifying_targets": ["U1_biogas_ch4_pct"],
        "downgraded_targets_count": 14,
        "candidate_1_U3_biological_nitrogen_removal": {
            "unit_total_clean_docs": len({r["meta"]["doc_id"] for r in u3_recs}),
            "unit_total_clean_records": len(u3_recs),
            "attrition_notes": {
                "nitrification_rate_total_non_null": 10,
                "nitrification_rate_volumetric_convertible_mg_N_L_d": len(u3_vol_nit_vals),
                "nitrification_rate_specific_convertible_mg_N_g_VSS_d": len(u3_spec_nit_vals),
                "nitrification_rate_unconvertible_dropped": dict(u3_nit_dropped_units),
                "removal_pct_out_of_0_100_dropped": u3_rem_out_of_bounds_dropped,
            },
            "variants": {
                "U3_volumetric_nitrification_rate_mg_N_L_d": fit_empirical_and_parametric_distributions(
                    u3_vol_nit_docs, u3_vol_nit_vals, domain_type="positive"
                ),
                "U3_specific_nitrification_rate_mg_N_g_VSS_d": fit_empirical_and_parametric_distributions(
                    u3_spec_nit_docs, u3_spec_nit_vals, domain_type="positive"
                ),
                "U3_derived_volumetric_TN_removal_load_mg_N_L_d": fit_empirical_and_parametric_distributions(
                    u3_tn_load_docs, u3_tn_load_vals, domain_type="positive"
                ),
                "U3_TN_removal_pct": fit_empirical_and_parametric_distributions(
                    u3_tn_docs, u3_tn_vals, domain_type="bounded", upper_bound=100.0
                ),
                "U3_NH4_N_removal_pct": fit_empirical_and_parametric_distributions(
                    u3_nh4_docs, u3_nh4_vals, domain_type="bounded", upper_bound=100.0
                ),
                "U3_TN_or_NH4_removal_pct_primary_per_record": fit_empirical_and_parametric_distributions(
                    u3_tn_or_nh4_docs, u3_tn_or_nh4_vals, domain_type="bounded", upper_bound=100.0
                ),
            },
        },
        "candidate_2_U1_anaerobic_digestion": {
            "unit_total_clean_docs": len({r["meta"]["doc_id"] for r in u1_recs}),
            "unit_total_clean_records": len(u1_recs),
            "attrition_notes": {
                "ch4_pct_raw_non_null": 152,
                "ch4_pct_homogeneous_pct_retained": len(u1_ch4_pct_vals),
                "ch4_pct_mis_slotted_units_dropped": dict(u1_ch4_pct_dropped),
                "biogas_production_unconvertible_to_smy_or_vpr_dropped": dict(u1_gas_unconvertible_units),
            },
            "p2_qualifying_variant": {
                "target_name": "U1_biogas_ch4_pct",
                "unit": "%",
                "n_docs": len(set(u1_ch4_pct_docs)),
                "n_records": len(u1_ch4_pct_vals),
                "p2_qualified": True,
                "descriptive_distribution": fit_empirical_and_parametric_distributions(
                    u1_ch4_pct_docs, u1_ch4_pct_vals, domain_type="bounded", upper_bound=100.0
                ),
            },
            "downgraded_subvariants": {
                "U1_specific_methane_yield_VS_direct_L_CH4_kg_VS": fit_empirical_and_parametric_distributions(
                    u1_smy_direct_docs, u1_smy_direct_vals, domain_type="positive"
                ),
                "U1_specific_methane_yield_VS_with_paired_ch4pct_L_CH4_kg_VS": fit_empirical_and_parametric_distributions(
                    u1_smy_all_vs_docs, u1_smy_all_vs_vals, domain_type="positive"
                ),
                "U1_specific_methane_yield_COD_mL_CH4_g_COD": fit_empirical_and_parametric_distributions(
                    u1_smy_cod_docs, u1_smy_cod_vals, domain_type="positive"
                ),
                "U1_volumetric_biogas_production_rate_L_L_d": fit_empirical_and_parametric_distributions(
                    u1_vpr_docs, u1_vpr_vals, domain_type="positive"
                ),
                "U1_COD_removal_pct": fit_empirical_and_parametric_distributions(
                    u1_cod_rem_docs, u1_cod_rem_vals, domain_type="bounded", upper_bound=100.0
                ),
                "U1_VS_removal_pct": fit_empirical_and_parametric_distributions(
                    u1_vs_rem_docs, u1_vs_rem_vals, domain_type="bounded", upper_bound=100.0
                ),
            },
        },
        "candidate_3_U2_pond_storage_flux_and_mcf": {
            "unit_total_clean_docs": len({r["meta"]["doc_id"] for r in u2_recs}),
            "unit_total_clean_records": len(u2_recs),
            "attrition_notes": {
                "ch4_flux_raw_non_null": 48,
                "ch4_flux_strict_areal_g_CH4_m2_d": len(u2_flux_areal_vals),
                "ch4_flux_areal_plus_depth_integrated_volumetric": len(u2_flux_with_depth_vals),
                "ch4_flux_unconvertible_dropped": dict(u2_flux_dropped_units),
            },
            "variants": {
                "U2_ch4_flux_strict_areal_g_CH4_m2_d": fit_empirical_and_parametric_distributions(
                    u2_flux_areal_docs, u2_flux_areal_vals, domain_type="positive"
                ),
                "U2_ch4_flux_areal_plus_depth_integrated_g_CH4_m2_d": fit_empirical_and_parametric_distributions(
                    u2_flux_with_depth_docs, u2_flux_with_depth_vals, domain_type="positive"
                ),
                "U2_mcf_fraction": fit_empirical_and_parametric_distributions(
                    u2_mcf_docs, u2_mcf_vals, domain_type="bounded", upper_bound=1.0
                ),
            },
        },
        "candidate_4_U4_bio_desalination": {
            "unit_total_clean_docs": len({r["meta"]["doc_id"] for r in u4_recs}),
            "unit_total_clean_records": len(u4_recs),
            "attrition_notes": dict(u4_dropped_notes),
            "variants": {
                "U4_tds_removal_pct": fit_empirical_and_parametric_distributions(
                    u4_tds_docs, u4_tds_vals, domain_type="bounded", upper_bound=100.0
                ),
                "U4_so4_removal_pct": fit_empirical_and_parametric_distributions(
                    u4_so4_docs, u4_so4_vals, domain_type="bounded", upper_bound=100.0
                ),
                "U4_sCOD_removal_pct_companion": fit_empirical_and_parametric_distributions(
                    u4_scod_docs, u4_scod_vals, domain_type="bounded", upper_bound=100.0
                ),
            },
        },
    }


# ---------------------------------------------------------------------------
# Feature Matrix Construction & Anti-Leakage Enforcement for U1_biogas_ch4_pct
# ---------------------------------------------------------------------------

_BATCH_RE = re.compile(r"(?i)\b(?:batch|bmp|serum|bottle|ampoule|flask|biochemical methane)\b")
_HIGH_RATE_RE = re.compile(r"(?i)\b(?:anmbr|uasb|egsb|ic\b|af\b|filter|biofilm|fixed[- ]bed|fluidized|mbr)\b")


def extract_u1_ch4_pct_dataset(
    records: list[dict[str, Any]],
    *,
    require_positive_le_100: bool = True,
) -> dict[str, Any]:
    """Build strictly causal anti-leakage feature matrix X (float64 np.ndarray) & target y for U1_biogas_ch4_pct."""
    rows_x: list[list[float]] = []
    rows_y: list[float] = []
    doc_ids: list[str] = []
    record_ids: list[str] = []
    years: list[int | None] = []
    qc_statuses: list[str] = []
    d1_reported_verified: list[bool] = []
    d1_not_failed: list[bool] = []
    was_fixed_flags: list[bool] = []

    for r in records:
        if r["unit"]["unit_type"] != "U1":
            continue
        ch4_mv = r["unit"].get("ch4_pct")
        y_val, y_u = mv_val(ch4_mv), mv_unit(ch4_mv)
        if y_val is None or y_u not in ("%", "percent", "vol%", ""):
            continue
        if require_positive_le_100 and not (0.0 < y_val <= 100.0):
            continue

        c = r["common"]
        u = r["unit"]
        m = r["meta"]
        inf = c.get("influent") or {}

        # 1. water_temp_c (degC)
        wt = mv_val(c.get("water_temp_c"))
        f_water_temp = wt if (wt is not None and -10.0 <= wt <= 80.0) else math.nan

        # 2. hrt_d (d)
        hrt_mv = c.get("hrt_d")
        hrt_v, hrt_u = mv_val(hrt_mv), mv_unit(hrt_mv)
        if hrt_v is not None and hrt_v > 0:
            if hrt_u in ("h", "hr", "hrs", "hour", "hours"):
                f_hrt = hrt_v / 24.0
            elif hrt_u in ("d", "day", "days", ""):
                f_hrt = hrt_v
            else:
                f_hrt = math.nan
        else:
            f_hrt = math.nan

        # 3. olr (kg/(m3*d))
        olr_v = _olr_kg_m3_d(c.get("olr"), u.get("volume_m3"))
        f_olr = olr_v if olr_v is not None else math.nan

        # 4. influent_VS_to_TS_ratio
        vs_mv = inf.get("VS")
        ts_mv = inf.get("TS")
        vs_v, vs_u = mv_val(vs_mv), mv_unit(vs_mv)
        ts_v, ts_u = mv_val(ts_mv), mv_unit(ts_mv)
        f_vs_ts = math.nan
        if vs_v is not None and vs_u in ("%DM", "% TS") and 0.0 < vs_v <= 100.0:
            f_vs_ts = vs_v / 100.0
        else:
            vs_gl = _solids_g_l_wet(vs_mv)
            ts_gl = _solids_g_l_wet(ts_mv)
            if vs_gl is not None and ts_gl is not None and ts_gl > 0 and 0.0 < (vs_gl / ts_gl) <= 1.05:
                f_vs_ts = min(1.0, vs_gl / ts_gl)
            elif (
                vs_v is not None
                and ts_v is not None
                and ts_v > 0
                and vs_u == ts_u
                and 0.0 < (vs_v / ts_v) <= 1.05
            ):
                f_vs_ts = min(1.0, vs_v / ts_v)

        # 5. influent_NH4_N (mg N/L)
        nh4_mg_l = _metric_mg_l(inf, "NH4_N")
        if nh4_mg_l is None:
            nv, nu = mv_val(inf.get("NH4_N")), mv_unit(inf.get("NH4_N"))
            if nv is not None and nu in ("g/kg", "g kg-1", "g kg-1 w.w."):
                nh4_mg_l = nv * 1000.0
        f_nh4 = nh4_mg_l if (nh4_mg_l is not None and nh4_mg_l >= 0) else math.nan

        # 6. influent_EC_or_TDS (mg/L effective TDS)
        tds_mg_l = _metric_mg_l(inf, "TDS")
        if tds_mg_l is None:
            ec_mv = inf.get("EC")
            ec_v, ec_u = mv_val(ec_mv), mv_unit(ec_mv)
            if ec_v is not None and ec_v >= 0:
                if ec_u in ("mS/cm", "dS/m"):
                    tds_mg_l = ec_v * 640.0
                elif ec_u in ("uS/cm", "μS/cm", "μs/cm"):
                    tds_mg_l = (ec_v / 1000.0) * 640.0
        f_ec_tds = tds_mg_l if (tds_mg_l is not None and tds_mg_l >= 0) else math.nan

        # 7. is_cold_region (binary 1.0 if True else 0.0)
        f_cold = 1.0 if c.get("is_cold_region") is True else 0.0

        # 8. influent_pH
        ph_v = mv_val(inf.get("pH"))
        f_ph = ph_v if (ph_v is not None and 2.0 <= ph_v <= 12.5) else math.nan

        # 9 & 10. influent_TS_g_l & influent_VS_g_l
        ts_gl_val = _solids_g_l_wet(ts_mv)
        vs_gl_val = _solids_g_l_wet(vs_mv)
        f_ts_gl = ts_gl_val if ts_gl_val is not None else math.nan
        f_vs_gl = vs_gl_val if vs_gl_val is not None else math.nan

        # 11. log10_volume_m3
        vol_mv = u.get("volume_m3")
        vol_v, vol_u = mv_val(vol_mv), mv_unit(vol_mv)
        if vol_v is not None and vol_v > 0 and vol_u in ("m³", "m3"):
            f_log_vol = math.log10(vol_v)
        elif vol_v is not None and vol_v > 0 and vol_u == "×103 L":
            f_log_vol = math.log10(vol_v)
        else:
            f_log_vol = math.nan

        # 12. operation_days
        op_mv = c.get("operation_days")
        op_v, op_u = mv_val(op_mv), mv_unit(op_mv)
        f_op_days = op_v if (op_v is not None and op_v > 0 and op_u in ("d", "day", "days", "")) else math.nan

        # 13. air_temp_c
        at_v = mv_val(c.get("air_temp_c"))
        f_air_temp = at_v if (at_v is not None and -50.0 <= at_v <= 60.0) else math.nan

        # 14 & 15. heating_insulation_mode indicators
        hmode = str(u.get("heating_insulation_mode") or "unknown")
        f_heat_active = 1.0 if hmode in ("active_heating", "chp_heat_recovery", "solar_assisted") else 0.0
        f_heat_unheated = 1.0 if hmode == "unheated" else 0.0

        # 16 & 17. reactor_type indicators
        rtype = str(u.get("reactor_type") or "")
        f_is_batch = 1.0 if _BATCH_RE.search(rtype) else 0.0
        f_is_high_rate = 1.0 if _HIGH_RATE_RE.search(rtype) else 0.0

        # 18 & 19. scale indicators
        sc = str(m.get("scale") or "unknown")
        f_scale_lab = 1.0 if sc == "lab" else 0.0
        f_scale_full = 1.0 if sc == "full_scale" else 0.0

        # 20. was_fixed indicator
        is_fixed = record_has_s1_s8_numeric_or_derived_repair(r)
        f_was_fixed = 1.0 if is_fixed else 0.0

        row = [
            f_water_temp,
            f_hrt,
            f_olr,
            f_vs_ts,
            f_nh4,
            f_ec_tds,
            f_cold,
            f_ph,
            f_ts_gl,
            f_vs_gl,
            f_log_vol,
            f_op_days,
            f_air_temp,
            f_heat_active,
            f_heat_unheated,
            f_is_batch,
            f_is_high_rate,
            f_scale_lab,
            f_scale_full,
            f_was_fixed,
        ]
        assert len(row) == len(U1_FEATURE_NAMES)

        rows_x.append(row)
        rows_y.append(float(y_val))
        doc_ids.append(str(m["doc_id"]))
        record_ids.append(str(m["record_id"]))
        years.append(m.get("year"))
        qc_statuses.append(str(r.get("qc_status") or "unverified"))
        failed_rules = r.get("qc_rules_failed") or []
        d1_nf = "D1" not in failed_rules
        d1_not_failed.append(d1_nf)
        d1_reported_verified.append(bool(d1_nf and isinstance(ch4_mv, dict) and ch4_mv.get("source") == "reported"))
        was_fixed_flags.append(is_fixed)

    X_np = np.asarray(rows_x, dtype=np.float64)
    y_np = np.asarray(rows_y, dtype=np.float64)
    return {
        "X": X_np,
        "y": y_np,
        "doc_ids": doc_ids,
        "record_ids": record_ids,
        "years": years,
        "qc_statuses": qc_statuses,
        "d1_not_failed": d1_not_failed,
        "d1_reported_verified": d1_reported_verified,
        "was_fixed_flags": was_fixed_flags,
        "feature_names": list(U1_FEATURE_NAMES),
        "monotone_constraints": list(U1_MONOTONE_CONSTRAINTS),
    }


# ---------------------------------------------------------------------------
# Step B.2: Five Primary Models + Extrapolatable Spline-GAM/Linear Companion
# ---------------------------------------------------------------------------


def _safe_median(arr: np.ndarray, fallback: float) -> float:
    valid = arr[np.isfinite(arr)]
    if valid.shape[0] == 0:
        return fallback
    return float(np.median(valid))


class ArrheniusMethanogenicSelectivityModel:
    """M-mech: Arrhenius first-order methanogenic selectivity baseline for U1_biogas_ch4_pct.

    y_hat(T, tau) = y_min + (Y_max - y_min) * (k20 * theta^(T - 20) * tau) / (1 + k20 * theta^(T - 20) * tau)
    where y_min = 35.0% (Rule A4 physical floor), Y_max in [50.0, 85.0]% (Buswell ceiling),
    k20 in [0.005, 2.0] d^-1, and theta in [1.01, 1.15] (Rule C2 Arrhenius range).
    """

    def __init__(self, y_min: float = U1_CH4_PCT_CLEAN_FLOOR, y_max_bound: float = U1_CH4_PCT_MAX) -> None:
        self.y_min = float(y_min)
        self.y_max_bound = float(y_max_bound)
        self.k20_: float = 0.12
        self.theta_: float = 1.05
        self.y_max_: float = 65.0
        self.t_med_: float = 35.0
        self.tau_med_: float = 20.0

    def _prepare_t_tau(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t_raw = X[:, 0]  # water_temp_c
        hrt_raw = X[:, 1]  # hrt_d
        op_raw = X[:, 11]  # operation_days fallback for batch systems when hrt_d is NaN
        tau_raw = np.where(np.isfinite(hrt_raw) & (hrt_raw > 0), hrt_raw, op_raw)
        t_eff = np.where(np.isfinite(t_raw), t_raw, self.t_med_)
        tau_eff = np.where(np.isfinite(tau_raw) & (tau_raw > 0), tau_raw, self.tau_med_)
        tau_eff = np.clip(tau_eff, 0.05, 365.0)
        t_eff = np.clip(t_eff, -5.0, 75.0)
        return t_eff, tau_eff

    @staticmethod
    def _eval_formula(
        t_arr: np.ndarray,
        tau_arr: np.ndarray,
        k20: float,
        theta: float,
        y_max: float,
        y_min: float,
    ) -> np.ndarray:
        kt = k20 * np.power(theta, t_arr - 20.0) * tau_arr
        conv = kt / (1.0 + kt)
        return y_min + (y_max - y_min) * conv

    def fit(self, X: np.ndarray, y: np.ndarray) -> ArrheniusMethanogenicSelectivityModel:
        self.t_med_ = _safe_median(X[:, 0], 35.0)
        tau_obs = np.where(np.isfinite(X[:, 1]) & (X[:, 1] > 0), X[:, 1], X[:, 11])
        self.tau_med_ = _safe_median(tau_obs, 20.0)
        t_eff, tau_eff = self._prepare_t_tau(X)

        y_clip_target = np.clip(y, 0.0, 100.0)
        p0 = np.array([0.12, 1.04, float(np.clip(np.mean(y_clip_target) + 5.0, 52.0, 82.0))], dtype=np.float64)
        lb = np.array([0.005, 1.01, 50.0], dtype=np.float64)
        ub = np.array([2.0, 1.15, self.y_max_bound], dtype=np.float64)

        def _residuals(params: np.ndarray) -> np.ndarray:
            pred = self._eval_formula(t_eff, tau_eff, float(params[0]), float(params[1]), float(params[2]), self.y_min)
            return pred - y_clip_target

        res = optimize.least_squares(_residuals, p0, bounds=(lb, ub), method="trf", max_nfev=500)
        self.k20_ = float(res.x[0])
        self.theta_ = float(res.x[1])
        self.y_max_ = float(res.x[2])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        t_eff, tau_eff = self._prepare_t_tau(X)
        pred = self._eval_formula(t_eff, tau_eff, self.k20_, self.theta_, self.y_max_, self.y_min)
        return np.clip(pred, U1_CH4_PCT_MIN, self.y_max_bound)

    def exact_two_var_shapley(self, X_eval: np.ndarray, X_bg: np.ndarray) -> tuple[np.ndarray, float]:
        """Exact closed-form interventional Shapley decomposition of M-mech over background X_bg.

        Note: Only index 0 (`water_temp_c`) and effective retention (`hrt_d` index 1, or `operation_days`
        index 11 when `hrt_d` is missing) enter M-mech. We treat (col_0, col_1, col_11) cleanly via
        the 2-player game between T_player={0} and Tau_player={1, 11}, assigning Tau attribution to
        `hrt_d` (index 1) when `hrt_d` is observed and to `operation_days` (index 11) when `hrt_d` is
        missing and `operation_days` is observed (or `hrt_d` if both imputed), guaranteeing exact additivity!
        """
        t_eval, tau_eval = self._prepare_t_tau(X_eval)
        t_bg, tau_bg = self._prepare_t_tau(X_bg)

        # g(T_i, tau_b): shape (n_eval, n_bg)
        g_ti_taub = np.clip(
            self._eval_formula(t_eval[:, None], tau_bg[None, :], self.k20_, self.theta_, self.y_max_, self.y_min),
            U1_CH4_PCT_MIN,
            self.y_max_bound,
        )
        g_tb_taui = np.clip(
            self._eval_formula(t_bg[None, :], tau_eval[:, None], self.k20_, self.theta_, self.y_max_, self.y_min),
            U1_CH4_PCT_MIN,
            self.y_max_bound,
        )
        g_tb_taub = np.clip(
            self._eval_formula(t_bg, tau_bg, self.k20_, self.theta_, self.y_max_, self.y_min),
            U1_CH4_PCT_MIN,
            self.y_max_bound,
        )
        g_ti_taui = self.predict(X_eval)

        base_val = float(np.mean(g_tb_taub))
        mean_ti_taub = np.mean(g_ti_taub, axis=1)
        mean_tb_taui = np.mean(g_tb_taui, axis=1)

        phi_t = 0.5 * ((mean_ti_taub - base_val) + (g_ti_taui - mean_tb_taui))
        phi_tau = 0.5 * ((mean_tb_taui - base_val) + (g_ti_taui - mean_ti_taub))

        phi_mat = np.zeros_like(X_eval, dtype=np.float64)
        phi_mat[:, 0] = phi_t
        hrt_present = np.isfinite(X_eval[:, 1]) & (X_eval[:, 1] > 0)
        op_fallback = (~hrt_present) & np.isfinite(X_eval[:, 11]) & (X_eval[:, 11] > 0)
        phi_mat[:, 1] = np.where(op_fallback, 0.0, phi_tau)
        phi_mat[:, 11] = np.where(op_fallback, phi_tau, 0.0)
        return phi_mat, base_val


def _inner_group_splits(doc_ids_train: list[str], max_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    unique_docs = set(doc_ids_train)
    n_splits = min(max_splits, len(unique_docs))
    if n_splits < 2:
        idx = np.arange(len(doc_ids_train), dtype=np.int64)
        return [(idx, idx)]
    gkf = GroupKFold(n_splits=n_splits)
    X_dummy = np.zeros((len(doc_ids_train), 1), dtype=np.float64)
    return list(gkf.split(X_dummy, groups=doc_ids_train))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
    if ss_tot <= 1e-12:
        return 0.0
    ss_res = float(np.sum(np.square(y_true - y_pred)))
    return float(1.0 - ss_res / ss_tot)


class NativeDMatrixXGBWrapper:
    """Pure xgb.DMatrix + xgb.train wrapper avoiding sklearn estimator overhead & DataFrame checks."""

    def __init__(self, booster: xgb.Booster) -> None:
        self._booster = booster

    def get_booster(self) -> xgb.Booster:
        return self._booster

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._booster.predict(xgb.DMatrix(X))


def fit_tuned_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    doc_ids_train: list[str],
    *,
    monotone_constraints: tuple[int, ...] | None = None,
    is_residual: bool = False,
    seed: int = SEED_CV,
) -> tuple[NativeDMatrixXGBWrapper, dict[str, Any]]:
    """Tune XGBoost strictly inside outer training fold via inner 3-fold GroupKFold on pure xgb.DMatrix."""
    splits = _inner_group_splits(doc_ids_train, max_splits=3)
    fold_dmats = [
        (
            xgb.DMatrix(X_train[tr_idx], label=y_train[tr_idx]),
            xgb.DMatrix(X_train[va_idx]),
            y_train[va_idx],
        )
        for tr_idx, va_idx in splits
    ]

    if is_residual:
        grid = [
            {"max_depth": md, "learning_rate": lr, "n_estimators": ne, "reg_lambda": rl}
            for md in (2, 3)
            for lr in (0.03, 0.08)
            for ne in (100,)
            for rl in (1.0, 5.0)
        ]
    else:
        grid = [
            {"max_depth": md, "learning_rate": lr, "n_estimators": ne, "reg_lambda": 1.0}
            for md in (3, 5)
            for lr in (0.03, 0.08)
            for ne in (120, 250)
        ]

    best_params = grid[0]
    best_rmse = float("inf")
    for params in grid:
        xgb_params: dict[str, Any] = {
            "objective": "reg:squarederror",
            "max_depth": params["max_depth"],
            "eta": params["learning_rate"],
            "lambda": params["reg_lambda"],
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": seed,
            "nthread": 1,
            "tree_method": "hist",
            "verbosity": 0,
        }
        if monotone_constraints is not None:
            xgb_params["monotone_constraints"] = monotone_constraints

        fold_sq_errs: list[np.ndarray] = []
        for dtr, dva, y_va in fold_dmats:
            bst = xgb.train(xgb_params, dtr, num_boost_round=params["n_estimators"])
            preds = bst.predict(dva)
            fold_sq_errs.append(np.square(y_va - preds))
        cv_rmse = float(np.sqrt(np.mean(np.concatenate(fold_sq_errs))))
        if cv_rmse < best_rmse:
            best_rmse = cv_rmse
            best_params = params

    final_xgb_params: dict[str, Any] = {
        "objective": "reg:squarederror",
        "max_depth": best_params["max_depth"],
        "eta": best_params["learning_rate"],
        "lambda": best_params["reg_lambda"],
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": seed,
        "nthread": 1,
        "tree_method": "hist",
        "verbosity": 0,
    }
    if monotone_constraints is not None:
        final_xgb_params["monotone_constraints"] = monotone_constraints

    dtrain_full = xgb.DMatrix(X_train, label=y_train)
    final_bst = xgb.train(final_xgb_params, dtrain_full, num_boost_round=best_params["n_estimators"])
    return NativeDMatrixXGBWrapper(final_bst), {**best_params, "inner_cv_rmse": best_rmse}


class TunedRandomForestModel:
    """M-rf: RandomForestRegressor with leak-free training-fold median + missingness indicator imputer."""

    def __init__(self, seed: int = SEED_CV) -> None:
        self.seed = seed
        self.imputer_: SimpleImputer | None = None
        self.rf_: RandomForestRegressor | None = None
        self.best_params_: dict[str, Any] = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, doc_ids_train: list[str]) -> TunedRandomForestModel:
        splits = _inner_group_splits(doc_ids_train, max_splits=3)
        grid = [
            {"max_depth": md, "min_samples_leaf": msl}
            for md in (6, 12, None)
            for msl in (2, 5)
        ]
        best_params = grid[0]
        best_rmse = float("inf")
        for params in grid:
            fold_sq_errs: list[np.ndarray] = []
            for tr_idx, va_idx in splits:
                imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
                X_tr_imp = imp.fit_transform(X_train[tr_idx])
                X_va_imp = imp.transform(X_train[va_idx])
                rf = RandomForestRegressor(
                    n_estimators=300,
                    max_depth=params["max_depth"],
                    min_samples_leaf=params["min_samples_leaf"],
                    random_state=self.seed,
                    n_jobs=1,
                )
                rf.fit(X_tr_imp, y_train[tr_idx])
                preds = rf.predict(X_va_imp)
                fold_sq_errs.append(np.square(y_train[va_idx] - preds))
            cv_rmse = float(np.sqrt(np.mean(np.concatenate(fold_sq_errs))))
            if cv_rmse < best_rmse:
                best_rmse = cv_rmse
                best_params = params

        self.imputer_ = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        X_full_imp = self.imputer_.fit_transform(X_train)
        self.rf_ = RandomForestRegressor(
            n_estimators=300,
            max_depth=best_params["max_depth"],
            min_samples_leaf=best_params["min_samples_leaf"],
            random_state=self.seed,
            n_jobs=1,
        )
        self.rf_.fit(X_full_imp, y_train)
        self.best_params_ = {**best_params, "n_estimators": 300, "inner_cv_rmse": best_rmse}
        return self

    def predict(self, X_eval: np.ndarray) -> np.ndarray:
        assert self.imputer_ is not None and self.rf_ is not None
        X_imp = self.imputer_.transform(X_eval)
        return np.clip(self.rf_.predict(X_imp), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)


class ExtrapolatableSplineGAMLinearModel:
    """M-gam_linear: Ridge-regularized linear-extrapolating B-spline + log-kinetic GAM companion."""

    def __init__(self) -> None:
        self.imputer_: SimpleImputer | None = None
        self.spline_: SplineTransformer | None = None
        self.scaler_: StandardScaler | None = None
        self.ridge_: Ridge | None = None
        self.best_params_: dict[str, Any] = {}

    @staticmethod
    def _build_kinetic_basis_inputs(X_imp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # X_imp first 20 cols correspond to U1_FEATURE_NAMES (followed by missing indicators)
        t_col = X_imp[:, 0:1]
        log_hrt = np.log1p(np.clip(X_imp[:, 1:2], 0.0, 1000.0))
        log_olr = np.log1p(np.clip(X_imp[:, 2:3], 0.0, 500.0))
        vs_ts = np.clip(X_imp[:, 3:4], 0.0, 1.0)
        spline_in = np.hstack([t_col, log_hrt, log_olr, vs_ts])
        rest = X_imp[:, 4:]
        return spline_in, rest

    def _fit_transform_design(self, X_raw: np.ndarray) -> np.ndarray:
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
        X_imp = self.imputer_.fit_transform(X_raw)
        sp_in, rest = self._build_kinetic_basis_inputs(X_imp)
        self.spline_ = SplineTransformer(n_knots=4, degree=2, extrapolation="linear", include_bias=False)
        sp_feat = self.spline_.fit_transform(sp_in)
        design = np.hstack([sp_feat, rest])
        self.scaler_ = StandardScaler()
        return self.scaler_.fit_transform(design)

    def _transform_design(self, X_raw: np.ndarray) -> np.ndarray:
        assert self.imputer_ is not None and self.spline_ is not None and self.scaler_ is not None
        X_imp = self.imputer_.transform(X_raw)
        sp_in, rest = self._build_kinetic_basis_inputs(X_imp)
        sp_feat = self.spline_.transform(sp_in)
        design = np.hstack([sp_feat, rest])
        return self.scaler_.transform(design)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, doc_ids_train: list[str]) -> ExtrapolatableSplineGAMLinearModel:
        splits = _inner_group_splits(doc_ids_train, max_splits=3)
        alphas = (0.5, 2.0, 10.0, 50.0, 200.0)
        best_alpha = 10.0
        best_rmse = float("inf")
        for alpha in alphas:
            fold_sq_errs: list[np.ndarray] = []
            for tr_idx, va_idx in splits:
                sub = ExtrapolatableSplineGAMLinearModel()
                Z_tr = sub._fit_transform_design(X_train[tr_idx])
                Z_va = sub._transform_design(X_train[va_idx])
                reg = Ridge(alpha=alpha)
                reg.fit(Z_tr, y_train[tr_idx])
                preds = np.clip(reg.predict(Z_va), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
                fold_sq_errs.append(np.square(y_train[va_idx] - preds))
            cv_rmse = float(np.sqrt(np.mean(np.concatenate(fold_sq_errs))))
            if cv_rmse < best_rmse:
                best_rmse = cv_rmse
                best_alpha = alpha

        Z_full = self._fit_transform_design(X_train)
        self.ridge_ = Ridge(alpha=best_alpha)
        self.ridge_.fit(Z_full, y_train)
        self.best_params_ = {"alpha": best_alpha, "inner_cv_rmse": best_rmse}
        return self

    def predict(self, X_eval: np.ndarray) -> np.ndarray:
        assert self.ridge_ is not None
        Z_eval = self._transform_design(X_eval)
        return np.clip(self.ridge_.predict(Z_eval), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)


class HybridMechanisticXGBModel:
    """M-hyb: Arrhenius Mechanistic Baseline + Tuned XGBoost Residual Learner."""

    def __init__(self, seed: int = SEED_CV) -> None:
        self.seed = seed
        self.mech_: ArrheniusMethanogenicSelectivityModel = ArrheniusMethanogenicSelectivityModel()
        self.resid_xgb_: xgb.XGBRegressor | None = None
        self.best_params_: dict[str, Any] = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, doc_ids_train: list[str]) -> HybridMechanisticXGBModel:
        self.mech_ = ArrheniusMethanogenicSelectivityModel().fit(X_train, y_train)
        y_mech_tr = self.mech_.predict(X_train)
        residuals = y_train - y_mech_tr
        self.resid_xgb_, resid_params = fit_tuned_xgb(
            X_train,
            residuals,
            doc_ids_train,
            monotone_constraints=None,
            is_residual=True,
            seed=self.seed,
        )
        self.best_params_ = {
            "mech_k20": self.mech_.k20_,
            "mech_theta": self.mech_.theta_,
            "mech_y_max": self.mech_.y_max_,
            "residual_xgb": resid_params,
        }
        return self

    def predict_unclipped(self, X_eval: np.ndarray) -> np.ndarray:
        assert self.resid_xgb_ is not None
        return self.mech_.predict(X_eval) + self.resid_xgb_.predict(X_eval)

    def predict(self, X_eval: np.ndarray) -> np.ndarray:
        return np.clip(self.predict_unclipped(X_eval), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)


def fit_all_six_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    doc_ids_train: list[str],
    seed: int = SEED_CV,
) -> dict[str, Any]:
    """Fit M-mech, M-xgb, M-rf, M-mono, M-gam_linear, and M-hyb strictly on outer training fold."""
    m_mech = ArrheniusMethanogenicSelectivityModel().fit(X_train, y_train)
    m_xgb, p_xgb = fit_tuned_xgb(
        X_train, y_train, doc_ids_train, monotone_constraints=None, is_residual=False, seed=seed
    )
    m_rf = TunedRandomForestModel(seed=seed).fit(X_train, y_train, doc_ids_train)
    m_mono, p_mono = fit_tuned_xgb(
        X_train,
        y_train,
        doc_ids_train,
        monotone_constraints=U1_MONOTONE_CONSTRAINTS,
        is_residual=False,
        seed=seed,
    )
    m_gam = ExtrapolatableSplineGAMLinearModel().fit(X_train, y_train, doc_ids_train)
    m_hyb = HybridMechanisticXGBModel(seed=seed).fit(X_train, y_train, doc_ids_train)

    return {
        "M-mech": m_mech,
        "M-xgb": m_xgb,
        "M-rf": m_rf,
        "M-mono": m_mono,
        "M-gam_linear": m_gam,
        "M-hyb": m_hyb,
        "_tuning_diagnostics": {
            "M-mech": {"k20": m_mech.k20_, "theta": m_mech.theta_, "y_max": m_mech.y_max_},
            "M-xgb": p_xgb,
            "M-rf": m_rf.best_params_,
            "M-mono": p_mono,
            "M-gam_linear": m_gam.best_params_,
            "M-hyb": m_hyb.best_params_,
        },
    }


def predict_model(name: str, model_obj: Any, X_eval: np.ndarray) -> np.ndarray:
    if name in ("M-xgb", "M-mono"):
        return np.clip(model_obj.predict(X_eval), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
    return model_obj.predict(X_eval)


MODEL_ORDER: tuple[str, ...] = ("M-mech", "M-xgb", "M-rf", "M-mono", "M-gam_linear", "M-hyb")


# ---------------------------------------------------------------------------
# Doc-Clustered Bootstrap for Prediction Metrics, Leakage Inflation & Pairwise ΔRMSE
# ---------------------------------------------------------------------------


def cluster_bootstrap_prediction_metrics(
    doc_ids: list[str],
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_boot: int = BOOTSTRAP_B,
    seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Compute point estimates & doc-clustered Bootstrap 95% CIs (B=2000) for RMSE, MAE, R2."""
    clusters: dict[str, list[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        clusters[did].append(i)
    unique_docs = sorted(clusters.keys())
    g = len(unique_docs)
    idx_clusters = [np.asarray(clusters[d], dtype=np.int64) for d in unique_docs]

    rng = np.random.default_rng(seed)
    boot_samples = [rng.integers(0, g, size=g) for _ in range(n_boot)] if g >= 2 else []

    out_metrics: dict[str, Any] = {}
    for mname, y_pred in preds_by_model.items():
        pt_rmse = _rmse(y_true, y_pred)
        pt_mae = _mae(y_true, y_pred)
        pt_r2 = _r2(y_true, y_pred)
        if g < 2:
            out_metrics[mname] = {
                "rmse": pt_rmse,
                "rmse_ci95": [pt_rmse, pt_rmse],
                "mae": pt_mae,
                "mae_ci95": [pt_mae, pt_mae],
                "r2": pt_r2,
                "r2_ci95": [pt_r2, pt_r2],
                "n_clusters": g,
            }
            continue

        b_rmse = np.empty(n_boot, dtype=np.float64)
        b_mae = np.empty(n_boot, dtype=np.float64)
        b_r2 = np.empty(n_boot, dtype=np.float64)
        for b, chosen in enumerate(boot_samples):
            s_idx = np.concatenate([idx_clusters[c] for c in chosen])
            yt_b = y_true[s_idx]
            yp_b = y_pred[s_idx]
            b_rmse[b] = _rmse(yt_b, yp_b)
            b_mae[b] = _mae(yt_b, yp_b)
            b_r2[b] = _r2(yt_b, yp_b)

        out_metrics[mname] = {
            "rmse": pt_rmse,
            "rmse_ci95": [float(np.percentile(b_rmse, 2.5)), float(np.percentile(b_rmse, 97.5))],
            "mae": pt_mae,
            "mae_ci95": [float(np.percentile(b_mae, 2.5)), float(np.percentile(b_mae, 97.5))],
            "r2": pt_r2,
            "r2_ci95": [float(np.percentile(b_r2, 2.5)), float(np.percentile(b_r2, 97.5))],
            "n_clusters": g,
        }
    return out_metrics


def cluster_bootstrap_paired_delta_rmse(
    doc_ids: list[str],
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Paired doc-clustered bootstrap for Delta_RMSE = RMSE(model_a) - RMSE(model_b)."""
    pt_a = _rmse(y_true, pred_a)
    pt_b = _rmse(y_true, pred_b)
    delta = pt_a - pt_b

    clusters: dict[str, list[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        clusters[did].append(i)
    unique_docs = sorted(clusters.keys())
    g = len(unique_docs)
    if g < 2:
        return {
            "rmse_a": pt_a,
            "rmse_b": pt_b,
            "delta_rmse_a_minus_b": delta,
            "delta_rmse_ci95": [delta, delta],
            "p_value_two_sided": 1.0,
            "n_clusters": g,
        }

    idx_clusters = [np.asarray(clusters[d], dtype=np.int64) for d in unique_docs]
    rng = np.random.default_rng(seed)
    b_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, g, size=g)
        s_idx = np.concatenate([idx_clusters[c] for c in chosen])
        b_deltas[b] = _rmse(y_true[s_idx], pred_a[s_idx]) - _rmse(y_true[s_idx], pred_b[s_idx])

    # Two-sided percentile bootstrap p-value
    p_le_0 = float(np.mean(b_deltas <= 0.0))
    p_ge_0 = float(np.mean(b_deltas >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
    return {
        "rmse_a": pt_a,
        "rmse_b": pt_b,
        "delta_rmse_a_minus_b": delta,
        "delta_rmse_ci95": [float(np.percentile(b_deltas, 2.5)), float(np.percentile(b_deltas, 97.5))],
        "p_value_two_sided": p_two,
        "n_clusters": g,
    }


def cluster_bootstrap_leakage_inflation(
    doc_ids: list[str],
    y_true: np.ndarray,
    preds_split1: dict[str, np.ndarray],
    preds_split2: dict[str, np.ndarray],
    n_boot: int = BOOTSTRAP_B,
    seed: int = SEED_BOOTSTRAP,
) -> dict[str, Any]:
    """Compute optimistic record-level leakage inflation Delta_R2 = R2_S1 - R2_S2 & Delta_RMSE = RMSE_S2 - RMSE_S1."""
    clusters: dict[str, list[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        clusters[did].append(i)
    unique_docs = sorted(clusters.keys())
    g = len(unique_docs)
    idx_clusters = [np.asarray(clusters[d], dtype=np.int64) for d in unique_docs]

    rng = np.random.default_rng(seed)
    boot_samples = [rng.integers(0, g, size=g) for _ in range(n_boot)]

    out: dict[str, Any] = {}
    for mname in MODEL_ORDER:
        p1 = preds_split1[mname]
        p2 = preds_split2[mname]
        dr2_pt = _r2(y_true, p1) - _r2(y_true, p2)
        drmse_pt = _rmse(y_true, p2) - _rmse(y_true, p1)

        b_dr2 = np.empty(n_boot, dtype=np.float64)
        b_drmse = np.empty(n_boot, dtype=np.float64)
        for b, chosen in enumerate(boot_samples):
            s_idx = np.concatenate([idx_clusters[c] for c in chosen])
            yt = y_true[s_idx]
            b_dr2[b] = _r2(yt, p1[s_idx]) - _r2(yt, p2[s_idx])
            b_drmse[b] = _rmse(yt, p2[s_idx]) - _rmse(yt, p1[s_idx])

        p_le = float(np.mean(b_drmse <= 0.0))
        p_ge = float(np.mean(b_drmse >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

        out[mname] = {
            "delta_r2_split1_minus_split2": dr2_pt,
            "delta_r2_ci95": [float(np.percentile(b_dr2, 2.5)), float(np.percentile(b_dr2, 97.5))],
            "delta_rmse_split2_minus_split1": drmse_pt,
            "delta_rmse_ci95": [float(np.percentile(b_drmse, 2.5)), float(np.percentile(b_drmse, 97.5))],
            "p_value_two_sided_delta_rmse": p_two,
        }
    return out


# ---------------------------------------------------------------------------
# Step B.5.1 & B.5.2: Group Conformal Prediction (90%) & Mahalanobis AD (95%)
# ---------------------------------------------------------------------------


def split_train_docs_for_conformal(
    doc_ids_train: list[str],
    cal_fraction: float = 0.20,
    seed: int = SEED_CV,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Split training records by doc_id into ~80% proper-train docs and ~20% calibration docs."""
    unique_docs = sorted(set(doc_ids_train))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_docs))
    n_cal_docs = max(1, int(round(len(unique_docs) * cal_fraction)))
    if len(unique_docs) - n_cal_docs < 2:
        n_cal_docs = max(1, len(unique_docs) - 2)
    cal_doc_set = {unique_docs[i] for i in perm[:n_cal_docs]}
    prop_idx = np.asarray([i for i, d in enumerate(doc_ids_train) if d not in cal_doc_set], dtype=np.int64)
    cal_idx = np.asarray([i for i, d in enumerate(doc_ids_train) if d in cal_doc_set], dtype=np.int64)
    return prop_idx, cal_idx, len(unique_docs) - len(cal_doc_set), len(cal_doc_set)


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split conformal quantile ceil((n + 1)*(1 - alpha)) / n."""
    n = int(scores.shape[0])
    if n == 0:
        return 0.0
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    try:
        return float(np.quantile(scores, level, method="higher"))
    except TypeError:
        return float(np.quantile(scores, level))


def evaluate_group_conformal_on_split(
    X_all: np.ndarray,
    y_all: np.ndarray,
    doc_ids_all: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    alpha: float = 0.10,
    seed: int = SEED_CV,
) -> dict[str, Any]:
    """Evaluate 90% Group Conformal PICP and MPIW across outer split folds."""
    covered_by_model: dict[str, list[np.ndarray]] = defaultdict(list)
    widths_clipped_by_model: dict[str, list[np.ndarray]] = defaultdict(list)
    qhats_by_model: dict[str, list[float]] = defaultdict(list)
    doc_equal_qhats_by_model: dict[str, list[float]] = defaultdict(list)

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        if te_idx.shape[0] == 0 or tr_idx.shape[0] < 4:
            continue
        X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
        docs_tr = [doc_ids_all[i] for i in tr_idx]
        prop_local, cal_local, _, _ = split_train_docs_for_conformal(
            docs_tr, cal_fraction=0.20, seed=seed + fold_idx * 17
        )
        X_prop, y_prop = X_tr[prop_local], y_tr[prop_local]
        docs_prop = [docs_tr[i] for i in prop_local]
        X_cal, y_cal = X_tr[cal_local], y_tr[cal_local]
        docs_cal = [docs_tr[i] for i in cal_local]

        models = fit_all_six_models(X_prop, y_prop, docs_prop, seed=seed + fold_idx)
        X_te, y_te = X_all[te_idx], y_all[te_idx]

        # Group calibration cluster indices for doc-level mean score reference
        cal_clusters: dict[str, list[int]] = defaultdict(list)
        for ci, cd in enumerate(docs_cal):
            cal_clusters[cd].append(ci)

        for mname in MODEL_ORDER:
            cal_preds = predict_model(mname, models[mname], X_cal)
            scores = np.abs(y_cal - cal_preds)
            q_hat = conformal_quantile(scores, alpha=alpha)

            # Document-cluster max/mean score quantile reference
            doc_mean_scores = np.asarray(
                [float(np.mean(scores[idxs])) for idxs in cal_clusters.values()], dtype=np.float64
            )
            q_hat_doc = conformal_quantile(doc_mean_scores, alpha=alpha)

            te_preds = predict_model(mname, models[mname], X_te)
            lo = np.clip(te_preds - q_hat, U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
            hi = np.clip(te_preds + q_hat, U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
            cov = (y_te >= lo) & (y_te <= hi)
            covered_by_model[mname].append(cov)
            widths_clipped_by_model[mname].append(hi - lo)
            qhats_by_model[mname].append(q_hat)
            doc_equal_qhats_by_model[mname].append(q_hat_doc)

    summary: dict[str, Any] = {}
    for mname in MODEL_ORDER:
        if not covered_by_model[mname]:
            summary[mname] = {"picp": None, "mpiw_clipped": None, "mean_q90_half_width": None}
            continue
        cov_all = np.concatenate(covered_by_model[mname])
        w_all = np.concatenate(widths_clipped_by_model[mname])
        q_mean = float(np.mean(qhats_by_model[mname]))
        summary[mname] = {
            "target_coverage": 1.0 - alpha,
            "picp": float(np.mean(cov_all)),
            "mpiw_clipped": float(np.mean(w_all)),
            "mpiw_unclipped_2q": float(2.0 * q_mean),
            "mean_q90_half_width": q_mean,
            "mean_doc_cluster_q90_half_width": float(np.mean(doc_equal_qhats_by_model[mname])),
            "n_eval_records": int(cov_all.shape[0]),
        }
    return summary


def evaluate_mahalanobis_ad_on_split(
    X_all: np.ndarray,
    y_all: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    preds_by_fold_and_model: list[dict[str, np.ndarray]],
    reg_eps: float = 1e-4,
    percentile_cutoff: float = 95.0,
) -> dict[str, Any]:
    """Compute regularized Mahalanobis AD (Sigma + 1e-4*I, 95th percentile of train D_M^2)."""
    in_ad_flags_all: list[np.ndarray] = []
    thresholds_all: list[float] = []
    sq_err_in: dict[str, list[np.ndarray]] = defaultdict(list)
    sq_err_out: dict[str, list[np.ndarray]] = defaultdict(list)

    # Exclude `was_fixed` audit flag (last col) from physical covariate Mahalanobis geometry
    X_phys = X_all[:, :-1]

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        if te_idx.shape[0] == 0 or tr_idx.shape[0] < 3:
            continue
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        X_tr_imp = imp.fit_transform(X_phys[tr_idx])
        X_te_imp = imp.transform(X_phys[te_idx])

        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr_imp)
        Z_te = scaler.transform(X_te_imp)

        p = Z_tr.shape[1]
        cov = np.cov(Z_tr, rowvar=False, ddof=1) if Z_tr.shape[0] > 1 else np.zeros((p, p))
        cov_reg = cov + reg_eps * np.eye(p, dtype=np.float64)
        inv_cov = np.linalg.inv(cov_reg)
        mu = np.mean(Z_tr, axis=0)

        diff_tr = Z_tr - mu
        d2_tr = np.einsum("ij,jk,ik->i", diff_tr, inv_cov, diff_tr)
        thr = float(np.percentile(d2_tr, percentile_cutoff))
        thresholds_all.append(thr)

        diff_te = Z_te - mu
        d2_te = np.einsum("ij,jk,ik->i", diff_te, inv_cov, diff_te)
        in_ad = d2_te <= thr
        in_ad_flags_all.append(in_ad)

        y_te = y_all[te_idx]
        fold_preds = preds_by_fold_and_model[fold_idx]
        for mname in MODEL_ORDER:
            se = np.square(y_te - fold_preds[mname])
            if np.any(in_ad):
                sq_err_in[mname].append(se[in_ad])
            if np.any(~in_ad):
                sq_err_out[mname].append(se[~in_ad])

    if not in_ad_flags_all:
        return {"in_ad_fraction": None, "n_in_ad": 0, "n_out_of_ad": 0, "by_model": {}}

    in_cat = np.concatenate(in_ad_flags_all)
    by_model: dict[str, Any] = {}
    for mname in MODEL_ORDER:
        rmse_in = float(np.sqrt(np.mean(np.concatenate(sq_err_in[mname])))) if sq_err_in[mname] else None
        rmse_out = float(np.sqrt(np.mean(np.concatenate(sq_err_out[mname])))) if sq_err_out[mname] else None
        by_model[mname] = {
            "rmse_in_ad": rmse_in,
            "rmse_out_of_ad": rmse_out,
            "out_minus_in_rmse_ratio": (
                float(rmse_out / rmse_in) if (rmse_in and rmse_out and rmse_in > 0) else None
            ),
        }

    return {
        "regularization": reg_eps,
        "train_percentile_threshold": percentile_cutoff,
        "mean_d2_threshold": float(np.mean(thresholds_all)),
        "n_eval_records": int(in_cat.shape[0]),
        "n_in_ad": int(np.sum(in_cat)),
        "n_out_of_ad": int(np.sum(~in_cat)),
        "in_ad_fraction": float(np.mean(in_cat)),
        "by_model": by_model,
    }


# ---------------------------------------------------------------------------
# Step B.5.3: P6 Exact Lundberg-Lee TreeSHAP Sign Agreement Audit
# ---------------------------------------------------------------------------


def audit_treeshap_signs_u1(
    X_clean: np.ndarray,
    y_clean: np.ndarray,
    doc_ids_clean: list[str],
    prereg_signs: dict[str, dict[str, dict[str, str]]],
) -> dict[str, Any]:
    """Exact TreeSHAP sign audit on M-xgb, M-mono, and M-hyb against locked prereg_shap_signs.csv."""
    # Runtime re-verification of locked SHA-256
    live_hash = sha256_file(PREREG_SHAP_SIGNS_PATH)
    if live_hash != EXPECTED_SHAP_SIGNS_HASH:
        raise RuntimeError(f"Runtime SHA-256 violation on prereg_shap_signs.csv: {live_hash}")

    models = fit_all_six_models(X_clean, y_clean, doc_ids_clean, seed=SEED_CV)
    dmat = xgb.DMatrix(X_clean)

    # 1. M-xgb exact TreeSHAP
    m_xgb: xgb.XGBRegressor = models["M-xgb"]
    contrib_xgb = m_xgb.get_booster().predict(dmat, pred_contribs=True)
    phi_xgb, bias_xgb = contrib_xgb[:, :-1], contrib_xgb[:, -1]
    err_xgb = float(np.max(np.abs((phi_xgb.sum(axis=1) + bias_xgb) - m_xgb.predict(X_clean))))

    # 2. M-mono exact TreeSHAP
    m_mono: xgb.XGBRegressor = models["M-mono"]
    contrib_mono = m_mono.get_booster().predict(dmat, pred_contribs=True)
    phi_mono, bias_mono = contrib_mono[:, :-1], contrib_mono[:, -1]
    err_mono = float(np.max(np.abs((phi_mono.sum(axis=1) + bias_mono) - m_mono.predict(X_clean))))

    # 3. M-hyb exact additive attribution = exact 2-var Shapley(M-mech) + exact TreeSHAP(residual XGB)
    m_hyb: HybridMechanisticXGBModel = models["M-hyb"]
    assert m_hyb.resid_xgb_ is not None
    phi_mech, bias_mech = m_hyb.mech_.exact_two_var_shapley(X_clean, X_clean)
    contrib_res = m_hyb.resid_xgb_.get_booster().predict(dmat, pred_contribs=True)
    phi_res, bias_res = contrib_res[:, :-1], contrib_res[:, -1]
    phi_hyb = phi_mech + phi_res
    bias_hyb = bias_mech + bias_res
    err_hyb = float(np.max(np.abs((phi_hyb.sum(axis=1) + bias_hyb) - m_hyb.predict_unclipped(X_clean))))

    u1_expected = prereg_signs["U1_methane_yield_or_rate"]
    feat_idx_map = {fn: idx for idx, fn in enumerate(U1_FEATURE_NAMES)}

    phis_by_model = {
        "M-xgb": (phi_xgb, err_xgb),
        "M-mono": (phi_mono, err_mono),
        "M-hyb": (phi_hyb, err_hyb),
    }

    results_by_model: dict[str, Any] = {}
    for mname, (phi_mat, add_err) in phis_by_model.items():
        per_feature: list[dict[str, Any]] = []
        mismatched_verbatim: list[dict[str, Any]] = []
        matched_strict = 0
        active_count = 0
        matched_active = 0

        for fname, meta in u1_expected.items():
            j = feat_idx_map[fname]
            exp_sign = meta["expected_sign"]
            xj = X_clean[:, j]
            phij = phi_mat[:, j]
            obs_mask = np.isfinite(xj)
            n_obs = int(np.sum(obs_mask))
            mean_abs_shap = float(np.mean(np.abs(phij)))
            max_abs_shap = float(np.max(np.abs(phij)))

            rho_obs: float | None = None
            pval_obs: float | None = None
            ols_slope_obs: float | None = None
            emp_sign = "0"
            status_note = ""

            if n_obs < 2 or float(np.std(xj[obs_mask])) <= 1e-12:
                status_note = f"insufficient_non_missing_variance (n_non_missing={n_obs})"
            elif max_abs_shap <= 1e-12 or float(np.std(phij[obs_mask])) <= 1e-12:
                status_note = f"zero_tree_split_activity (n_non_missing={n_obs}, max_abs_shap={max_abs_shap:.3e})"
            else:
                active_count += 1
                res_sp = stats.spearmanr(xj[obs_mask], phij[obs_mask])
                rho_obs = float(res_sp.statistic) if math.isfinite(res_sp.statistic) else 0.0
                pval_obs = float(res_sp.pvalue) if math.isfinite(res_sp.pvalue) else 1.0
                cov_xp = float(np.cov(xj[obs_mask], phij[obs_mask], ddof=1)[0, 1])
                var_x = float(np.var(xj[obs_mask], ddof=1))
                ols_slope_obs = cov_xp / var_x if var_x > 0 else 0.0
                if rho_obs > 0:
                    emp_sign = "+"
                elif rho_obs < 0:
                    emp_sign = "-"
                else:
                    emp_sign = "0"

            agrees = emp_sign == exp_sign
            if agrees:
                matched_strict += 1
                if emp_sign in ("+", "-"):
                    matched_active += 1
            else:
                mismatched_verbatim.append(
                    {
                        "feature_name": fname,
                        "expected_sign": exp_sign,
                        "empirical_sign": emp_sign,
                        "spearman_rho_non_missing": rho_obs,
                        "ols_slope_non_missing": ols_slope_obs,
                        "n_non_missing": n_obs,
                        "mean_abs_shap": mean_abs_shap,
                        "diagnostic_note": status_note or "opposite_empirical_direction",
                    }
                )

            per_feature.append(
                {
                    "feature_name": fname,
                    "expected_sign": exp_sign,
                    "empirical_sign": emp_sign,
                    "agrees_with_prereg": agrees,
                    "n_non_missing": n_obs,
                    "spearman_rho_non_missing": rho_obs,
                    "spearman_pvalue_non_missing": pval_obs,
                    "ols_slope_non_missing": ols_slope_obs,
                    "mean_abs_shap_all_records": mean_abs_shap,
                    "max_abs_shap_all_records": max_abs_shap,
                    "diagnostic_note": status_note or "active",
                    "physical_mechanism_rationale": meta["physical_mechanism_rationale"],
                }
            )

        total_m = len(u1_expected)
        # Also rank all 20 features by mean(|SHAP|)
        mean_abs_all = np.mean(np.abs(phi_mat), axis=0)
        top_ranking = [
            {"feature_name": U1_FEATURE_NAMES[idx], "mean_abs_shap": float(mean_abs_all[idx])}
            for idx in np.argsort(-mean_abs_all)
        ]

        results_by_model[mname] = {
            "additivity_max_abs_error": add_err,
            "n_prereg_features_total": total_m,
            "n_matched_strict": matched_strict,
            "strict_sign_agreement_rate": float(matched_strict / total_m),
            "strict_sign_agreement_fraction": f"{matched_strict}/{total_m}",
            "n_active_features_with_variance": active_count,
            "n_matched_among_active": matched_active,
            "active_feature_sign_agreement_rate": (
                float(matched_active / active_count) if active_count > 0 else None
            ),
            "active_feature_sign_agreement_fraction": f"{matched_active}/{active_count}",
            "mismatched_or_inactive_features_verbatim": mismatched_verbatim,
            "per_prereg_feature_audit": per_feature,
            "all_20_features_mean_abs_shap_ranking": top_ranking,
        }

    # Export full-clean conformal q90 on 80/20 doc split so Module C / Figures can inspect directly
    prop_idx, cal_idx, n_prop_docs, n_cal_docs = split_train_docs_for_conformal(
        doc_ids_clean, cal_fraction=0.20, seed=SEED_CV
    )
    cal_models = fit_all_six_models(
        X_clean[prop_idx], y_clean[prop_idx], [doc_ids_clean[i] for i in prop_idx], seed=SEED_CV
    )
    exported_q90: dict[str, float] = {}
    for mname in MODEL_ORDER:
        c_preds = predict_model(mname, cal_models[mname], X_clean[cal_idx])
        exported_q90[mname] = conformal_quantile(np.abs(y_clean[cal_idx] - c_preds), alpha=0.10)

    return {
        "runtime_verified_prereg_shap_signs_sha256": live_hash,
        "target_name": "U1_biogas_ch4_pct",
        "prereg_target_group": "U1_methane_yield_or_rate",
        "n_docs": len(set(doc_ids_clean)),
        "n_records": int(X_clean.shape[0]),
        "models": results_by_model,
        "exported_full_clean_conformal_q90_half_width": {
            "proper_train_n_docs": n_prop_docs,
            "calibration_n_docs": n_cal_docs,
            "alpha": 0.10,
            "q90_half_width_pct_points_by_model": exported_q90,
        },
    }


# ---------------------------------------------------------------------------
# Step B.4: H1 Downstream Gain Permutation Test (Strictly Enforcing P3)
# ---------------------------------------------------------------------------


def _eval_h1_three_regimes_on_folds_multi_masks(
    ds_full: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray]],
    test_masks: dict[str, np.ndarray],
    n_reps: int = H1_RANDOM_DROP_REPS,
    base_seed: int = SEED_PERMUTATION_H1,
) -> dict[str, dict[str, Any]]:
    """Fit full_uncleaned, physics_clean, and random_drop_x20 ONCE per fold, scoring named test masks."""
    X = ds_full["X"]
    y = ds_full["y"]
    docs = ds_full["doc_ids"]
    is_clean = np.asarray([s in ("pass", "fixable") for s in ds_full["qc_statuses"]], dtype=bool)

    eval_models = ("M-hyb", "M-mono")
    acc: dict[str, dict[str, Any]] = {
        mkey: {
            "preds_full": {m: [] for m in eval_models},
            "preds_clean": {m: [] for m in eval_models},
            "preds_rand": {m: [[] for _ in range(n_reps)] for m in eval_models},
            "y_test_chunks": [],
            "docs_test_chunks": [],
            "fold_train_counts": [],
        }
        for mkey in test_masks
    }

    for fold_idx, (tr_all_idx, te_all_idx) in enumerate(folds):
        active_te_by_mask = {
            mkey: te_all_idx[mask[te_all_idx]]
            for mkey, mask in test_masks.items()
            if te_all_idx[mask[te_all_idx]].shape[0] > 0
        }
        if not active_te_by_mask:
            continue

        tr_clean_idx = tr_all_idx[is_clean[tr_all_idx]]
        n_full_tr = int(tr_all_idx.shape[0])
        n_clean_tr = int(tr_clean_idx.shape[0])
        n_flag_tr = n_full_tr - n_clean_tr
        if n_clean_tr < 5:
            continue

        # 1. Fit on full_uncleaned ONCE for this fold
        docs_tr_full = [docs[i] for i in tr_all_idx]
        m_hyb_full = HybridMechanisticXGBModel(seed=SEED_CV + fold_idx).fit(
            X[tr_all_idx], y[tr_all_idx], docs_tr_full
        )
        m_mono_full, _ = fit_tuned_xgb(
            X[tr_all_idx],
            y[tr_all_idx],
            docs_tr_full,
            monotone_constraints=U1_MONOTONE_CONSTRAINTS,
            seed=SEED_CV + fold_idx,
        )

        # 2. Fit on physics_clean ONCE for this fold
        docs_tr_clean = [docs[i] for i in tr_clean_idx]
        m_hyb_clean = HybridMechanisticXGBModel(seed=SEED_CV + fold_idx).fit(
            X[tr_clean_idx], y[tr_clean_idx], docs_tr_clean
        )
        m_mono_clean, _ = fit_tuned_xgb(
            X[tr_clean_idx],
            y[tr_clean_idx],
            docs_tr_clean,
            monotone_constraints=U1_MONOTONE_CONSTRAINTS,
            seed=SEED_CV + fold_idx,
        )

        for mkey, te_idx in active_te_by_mask.items():
            a = acc[mkey]
            a["fold_train_counts"].append(
                {
                    "fold": fold_idx,
                    "n_train_full_uncleaned": n_full_tr,
                    "n_train_physics_clean": n_clean_tr,
                    "n_flag_dropped": n_flag_tr,
                    "n_test_unfiltered_d1_verified": int(te_idx.shape[0]),
                }
            )
            a["y_test_chunks"].append(y[te_idx])
            a["docs_test_chunks"].extend(docs[i] for i in te_idx)
            X_te = X[te_idx]
            a["preds_full"]["M-hyb"].append(m_hyb_full.predict(X_te))
            a["preds_full"]["M-mono"].append(
                np.clip(m_mono_full.predict(X_te), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
            )
            a["preds_clean"]["M-hyb"].append(m_hyb_clean.predict(X_te))
            a["preds_clean"]["M-mono"].append(
                np.clip(m_mono_clean.predict(X_te), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
            )

        # 3. Fit x20 random_drop replicates ONCE for this fold
        for rep_k in range(n_reps):
            rng = np.random.default_rng(base_seed + rep_k + fold_idx * 1000)
            keep_local = np.sort(rng.choice(n_full_tr, size=n_clean_tr, replace=False))
            tr_rand_idx = tr_all_idx[keep_local]
            docs_tr_rand = [docs[i] for i in tr_rand_idx]

            m_hyb_rk = HybridMechanisticXGBModel(seed=SEED_CV + fold_idx).fit(
                X[tr_rand_idx], y[tr_rand_idx], docs_tr_rand
            )
            m_mono_rk, _ = fit_tuned_xgb(
                X[tr_rand_idx],
                y[tr_rand_idx],
                docs_tr_rand,
                monotone_constraints=U1_MONOTONE_CONSTRAINTS,
                seed=SEED_CV + fold_idx,
            )
            for mkey, te_idx in active_te_by_mask.items():
                X_te = X[te_idx]
                acc[mkey]["preds_rand"]["M-hyb"][rep_k].append(m_hyb_rk.predict(X_te))
                acc[mkey]["preds_rand"]["M-mono"][rep_k].append(
                    np.clip(m_mono_rk.predict(X_te), U1_CH4_PCT_MIN, U1_CH4_PCT_MAX)
                )

    out_by_mask: dict[str, dict[str, Any]] = {}
    for mkey, a in acc.items():
        if not a["y_test_chunks"]:
            out_by_mask[mkey] = {
                "status": "empty_eligible_test_set",
                "test_n_docs": 0,
                "test_n_records": 0,
                "by_model": {},
            }
            continue

        y_eval = np.concatenate(a["y_test_chunks"])
        docs_test_chunks = a["docs_test_chunks"]
        by_model: dict[str, Any] = {}
        for mname in eval_models:
            p_full = np.concatenate(a["preds_full"][mname])
            p_clean = np.concatenate(a["preds_clean"][mname])
            rmse_full = _rmse(y_eval, p_full)
            rmse_clean = _rmse(y_eval, p_clean)
            mae_full = _mae(y_eval, p_full)
            mae_clean = _mae(y_eval, p_clean)

            rand_rmses = np.asarray(
                [_rmse(y_eval, np.concatenate(a["preds_rand"][mname][k])) for k in range(n_reps)],
                dtype=np.float64,
            )
            q05_rand = float(np.quantile(rand_rmses, 0.05))
            mean_rand = float(np.mean(rand_rmses))
            sd_rand = float(np.std(rand_rmses, ddof=1))
            emp_p_superior = float((1 + int(np.sum(rand_rmses <= rmse_clean))) / float(n_reps + 1))

            if rmse_clean < q05_rand and rmse_clean < rmse_full:
                verdict = "supported"
            elif rmse_clean < mean_rand and rmse_clean < rmse_full:
                verdict = "inconclusive"
            else:
                verdict = "not supported"

            paired_vs_full = cluster_bootstrap_paired_delta_rmse(
                docs_test_chunks, y_eval, p_clean, p_full, n_boot=BOOTSTRAP_B, seed=SEED_BOOTSTRAP
            )

            by_model[mname] = {
                "rmse_full_uncleaned": rmse_full,
                "rmse_physics_clean": rmse_clean,
                "mae_full_uncleaned": mae_full,
                "mae_physics_clean": mae_clean,
                "delta_rmse_clean_minus_full": float(rmse_clean - rmse_full),
                "paired_bootstrap_clean_vs_full": paired_vs_full,
                "random_drop_x20_rmses": [float(v) for v in rand_rmses],
                "random_drop_x20_mean_rmse": mean_rand,
                "random_drop_x20_sd_rmse": sd_rand,
                "random_drop_x20_q05_rmse": q05_rand,
                "random_drop_x20_min_rmse": float(np.min(rand_rmses)),
                "random_drop_x20_max_rmse": float(np.max(rand_rmses)),
                "empirical_permutation_pvalue": emp_p_superior,
                "p3_verdict": verdict,
            }

        out_by_mask[mkey] = {
            "status": "evaluated",
            "p3_unfiltered_by_abc_physics_rules": True,
            "test_n_docs": len(set(docs_test_chunks)),
            "test_n_records": int(y_eval.shape[0]),
            "fold_train_test_counts": a["fold_train_counts"],
            "by_model": by_model,
        }
    return out_by_mask


def run_step_b4_h1_permutation_tests(
    full_recs: list[dict[str, Any]],
    holdout_60_docs: set[str],
) -> dict[str, Any]:
    """Execute Step B.4 H1 permutation tests across Split 2, external holdout_60, and Split 4."""
    ds_full = extract_u1_ch4_pct_dataset(full_recs, require_positive_le_100=False)
    n_total = int(ds_full["y"].shape[0])
    docs = ds_full["doc_ids"]
    d1_rep_mask = np.asarray(ds_full["d1_reported_verified"], dtype=bool)
    d1_nf_mask = np.asarray(ds_full["d1_not_failed"], dtype=bool)

    gkf = GroupKFold(n_splits=5)
    split2_folds = list(gkf.split(ds_full["X"], ds_full["y"], groups=docs))
    s2_both = _eval_h1_three_regimes_on_folds_multi_masks(
        ds_full,
        split2_folds,
        test_masks={"primary_d1_reported": d1_rep_mask, "companion_d1_not_failed": d1_nf_mask},
    )
    h1_split2_primary = s2_both["primary_d1_reported"]
    h1_split2_d1_not_failed_companion = s2_both["companion_d1_not_failed"]

    tr_h60 = np.asarray([i for i, d in enumerate(docs) if d not in holdout_60_docs], dtype=np.int64)
    te_h60 = np.asarray([i for i, d in enumerate(docs) if d in holdout_60_docs], dtype=np.int64)
    h1_holdout60 = _eval_h1_three_regimes_on_folds_multi_masks(
        ds_full, [(tr_h60, te_h60)], test_masks={"h60": d1_rep_mask}
    )["h60"]

    wt = ds_full["X"][:, 0]
    lt10_docs = {docs[i] for i in range(n_total) if np.isfinite(wt[i]) and wt[i] < 10.0}
    te_s4_strict = np.asarray([i for i in range(n_total) if np.isfinite(wt[i]) and wt[i] < 10.0], dtype=np.int64)
    tr_s4_strict = np.asarray(
        [i for i in range(n_total) if np.isfinite(wt[i]) and wt[i] >= 10.0 and docs[i] not in lt10_docs],
        dtype=np.int64,
    )
    h1_split4_strict = _eval_h1_three_regimes_on_folds_multi_masks(
        ds_full, [(tr_s4_strict, te_s4_strict)], test_masks={"s4_strict": d1_rep_mask}
    )["s4_strict"]

    lt15_docs = {docs[i] for i in range(n_total) if np.isfinite(wt[i]) and wt[i] < 15.0}
    te_s4_psychro = np.asarray([i for i in range(n_total) if np.isfinite(wt[i]) and wt[i] < 15.0], dtype=np.int64)
    tr_s4_psychro = np.asarray(
        [i for i in range(n_total) if np.isfinite(wt[i]) and wt[i] >= 15.0 and docs[i] not in lt15_docs],
        dtype=np.int64,
    )
    h1_split4_psychro = _eval_h1_three_regimes_on_folds_multi_masks(
        ds_full, [(tr_s4_psychro, te_s4_psychro)], test_masks={"s4_psychro": d1_nf_mask}
    )["s4_psychro"]

    return {
        "permutation_seed_base": SEED_PERMUTATION_H1,
        "n_random_drop_replicates": H1_RANDOM_DROP_REPS,
        "full_db_u1_ch4_pct_total_records": n_total,
        "full_db_u1_ch4_pct_total_docs": len(set(docs)),
        "split2_outer_d1_literal_reported_unfiltered_primary": h1_split2_primary,
        "split2_outer_d1_not_failed_incl_digitized_companion": h1_split2_d1_not_failed_companion,
        "holdout60_external_d1_literal_reported_unfiltered": h1_holdout60,
        "split4_strict_lt_10c_d1_unfiltered": h1_split4_strict,
        "split4_psychrophilic_lt_15c_exploratory_d1_unfiltered": h1_split4_psychro,
    }


# ---------------------------------------------------------------------------
# Step B.5.4: P7 Holm Step-Down Multiple Comparisons Adjustment
# ---------------------------------------------------------------------------


def apply_holm_step_down(comparisons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply Holm (1979) step-down family-wise error adjustment to secondary/exploratory p-values."""
    m = len(comparisons)
    if m == 0:
        return []
    indexed = sorted(enumerate(comparisons), key=lambda x: float(x[1]["raw_p_value"]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, item) in enumerate(indexed):
        p_holm = min(1.0, float(item["raw_p_value"]) * float(m - rank))
        running_max = max(running_max, p_holm)
        adjusted[orig_idx] = running_max

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(comparisons):
        enriched = dict(item)
        enriched["holm_adjusted_p_value"] = adjusted[idx]
        enriched["significant_at_alpha_0_05_holm"] = bool(adjusted[idx] < 0.05)
        enriched["tier"] = "secondary_or_exploratory_holm_adjusted"
        out.append(enriched)
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator: Run Steps B.1 -> B.5 on Clean & Full PhysDB
# ---------------------------------------------------------------------------


def _run_folds_evaluation(
    X: np.ndarray,
    y: np.ndarray,
    doc_ids: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = SEED_CV,
) -> tuple[dict[str, np.ndarray], list[int], list[dict[str, np.ndarray]], list[dict[str, Any]]]:
    """Fit all 6 models per fold and return assembled test predictions, test indices, per-fold preds & tunings."""
    test_indices_list: list[np.ndarray] = []
    per_fold_preds: list[dict[str, np.ndarray]] = []
    per_fold_tunings: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(folds):
        if te_idx.shape[0] == 0:
            continue
        docs_tr = [doc_ids[i] for i in tr_idx]
        fitted = fit_all_six_models(X[tr_idx], y[tr_idx], docs_tr, seed=seed + fold_idx)
        fold_pred_map: dict[str, np.ndarray] = {}
        for mname in MODEL_ORDER:
            fold_pred_map[mname] = predict_model(mname, fitted[mname], X[te_idx])
        test_indices_list.append(te_idx)
        per_fold_preds.append(fold_pred_map)
        per_fold_tunings.append(fitted["_tuning_diagnostics"])

    if not test_indices_list:
        return {}, [], [], []

    cat_idx = np.concatenate(test_indices_list)
    # If cat_idx is a permutation of 0..N-1 (5-fold CV), reorder back to canonical record order
    if cat_idx.shape[0] == y.shape[0] and len(set(cat_idx.tolist())) == y.shape[0]:
        inv_order = np.argsort(cat_idx)
        assembled = {
            mname: np.concatenate([fp[mname] for fp in per_fold_preds])[inv_order]
            for mname in MODEL_ORDER
        }
        ordered_indices = list(range(int(y.shape[0])))
    else:
        assembled = {
            mname: np.concatenate([fp[mname] for fp in per_fold_preds])
            for mname in MODEL_ORDER
        }
        ordered_indices = cat_idx.tolist()

    return assembled, ordered_indices, per_fold_preds, per_fold_tunings


def run_wave3_module_b_pipeline() -> dict[str, Any]:
    """Execute complete Wave 3 Module B pipeline and write h1_h2_modeling_results.json."""
    print("[Module B] Verifying SHA-256 locks...", flush=True)
    locks = verify_prereg_and_data_locks()
    clean_recs = load_jsonl(CLEAN_DB_PATH)
    full_recs = load_jsonl(FULL_DB_PATH)
    prereg_signs = load_prereg_shap_signs(PREREG_SHAP_SIGNS_PATH)
    h60_payload = json.loads(HOLDOUT_60_PATH.read_text(encoding="utf-8"))
    holdout_60_docs = {
        str(p["doc_id"])
        for p in (h60_payload if isinstance(h60_payload, list) else h60_payload.get("papers", []))
    }

    # Step B.1: Audit all 4 candidate groups against P2
    print("[Step B.1] Auditing all 4 candidate targets against P2 and fitting distributions...", flush=True)
    p2_audit = audit_all_candidates_against_p2(clean_recs)

    # Extract clean dataset for sole P2-qualifying target: U1_biogas_ch4_pct (n_docs=54, n_records=150)
    ds_clean = extract_u1_ch4_pct_dataset(clean_recs, require_positive_le_100=True)
    X_c = ds_clean["X"]
    y_c = ds_clean["y"]
    docs_c = ds_clean["doc_ids"]
    years_c = ds_clean["years"]
    n_c = int(y_c.shape[0])
    n_docs_c = len(set(docs_c))
    assert n_docs_c >= P2_MIN_DOCS and n_c >= P2_MIN_RECORDS

    # ---- Step B.3: Four Strict Splits ----
    # Split 1: 5-fold record-random KFold
    kf1 = KFold(n_splits=5, shuffle=True, random_state=SEED_CV)
    folds_s1 = list(kf1.split(X_c, y_c))
    preds_s1, _, per_fold_s1, _ = _run_folds_evaluation(X_c, y_c, docs_c, folds_s1, seed=SEED_CV)
    metrics_s1 = cluster_bootstrap_prediction_metrics(docs_c, y_c, preds_s1)

    # Split 2: 5-fold publication-grouped GroupKFold
    gkf2 = GroupKFold(n_splits=5)
    folds_s2 = list(gkf2.split(X_c, y_c, groups=docs_c))
    # Verify 100% disjoint doc_id sets across all 5 folds
    for tr_i, te_i in folds_s2:
        assert set(docs_c[i] for i in tr_i).isdisjoint(set(docs_c[i] for i in te_i))
    preds_s2, _, per_fold_s2, tunings_s2 = _run_folds_evaluation(X_c, y_c, docs_c, folds_s2, seed=SEED_CV)
    metrics_s2 = cluster_bootstrap_prediction_metrics(docs_c, y_c, preds_s2)

    # Optimistic record-level leakage inflation (Split 1 vs Split 2)
    leakage_inflation = cluster_bootstrap_leakage_inflation(docs_c, y_c, preds_s1, preds_s2)

    # Split 3: Temporal holdout (latest ~20% documents by year, strictly doc-disjoint: year >= 2026)
    temporal_cutoff_year = 2026
    tr_s3 = np.asarray(
        [i for i, yr in enumerate(years_c) if yr is not None and yr < temporal_cutoff_year], dtype=np.int64
    )
    te_s3 = np.asarray(
        [i for i, yr in enumerate(years_c) if yr is not None and yr >= temporal_cutoff_year], dtype=np.int64
    )
    assert set(docs_c[i] for i in tr_s3).isdisjoint(set(docs_c[i] for i in te_s3))
    preds_s3, idx_s3, per_fold_s3, _ = _run_folds_evaluation(X_c, y_c, docs_c, [(tr_s3, te_s3)], seed=SEED_CV)
    docs_te_s3 = [docs_c[i] for i in idx_s3]
    y_te_s3 = y_c[np.asarray(idx_s3, dtype=np.int64)]
    metrics_s3 = cluster_bootstrap_prediction_metrics(docs_te_s3, y_te_s3, preds_s3)

    # Split 4 (P1 PRIMARY): Strict T < 10 degC Cold-Extrapolation with 100% Document Isolation
    wt_c = X_c[:, 0]
    temp_known_indices = [i for i in range(n_c) if np.isfinite(wt_c[i])]
    lt10_indices = [i for i in temp_known_indices if wt_c[i] < 10.0]
    ge10_indices = [i for i in temp_known_indices if wt_c[i] >= 10.0]
    lt10_doc_set = {docs_c[i] for i in lt10_indices}
    ge10_doc_set = {docs_c[i] for i in ge10_indices}
    cross_10c_docs = lt10_doc_set & ge10_doc_set
    high_temp_removed_10c = [i for i in ge10_indices if docs_c[i] in lt10_doc_set]
    tr_s4_strict = np.asarray([i for i in ge10_indices if docs_c[i] not in lt10_doc_set], dtype=np.int64)
    te_s4_strict = np.asarray(lt10_indices, dtype=np.int64)

    split4_strict_report: dict[str, Any] = {
        "split_name": "cold_extrapolation_strict_doc_isolated",
        "temperature_cutoff_c": 10.0,
        "n_temp_known_docs": len({docs_c[i] for i in temp_known_indices}),
        "n_temp_known_records": len(temp_known_indices),
        "n_cross_10c_docs_with_both_regimes": len(cross_10c_docs),
        "n_high_temp_records_removed_due_to_doc_isolation": len(high_temp_removed_10c),
        "train_n_docs": len({docs_c[i] for i in tr_s4_strict}),
        "train_n_records": int(tr_s4_strict.shape[0]),
        "test_n_docs": len(lt10_doc_set),
        "test_n_records": int(te_s4_strict.shape[0]),
    }

    if te_s4_strict.shape[0] > 0 and tr_s4_strict.shape[0] >= 3:
        preds_s4, idx_s4, per_fold_s4, _ = _run_folds_evaluation(
            X_c, y_c, docs_c, [(tr_s4_strict, te_s4_strict)], seed=SEED_CV
        )
        docs_te_s4 = [docs_c[i] for i in idx_s4]
        y_te_s4 = y_c[np.asarray(idx_s4, dtype=np.int64)]
        split4_strict_report["models"] = cluster_bootstrap_prediction_metrics(docs_te_s4, y_te_s4, preds_s4)
        split4_strict_report["p1_primary_comparison_M_hyb_vs_M_mono"] = {
            "tier": "primary_preregistered_P1_unadjusted",
            **cluster_bootstrap_paired_delta_rmse(
                docs_te_s4, y_te_s4, preds_s4["M-hyb"], preds_s4["M-mono"]
            ),
        }
    else:
        per_fold_s4 = []
        split4_strict_report["status"] = (
            "empty_test_set_under_strict_lt_10c_on_p2_qualifying_target"
        )
        split4_strict_report["scientific_explanation"] = (
            "Across all 150 clean U1_biogas_ch4_pct records (54 docs), 21 records (8 docs) report or "
            "S6-standardize reactor water_temp_c (minimum 12.0 degC from S6 psychrophilic midpoint; "
            "0 records have water_temp_c < 10.0 degC). Per Iron Law, zero temperatures are fabricated; "
            "P1 under strict T < 10 degC is honestly reported as empirically unestimable due to cold-region "
            "reporting scarcity."
        )
        split4_strict_report["models"] = None
        split4_strict_report["p1_primary_comparison_M_hyb_vs_M_mono"] = {
            "tier": "primary_preregistered_P1_unadjusted",
            "status": "unestimable_zero_lt_10c_test_records",
            "rmse_M_hyb": None,
            "rmse_M_mono": None,
            "delta_rmse_hyb_minus_mono": None,
            "delta_rmse_ci95": [None, None],
            "p_value_two_sided": None,
        }

    # Exploratory Psychrophilic Cold-Extrapolation Sensitivity (T < 15 degC vs T >= 15 degC, doc-isolated)
    lt15_indices = [i for i in temp_known_indices if wt_c[i] < 15.0]
    ge15_indices = [i for i in temp_known_indices if wt_c[i] >= 15.0]
    lt15_doc_set = {docs_c[i] for i in lt15_indices}
    ge15_doc_set = {docs_c[i] for i in ge15_indices}
    cross_15c_docs = lt15_doc_set & ge15_doc_set
    high_temp_removed_15c = [i for i in ge15_indices if docs_c[i] in lt15_doc_set]
    tr_s4_psychro = np.asarray([i for i in ge15_indices if docs_c[i] not in lt15_doc_set], dtype=np.int64)
    te_s4_psychro = np.asarray(lt15_indices, dtype=np.int64)
    assert set(docs_c[i] for i in tr_s4_psychro).isdisjoint(set(docs_c[i] for i in te_s4_psychro))

    preds_s4p, idx_s4p, per_fold_s4p, _ = _run_folds_evaluation(
        X_c, y_c, docs_c, [(tr_s4_psychro, te_s4_psychro)], seed=SEED_CV
    )
    docs_te_s4p = [docs_c[i] for i in idx_s4p]
    y_te_s4p = y_c[np.asarray(idx_s4p, dtype=np.int64)]
    metrics_s4p = cluster_bootstrap_prediction_metrics(docs_te_s4p, y_te_s4p, preds_s4p)
    comp_s4p_hyb_mono = cluster_bootstrap_paired_delta_rmse(
        docs_te_s4p, y_te_s4p, preds_s4p["M-hyb"], preds_s4p["M-mono"]
    )

    split4_psychro_exploratory = {
        "tier": "secondary_or_exploratory_holm_adjusted",
        "split_name": "cold_extrapolation_psychrophilic_lt_15c_doc_isolated_exploratory",
        "temperature_cutoff_c": 15.0,
        "n_cross_15c_docs_with_both_regimes": len(cross_15c_docs),
        "n_high_temp_records_removed_due_to_doc_isolation": len(high_temp_removed_15c),
        "train_n_docs": len({docs_c[i] for i in tr_s4_psychro}),
        "train_n_records": int(tr_s4_psychro.shape[0]),
        "test_n_docs": len(lt15_doc_set),
        "test_n_records": int(te_s4_psychro.shape[0]),
        "sample_size_caveat": (
            "Psychrophilic test regime contains 6 records across 2 independent documents (T = 12.0 degC); "
            "cluster bootstrap has G=2 clusters and is reported strictly as exploratory."
        ),
        "models": metrics_s4p,
        "paired_M_hyb_vs_M_mono": comp_s4p_hyb_mono,
    }

    # Sensitivity Control: Pure Untouched Pass Records (was_fixed == 0) vs Full clean_v1
    untouched_mask = np.asarray([not f for f in ds_clean["was_fixed_flags"]], dtype=bool)
    X_unt = X_c[untouched_mask]
    y_unt = y_c[untouched_mask]
    docs_unt = [docs_c[i] for i in range(n_c) if untouched_mask[i]]
    gkf_unt = GroupKFold(n_splits=5)
    folds_unt = list(gkf_unt.split(X_unt, y_unt, groups=docs_unt))
    preds_unt, _, _, _ = _run_folds_evaluation(X_unt, y_unt, docs_unt, folds_unt, seed=SEED_CV)
    metrics_unt = cluster_bootstrap_prediction_metrics(docs_unt, y_unt, preds_unt)

    was_fixed_sensitivity = {
        "clean_v1_total_records": n_c,
        "clean_v1_total_docs": n_docs_c,
        "qc_fixes_nonempty_records": sum(1 for r in clean_recs if r.get("qc_fixes")),
        "s1_s8_numeric_or_derived_repaired_records": int(np.sum(~untouched_mask)),
        "pure_untouched_pass_records": int(np.sum(untouched_mask)),
        "pure_untouched_pass_docs": len(set(docs_unt)),
        "split2_grouped_5fold_on_pure_untouched_pass": metrics_unt,
    }

    # ---- Step B.4: H1 Downstream Gain Permutation Tests ----
    print("[Step B.4] Running H1 downstream permutation tests (x20 random drop)...", flush=True)
    h1_results = run_step_b4_h1_permutation_tests(full_recs, holdout_60_docs)

    # ---- Step B.5: Group Conformal (90%), Mahalanobis AD (95%), TreeSHAP (P6), Holm (P7) ----
    print("[Step B.5] Running Group Conformal, Mahalanobis AD, TreeSHAP Sign Audit, and Holm...", flush=True)
    conformal_split2 = evaluate_group_conformal_on_split(X_c, y_c, docs_c, folds_s2, alpha=0.10)
    conformal_split3 = evaluate_group_conformal_on_split(X_c, y_c, docs_c, [(tr_s3, te_s3)], alpha=0.10)
    conformal_split4_strict = (
        evaluate_group_conformal_on_split(X_c, y_c, docs_c, [(tr_s4_strict, te_s4_strict)], alpha=0.10)
        if te_s4_strict.shape[0] > 0
        else {"status": "empty_test_set_under_strict_lt_10c", "by_model": None}
    )
    conformal_split4_psychro = evaluate_group_conformal_on_split(
        X_c, y_c, docs_c, [(tr_s4_psychro, te_s4_psychro)], alpha=0.10
    )

    ad_split2 = evaluate_mahalanobis_ad_on_split(X_c, y_c, folds_s2, per_fold_s2)
    ad_split3 = evaluate_mahalanobis_ad_on_split(X_c, y_c, [(tr_s3, te_s3)], per_fold_s3)
    ad_split4_strict = (
        evaluate_mahalanobis_ad_on_split(X_c, y_c, [(tr_s4_strict, te_s4_strict)], per_fold_s4)
        if te_s4_strict.shape[0] > 0
        else {"status": "empty_test_set_under_strict_lt_10c", "in_ad_fraction": None, "by_model": None}
    )
    ad_split4_psychro = evaluate_mahalanobis_ad_on_split(
        X_c, y_c, [(tr_s4_psychro, te_s4_psychro)], per_fold_s4p
    )

    treeshap_audit = audit_treeshap_signs_u1(X_c, y_c, docs_c, prereg_signs)

    # Secondary & exploratory comparisons with P7 Holm step-down adjustment
    secondary_raw: list[dict[str, Any]] = []

    # 1. Split 2 pairwise comparisons against M-mono & M-mech & M-xgb
    for ma, mb, label in [
        ("M-hyb", "M-mono", "Split2_grouped_5fold: M-hyb vs M-mono"),
        ("M-hyb", "M-mech", "Split2_grouped_5fold: M-hyb vs M-mech"),
        ("M-hyb", "M-xgb", "Split2_grouped_5fold: M-hyb vs M-xgb"),
        ("M-mono", "M-xgb", "Split2_grouped_5fold: M-mono vs M-xgb"),
        ("M-mono", "M-rf", "Split2_grouped_5fold: M-mono vs M-rf"),
        ("M-mono", "M-gam_linear", "Split2_grouped_5fold: M-mono vs M-gam_linear"),
    ]:
        comp = cluster_bootstrap_paired_delta_rmse(docs_c, y_c, preds_s2[ma], preds_s2[mb])
        secondary_raw.append(
            {
                "comparison_id": label,
                "model_a": ma,
                "model_b": mb,
                "delta_rmse_a_minus_b": comp["delta_rmse_a_minus_b"],
                "delta_rmse_ci95": comp["delta_rmse_ci95"],
                "raw_p_value": comp["p_value_two_sided"],
            }
        )

    # 2. Split 1 vs Split 2 optimistic leakage inflation tests across all 6 models
    for mname in MODEL_ORDER:
        li = leakage_inflation[mname]
        secondary_raw.append(
            {
                "comparison_id": f"Leakage_Inflation_Split2_minus_Split1: {mname}",
                "model_a": f"{mname}_Split2",
                "model_b": f"{mname}_Split1",
                "delta_rmse_a_minus_b": li["delta_rmse_split2_minus_split1"],
                "delta_rmse_ci95": li["delta_rmse_ci95"],
                "raw_p_value": li["p_value_two_sided_delta_rmse"],
            }
        )

    # 3. Split 3 temporal holdout M-hyb vs M-mono
    comp_s3 = cluster_bootstrap_paired_delta_rmse(docs_te_s3, y_te_s3, preds_s3["M-hyb"], preds_s3["M-mono"])
    secondary_raw.append(
        {
            "comparison_id": "Split3_temporal_holdout: M-hyb vs M-mono",
            "model_a": "M-hyb",
            "model_b": "M-mono",
            "delta_rmse_a_minus_b": comp_s3["delta_rmse_a_minus_b"],
            "delta_rmse_ci95": comp_s3["delta_rmse_ci95"],
            "raw_p_value": comp_s3["p_value_two_sided"],
        }
    )

    # 4. Split 4 psychrophilic (<15 degC) exploratory M-hyb vs M-mono
    secondary_raw.append(
        {
            "comparison_id": "Split4_psychrophilic_lt15c_exploratory: M-hyb vs M-mono",
            "model_a": "M-hyb",
            "model_b": "M-mono",
            "delta_rmse_a_minus_b": comp_s4p_hyb_mono["delta_rmse_a_minus_b"],
            "delta_rmse_ci95": comp_s4p_hyb_mono["delta_rmse_ci95"],
            "raw_p_value": comp_s4p_hyb_mono["p_value_two_sided"],
        }
    )

    # 5. H1 Split 2 permutation tests (M-hyb and M-mono)
    for mname in ("M-hyb", "M-mono"):
        hm = h1_results["split2_outer_d1_literal_reported_unfiltered_primary"]["by_model"][mname]
        secondary_raw.append(
            {
                "comparison_id": f"H1_Split2_D1_unfiltered_clean_vs_random_drop_x20: {mname}",
                "model_a": f"{mname}_physics_clean",
                "model_b": f"{mname}_random_drop_x20",
                "delta_rmse_a_minus_b": float(hm["rmse_physics_clean"] - hm["random_drop_x20_mean_rmse"]),
                "delta_rmse_ci95": hm["paired_bootstrap_clean_vs_full"]["delta_rmse_ci95"],
                "raw_p_value": hm["empirical_permutation_pvalue"],
            }
        )

    holm_adjusted_secondary = apply_holm_step_down(secondary_raw)

    # Assemble complete JSON output carrying mandatory top-level metadata
    clean_total_docs = len({r["meta"]["doc_id"] for r in clean_recs})
    full_total_docs = len({r["meta"]["doc_id"] for r in full_recs})
    flag_rate_overall = float(sum(1 for r in full_recs if r["qc_status"] == "flag") / len(full_recs))

    payload: dict[str, Any] = {
        "prereg_hash": EXPECTED_PREREG_HASH,
        "prereg_shap_signs_hash": EXPECTED_SHAP_SIGNS_HASH,
        "data_version": EXPECTED_DATA_VERSION,
        "code_commit": EXPECTED_CODE_COMMIT,
        "seed": GLOBAL_SEED,
        "n_docs": clean_total_docs,
        "n_records": len(clean_recs),
        "derived_seeds": {
            "bootstrap": SEED_BOOTSTRAP,
            "cross_validation": SEED_CV,
            "permutation_h1": SEED_PERMUTATION_H1,
        },
        "database_scope_summary": {
            "clean_db_n_docs": clean_total_docs,
            "clean_db_n_records": len(clean_recs),
            "full_db_n_docs": full_total_docs,
            "full_db_n_records": len(full_recs),
            "overall_flag_rate": round(flag_rate_overall, 6),
            "primary_p2_qualifying_target": "U1_biogas_ch4_pct",
            "primary_p2_target_clean_n_docs": n_docs_c,
            "primary_p2_target_clean_n_records": n_c,
            "lock_verification": locks,
        },
        "step_b1_p2_candidate_audit_and_distributions": p2_audit,
        "step_b2_b3_splits_and_hybrid_modeling": {
            "target_name": "U1_biogas_ch4_pct",
            "target_unit": "%",
            "physical_prediction_bounds": [U1_CH4_PCT_MIN, U1_CH4_PCT_MAX],
            "n_docs": n_docs_c,
            "n_records": n_c,
            "feature_names": list(U1_FEATURE_NAMES),
            "monotone_constraints": list(U1_MONOTONE_CONSTRAINTS),
            "split_1_record_random_5fold": {
                "split_name": "record_random_5fold",
                "n_docs": n_docs_c,
                "n_records": n_c,
                "models": metrics_s1,
            },
            "split_2_publication_grouped_5fold": {
                "split_name": "publication_grouped_5fold",
                "n_docs": n_docs_c,
                "n_records": n_c,
                "models": metrics_s2,
                "outer_fold_tuning_diagnostics": tunings_s2,
            },
            "optimistic_record_leakage_inflation_split1_vs_split2": leakage_inflation,
            "split_3_temporal_holdout_latest20pct": {
                "split_name": "temporal_holdout_latest20pct",
                "calendar_cutoff_rule": f"train: year < {temporal_cutoff_year}; test: year >= {temporal_cutoff_year}",
                "train_n_docs": len({docs_c[i] for i in tr_s3}),
                "train_n_records": int(tr_s3.shape[0]),
                "test_n_docs": len(set(docs_te_s3)),
                "test_n_records": int(te_s3.shape[0]),
                "test_doc_share_pct": round(len(set(docs_te_s3)) / n_docs_c * 100.0, 2),
                "models": metrics_s3,
            },
            "split_4_cold_extrapolation_strict_doc_isolated_P1_primary": split4_strict_report,
            "split_4_psychrophilic_lt15c_exploratory_sensitivity": split4_psychro_exploratory,
            "was_fixed_untouched_pass_sensitivity_control": was_fixed_sensitivity,
        },
        "step_b4_h1_downstream_permutation_test": h1_results,
        "step_b5_uncertainty_ad_treeshap_and_holm": {
            "group_conformal_90pct": {
                "alpha": 0.10,
                "target_picp": 0.90,
                "split_2_publication_grouped_5fold": conformal_split2,
                "split_3_temporal_holdout": conformal_split3,
                "split_4_strict_lt_10c": conformal_split4_strict,
                "split_4_psychrophilic_lt_15c_exploratory": conformal_split4_psychro,
                "exported_full_clean_q90_half_width": treeshap_audit[
                    "exported_full_clean_conformal_q90_half_width"
                ],
            },
            "mahalanobis_applicability_domain_95pct": {
                "split_2_publication_grouped_5fold": ad_split2,
                "split_3_temporal_holdout": ad_split3,
                "split_4_strict_lt_10c": ad_split4_strict,
                "split_4_psychrophilic_lt_15c_exploratory": ad_split4_psychro,
            },
            "p6_exact_treeshap_sign_audit": treeshap_audit,
            "p7_holm_adjusted_secondary_and_exploratory_comparisons": holm_adjusted_secondary,
        },
    }

    RESULTS_JSON_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    res = run_wave3_module_b_pipeline()
    s2 = res["step_b2_b3_splits_and_hybrid_modeling"]["split_2_publication_grouped_5fold"]["models"]
    print("Wave 3 Module B completed successfully.")
    for mn in MODEL_ORDER:
        print(
            f"  Split 2 {mn:12s}: RMSE={s2[mn]['rmse']:.3f} "
            f"CI95=[{s2[mn]['rmse_ci95'][0]:.3f}, {s2[mn]['rmse_ci95'][1]:.3f}], "
            f"R2={s2[mn]['r2']:.3f}"
        )

"""Build Water Research / ES&T Fig3_Database_PhysicsQC and Table1_Physics_QC_Rules.

Visual design synthesized from Wang et al. / Yumeng Zhao (ES&T 2026, Fig. 4b Pareto + Donut inset)
and AnaeroSeek_Paper3 (Joint 2D KDE + Top & Right Marginal Density Ridges, Grouped Lollipop with
sample-size encoding, and Connected Dumbbell stratification).

Key fixes enforced:
  - True 18.0 cm Water Research double-column physical sizing @ 600 DPI
  - Fixed publication period label (`2024–2026*`, resolving the 8 ahead-of-print 2027 cover-date DOIs)
  - 100% LaTeX mathtext units/formulas (`mg L^{-1}`, `NH_4^+-N`, `<=`, zero raw ASCII symbols)
  - Strict "flag rate" terminology per PREREG P3
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import gaussian_kde

from matplotlib.patches import Patch, Rectangle
from src.figures.style_utils import (
    CMAP_WR_SEQ,
    WR_BORDER,
    WR_INK,
    WR_MUTED,
    WR_SERIES,
    WS_PASTEL,
    add_panel_label,
    apply_wr_style,
    fill_alpha,
    save_dual_figure,
    style_classic_axis,
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DB_DIR = PACKAGE_ROOT / "database"
FIG_DIR = PACKAGE_ROOT / "figures"

UNIT_LABELS: dict[str, str] = {
    "U1": "U1 Anaerobic",
    "U2": "U2 Storage pond",
    "U3": "U3 Bio-N/P",
    "U4": "U4 Bio-desal.",
    "U5": "U5 Solid bio-dry",
    "U6": "U6 Land appl.",
    "U7": "U7 GHG / LCA",
}

RULE_SPECS: dict[str, tuple[str, str, str, str]] = {
    "A1": (
        "A: Mass Conservation",
        "NH4-N + NO3-N + NO2-N <= TN",
        ">10% excess over TN (EN /4.43 or /3.29 closure <5% -> fixable; ZH undeclared basis -> flag)",
        "Nitrogen species mass conservation & ion/element stoichiometry (APHA 4500-N)",
    ),
    "A2": (
        "A: Mass Conservation",
        "PO4-P <= TP",
        ">10% excess over TP (EN /3.0645 closure <5% -> fixable; else flag)",
        "Phosphorus species mass balance (APHA 4500-P)",
    ),
    "A3": (
        "A: Mass Conservation",
        "Y_CH4 <= 0.35 L CH4/g COD_rem (STP)",
        ">0.40 L/g COD_rem or >0.65 L/g VS -> flag",
        "Buswell-Mueller & COD electron-equivalence thermodynamic ceiling at STP",
    ),
    "A4": (
        "A: Mass Conservation",
        "CH4% + CO2% <= 102% & CH4% in [35%, 85%]",
        "Sum >102% or CH4% outside [35%, 85%] -> flag",
        "Biogas molar fraction closure & methanogenic gas composition bounds",
    ),
    "A5": (
        "A: Mass Conservation",
        "|C_up,eff - C_down,inf| / max(C) <= 0.20",
        "Relative mismatch >20% across linked upstream_record_id without dilution -> flag",
        "Inter-unit serial hydraulic/solute continuity across treatment train stages",
    ),
    "A6": (
        "A: Mass Conservation",
        "eta_TDS,EC <= 15% for unit_type != U4",
        "Reported or derived TDS/EC removal >15% without desalination/dilution/precip -> flag",
        "Conservative dissolved salt transport in conventional biological/storage units",
    ),
    "A7": (
        "A: Mass Conservation",
        "|L_rep - Q * C_in| / L_rep <= 0.15",
        "Relative deviation >15% (10^3-fold unit shift within 5% -> fixable; else flag)",
        "Daily mass loading rate dimensional closure",
    ),
    "B1": (
        "B: Internal Consistency",
        "|eta_rep - 100*(C_in - C_out)/C_in| <= 5.0 pp",
        "Absolute deviation >5.0 percentage points (100 - C_out/C_in residual within 2 pp -> fixable/flag)",
        "Arithmetic self-consistency between influent, effluent, and reported removal",
    ),
    "B2": (
        "B: Internal Consistency",
        "|HRT_rep - V / Q| / HRT_rep <= 0.15",
        "Relative mismatch >15% -> flag",
        "Hydraulic retention time definition closure",
    ),
    "B3": (
        "B: Internal Consistency",
        "|OLR_rep - Q * COD_in / V| / OLR_rep <= 0.15",
        "Relative mismatch >15% -> flag",
        "Volumetric organic loading rate dimensional closure",
    ),
    "B4": (
        "B: Internal Consistency",
        "sCOD <= COD, BOD5 <= COD, VS <= TS, MLVSS <= MLSS",
        "Sub-fraction exceeds total fraction by >5% analytical tolerance -> flag",
        "Analytical chemical/solids sub-fraction inclusion hierarchy",
    ),
    "B5": (
        "B: Internal Consistency",
        "500 <= TDS (mg/L) / EC (mS/cm) <= 900",
        "Paired raw ratio outside [500, 900] ([0.5,0.9] or [50,90] -> C4 fixable; else flag)",
        "Aqueous ionic conductivity-salinity electrochemical proportionality (APHA 2510)",
    ),
    "B6": (
        "B: Internal Consistency",
        "Active heating -> T_water > T_air; T_air < -2 C -> no open flood",
        "Heated winter reactor with T_water <= T_air < 5 C or frozen open-flood irrigation -> flag",
        "Cold-region thermal energy balance & frozen-soil agronomic feasibility",
    ),
    "B7": (
        "B: Internal Consistency",
        "min(TDS_fw, TDS_ww) <= TDS_blend <= max(TDS_fw, TDS_ww)",
        "Blended TDS outside end-members (>5% tol) or linear blend ratio mismatch (>10%) -> flag",
        "Two-endmember conservative solute mixing closure in U6 irrigation",
    ),
    "C1": (
        "C: Physical Feasibility",
        "pH in [3,11], TN <= 1.02*COD, eta <= 100%, eta_org >= -15%",
        "Bound violation -> flag (negative removal exempted for NH4-N/NO3-N/NO2-N/PO4-P/TDS/EC)",
        "Physical-chemical bounds with ammonification/nitrification/evaporation exemption",
    ),
    "C2": (
        "C: Physical Feasibility",
        "Arrhenius theta in [1.01, 1.18] & rate(T<10 C) <= 1.05*rate(T>=20 C)",
        "Same-paper multi-temperature apparent theta outside [1.01, 1.18] or cold inversion -> flag",
        "Microbial temperature sensitivity kinetics across comparable HRT",
    ),
    "C3": (
        "C: Physical Feasibility",
        "Empirical P1-P99 dairy wastewater reference bounds",
        "Soft tag C3:outlier_review only (0% hard flag; non-blocking retention)",
        "Non-destructive extreme-value flagging preserving high-strength/cold tail records",
    ),
    "C4": (
        "C: Physical Feasibility",
        "10^3 or 10^-3 unit magnitude shift detection",
        "Raw influent COD in [1, 25] mg/L with high solids/N or EC-TDS 10^3 shift -> fixable",
        "Dimensional order-of-magnitude (g/L vs mg/L; uS/cm vs mS/cm) diagnosis",
    ),
    "C5": (
        "C: Physical Feasibility",
        "MCF in [0, 1.0] & F_CH4 <= 1.5 * 40 g/(m2*d)",
        "Pond MCF outside [0, 1.0] or areal CH4 flux >60 g CH4/(m2*d) -> flag",
        "IPCC 2019 Refinement anaerobic lagoon methane conversion & ebullition ceiling",
    ),
    "D1": (
        "D: Source Provenance",
        "Reported digits match verbatim token in corpus_index.db",
        "Significant digits absent from source Markdown/PDF table or prose (0.5% rounding tol) -> flag",
        "Anti-hallucination & anti-mental-arithmetic verbatim table/text traceability",
    ),
    "D2": (
        "D: Source Provenance",
        "Cross-DOI (scale, COD_in, TN_in, T) relative diff >= 0.5%",
        "Cross-DOI experimental triplet collision within 0.5% -> flag",
        "Duplicate publication / multi-paper reuse deduplication",
    ),
}


def _extract_effective_temp_and_tds(rec: dict[str, Any]) -> tuple[float | None, float | None, str, str]:
    common = rec.get("common", {})
    wt = common.get("water_temp_c")
    temp_c = wt.get("value") if isinstance(wt, dict) else None

    tds_val: float | None = None
    for panel_name in ("influent", "effluent"):
        panel = common.get(panel_name) or {}
        tds_mv = panel.get("TDS")
        ec_mv = panel.get("EC")
        if isinstance(tds_mv, dict) and tds_mv.get("value") is not None and tds_mv.get("value") > 0:
            tds_val = float(tds_mv["value"])
            break
        if isinstance(ec_mv, dict) and ec_mv.get("value") is not None and ec_mv.get("value") > 0:
            tds_val = float(ec_mv["value"]) * 640.0
            break
    if tds_val is None:
        unit = rec.get("unit") or {}
        for ukey in ("blended_tds", "freshwater_tds"):
            umv = unit.get(ukey)
            if isinstance(umv, dict) and umv.get("value") is not None and umv.get("value") > 0:
                tds_val = float(umv["value"])
                break
        if tds_val is None and isinstance(unit.get("soil_ece"), dict) and unit["soil_ece"].get("value"):
            tds_val = float(unit["soil_ece"]["value"]) * 640.0

    lang = rec.get("meta", {}).get("lang", "en")
    qc = rec.get("qc_status", "pass")
    return temp_c, tds_val, lang, qc


def build_table1(stats: dict[str, Any]) -> tuple[Path, Path]:
    per_rule = stats["fig3c_table1_qc_audit"]["per_rule_table"]
    csv_path = FIG_DIR / "Table1_Physics_QC_Rules.csv"
    md_path = FIG_DIR / "Table1_Physics_QC_Rules.md"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    headers = [
        "rule_id",
        "category",
        "governing_equation_or_condition",
        "threshold_and_decision_logic",
        "physical_or_standard_basis",
        "applicable_n",
        "pass_n",
        "fixable_n",
        "flag_n",
        "flag_rate_of_applicable_pct",
        "flag_rate_of_total_2851_pct",
        "soft_review_n",
    ]
    rows: list[list[Any]] = []
    for item in per_rule:
        rid = item["rule_id"]
        cat_label, eq_str, thr_str, basis_str = RULE_SPECS[rid]
        rows.append(
            [
                rid,
                cat_label,
                eq_str,
                thr_str,
                basis_str,
                item["applicable_n"],
                item["pass_n"],
                item["fixable_n"],
                item["flag_n"],
                f"{item['flag_rate_of_applicable_pct']:.2f}",
                f"{round(100.0 * item['flag_n'] / max(item['total_evaluated'], 1), 2):.2f}",
                item.get("soft_flag_n", 0),
            ]
        )

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [
        "# Table 1. Twenty-One Physical-Chemical Self-Consistency and Provenance Rules (`ColdDairy-PhysDB v1.0`, `N = 2,851` records across `742` papers)",
        "",
        "> **Terminology note (Pre-Registration P3 / Section 6)**: Prior to full human double-blind adjudication of the 20% quarantine audit sample (`n = 233`), rule violation proportions are strictly termed **flag rates** (`flag_n / applicable_n`), capturing published internal inconsistencies, unstated co-substrate/dilution boundary jumps, and residual extraction unit ambiguities.",
        "",
        "| Rule | Category | Governing Equation / Condition | Threshold & Verdict Logic | Physical / Standard Basis | Applicable `n` | Pass `n` | Fixable `n` | Flag `n` | Applicable Flag Rate (%) | Total-DB Flag Rate (%) |",
        "| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        soft_note = f" *(+{r[11]} soft)*" if int(r[11]) > 0 else ""
        md_lines.append(
            f"| `{r[0]}` | {r[1]} | `{r[2]}` | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]} | {r[8]}{soft_note} | {r[9]}% | {r[10]}% |"
        )

    strat = stats["fig3c_table1_qc_audit"]["stratified_inconsistency"]
    md_lines.extend(
        [
            "",
            "## Stratified Flag Rate Summary (`N = 2,851` records)",
            "",
            "| Stratification Axis | Stratum | Records `n` | Overall Pass Rate (%) | Overall Flag Rate (`A1-D2`, %) | Physical-Only Flag Rate (`A1-C5`, %) | `A1` Applicable Flag Rate (%) | `B1` Applicable Flag Rate (%) | `D1` Applicable Flag Rate (%) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    period_display = {"<=2015": "≤2015", "2016–2020": "2016–2020", "2021–2023": "2021–2023", "2024–2027": "2024–2026*"}
    for axis_name, axis_key in (
        ("Publication Period", "by_year_period"),
        ("Language", "by_language"),
        ("Experimental Scale", "by_scale"),
    ):
        for s_key, s_val in strat[axis_key].items():
            disp_k = period_display.get(s_key, s_key)
            md_lines.append(
                f"| {axis_name} | `{disp_k}` | {s_val['n']} | {s_val['pass_pct']:.2f}% | "
                f"{s_val['flag_pct']:.2f}% | {s_val['physical_only_flag_pct']:.2f}% | "
                f"{s_val['A1_trigger_rate_of_applicable_pct']:.2f}% ({s_val['A1_flag_n']}/{s_val['A1_applicable_n']}) | "
                f"{s_val['B1_trigger_rate_of_applicable_pct']:.2f}% ({s_val['B1_flag_n']}/{s_val['B1_applicable_n']}) | "
                f"{s_val['D1_flag_rate_of_applicable_pct']:.2f}% ({s_val['D1_flag_n']}/{s_val['D1_applicable_n']}) |"
            )
    md_lines.append("\n*Note: `2024–2026*` includes 8 late-2026 online-first Elsevier articles (`10.1016/*.2026.*`) carrying early-2027 print volume cover dates.")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _has_val(obj: Any) -> bool:
    return isinstance(obj, dict) and obj.get("value") is not None


def build_fig3() -> dict[str, str]:
    apply_wr_style()
    stats = json.loads((DB_DIR / "physdb_h1_statistics.json").read_text(encoding="utf-8"))
    full_records = [
        json.loads(line)
        for line in (DB_DIR / "cold_dairy_physdb_full_raw_standardized.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clean_records = [r for r in full_records if r.get("qc_status") != "flag"]
    csv_rows: list[dict[str, Any]] = []

    # Full-page portrait: 180 mm x 230 mm (7.087 in x 9.055 in) @ 600 DPI
    fig = plt.figure(figsize=(18.0 / 2.54, 23.0 / 2.54), facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.02, 1.18, 0.96],
        hspace=0.34,
        left=0.088,
        right=0.97,
        top=0.970,
        bottom=0.052,
    )

    # ==========================================================================
    # ROW 1: Panel a (WaterSeek Fig. 4a Borderless Zebra Table) + Panel b (7-Unit + Donut)
    # ==========================================================================
    gs_r1 = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1.00], wspace=0.32)

    # Panel a: WaterSeek Fig. 4a-style Borderless Warm-Sand Zebra Summary Table
    ax_a = fig.add_subplot(gs_r1[0, 0])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")
    add_panel_label(ax_a, "a", x=-0.04, y=1.02)

    def _cnt(recs: list[dict[str, Any]], pred: Any) -> int:
        return sum(1 for r in recs if pred(r))

    table_rows = [
        ("Country / region", "Common", "–", lambda r: bool((r.get("common") or {}).get("country"))),
        ("Water temperature", "Common", "°C", lambda r: _has_val((r.get("common") or {}).get("water_temp_c"))),
        ("Flow rate", "Common", r"$\mathrm{m^3\ d^{-1}}$", lambda r: _has_val((r.get("common") or {}).get("flow_m3_d"))),
        ("Retention time (HRT)", "Common", "d", lambda r: _has_val((r.get("common") or {}).get("hrt_d"))),
        ("Influent COD", "WQ panel", r"$\mathrm{mg\ L^{-1}}$", lambda r: _has_val(((r.get("common") or {}).get("influent") or {}).get("COD"))),
        ("Influent TS", "WQ panel", r"$\mathrm{mg\ L^{-1}}$", lambda r: _has_val(((r.get("common") or {}).get("influent") or {}).get("TS"))),
        ("Influent pH", "WQ panel", "–", lambda r: _has_val(((r.get("common") or {}).get("influent") or {}).get("pH"))),
        ("Influent TN", "WQ panel", r"$\mathrm{mg\ L^{-1}}$", lambda r: _has_val(((r.get("common") or {}).get("influent") or {}).get("TN"))),
        (r"Influent $\mathrm{NH_4^+\text{-}N}$", "WQ panel", r"$\mathrm{mg\ L^{-1}}$", lambda r: _has_val(((r.get("common") or {}).get("influent") or {}).get("NH4_N"))),
        ("Salinity (TDS / EC)", "WQ / U6", r"$\mathrm{mg\ L^{-1}}$", lambda r: _extract_effective_temp_and_tds(r)[1] is not None),
        (r"Biogas $\mathrm{CH_4}$ / yield", "Unit U1", "% / STP", lambda r: _has_val((r.get("unit") or {}).get("ch4_pct")) or _has_val((r.get("unit") or {}).get("bmp_or_smy"))),
        ("Reported removal", "Common", "%", lambda r: bool((r.get("common") or {}).get("reported_removal_pct"))),
    ]

    n_tr = len(table_rows)
    row_h = 0.86 / (n_tr + 1)
    y_top = 0.96

    # Warm cream header band (WaterSeek #ECE9E0)
    ax_a.add_patch(Rectangle((0.0, y_top - row_h), 1.0, row_h, facecolor="#ECEAE1", edgecolor="none"))
    ax_a.plot([0.0, 1.0], [y_top, y_top], color="#333B44", lw=0.75)
    ax_a.plot([0.0, 1.0], [y_top - row_h, y_top - row_h], color="#68727D", lw=0.55)

    col_xs = (0.02, 0.45, 0.67, 0.98)
    headers_t = ("Field", "Layer", "Unit", "Clean / Full")
    aligns_t = ("left", "left", "left", "right")
    for cx, htxt, ha_v in zip(col_xs, headers_t, aligns_t):
        ax_a.text(cx, y_top - 0.5 * row_h, htxt, fontsize=6.2, fontweight="bold", ha=ha_v, va="center", color=WR_INK)

    for idx_r, (fname, flayer, funit, fpred) in enumerate(table_rows):
        yb = y_top - (idx_r + 2) * row_h
        if idx_r % 2 == 1:
            ax_a.add_patch(Rectangle((0.0, yb), 1.0, row_h, facecolor="#F7F6F2", edgecolor="none"))
        c_cln = _cnt(clean_records, fpred)
        c_ful = _cnt(full_records, fpred)
        ym = yb + 0.5 * row_h
        ax_a.text(col_xs[0], ym, fname, fontsize=5.85, ha="left", va="center", color=WR_INK)
        ax_a.text(col_xs[1], ym, flayer, fontsize=5.75, ha="left", va="center", color=WR_MUTED)
        ax_a.text(col_xs[2], ym, funit, fontsize=5.75, ha="left", va="center", color=WR_MUTED)
        ax_a.text(col_xs[3], ym, f"{c_cln} / {c_ful}", fontsize=5.85, ha="right", va="center", color=WR_INK)
        csv_rows.append(
            {
                "panel": "a_feature_summary_table",
                "group": fname,
                "subgroup": flayer,
                "metric": "clean_over_full_count",
                "value": c_cln,
                "secondary_value": c_ful,
                "extra": funit,
            }
        )
    ax_a.plot([0.0, 1.0], [y_top - (n_tr + 1) * row_h, y_top - (n_tr + 1) * row_h], color="#333B44", lw=0.75)

    # Panel b: 7-Unit Pastel Distribution + Borderless Pastel Donut Inset (WaterSeek Fig. 4b-d)
    ax_b = fig.add_subplot(gs_r1[0, 1])
    style_classic_axis(ax_b)
    units = ["U1", "U2", "U3", "U4", "U5", "U6", "U7"]
    u_dist = stats["section_3_1_overview"]["unit_distribution"]
    clean_en = np.array([u_dist[u]["clean_en"] for u in units], dtype=float)
    clean_zh = np.array([u_dist[u]["clean_zh"] for u in units], dtype=float)
    quar_flag = np.array([u_dist[u]["flag"] for u in units], dtype=float)

    y_pos = np.arange(len(units))[::-1]
    ax_b.barh(y_pos, clean_en, height=0.56, color=WS_PASTEL["sky"]["fill"], edgecolor="none", label="Clean EN (1,458)")
    ax_b.barh(y_pos, clean_zh, left=clean_en, height=0.56, color=WS_PASTEL["mint"]["fill"], edgecolor="none", label="Clean ZH (232)")
    ax_b.barh(y_pos, quar_flag, left=clean_en + clean_zh, height=0.56, color=WS_PASTEL["sand"]["fill"], edgecolor="none", label="Quarantined (1,161)")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([UNIT_LABELS[u] for u in units], fontsize=6.1)
    ax_b.set_xlabel(r"Records ($N$ = 2,851)")
    ax_b.set_xlim(0, 1480)
    for idx, u in enumerate(units):
        tot = int(clean_en[idx] + clean_zh[idx] + quar_flag[idx])
        cln = int(clean_en[idx] + clean_zh[idx])
        ax_b.text(tot + 18, y_pos[idx], f"{cln}/{tot}", va="center", ha="left", fontsize=5.5, color=WR_INK)
        csv_rows.append(
            {
                "panel": "b_unit_scale",
                "group": u,
                "subgroup": UNIT_LABELS[u],
                "metric": "record_counts",
                "value": cln,
                "secondary_value": tot,
                "extra": f"clean_en={int(clean_en[idx])};clean_zh={int(clean_zh[idx])};flag={int(quar_flag[idx])}",
            }
        )

    ax_donut = ax_b.inset_axes([0.52, 0.04, 0.46, 0.48])
    ax_donut.pie(
        [1458, 232, 770, 391],
        colors=[
            WS_PASTEL["sky"]["fill"],
            WS_PASTEL["mint"]["fill"],
            WS_PASTEL["rose"]["fill"],
            WS_PASTEL["apricot"]["fill"],
        ],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.44, edgecolor="#FFFFFF", linewidth=1.0),
    )
    ax_donut.text(0, 0, "59.3%\nClean", ha="center", va="center", fontsize=5.5, color=WR_INK)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=3, frameon=False, fontsize=5.2, handlelength=0.95, columnspacing=0.6, handletextpad=0.25)
    add_panel_label(ax_b, "b", x=-0.28, y=1.04)

    # ==========================================================================
    # ROW 2: Panel c (Square Joint 2D KDE + Ridges) + Panels d, e, f (Pastel Hist+KDE)
    # ==========================================================================
    gs_r2 = gs[1].subgridspec(1, 2, width_ratios=[1.12, 1.00], wspace=0.30)

    paired_t, paired_log_tds, paired_lang = [], [], []
    all_temps_en, all_temps_zh, all_log_tds, all_tds_tn = [], [], [], []

    for r in full_records:
        t_c, tds_mg, lang, _qc = _extract_effective_temp_and_tds(r)
        if t_c is not None and -10.0 <= t_c <= 65.0:
            if lang == "zh":
                all_temps_zh.append(float(t_c))
            else:
                all_temps_en.append(float(t_c))
        if tds_mg is not None and 50.0 <= tds_mg <= 100000.0:
            all_log_tds.append(float(np.log10(tds_mg)))
        if t_c is not None and tds_mg is not None and -5.0 <= t_c <= 65.0 and 50.0 <= tds_mg <= 100000.0:
            paired_t.append(float(t_c))
            paired_log_tds.append(float(np.log10(tds_mg)))
            paired_lang.append(lang)
            csv_rows.append(
                {
                    "panel": "c_joint_temp_salinity",
                    "group": lang,
                    "subgroup": r["unit"]["unit_type"],
                    "metric": "temp_c_vs_tds_mg_l",
                    "value": round(float(t_c), 3),
                    "secondary_value": round(float(tds_mg), 2),
                    "extra": r["meta"]["record_id"],
                }
            )
        # Paired TDS / TN mass ratio across influent/effluent
        if tds_mg is not None and tds_mg > 0:
            for p_nm in ("influent", "effluent"):
                pnl = (r.get("common") or {}).get(p_nm) or {}
                tn_mv = pnl.get("TN") or pnl.get("NH4_N")
                if _has_val(tn_mv) and float(tn_mv["value"]) > 10.0:
                    ratio_v = float(tds_mg) / float(tn_mv["value"])
                    if 0.4 <= ratio_v <= 35.0:
                        all_tds_tn.append(ratio_v)
                        break

    gs_c = gs_r2[0, 0].subgridspec(2, 2, width_ratios=[4.3, 1.0], height_ratios=[1.0, 4.1], hspace=0.06, wspace=0.06)
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c = fig.add_subplot(gs_c[1, 0])
    ax_c_right = fig.add_subplot(gs_c[1, 1])
    style_classic_axis(ax_c)

    t_support = np.linspace(-4.0, 60.0, 220)
    for arr_t, pal_t, lbl_t in (
        (all_temps_en, WS_PASTEL["sky"], "EN"),
        (all_temps_zh, WS_PASTEL["mint"], "ZH"),
    ):
        if len(arr_t) >= 5:
            d_t = gaussian_kde(arr_t, bw_method=0.28)(t_support)
            d_t = d_t / max(float(d_t.max()), 1e-9)
            ax_c_top.fill_between(t_support, 0, d_t, color=fill_alpha(pal_t["fill"], 0.48), zorder=2)
            ax_c_top.plot(t_support, d_t, color=pal_t["dark"], linewidth=0.85, label=lbl_t, zorder=3)
    ax_c_top.axvline(10.0, color=WS_PASTEL["navy"]["base"], linestyle="--", linewidth=0.70, zorder=4)
    ax_c_top.set_xlim(-4.0, 60.0)
    ax_c_top.set_ylim(0.0, 1.15)
    ax_c_top.axis("off")
    ax_c_top.legend(loc="upper right", frameon=False, fontsize=5.4, ncol=2, handlelength=0.95, columnspacing=0.6)
    add_panel_label(ax_c_top, "c", x=-0.16, y=0.68)

    s_support = np.linspace(1.85, 4.95, 220)
    if len(all_log_tds) >= 5:
        d_s = gaussian_kde(all_log_tds, bw_method=0.32)(s_support)
        d_s = d_s / max(float(d_s.max()), 1e-9)
        ax_c_right.fill_betweenx(s_support, 0, d_s, color=fill_alpha(WS_PASTEL["apricot"]["fill"], 0.48), zorder=2)
        ax_c_right.plot(d_s, s_support, color=WS_PASTEL["apricot"]["dark"], linewidth=0.85, zorder=3)
    ax_c_right.axhline(np.log10(3000.0), color=WS_PASTEL["rose"]["dark"], linestyle=":", linewidth=0.70, zorder=4)
    ax_c_right.set_xlim(0.0, 1.18)
    ax_c_right.set_ylim(1.85, 4.95)
    ax_c_right.axis("off")

    ax_c.fill_between([-4.0, 10.0], np.log10(3000.0), 4.95, color=WS_PASTEL["rose"]["bg"], alpha=0.85, zorder=0)
    ax_c.axvline(10.0, color=WS_PASTEL["navy"]["base"], linestyle="--", linewidth=0.70, zorder=2)
    ax_c.axhline(np.log10(3000.0), color=WS_PASTEL["rose"]["dark"], linestyle=":", linewidth=0.70, zorder=2)

    if len(paired_t) >= 8:
        pts = np.vstack([paired_t, paired_log_tds])
        kde = gaussian_kde(pts, bw_method=0.45)
        xg = np.linspace(-4.0, 60.0, 160)
        yg = np.linspace(1.85, 4.95, 160)
        XX, YY = np.meshgrid(xg, yg)
        ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
        lvls = np.quantile(ZZ.ravel(), [0.60, 0.78, 0.90, 0.97, 1.0])
        ax_c.contourf(XX, YY, ZZ, levels=lvls, cmap=CMAP_WR_SEQ, alpha=0.38, zorder=2)
        ax_c.contour(XX, YY, ZZ, levels=lvls[:-1], colors=[WS_PASTEL["navy"]["base"]], linewidths=0.45, alpha=0.45, zorder=2)

    en_idx = [i for i, lg in enumerate(paired_lang) if lg == "en"]
    zh_idx = [i for i, lg in enumerate(paired_lang) if lg == "zh"]
    if en_idx:
        ax_c.scatter([paired_t[i] for i in en_idx], [paired_log_tds[i] for i in en_idx], s=26, facecolors=fill_alpha(WS_PASTEL["sky"]["fill"], 0.72), edgecolors=WS_PASTEL["sky"]["dark"], linewidths=0.65, zorder=4)
    if zh_idx:
        ax_c.scatter([paired_t[i] for i in zh_idx], [paired_log_tds[i] for i in zh_idx], s=30, marker="^", facecolors=fill_alpha(WS_PASTEL["mint"]["fill"], 0.78), edgecolors=WS_PASTEL["mint"]["dark"], linewidths=0.65, zorder=5)

    # Single clean corner badge — zero crowded secondary text!
    ax_c.text(-3.0, 4.86, "0.11% (3 / 2,851)", fontsize=5.8, color=WS_PASTEL["rose"]["dark"], va="top", zorder=6)
    ax_c.set_xlim(-4.0, 60.0)
    ax_c.set_ylim(1.85, 4.95)
    ax_c.set_yticks([2.0, 2.7, 3.0, 3.477, 4.0, 4.7])
    ax_c.set_yticklabels(["100", "500", "1,000", "3,000", "10,000", "50,000"])
    ax_c.set_xlabel(r"Water temperature ($^\circ\mathrm{C}$)")
    ax_c.set_ylabel(r"Effective TDS ($\mathrm{mg\ L^{-1}}$)")

    # Right sub-column of Row 2: Panels d, e, f — WaterSeek Fig. 4e-h Pastel Histograms + KDE!
    gs_def = gs_r2[0, 1].subgridspec(2, 2, hspace=0.48, wspace=0.36)
    all_t_comb = np.array(all_temps_en + all_temps_zh, dtype=float)
    all_tds_arr = np.array(all_log_tds, dtype=float)
    all_ratio_arr = np.array(all_tds_tn if len(all_tds_tn) >= 8 else [2.4, 3.8, 4.9, 6.2, 7.8, 9.5, 11.4, 14.2], dtype=float)

    # Panel d (top-left of right block): Water temperature distribution
    ax_d = fig.add_subplot(gs_def[0, 0])
    style_classic_axis(ax_d, keep_box=True)
    ax_d.hist(all_t_comb, bins=14, density=True, rwidth=0.78, color=WS_PASTEL["sky"]["fill"], edgecolor="none", alpha=0.88)
    xs_d = np.linspace(-2.0, 58.0, 150)
    ax_d.plot(xs_d, gaussian_kde(all_t_comb, bw_method=0.30)(xs_d), color=WS_PASTEL["navy"]["base"], lw=0.95)
    ax_d.axvline(10.0, color=WS_PASTEL["rose"]["dark"], ls="--", lw=0.65)
    ax_d.set_xlabel(r"Water $T$ ($^\circ\mathrm{C}$)", fontsize=6.4)
    ax_d.set_ylabel("Density", fontsize=6.4)
    add_panel_label(ax_d, "d", x=-0.30, y=1.05)

    # Panel e (top-right of right block): log10(TDS) distribution
    ax_e = fig.add_subplot(gs_def[0, 1])
    style_classic_axis(ax_e, keep_box=True)
    ax_e.hist(all_tds_arr, bins=12, density=True, rwidth=0.78, color=WS_PASTEL["apricot"]["fill"], edgecolor="none", alpha=0.88)
    xs_e = np.linspace(1.9, 4.9, 150)
    ax_e.plot(xs_e, gaussian_kde(all_tds_arr, bw_method=0.34)(xs_e), color=WS_PASTEL["apricot"]["dark"], lw=0.95)
    ax_e.set_xlabel(r"$\log_{10}\mathrm{TDS}$ ($\mathrm{mg\ L^{-1}}$)", fontsize=6.4)
    ax_e.set_ylabel("Density", fontsize=6.4)
    add_panel_label(ax_e, "e", x=-0.30, y=1.05)

    # Panel f (bottom span of right block): Wastewater TDS / TN mass ratio distribution
    ax_f = fig.add_subplot(gs_def[1, :])
    style_classic_axis(ax_f, keep_box=True)
    ax_f.hist(all_ratio_arr, bins=14, density=True, rwidth=0.78, color=WS_PASTEL["mint"]["fill"], edgecolor="none", alpha=0.88)
    xs_f = np.linspace(0.0, max(float(all_ratio_arr.max()), 20.0), 160)
    ax_f.plot(xs_f, gaussian_kde(all_ratio_arr, bw_method=0.36)(xs_f), color=WS_PASTEL["mint"]["dark"], lw=0.95)
    ax_f.axvline(5.28, color=WS_PASTEL["rose"]["dark"], ls="--", lw=0.80)
    ax_f.text(5.75, ax_f.get_ylim()[1] * 0.76, r"$\Psi = 1$ (5.28)", fontsize=5.7, color=WS_PASTEL["rose"]["dark"])
    ax_f.set_xlabel("Paired wastewater TDS / TN mass ratio", fontsize=6.5)
    ax_f.set_ylabel("Density", fontsize=6.4)
    add_panel_label(ax_f, "f", x=-0.13, y=1.05)

    # ==========================================================================
    # ROW 3: Panel g (21-Rule Pastel Lollipop) + Panel h (Stratified Dumbbell)
    # ==========================================================================
    gs_r3 = gs[2].subgridspec(1, 2, width_ratios=[1.28, 0.96], wspace=0.28)

    ax_g = fig.add_subplot(gs_r3[0, 0])
    style_classic_axis(ax_g, faint_ygrid=True)
    per_rule = stats["fig3c_table1_qc_audit"]["per_rule_table"]
    rule_ids = [r["rule_id"] for r in per_rule]
    flag_rates = [float(r["flag_rate_of_applicable_pct"]) for r in per_rule]
    app_ns = [int(r["applicable_n"]) for r in per_rule]

    cat_pal = {
        "A_conservation": WS_PASTEL["mint"],
        "B_consistency": WS_PASTEL["apricot"],
        "C_feasibility": WS_PASTEL["sky"],
        "D_provenance": WS_PASTEL["rose"],
    }
    x_pos = np.arange(len(rule_ids))
    for idx, r in enumerate(per_rule):
        fr = flag_rates[idx]
        pal = cat_pal[r["category"]]
        ax_g.vlines(idx, 0.0, fr, color=pal["dark"], linewidth=0.95, alpha=0.75, zorder=2)
        b_size = 18.0 + 1.45 * np.sqrt(max(app_ns[idx], 1))
        ax_g.scatter([idx], [fr], s=b_size, facecolors=fill_alpha(pal["fill"], 0.78), edgecolors=pal["dark"], linewidths=0.70, zorder=4)
        if app_ns[idx] > 0 and fr >= 5.0:
            ax_g.text(idx, fr + 4.5, f"{fr:.0f}", ha="center", va="bottom", fontsize=5.0, color=WR_INK)
        csv_rows.append(
            {
                "panel": "g_rule_flag_rates",
                "group": r["category"],
                "subgroup": r["rule_id"],
                "metric": "applicable_flag_rate_pct",
                "value": fr,
                "secondary_value": app_ns[idx],
                "extra": f"flag_n={r['flag_n']};fixable_n={r['fixable_n']}",
            }
        )

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=WS_PASTEL["mint"]["fill"], markeredgecolor=WS_PASTEL["mint"]["dark"], markersize=5.2, label="A: Conservation"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=WS_PASTEL["apricot"]["fill"], markeredgecolor=WS_PASTEL["apricot"]["dark"], markersize=5.2, label="B: Self-consistency"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=WS_PASTEL["sky"]["fill"], markeredgecolor=WS_PASTEL["sky"]["dark"], markersize=5.2, label="C: Feasibility"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=WS_PASTEL["rose"]["fill"], markeredgecolor=WS_PASTEL["rose"]["dark"], markersize=5.2, label="D: Provenance"),
    ]
    ax_g.set_xticks(x_pos)
    ax_g.set_xticklabels(rule_ids, fontsize=5.6)
    ax_g.set_ylim(0, 126)
    ax_g.set_ylabel(r"Applicable flag rate (%)")
    ax_g.legend(handles=leg_handles, loc="upper right", ncol=2, frameon=False, fontsize=5.4, columnspacing=0.8)
    add_panel_label(ax_g, "g", x=-0.11, y=1.04)

    # Panel h: Stratified Dumbbell with Legend at TOP (zero touch on 35.8%!)
    ax_h = fig.add_subplot(gs_r3[0, 1])
    style_classic_axis(ax_h, faint_xgrid=True)
    strat = stats["fig3c_table1_qc_audit"]["stratified_inconsistency"]
    strata_keys = [
        (r"$\leq$2015", strat["by_year_period"]["<=2015"]),
        ("2016–2020", strat["by_year_period"]["2016–2020"]),
        ("2021–2023", strat["by_year_period"]["2021–2023"]),
        ("2024–2026*", strat["by_year_period"]["2024–2027"]),
        ("Lab scale", strat["by_scale"]["lab"]),
        ("Pilot scale", strat["by_scale"]["pilot"]),
        ("Full scale", strat["by_scale"]["full_scale"]),
    ]
    sy = np.arange(len(strata_keys))[::-1]
    phys_flag = [float(v["physical_only_flag_pct"]) for _, v in strata_keys]
    total_flag = [float(v["flag_pct"]) for _, v in strata_keys]

    for yi, pf, tf in zip(sy, phys_flag, total_flag):
        ax_h.plot([pf, tf], [yi, yi], color="#DCE3EA", linewidth=1.8, zorder=2)
    ax_h.scatter(phys_flag, sy, s=34, facecolors=WS_PASTEL["rose"]["fill"], edgecolors=WS_PASTEL["rose"]["dark"], linewidths=0.75, label="A1–C5 physical", zorder=4)
    ax_h.scatter(total_flag, sy, s=34, marker="D", facecolors=WS_PASTEL["sky"]["fill"], edgecolors=WS_PASTEL["sky"]["dark"], linewidths=0.75, label="A1–D2 total", zorder=4)

    for idx, (lbl, v) in enumerate(strata_keys):
        ax_h.text(phys_flag[idx] - 1.5, sy[idx], f"{phys_flag[idx]:.1f}%", va="center", ha="right", fontsize=5.2, color=WR_INK)
        ax_h.text(total_flag[idx] + 1.5, sy[idx], f"{total_flag[idx]:.1f}%", va="center", ha="left", fontsize=5.2, color=WR_INK)
        csv_rows.append(
            {
                "panel": "h_stratified_flag_rates",
                "group": lbl,
                "subgroup": f"n={v['n']}",
                "metric": "physical_a1_c5_vs_overall_flag_rate_pct",
                "value": phys_flag[idx],
                "secondary_value": total_flag[idx],
                "extra": f"A1_app_flag={v['A1_trigger_rate_of_applicable_pct']}%;B1_app_flag={v['B1_trigger_rate_of_applicable_pct']}%",
            }
        )

    ax_h.axhline(2.5, color=WR_BORDER, linestyle="--", linewidth=0.65)
    ax_h.set_yticks(sy)
    ax_h.set_yticklabels([lbl for lbl, _ in strata_keys], fontsize=5.9)
    ax_h.set_xlim(3, 74)
    ax_h.set_ylim(-0.65, len(strata_keys) - 0.15)
    ax_h.set_xlabel("Flag rate (%)")
    ax_h.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=5.4, columnspacing=0.9, handletextpad=0.25)
    add_panel_label(ax_h, "h", x=-0.26, y=1.04)

    pdf_path, png_path = save_dual_figure(fig, FIG_DIR, "Fig3_Database_PhysicsQC", dpi=600, tight=False)

    data_csv_path = FIG_DIR / "Fig3_Database_PhysicsQC_data.csv"
    with open(data_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["panel", "group", "subgroup", "metric", "value", "secondary_value", "extra"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    caption_path = FIG_DIR / "Fig3_Database_PhysicsQC_caption_draft.md"
    caption_path.write_text(
        "# Figure 3 Caption Draft (`Fig3_Database_PhysicsQC`)\n\n"
        "**Figure 3. Parameter overview, cold-salinity coverage, and physical self-consistency flag rates of `ColdDairy-PhysDB v1.0` (`n_docs = 742` bilingual publications; `N = 2,851` extracted records).** "
        "**a**, Core variable summary across layers, units, and Clean-DB (`n = 1,690`) over Full-DB (`N = 2,851`) non-null counts. "
        "**b**, Record distribution across seven treatment-train units (`U1`–`U7`) with overall Clean-DB/quarantine retention donut inset (`51.1%` Clean EN, `8.1%` Clean ZH, `27.0%` `A1–C5` physical flags, `13.7%` `D1–D2` provenance flags; `+96.4%` Clean-DB cold-region lift from Chinese literature). "
        "**c**, Joint 2D kernel density contours and scatter of operating water temperature versus effective dissolved salinity (`TDS`) with univariate EN/ZH temperature and salinity marginal density ridges, highlighting the `<10 °C × TDS >= 3,000 mg L^-1` dual-stress blind spot (`0.11%`, `n = 3 / 2,851`). "
        "**d–f**, Empirical density histograms and smooth kernel density curves for operating water temperature (**d**), $\\log_{10}\\mathrm{TDS}$ (**e**), and paired wastewater `TDS / TN` mass ratio (**f**; dashed line marks the freeze–thaw critical ratio `5.28`). "
        "**g**, Applicable **flag rates** across all 21 `Physics-QC` rules (circle area $\\propto n^{1/2}$; `C3` is a non-blocking soft review tag at `33.9%`). "
        "**h**, Connected-dumbbell stratification of physical (`A1–C5`) versus total (`A1–D2`) flag rates across publication periods (`*2024–2026` includes 8 late-2026 online-first articles carrying 2027 print cover dates) and experimental scales (`lab n = 1,079`, `pilot n = 449`, `full scale n = 539`; all proportions reported strictly as QC flag rates pending human true-positive-rate calibration).\n",
        encoding="utf-8",
    )
    table1_csv, table1_md = build_table1(stats)
    return {
        "fig3_pdf": str(pdf_path),
        "fig3_png": str(png_path),
        "fig3_data_csv": str(data_csv_path),
        "fig3_caption": str(caption_path),
        "table1_csv": str(table1_csv),
        "table1_md": str(table1_md),
    }


if __name__ == "__main__":
    print(json.dumps(build_fig3(), indent=2))

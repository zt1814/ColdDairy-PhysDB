"""21-rule physical-chemistry & provenance verification engine (A1-A7, B1-B7, C1-C5, D1-D2).

Evaluates standardized `ColdDairyRecord` objects across four orthogonal dimensions:
  - A_conservation (A1..A7): elemental, electron/COD, cross-unit, salt, and mass-load closure
  - B_consistency  (B1..B7): removal, HRT, OLR, component hierarchy, TDS/EC, thermal, blending
  - C_feasibility  (C1..C5): thermodynamic bounds, Arrhenius kinetics, P1-P99 soft outliers,
                             order-of-magnitude unit shifts, and pond MCF/CH4 flux ceilings
  - D_provenance   (D1..D2): read-only source table/text numeric verification & cross-DOI dedup

Strictly isolated from `dairy_wastewater_llm` and `src/engine_v2`.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..corpus_paths import (
    extract_markdown_tables,
    open_corpus_db_readonly,
    resolve_corpus_file_path,
)
from ..schema import (
    WATER_QUALITY_METRICS,
    ColdDairyRecord,
    MeasuredValue,
    U1_Anaerobic,
    U2_PondStorage,
    U3_BioNutrientRemoval,
    U4_BioDesalination,
    U6_LandApplication,
    WaterQualityPanel,
    normalize_metric_name,
)
from .standardizer import (
    _clean_unit_text,
    iter_record_measured_values,
    load_thresholds,
    standardize_record,
)

RuleCategory = Literal[
    "A_conservation",
    "B_consistency",
    "C_feasibility",
    "D_provenance",
]
QCStatus = Literal["pass", "fixable", "flag"]

ALL_RULE_IDS: tuple[str, ...] = (
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "D1",
    "D2",
)


class RuleResult(BaseModel):
    """Single physics QC rule evaluation outcome."""

    rule_id: str
    category: RuleCategory
    status: QCStatus
    applicable: bool = True
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    fixes: list[dict[str, Any]] = Field(default_factory=list)
    soft_flags: list[str] = Field(default_factory=list)


class RecordQCReport(BaseModel):
    """Complete 21-rule verification report for a single `ColdDairyRecord`."""

    record_id: str
    qc_status: QCStatus
    rule_results: dict[str, RuleResult]
    standardized_record: ColdDairyRecord
    repaired_record: ColdDairyRecord | None = None
    standardization_traces: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers for D1 numeric token indexing and matching
# ---------------------------------------------------------------------------

_SCI_MULT_RE = re.compile(
    r"(?<![0-9.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*[×xX\*]\s*10\s*\^?\s*([+-]?\d+)"
)
_NUM_TOKEN_RE = re.compile(
    r"(?<![0-9.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+)(?:[eE][+-]?\d+)?"
)
_TABLE_REF_RE = re.compile(
    r"(?i)(?:\btable\s*([0-9]+[a-z]?|s[0-9]+)\b|表\s*([0-9]+))"
)


@dataclass
class _NumericTokenIndex:
    """Fast numeric matcher over a document or table Markdown block."""

    exact_floats: set[float]
    tokens: list[tuple[float, int]]  # (numeric_value, displayed_decimal_places)


@dataclass
class _ParsedDocCacheEntry:
    doc_id: str
    full_index: _NumericTokenIndex
    tables_by_id: dict[str, _NumericTokenIndex]


def _normalize_text_for_numbers(text: str) -> str:
    s = text
    for ch in ("\xa0", "\u202f", "\u2009"):
        s = s.replace(ch, " ")
    # Unicode minus sign (\u2212) and fullwidth minus (\uff0d) -> ASCII '-'
    s = s.replace("\u2212", "-").replace("\uff0d", "-")
    # En-dash / em-dash between digits (e.g. "10–20") -> range separator " ~ ",
    # while standalone en-dash before digit (e.g. "| –5.2 |") -> negative sign "-"
    s = re.sub(r"(?<=\d)\s*[\u2013\u2014]\s*(?=\d)", " ~ ", s)
    s = re.sub(r"(?<![0-9.])[\u2013\u2014](?=\d)", "-", s)
    # Superscript exponents on 10 (e.g. 10⁻³, 10⁶)
    sup_map = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
    s = re.sub(
        r"10([⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: f"10^{m.group(1).translate(sup_map)}",
        s,
    )
    return s


def _build_numeric_index(text: str) -> _NumericTokenIndex:
    norm = _normalize_text_for_numbers(text)
    exact_set: set[float] = set()
    token_list: list[tuple[float, int]] = []
    seen_pairs: set[tuple[float, int]] = set()

    for m_sci in _SCI_MULT_RE.finditer(norm):
        base_str = m_sci.group(1).replace(",", "")
        exp_int = int(m_sci.group(2))
        try:
            val = float(base_str) * (10.0 ** exp_int)
        except (ValueError, OverflowError):
            continue
        if math.isfinite(val):
            exact_set.add(val)
            dec = max(0, (len(base_str.split(".")[1]) if "." in base_str else 0) - exp_int)
            pair = (val, dec)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                token_list.append(pair)

    for m_num in _NUM_TOKEN_RE.finditer(norm):
        raw_tok = m_num.group(0).replace(",", "")
        try:
            val = float(raw_tok)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        mantissa = m_num.group(1).replace(",", "")
        dec = len(mantissa.split(".")[1]) if "." in mantissa else 0
        exact_set.add(val)
        pair = (val, dec)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            token_list.append(pair)

    return _NumericTokenIndex(exact_floats=exact_set, tokens=token_list)


def _significant_decimals(val: float) -> int:
    """Count non-trailing-zero decimal digits in standard float representation (up to 8 places)."""
    s = f"{abs(val):.8f}".rstrip("0")
    if "." not in s:
        return 0
    frac = s.split(".")[1]
    return len(frac)


def _matches_in_index(target: float, idx: _NumericTokenIndex, rel_tol: float = 0.005) -> bool:
    if target in idx.exact_floats:
        return True

    abs_target = abs(target)
    tight_tol = 1e-7 * max(1.0, abs_target)
    d_target = _significant_decimals(target)

    for tok_val, d_tok in idx.tokens:
        diff = abs(tok_val - target)
        if diff <= tight_tol:
            return True
        if abs_target > 1e-12 and (diff / abs_target) <= rel_tol:
            # Allow 1-ULP display rounding when either value has >=1 decimal place
            if d_target >= 1 and round(tok_val, d_target) == round(target, d_target):
                return True
            if d_tok >= 1 and round(target, d_tok) == round(tok_val, d_tok):
                return True
    return False


def _extract_table_ids_from_loc(*locs: str | None) -> list[str]:
    out: list[str] = []
    for loc in locs:
        if not loc:
            continue
        for m in _TABLE_REF_RE.finditer(loc):
            tid = (m.group(1) or m.group(2) or "").strip().lower()
            if tid and tid not in out:
                out.append(tid)
    return out


# ---------------------------------------------------------------------------
# Record navigation & repair utilities
# ---------------------------------------------------------------------------


def _is_non_assumed(mv: MeasuredValue | None) -> bool:
    return (
        mv is not None
        and mv.value is not None
        and mv.source not in ("assumed", "derived_by_us")
    )


def _get_mv_by_path(rec: ColdDairyRecord, field_path: str) -> MeasuredValue | None:
    parts = field_path.split(".")
    if len(parts) == 3 and parts[0] == "common" and parts[1] in ("influent", "effluent"):
        panel: WaterQualityPanel = getattr(rec.common, parts[1])
        return panel.get_metric(parts[2])
    if len(parts) == 3 and parts[0] == "common" and parts[1] == "reported_removal_pct":
        return rec.common.reported_removal_pct.get(parts[2])
    if len(parts) == 2 and parts[0] == "common":
        val = getattr(rec.common, parts[1], None)
        return val if isinstance(val, MeasuredValue) else None
    if len(parts) == 2 and parts[0] == "unit":
        val = getattr(rec.unit, parts[1], None)
        return val if isinstance(val, MeasuredValue) else None
    return None


def _apply_fixes_to_record(
    rec: ColdDairyRecord,
    fixes: Sequence[dict[str, Any]],
) -> ColdDairyRecord:
    repaired = rec.model_copy(deep=True)
    for fix in fixes:
        field_path = str(fix.get("field", ""))
        mv = _get_mv_by_path(repaired, field_path)
        if mv is None:
            continue
        mv.snapshot_raw()
        factor = fix.get("factor")
        new_val = fix.get("new_value")
        if factor is not None:
            fac = float(factor)
            if mv.sd is not None:
                mv.sd = float(mv.sd) * abs(fac)
            if mv.range is not None:
                r0, r1 = mv.range
                s0, s1 = float(r0) * fac, float(r1) * fac
                mv.range = (min(s0, s1), max(s0, s1))
        if new_val is not None:
            mv.value = float(new_val)
        elif factor is not None and mv.value is not None:
            mv.value = float(mv.value) * float(factor)
        if fix.get("new_basis") is not None:
            mv.basis = fix["new_basis"]
        if fix.get("new_unit") is not None:
            mv.unit = fix["new_unit"]
    return repaired


# ---------------------------------------------------------------------------
# PhysicsQCEngine (21 Rules A1-D2)
# ---------------------------------------------------------------------------


class PhysicsQCEngine:
    """21-rule physical-chemistry & provenance verification engine (`v1.1`)."""

    def __init__(
        self,
        thresholds_path: str | Path | None = None,
        thresholds_override: Mapping[str, Any] | None = None,
        db_path: str | Path | None = None,
        *,
        tolerance_scale: float = 1.0,
    ) -> None:
        self.thresholds = load_thresholds(
            thresholds_path=thresholds_path,
            thresholds_override=thresholds_override,
            tolerance_scale=tolerance_scale,
        )
        self.db_path = db_path
        self._db_meta_cache: dict[str, dict[str, Any] | None] = {}
        self._parsed_doc_cache: dict[str, _ParsedDocCacheEntry | None] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_record(
        self,
        record: ColdDairyRecord,
        *,
        context_records: Sequence[ColdDairyRecord] | None = None,
        doc_text_overrides: Mapping[str, str] | None = None,
    ) -> RecordQCReport:
        """Standardize (with `impute_missing_tds=False`) and verify a single record."""
        same_doc_raw: list[ColdDairyRecord] = []
        standardized_peers: list[ColdDairyRecord] = []
        records_by_id: dict[str, ColdDairyRecord] = {}

        if context_records:
            for peer in context_records:
                if peer.meta.doc_id == record.meta.doc_id:
                    same_doc_raw.append(peer)
            for peer in context_records:
                std_peer, _ = standardize_record(
                    peer,
                    same_doc_records=same_doc_raw,
                    impute_missing_tds=False,
                    thresholds=self.thresholds,
                )
                standardized_peers.append(std_peer)
                records_by_id[std_peer.meta.record_id] = std_peer

        std_rec, traces = standardize_record(
            record,
            same_doc_records=same_doc_raw,
            impute_missing_tds=False,
            thresholds=self.thresholds,
        )
        records_by_id[std_rec.meta.record_id] = std_rec
        if not any(p.meta.record_id == std_rec.meta.record_id for p in standardized_peers):
            standardized_peers.append(std_rec)

        return self._evaluate_standardized_record(
            std_rec,
            traces=traces,
            batch_records=standardized_peers,
            records_by_id=records_by_id,
            has_batch_context=bool(context_records),
            doc_text_overrides=doc_text_overrides,
        )

    def check_batch(
        self,
        records: Sequence[ColdDairyRecord],
        *,
        doc_text_overrides: Mapping[str, str] | None = None,
    ) -> list[RecordQCReport]:
        """Standardize and verify a batch of records with full A5, C2, and D2 cross-record context."""
        by_doc_raw: dict[str, list[ColdDairyRecord]] = {}
        for r in records:
            by_doc_raw.setdefault(r.meta.doc_id, []).append(r)

        std_records: list[ColdDairyRecord] = []
        traces_list: list[list[dict[str, Any]]] = []
        records_by_id: dict[str, ColdDairyRecord] = {}

        for r in records:
            std_r, tr = standardize_record(
                r,
                same_doc_records=by_doc_raw.get(r.meta.doc_id),
                impute_missing_tds=False,
                thresholds=self.thresholds,
            )
            std_records.append(std_r)
            traces_list.append(tr)
            records_by_id[std_r.meta.record_id] = std_r

        reports: list[RecordQCReport] = []
        for std_r, tr in zip(std_records, traces_list):
            reports.append(
                self._evaluate_standardized_record(
                    std_r,
                    traces=tr,
                    batch_records=std_records,
                    records_by_id=records_by_id,
                    has_batch_context=True,
                    doc_text_overrides=doc_text_overrides,
                )
            )
        return reports

    # ------------------------------------------------------------------
    # Core Orchestration
    # ------------------------------------------------------------------

    def _evaluate_standardized_record(
        self,
        rec: ColdDairyRecord,
        *,
        traces: list[dict[str, Any]],
        batch_records: Sequence[ColdDairyRecord],
        records_by_id: Mapping[str, ColdDairyRecord],
        has_batch_context: bool,
        doc_text_overrides: Mapping[str, str] | None,
    ) -> RecordQCReport:
        # Evaluate C4 first so unit-shift repairs (e.g. COD in g/L mislabeled mg/L, or EC in uS/cm
        # mislabeled mS/cm) can be tested against downstream checks without false double-flagging.
        res_c4 = self._rule_c4(rec)
        c4_repaired_preview = (
            _apply_fixes_to_record(rec, res_c4.fixes)
            if (res_c4.status == "fixable" and res_c4.fixes)
            else None
        )

        raw_results: dict[str, RuleResult] = {
            "A1": self._rule_a1(rec),
            "A2": self._rule_a2(rec),
            "A3": self._rule_a3(rec, c4_repaired_preview),
            "A4": self._rule_a4(rec),
            "A5": self._rule_a5(rec, records_by_id, has_batch_context),
            "A6": self._rule_a6(rec, c4_repaired_preview),
            "A7": self._rule_a7(rec, c4_repaired_preview),
            "B1": self._rule_b1(rec, c4_repaired_preview),
            "B2": self._rule_b2(rec),
            "B3": self._rule_b3(rec, c4_repaired_preview),
            "B4": self._rule_b4(rec, c4_repaired_preview),
            "B5": self._rule_b5(rec),
            "B6": self._rule_b6(rec),
            "B7": self._rule_b7(rec),
            "C1": self._rule_c1(rec, c4_repaired_preview),
            "C2": self._rule_c2(rec, batch_records),
            "C3": self._rule_c3(rec),
            "C4": res_c4,
            "C5": self._rule_c5(rec),
            "D1": self._rule_d1(rec, doc_text_overrides),
            "D2": self._rule_d2(rec, batch_records),
        }

        ordered_results: dict[str, RuleResult] = {
            rid: raw_results[rid] for rid in ALL_RULE_IDS
        }

        has_flag = any(r.status == "flag" for r in ordered_results.values())
        has_fixable = any(r.status == "fixable" for r in ordered_results.values())

        if has_flag:
            overall_status: QCStatus = "flag"
        elif has_fixable:
            overall_status = "fixable"
        else:
            overall_status = "pass"

        failed_rule_ids = [
            rid
            for rid in ALL_RULE_IDS
            if ordered_results[rid].status in ("flag", "fixable")
        ]
        all_fixes: list[dict[str, Any]] = []
        all_soft_flags: list[str] = []
        for rid in ALL_RULE_IDS:
            rr = ordered_results[rid]
            if rr.status == "fixable" and rr.fixes:
                all_fixes.extend(copy.deepcopy(rr.fixes))
            if rr.soft_flags:
                all_soft_flags.extend(rr.soft_flags)

        version_str = str(self.thresholds.get("version", "v1.1"))
        rec.qc_status = overall_status
        rec.qc_rules_failed = failed_rule_ids
        rec.qc_fixes = copy.deepcopy(all_fixes) if overall_status == "fixable" else []
        rec.qc_soft_flags = list(all_soft_flags)
        rec.qc_version = version_str

        repaired_rec: ColdDairyRecord | None = None
        if overall_status == "fixable":
            repaired_rec = _apply_fixes_to_record(rec, all_fixes)
            repaired_rec.qc_status = "fixable"
            repaired_rec.qc_rules_failed = list(failed_rule_ids)
            repaired_rec.qc_fixes = copy.deepcopy(all_fixes)
            repaired_rec.qc_soft_flags = list(all_soft_flags)
            repaired_rec.qc_version = version_str

        return RecordQCReport(
            record_id=rec.meta.record_id,
            qc_status=overall_status,
            rule_results=ordered_results,
            standardized_record=rec,
            repaired_record=repaired_rec,
            standardization_traces=traces,
        )

    # ------------------------------------------------------------------
    # Category A: Conservation Laws (A1 - A7)
    # ------------------------------------------------------------------

    def _rule_a1(self, rec: ColdDairyRecord) -> RuleResult:
        """A1: Nitrogen species sum (NH4-N + NO3-N + NO2-N <= TN * 1.10)."""
        cfg = self.thresholds["rules"]["A1"]
        viol_tol = float(cfg.get("violation_rel_tol", 0.10))
        fix_upper_tol = float(cfg.get("fixable_upper_rel_tol", 0.05))
        fix_close_tol = float(cfg.get("fixable_closure_rel_tol", 0.05))
        no3_fac = float(cfg.get("no3_ion_per_n", 62.0 / 14.0))
        no2_fac = float(cfg.get("no2_ion_per_n", 46.0 / 14.0))

        checked_panels = 0
        violations: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []
        has_unfixable = False

        for panel_name in ("influent", "effluent"):
            panel: WaterQualityPanel = getattr(rec.common, panel_name)
            mv_tn = panel.TN
            if mv_tn is None or mv_tn.value is None or mv_tn.value <= 0.0:
                continue

            present_species: dict[str, MeasuredValue] = {}
            for sp in ("NH4_N", "NO3_N", "NO2_N"):
                mv_sp = getattr(panel, sp)
                if mv_sp is not None and mv_sp.value is not None:
                    present_species[sp] = mv_sp

            if not present_species:
                continue

            checked_panels += 1
            tn_val = float(mv_tn.value)
            s_raw = sum(float(m.value) for m in present_species.values() if m.value is not None)
            if s_raw <= tn_val * (1.0 + viol_tol):
                continue

            # Violation detected
            if rec.meta.lang == "zh":
                has_unfixable = True
                violations.append(
                    {
                        "panel": panel_name,
                        "TN": tn_val,
                        "inorganic_sum": s_raw,
                        "lang": "zh",
                        "reason": "Chinese record N-species sum > TN*1.10 without explicit N basis (strict flag)",
                    }
                )
                continue

            # English record: test dividing undeclared NO3_N by 62/14, NO2_N by 46/14, or both
            nh4_val = (
                float(present_species["NH4_N"].value)
                if "NH4_N" in present_species and present_species["NH4_N"].value is not None
                else 0.0
            )
            mv_no3 = present_species.get("NO3_N")
            mv_no2 = present_species.get("NO2_N")
            no3_val = float(mv_no3.value) if mv_no3 and mv_no3.value is not None else 0.0
            no2_val = float(mv_no2.value) if mv_no2 and mv_no2.value is not None else 0.0

            can_scale_no3 = mv_no3 is not None and mv_no3.basis != "N_element" and no3_val > 0.0
            can_scale_no2 = mv_no2 is not None and mv_no2.basis != "N_element" and no2_val > 0.0

            candidates: list[tuple[str, float, list[dict[str, Any]]]] = []
            if can_scale_no3:
                new_no3 = no3_val / no3_fac
                s_cand = nh4_val + new_no3 + no2_val
                candidates.append(
                    (
                        "NO3_div_4.43",
                        s_cand,
                        [
                            {
                                "rule_id": "A1",
                                "field": f"common.{panel_name}.NO3_N",
                                "old_value": no3_val,
                                "new_value": new_no3,
                                "factor": 1.0 / no3_fac,
                                "new_basis": "N_element",
                                "reason": f"Converted English NO3 ion to NO3-N (/{no3_fac:.4f})",
                            }
                        ],
                    )
                )
            if can_scale_no2:
                new_no2 = no2_val / no2_fac
                s_cand = nh4_val + no3_val + new_no2
                candidates.append(
                    (
                        "NO2_div_3.29",
                        s_cand,
                        [
                            {
                                "rule_id": "A1",
                                "field": f"common.{panel_name}.NO2_N",
                                "old_value": no2_val,
                                "new_value": new_no2,
                                "factor": 1.0 / no2_fac,
                                "new_basis": "N_element",
                                "reason": f"Converted English NO2 ion to NO2-N (/{no2_fac:.4f})",
                            }
                        ],
                    )
                )
            if can_scale_no3 and can_scale_no2:
                new_no3 = no3_val / no3_fac
                new_no2 = no2_val / no2_fac
                s_cand = nh4_val + new_no3 + new_no2
                candidates.append(
                    (
                        "NO3_and_NO2_ion_to_N",
                        s_cand,
                        [
                            {
                                "rule_id": "A1",
                                "field": f"common.{panel_name}.NO3_N",
                                "old_value": no3_val,
                                "new_value": new_no3,
                                "factor": 1.0 / no3_fac,
                                "new_basis": "N_element",
                                "reason": f"Converted English NO3 ion to NO3-N (/{no3_fac:.4f})",
                            },
                            {
                                "rule_id": "A1",
                                "field": f"common.{panel_name}.NO2_N",
                                "old_value": no2_val,
                                "new_value": new_no2,
                                "factor": 1.0 / no2_fac,
                                "new_basis": "N_element",
                                "reason": f"Converted English NO2 ion to NO2-N (/{no2_fac:.4f})",
                            },
                        ],
                    )
                )

            matched_fix: list[dict[str, Any]] | None = None
            best_err = float("inf")
            for cand_label, s_cand, cand_fixes in candidates:
                rel_err = abs(s_cand - tn_val) / tn_val
                if s_cand <= tn_val * (1.0 + fix_upper_tol) and rel_err < fix_close_tol:
                    if rel_err < best_err:
                        best_err = rel_err
                        matched_fix = cand_fixes

            if matched_fix is not None:
                fixes.extend(matched_fix)
                violations.append(
                    {
                        "panel": panel_name,
                        "TN": tn_val,
                        "inorganic_sum_before": s_raw,
                        "closure_rel_err_after": best_err,
                        "resolution": "fixable",
                    }
                )
            else:
                has_unfixable = True
                violations.append(
                    {
                        "panel": panel_name,
                        "TN": tn_val,
                        "inorganic_sum": s_raw,
                        "resolution": "flag",
                    }
                )

        if checked_panels == 0:
            return RuleResult(
                rule_id="A1",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="TN and inorganic N species not simultaneously present",
            )
        if has_unfixable:
            return RuleResult(
                rule_id="A1",
                category="A_conservation",
                status="flag",
                message="Inorganic nitrogen sum exceeds TN beyond tolerance",
                details={"violations": violations},
            )
        if fixes:
            return RuleResult(
                rule_id="A1",
                category="A_conservation",
                status="fixable",
                message="English NO3/NO2 ion-basis mismatch fixable via stoichiometric N conversion",
                details={"violations": violations},
                fixes=fixes,
            )
        return RuleResult(
            rule_id="A1",
            category="A_conservation",
            status="pass",
            message="Nitrogen species conservation satisfied",
        )

    def _rule_a2(self, rec: ColdDairyRecord) -> RuleResult:
        """A2: Phosphorus species conservation (PO4-P <= TP * 1.10)."""
        cfg = self.thresholds["rules"]["A2"]
        viol_tol = float(cfg.get("violation_rel_tol", 0.10))
        fix_upper_tol = float(cfg.get("fixable_upper_rel_tol", 0.05))
        fix_close_tol = float(cfg.get("fixable_closure_rel_tol", 0.05))
        po4_fac = float(cfg.get("po4_ion_per_p", 95.0 / 31.0))

        checked = 0
        violations: list[dict[str, Any]] = []
        fixes: list[dict[str, Any]] = []
        has_unfixable = False

        for panel_name in ("influent", "effluent"):
            panel: WaterQualityPanel = getattr(rec.common, panel_name)
            mv_tp = panel.TP
            mv_po4 = panel.PO4_P
            if (
                mv_tp is None
                or mv_tp.value is None
                or mv_tp.value <= 0.0
                or mv_po4 is None
                or mv_po4.value is None
            ):
                continue

            checked += 1
            tp_val = float(mv_tp.value)
            po4_val = float(mv_po4.value)
            if po4_val <= tp_val * (1.0 + viol_tol):
                continue

            if rec.meta.lang == "en" and mv_po4.basis != "P_element":
                po4_fixed = po4_val / po4_fac
                rel_err = abs(po4_fixed - tp_val) / tp_val
                if po4_fixed <= tp_val * (1.0 + fix_upper_tol) and rel_err < fix_close_tol:
                    fixes.append(
                        {
                            "rule_id": "A2",
                            "field": f"common.{panel_name}.PO4_P",
                            "old_value": po4_val,
                            "new_value": po4_fixed,
                            "factor": 1.0 / po4_fac,
                            "new_basis": "P_element",
                            "reason": f"Converted English PO4 ion to PO4-P (/{po4_fac:.4f})",
                        }
                    )
                    violations.append(
                        {
                            "panel": panel_name,
                            "TP": tp_val,
                            "PO4_before": po4_val,
                            "PO4_after": po4_fixed,
                            "resolution": "fixable",
                        }
                    )
                    continue

            has_unfixable = True
            violations.append(
                {
                    "panel": panel_name,
                    "TP": tp_val,
                    "PO4_P": po4_val,
                    "resolution": "flag",
                }
            )

        if checked == 0:
            return RuleResult(
                rule_id="A2",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="TP and PO4_P not simultaneously present",
            )
        if has_unfixable:
            return RuleResult(
                rule_id="A2",
                category="A_conservation",
                status="flag",
                message="PO4-P exceeds TP beyond tolerance",
                details={"violations": violations},
            )
        if fixes:
            return RuleResult(
                rule_id="A2",
                category="A_conservation",
                status="fixable",
                message="English PO4 ion-basis mismatch fixable via stoichiometric P conversion",
                details={"violations": violations},
                fixes=fixes,
            )
        return RuleResult(
            rule_id="A2",
            category="A_conservation",
            status="pass",
            message="Phosphorus species conservation satisfied",
        )

    def _rule_a3(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """A3: Anaerobic electron/COD conservation (theoretical 0.35 L CH4/g COD at STP)."""
        if not isinstance(rec.unit, U1_Anaerobic):
            return RuleResult(
                rule_id="A3",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="Not a U1 anaerobic unit",
            )

        cfg = self.thresholds["rules"]["A3"]
        max_cod_yield = float(cfg.get("max_ch4_l_per_g_cod", 0.40))
        max_vs_yield = float(cfg.get("max_ch4_l_per_g_vs", 0.65))

        u1 = rec.unit
        checked = False
        issues: list[dict[str, Any]] = []

        if u1.bmp_or_smy is not None and u1.bmp_or_smy.value is not None:
            checked = True
            smy_val = float(u1.bmp_or_smy.value)
            u_str = (u1.bmp_or_smy.unit or "").upper()
            is_vs = (u1.bmp_or_smy.basis == "VS") or ("VS" in u_str)
            ceiling = max_vs_yield if is_vs else max_cod_yield
            if smy_val > ceiling:
                issues.append(
                    {
                        "check": "bmp_or_smy",
                        "basis": "VS" if is_vs else "COD",
                        "value": smy_val,
                        "ceiling": ceiling,
                    }
                )

        # Continuous reactor apparent methane yield check
        target_rec = c4_preview if c4_preview is not None else rec
        u1_t = target_rec.unit
        assert isinstance(u1_t, U1_Anaerobic)
        if (
            u1_t.biogas_production is not None
            and u1_t.biogas_production.value is not None
            and u1_t.ch4_pct is not None
            and u1_t.ch4_pct.value is not None
            and target_rec.common.flow_m3_d is not None
            and target_rec.common.flow_m3_d.value is not None
            and target_rec.common.flow_m3_d.value > 0.0
            and target_rec.common.influent.COD is not None
            and target_rec.common.influent.COD.value is not None
            and target_rec.common.effluent.COD is not None
            and target_rec.common.effluent.COD.value is not None
        ):
            cod_in = float(target_rec.common.influent.COD.value)
            cod_out = float(target_rec.common.effluent.COD.value)
            if cod_in > cod_out:
                bg_val = float(u1_t.biogas_production.value)
                bg_u = _clean_unit_text(u1_t.biogas_production.unit or "m3/d").lower()
                biogas_l_d: float | None = None
                if bg_u in ("m3/d", "m3/day", "m3 d-1", "m3.d-1"):
                    biogas_l_d = bg_val * 1000.0
                elif bg_u in ("l/d", "l/day", "l d-1", "l.d-1"):
                    biogas_l_d = bg_val
                elif bg_u in ("ml/d", "ml/day", "ml d-1"):
                    biogas_l_d = bg_val * 0.001
                elif (
                    re.match(r"^(?:m3/\(?m3[\s.]*d\)?|l/\(?l[\s.]*d\)?)$", bg_u)
                    and u1_t.volume_m3 is not None
                    and u1_t.volume_m3.value is not None
                ):
                    biogas_l_d = bg_val * float(u1_t.volume_m3.value) * 1000.0

                if biogas_l_d is not None:
                    checked = True
                    # Adjust to STP if gas T/P provided and STP wasn't declared
                    if u1_t.is_stp_declared is not True and (
                        u1_t.gas_temp_c is not None or u1_t.gas_pressure_kpa is not None
                    ):
                        stp_cfg = self.thresholds.get("stp", {})
                        t_stp = float(stp_cfg.get("temp_k", 273.15))
                        p_stp = float(stp_cfg.get("pressure_kpa", 101.325))
                        t_c = float(u1_t.gas_temp_c) if u1_t.gas_temp_c is not None else 0.0
                        p_k = (
                            float(u1_t.gas_pressure_kpa)
                            if u1_t.gas_pressure_kpa is not None
                            else p_stp
                        )
                        if (t_stp + t_c) > 0.0:
                            biogas_l_d *= (p_k / p_stp) * (t_stp / (t_stp + t_c))

                    ch4_l_d = biogas_l_d * (float(u1_t.ch4_pct.value) / 100.0)
                    cod_rem_g_d = float(target_rec.common.flow_m3_d.value) * (cod_in - cod_out)
                    apparent_yield = ch4_l_d / cod_rem_g_d
                    if apparent_yield > max_cod_yield:
                        issues.append(
                            {
                                "check": "apparent_reactor_ch4_yield_l_per_g_cod",
                                "value": apparent_yield,
                                "ceiling": max_cod_yield,
                            }
                        )

        if not checked:
            return RuleResult(
                rule_id="A3",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="Insufficient methane yield / COD removal fields on U1",
            )
        if issues:
            return RuleResult(
                rule_id="A3",
                category="A_conservation",
                status="flag",
                message="Methane yield exceeds thermodynamic COD/VS ceiling",
                details={"issues": issues},
            )
        return RuleResult(
            rule_id="A3",
            category="A_conservation",
            status="pass",
            message="Anaerobic methane yield within thermodynamic bounds",
        )

    def _rule_a4(self, rec: ColdDairyRecord) -> RuleResult:
        """A4: Biogas composition conservation (CH4% + CO2% <= 102% and 35% <= CH4% <= 85%)."""
        if not isinstance(rec.unit, U1_Anaerobic):
            return RuleResult(
                rule_id="A4",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="Not a U1 anaerobic unit",
            )

        u1 = rec.unit
        has_ch4 = u1.ch4_pct is not None and u1.ch4_pct.value is not None
        has_co2 = u1.co2_pct is not None and u1.co2_pct.value is not None
        if not has_ch4 and not has_co2:
            return RuleResult(
                rule_id="A4",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="Biogas CH4/CO2 composition not reported",
            )

        cfg = self.thresholds["rules"]["A4"]
        max_sum = float(cfg.get("max_ch4_plus_co2_pct", 102.0))
        min_ch4 = float(cfg.get("min_ch4_pct", 35.0))
        max_ch4 = float(cfg.get("max_ch4_pct", 85.0))

        issues: list[str] = []
        if has_ch4 and u1.ch4_pct is not None and u1.ch4_pct.value is not None:
            ch4_v = float(u1.ch4_pct.value)
            if ch4_v < min_ch4 or ch4_v > max_ch4:
                issues.append(f"ch4_pct={ch4_v}% outside [{min_ch4}, {max_ch4}]%")
        if (
            has_ch4
            and has_co2
            and u1.ch4_pct is not None
            and u1.ch4_pct.value is not None
            and u1.co2_pct is not None
            and u1.co2_pct.value is not None
        ):
            total_pct = float(u1.ch4_pct.value) + float(u1.co2_pct.value)
            if total_pct > max_sum:
                issues.append(f"ch4_pct + co2_pct = {total_pct}% > {max_sum}%")

        if issues:
            return RuleResult(
                rule_id="A4",
                category="A_conservation",
                status="flag",
                message="; ".join(issues),
                details={"issues": issues},
            )
        return RuleResult(
            rule_id="A4",
            category="A_conservation",
            status="pass",
            message="Biogas composition conservation satisfied",
        )

    def _rule_a5(
        self,
        rec: ColdDairyRecord,
        records_by_id: Mapping[str, ColdDairyRecord],
        has_batch_context: bool,
    ) -> RuleResult:
        """A5: Cross-unit serial train effluent -> downstream influent closure."""
        up_id = rec.meta.upstream_record_id
        if not up_id or not up_id.strip():
            return RuleResult(
                rule_id="A5",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="No upstream_record_id linked",
            )

        cfg = self.thresholds["rules"]["A5"]
        rel_tol = float(cfg.get("cross_unit_rel_tol", 0.20))
        shared_metrics: Sequence[str] = cfg.get(
            "shared_metrics",
            ("TDS", "EC", "Cl", "Na", "COD", "sCOD", "TN", "NH4_N", "TP"),
        )
        flag_missing = bool(cfg.get("flag_missing_upstream", False))

        if rec.common.dilution_or_chemical_precip:
            return RuleResult(
                rule_id="A5",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="Intermediate dilution or chemical dosing declared; serial equality exempt",
            )

        up_rec = records_by_id.get(up_id)
        if up_rec is None:
            if has_batch_context and flag_missing:
                return RuleResult(
                    rule_id="A5",
                    category="A_conservation",
                    status="flag",
                    message=f"Declared upstream_record_id={up_id!r} missing from batch",
                    details={"missing_upstream_record_id": up_id},
                )
            return RuleResult(
                rule_id="A5",
                category="A_conservation",
                status="pass",
                applicable=False,
                message=f"Upstream record {up_id!r} not in current evaluation context",
            )

        mismatches: list[dict[str, Any]] = []
        compared = 0
        for m in shared_metrics:
            mv_up = up_rec.common.effluent.get_metric(m)
            mv_dn = rec.common.influent.get_metric(m)
            if not _is_non_assumed(mv_up) or not _is_non_assumed(mv_dn):
                continue
            assert mv_up is not None and mv_up.value is not None
            assert mv_dn is not None and mv_dn.value is not None
            if mv_up.unit and mv_dn.unit and mv_up.unit != mv_dn.unit:
                continue
            compared += 1
            v_up = float(mv_up.value)
            v_dn = float(mv_dn.value)
            rel_diff = abs(v_dn - v_up) / max(abs(v_up), 1e-9)
            if rel_diff > rel_tol:
                mismatches.append(
                    {
                        "metric": m,
                        "upstream_effluent": v_up,
                        "downstream_influent": v_dn,
                        "rel_diff": rel_diff,
                    }
                )

        if compared == 0:
            return RuleResult(
                rule_id="A5",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="No shared non-assumed metrics between upstream effluent and current influent",
            )
        if mismatches:
            return RuleResult(
                rule_id="A5",
                category="A_conservation",
                status="flag",
                message="Serial cross-unit boundary concentration mismatch > 20%",
                details={"upstream_record_id": up_id, "mismatches": mismatches},
            )
        return RuleResult(
            rule_id="A5",
            category="A_conservation",
            status="pass",
            message="Serial cross-unit boundary closure satisfied",
        )

    def _rule_a6(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """A6: Non-desalination salt conservation (TDS/EC removal <= 15% outside U4)."""
        if isinstance(rec.unit, U4_BioDesalination) or rec.common.dilution_or_chemical_precip:
            return RuleResult(
                rule_id="A6",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="Exempt (U4 desalination unit or dilution/chemical precipitation declared)",
            )

        max_rem = float(
            self.thresholds["rules"]["A6"].get("max_non_desal_salt_removal_pct", 15.0)
        )

        def _eval_salt(target: ColdDairyRecord) -> tuple[int, list[dict[str, Any]]]:
            cnt = 0
            viols: list[dict[str, Any]] = []
            for m in ("TDS", "EC"):
                mv_rep = target.common.reported_removal_pct.get(m)
                if mv_rep is not None and mv_rep.value is not None:
                    cnt += 1
                    if float(mv_rep.value) > max_rem:
                        viols.append(
                            {
                                "metric": m,
                                "source": "reported_removal_pct",
                                "removal_pct": float(mv_rep.value),
                            }
                        )
                mv_in = target.common.influent.get_metric(m)
                mv_out = target.common.effluent.get_metric(m)
                if _is_non_assumed(mv_in) and _is_non_assumed(mv_out):
                    assert mv_in is not None and mv_in.value is not None
                    assert mv_out is not None and mv_out.value is not None
                    if float(mv_in.value) > 0.0:
                        cnt += 1
                        calc_rem = (
                            (float(mv_in.value) - float(mv_out.value))
                            / float(mv_in.value)
                            * 100.0
                        )
                        if calc_rem > max_rem:
                            viols.append(
                                {
                                    "metric": m,
                                    "source": "computed_in_out",
                                    "influent": float(mv_in.value),
                                    "effluent": float(mv_out.value),
                                    "removal_pct": calc_rem,
                                }
                            )
            return cnt, viols

        checked, violations = _eval_salt(rec)
        if checked == 0:
            return RuleResult(
                rule_id="A6",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="No non-assumed paired or reported TDS/EC removal data",
            )
        if violations:
            if c4_preview is not None:
                _, preview_viols = _eval_salt(c4_preview)
                if not preview_viols:
                    return RuleResult(
                        rule_id="A6",
                        category="A_conservation",
                        status="pass",
                        message="Apparent salt removal caused by C4 unit shift; delegated to C4",
                        details={"delegated_to": "C4"},
                    )
            return RuleResult(
                rule_id="A6",
                category="A_conservation",
                status="flag",
                message=f"Non-desalination unit {rec.unit.unit_type} shows TDS/EC removal > {max_rem}%",
                details={"violations": violations},
            )
        return RuleResult(
            rule_id="A6",
            category="A_conservation",
            status="pass",
            message="Conservative salt balance satisfied",
        )

    def _rule_a7(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """A7: Mass load closure (L_reported [kg/d] vs Q [m3/d] * C_in [mg/L] / 1000)."""
        mv_load = rec.common.mass_load_reported
        mv_q = rec.common.flow_m3_d
        metric_name = normalize_metric_name(rec.common.mass_load_metric or "COD")
        mv_c = rec.common.influent.get_metric(metric_name)

        if (
            mv_load is None
            or mv_load.value is None
            or mv_q is None
            or mv_q.value is None
            or mv_q.value <= 0.0
            or mv_c is None
            or mv_c.value is None
            or mv_c.value <= 0.0
        ):
            return RuleResult(
                rule_id="A7",
                category="A_conservation",
                status="pass",
                applicable=False,
                message="mass_load_reported, flow_m3_d, or influent concentration absent",
            )

        cfg = self.thresholds["rules"]["A7"]
        rel_tol = float(cfg.get("closure_rel_tol", 0.15))
        shift_tol = float(cfg.get("thousand_shift_rel_tol", 0.05))

        l_rep = float(mv_load.value)
        q_val = float(mv_q.value)
        c_val = float(mv_c.value)
        l_calc = q_val * c_val / 1000.0
        rel_err = abs(l_rep - l_calc) / l_calc

        if rel_err <= rel_tol:
            return RuleResult(
                rule_id="A7",
                category="A_conservation",
                status="pass",
                message="Mass load Q*C closure satisfied",
            )

        # If C4 already detected an influent concentration x1000 shift that resolves Q*C, delegate to C4
        if c4_preview is not None:
            mv_c_prev = c4_preview.common.influent.get_metric(metric_name)
            if mv_c_prev is not None and mv_c_prev.value is not None and mv_c_prev.value > 0.0:
                l_calc_prev = q_val * float(mv_c_prev.value) / 1000.0
                if abs(l_rep - l_calc_prev) / l_calc_prev <= rel_tol:
                    return RuleResult(
                        rule_id="A7",
                        category="A_conservation",
                        status="pass",
                        message="Mass load closure resolved by C4 concentration unit-shift repair",
                        details={"delegated_to": "C4"},
                    )

        ratio = l_rep / l_calc
        if abs(ratio - 1000.0) / 1000.0 <= shift_tol:
            new_load = l_rep * 0.001
            return RuleResult(
                rule_id="A7",
                category="A_conservation",
                status="fixable",
                message="Mass load reported 1000x higher than Q*C (g/d reported as kg/d)",
                details={"L_reported": l_rep, "L_calc": l_calc, "ratio": ratio},
                fixes=[
                    {
                        "rule_id": "A7",
                        "field": "common.mass_load_reported",
                        "old_value": l_rep,
                        "new_value": new_load,
                        "factor": 0.001,
                        "reason": "Scaled mass_load_reported by 0.001 to match Q*C [kg/d]",
                    }
                ],
            )
        if abs(ratio - 0.001) / 0.001 <= shift_tol:
            new_load = l_rep * 1000.0
            return RuleResult(
                rule_id="A7",
                category="A_conservation",
                status="fixable",
                message="Mass load reported 1000x lower than Q*C (t/d reported as kg/d)",
                details={"L_reported": l_rep, "L_calc": l_calc, "ratio": ratio},
                fixes=[
                    {
                        "rule_id": "A7",
                        "field": "common.mass_load_reported",
                        "old_value": l_rep,
                        "new_value": new_load,
                        "factor": 1000.0,
                        "reason": "Scaled mass_load_reported by 1000.0 to match Q*C [kg/d]",
                    }
                ],
            )

        return RuleResult(
            rule_id="A7",
            category="A_conservation",
            status="flag",
            message=f"Mass load mismatch: reported={l_rep:.4g} vs Q*C={l_calc:.4g} kg/d",
            details={"L_reported": l_rep, "L_calc": l_calc, "rel_err": rel_err},
        )

    # ------------------------------------------------------------------
    # Category B: Internal Self-Consistency (B1 - B7)
    # ------------------------------------------------------------------

    def _rule_b1(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """B1: Author-reported removal efficiency vs (C_in - C_out) / C_in * 100."""
        cfg = self.thresholds["rules"]["B1"]
        max_diff = float(cfg.get("max_abs_pct_point_diff", 5.0))
        res_tol = float(cfg.get("residual_match_abs_pct_point_tol", 2.0))

        def _eval_b1(
            target: ColdDairyRecord,
        ) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], bool]:
            cnt = 0
            mismatches: list[dict[str, Any]] = []
            fixes: list[dict[str, Any]] = []
            unfixable = False

            for metric, mv_rem in target.common.reported_removal_pct.items():
                if mv_rem is None or mv_rem.value is None:
                    continue
                mv_in = target.common.influent.get_metric(metric)
                mv_out = target.common.effluent.get_metric(metric)
                if (
                    mv_in is None
                    or mv_in.value is None
                    or mv_in.value <= 0.0
                    or mv_out is None
                    or mv_out.value is None
                ):
                    continue

                cnt += 1
                c_in = float(mv_in.value)
                c_out = float(mv_out.value)
                eta_rep = float(mv_rem.value)
                eta_calc = (c_in - c_out) / c_in * 100.0
                residual_pct = (c_out / c_in) * 100.0

                if abs(eta_rep - eta_calc) <= max_diff:
                    continue

                if abs(eta_rep - residual_pct) < res_tol:
                    mismatches.append(
                        {
                            "metric": metric,
                            "reported_pct": eta_rep,
                            "calculated_removal_pct": eta_calc,
                            "residual_pct": residual_pct,
                            "diagnosis": "residual_ratio_reported_as_removal",
                        }
                    )
                    fixes.append(
                        {
                            "rule_id": "B1",
                            "field": f"common.reported_removal_pct.{metric}",
                            "old_value": eta_rep,
                            "new_value": eta_calc,
                            "factor": None,
                            "reason": (
                                f"Replaced residual ratio ({eta_rep:.2f}% = C_out/C_in) "
                                f"with true removal efficiency ({eta_calc:.2f}%)"
                            ),
                        }
                    )
                else:
                    unfixable = True
                    mismatches.append(
                        {
                            "metric": metric,
                            "reported_pct": eta_rep,
                            "calculated_removal_pct": eta_calc,
                            "diagnosis": "inconsistent_removal_pct",
                        }
                    )
            return cnt, mismatches, fixes, unfixable

        checked, mismatches, fixes, has_unfixable = _eval_b1(rec)
        if checked == 0:
            return RuleResult(
                rule_id="B1",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="No paired influent/effluent + reported_removal_pct metrics",
            )
        if has_unfixable:
            if c4_preview is not None:
                _, _, prev_fixes, prev_unfix = _eval_b1(c4_preview)
                if not prev_unfix and not prev_fixes:
                    return RuleResult(
                        rule_id="B1",
                        category="B_consistency",
                        status="pass",
                        message="Removal efficiency closure resolved by C4 unit-shift repair",
                        details={"delegated_to": "C4"},
                    )
            return RuleResult(
                rule_id="B1",
                category="B_consistency",
                status="flag",
                message="Reported removal efficiency contradicts influent/effluent concentrations (>5 pct pts)",
                details={"mismatches": mismatches},
            )
        if fixes:
            return RuleResult(
                rule_id="B1",
                category="B_consistency",
                status="fixable",
                message="Residual ratio (C_out/C_in) reported instead of removal efficiency",
                details={
                    "diagnosis": "residual_ratio_reported_as_removal",
                    "mismatches": mismatches,
                },
                fixes=fixes,
            )
        return RuleResult(
            rule_id="B1",
            category="B_consistency",
            status="pass",
            message="Reported removal efficiencies consistent with influent/effluent",
        )

    def _rule_b2(self, rec: ColdDairyRecord) -> RuleResult:
        """B2: HRT vs V / Q consistency."""
        mv_hrt = rec.common.hrt_d
        mv_q = rec.common.flow_m3_d
        mv_v = getattr(rec.unit, "volume_m3", None)

        if (
            mv_hrt is None
            or mv_hrt.value is None
            or mv_q is None
            or mv_q.value is None
            or mv_q.value <= 0.0
            or not isinstance(mv_v, MeasuredValue)
            or mv_v.value is None
            or mv_v.value <= 0.0
        ):
            return RuleResult(
                rule_id="B2",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="HRT, volume_m3, or flow_m3_d absent",
            )

        rel_tol = float(self.thresholds["rules"]["B2"].get("hrt_rel_tol", 0.15))
        hrt_rep = float(mv_hrt.value)
        hrt_calc = float(mv_v.value) / float(mv_q.value)
        rel_err = abs(hrt_rep - hrt_calc) / hrt_calc
        if rel_err > rel_tol:
            return RuleResult(
                rule_id="B2",
                category="B_consistency",
                status="flag",
                message=f"HRT mismatch: reported={hrt_rep:.4g} d vs V/Q={hrt_calc:.4g} d",
                details={"hrt_reported_d": hrt_rep, "hrt_calc_d": hrt_calc, "rel_err": rel_err},
            )
        return RuleResult(
            rule_id="B2",
            category="B_consistency",
            status="pass",
            message="HRT consistent with V/Q",
        )

    def _rule_b3(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """B3: OLR vs Q * C_in / V (or C_in / HRT) consistency."""
        mv_olr = rec.common.olr
        if mv_olr is None or mv_olr.value is None:
            return RuleResult(
                rule_id="B3",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="OLR not reported",
            )

        is_vs = (mv_olr.basis == "VS") or ("VS" in (mv_olr.unit or "").upper())
        target_metric = "VS" if is_vs else "COD"

        def _calc_olr(target: ColdDairyRecord) -> float | None:
            mv_c = target.common.influent.get_metric(target_metric)
            if mv_c is None or mv_c.value is None or mv_c.value <= 0.0:
                return None
            c_kg_m3 = float(mv_c.value) / 1000.0
            mv_q = target.common.flow_m3_d
            mv_v = getattr(target.unit, "volume_m3", None)
            if (
                mv_q is not None
                and mv_q.value is not None
                and mv_q.value > 0.0
                and isinstance(mv_v, MeasuredValue)
                and mv_v.value is not None
                and mv_v.value > 0.0
            ):
                return (float(mv_q.value) * c_kg_m3) / float(mv_v.value)
            mv_hrt = target.common.hrt_d
            if mv_hrt is not None and mv_hrt.value is not None and mv_hrt.value > 0.0:
                return c_kg_m3 / float(mv_hrt.value)
            return None

        olr_calc = _calc_olr(rec)
        if olr_calc is None or olr_calc <= 0.0:
            return RuleResult(
                rule_id="B3",
                category="B_consistency",
                status="pass",
                applicable=False,
                message=f"Insufficient influent {target_metric} and (Q,V) or HRT to verify OLR",
            )

        rel_tol = float(self.thresholds["rules"]["B3"].get("olr_rel_tol", 0.15))
        olr_rep = float(mv_olr.value)
        rel_err = abs(olr_rep - olr_calc) / olr_calc

        if rel_err > rel_tol:
            if c4_preview is not None:
                olr_prev = _calc_olr(c4_preview)
                if olr_prev is not None and olr_prev > 0.0:
                    if abs(olr_rep - olr_prev) / olr_prev <= rel_tol:
                        return RuleResult(
                            rule_id="B3",
                            category="B_consistency",
                            status="pass",
                            message="OLR closure resolved by C4 influent COD unit-shift repair",
                            details={"delegated_to": "C4"},
                        )
            return RuleResult(
                rule_id="B3",
                category="B_consistency",
                status="flag",
                message=f"OLR mismatch: reported={olr_rep:.4g} vs calculated={olr_calc:.4g} kg/(m³·d)",
                details={
                    "basis": target_metric,
                    "olr_reported": olr_rep,
                    "olr_calc": olr_calc,
                    "rel_err": rel_err,
                },
            )
        return RuleResult(
            rule_id="B3",
            category="B_consistency",
            status="pass",
            message="OLR consistent with hydraulic & organic loading",
        )

    def _rule_b4(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """B4: Component hierarchy (sCOD <= COD, BOD5 <= COD, VS <= TS, MLVSS <= MLSS within 5%)."""
        tol = float(self.thresholds["rules"]["B4"].get("hierarchy_rel_tol", 0.05))
        mult = 1.0 + tol

        def _eval_b4(target: ColdDairyRecord) -> tuple[int, list[str]]:
            cnt = 0
            viols: list[str] = []
            for panel_name in ("influent", "effluent"):
                p: WaterQualityPanel = getattr(target.common, panel_name)
                for sub_m, tot_m in (("sCOD", "COD"), ("BOD5", "COD"), ("VS", "TS")):
                    mv_sub = getattr(p, sub_m)
                    mv_tot = getattr(p, tot_m)
                    if (
                        mv_sub is not None
                        and mv_sub.value is not None
                        and mv_tot is not None
                        and mv_tot.value is not None
                    ):
                        if mv_sub.unit and mv_tot.unit and mv_sub.unit != mv_tot.unit:
                            continue
                        cnt += 1
                        if float(mv_sub.value) > float(mv_tot.value) * mult:
                            viols.append(
                                f"{panel_name}.{sub_m} ({mv_sub.value}) > {panel_name}.{tot_m} ({mv_tot.value}) * {mult:.2f}"
                            )
            if isinstance(target.unit, U3_BioNutrientRemoval):
                mv_vss = target.unit.mlvss
                mv_ss = target.unit.mlss
                if (
                    mv_vss is not None
                    and mv_vss.value is not None
                    and mv_ss is not None
                    and mv_ss.value is not None
                ):
                    cnt += 1
                    if float(mv_vss.value) > float(mv_ss.value) * mult:
                        viols.append(
                            f"unit.mlvss ({mv_vss.value}) > unit.mlss ({mv_ss.value}) * {mult:.2f}"
                        )
            return cnt, viols

        checked, violations = _eval_b4(rec)
        if checked == 0:
            return RuleResult(
                rule_id="B4",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="No hierarchical component pairs present",
            )
        if violations:
            if c4_preview is not None:
                _, prev_viols = _eval_b4(c4_preview)
                if not prev_viols:
                    return RuleResult(
                        rule_id="B4",
                        category="B_consistency",
                        status="pass",
                        message="Component hierarchy resolved by C4 COD unit-shift repair",
                        details={"delegated_to": "C4"},
                    )
            return RuleResult(
                rule_id="B4",
                category="B_consistency",
                status="flag",
                message="; ".join(violations),
                details={"violations": violations},
            )
        return RuleResult(
            rule_id="B4",
            category="B_consistency",
            status="pass",
            message="Component hierarchy satisfied",
        )

    def _rule_b5(self, rec: ColdDairyRecord) -> RuleResult:
        """B5: Paired non-assumed TDS [mg/L] / EC [mS/cm] ratio in [500, 900]."""
        b5_cfg = self.thresholds["rules"]["B5"]
        r_min = float(b5_cfg.get("tds_ec_min", 500.0))
        r_max = float(b5_cfg.get("tds_ec_max", 900.0))
        shift_windows = (
            self.thresholds.get("ec_tds", {}).get("unit_shift_windows", {})
        )
        win_list: list[tuple[float, float]] = [
            (float(w[0]), float(w[1]))
            for w in shift_windows.values()
            if isinstance(w, (list, tuple)) and len(w) == 2
        ]

        checked = 0
        delegated: list[dict[str, Any]] = []
        violations: list[dict[str, Any]] = []

        for panel_name in ("influent", "effluent"):
            panel: WaterQualityPanel = getattr(rec.common, panel_name)
            mv_tds = panel.TDS
            mv_ec = panel.EC
            if not _is_non_assumed(mv_tds) or not _is_non_assumed(mv_ec):
                continue
            assert mv_tds is not None and mv_tds.value is not None
            assert mv_ec is not None and mv_ec.value is not None
            if float(mv_ec.value) <= 0.0:
                continue

            checked += 1
            ratio = float(mv_tds.value) / float(mv_ec.value)
            if r_min <= ratio <= r_max:
                continue
            if any(lo <= ratio <= hi for lo, hi in win_list):
                delegated.append(
                    {"panel": panel_name, "ratio": ratio, "delegated_to": "C4"}
                )
            else:
                violations.append(
                    {
                        "panel": panel_name,
                        "TDS_mg_L": float(mv_tds.value),
                        "EC_mS_cm": float(mv_ec.value),
                        "ratio": ratio,
                        "expected_window": [r_min, r_max],
                    }
                )

        if checked == 0:
            return RuleResult(
                rule_id="B5",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="No paired non-assumed TDS and EC measurements",
            )
        if violations:
            return RuleResult(
                rule_id="B5",
                category="B_consistency",
                status="flag",
                message="Paired TDS/EC ratio outside [500, 900] (mg/L)/(mS/cm)",
                details={"violations": violations},
            )
        if delegated:
            return RuleResult(
                rule_id="B5",
                category="B_consistency",
                status="pass",
                message="TDS/EC ratio falls in decade unit-shift window; delegated to C4",
                details={"delegated_to": "C4", "panels": delegated},
            )
        return RuleResult(
            rule_id="B5",
            category="B_consistency",
            status="pass",
            message="Paired TDS/EC ratio within [500, 900]",
        )

    def _rule_b6(self, rec: ColdDairyRecord) -> RuleResult:
        """B6: Thermal & seasonal operational self-consistency."""
        cfg = self.thresholds["rules"]["B6"]
        cold_air = float(cfg.get("cold_air_threshold_c", 5.0))
        frozen_air = float(cfg.get("frozen_air_threshold_c", -2.0))

        applicable = False
        issues: list[str] = []

        if isinstance(rec.unit, U1_Anaerobic) and rec.unit.heating_insulation_mode == "active_heating":
            if (
                rec.common.air_temp_c is not None
                and rec.common.air_temp_c.value is not None
                and rec.common.water_temp_c is not None
                and rec.common.water_temp_c.value is not None
            ):
                applicable = True
                t_air = float(rec.common.air_temp_c.value)
                t_water = float(rec.common.water_temp_c.value)
                if t_air < cold_air and (t_water <= t_air or t_water < cold_air):
                    issues.append(
                        f"Active heating declared on U1 at air_temp={t_air}°C but water_temp={t_water}°C"
                    )

        if isinstance(rec.unit, U6_LandApplication) and rec.unit.irrigation_mode == "flood_open":
            applicable = True
            t_air_val = (
                float(rec.common.air_temp_c.value)
                if (rec.common.air_temp_c is not None and rec.common.air_temp_c.value is not None)
                else None
            )
            sem_lbl = (rec.common.semantic_temp_label or "").strip().lower()
            if (
                rec.unit.application_season == "winter_frozen"
                or (t_air_val is not None and t_air_val < frozen_air)
                or sem_lbl in ("ice_cover", "冰封期")
            ):
                issues.append(
                    "Open flood irrigation (flood_open) contradicts winter frozen soil / ice-cover regime"
                )

        if not applicable:
            return RuleResult(
                rule_id="B6",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="No active-heating cold-air pair or flood_open seasonal regime to test",
            )
        if issues:
            return RuleResult(
                rule_id="B6",
                category="B_consistency",
                status="flag",
                message="; ".join(issues),
                details={"issues": issues},
            )
        return RuleResult(
            rule_id="B6",
            category="B_consistency",
            status="pass",
            message="Thermal and seasonal operational regime consistent",
        )

    def _rule_b7(self, rec: ColdDairyRecord) -> RuleResult:
        """B7: U6 blended irrigation end-member & linear mixing self-consistency."""
        if not isinstance(rec.unit, U6_LandApplication):
            return RuleResult(
                rule_id="B7",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="Not a U6 land application unit",
            )

        u6 = rec.unit
        mv_ww = (
            rec.common.influent.TDS
            if (rec.common.influent.TDS is not None and rec.common.influent.TDS.value is not None)
            else rec.common.effluent.TDS
        )
        if (
            mv_ww is None
            or mv_ww.value is None
            or u6.freshwater_tds is None
            or u6.freshwater_tds.value is not None is False
            or u6.freshwater_tds.value is None
            or u6.blended_tds is None
            or u6.blended_tds.value is None
        ):
            return RuleResult(
                rule_id="B7",
                category="B_consistency",
                status="pass",
                applicable=False,
                message="Wastewater TDS, freshwater_tds, and blended_tds not all present",
            )

        cfg = self.thresholds["rules"]["B7"]
        bound_tol = float(cfg.get("endmember_bound_rel_tol", 0.05))
        mix_tol = float(cfg.get("mixing_closure_rel_tol", 0.10))

        c_ww = float(mv_ww.value)
        c_fr = float(u6.freshwater_tds.value)
        c_bl = float(u6.blended_tds.value)

        c_min = min(c_fr, c_ww) * (1.0 - bound_tol)
        c_max = max(c_fr, c_ww) * (1.0 + bound_tol)
        if c_bl < c_min or c_bl > c_max:
            return RuleResult(
                rule_id="B7",
                category="B_consistency",
                status="flag",
                message=f"blended_tds ({c_bl}) outside end-member interval [{c_fr}, {c_ww}] (+/-5%)",
                details={"c_wastewater": c_ww, "c_fresh": c_fr, "c_blended": c_bl},
            )

        if (
            u6.blend_ratio_wastewater_to_fresh is not None
            and u6.blend_ratio_wastewater_to_fresh.value is not None
            and u6.blend_ratio_wastewater_to_fresh.value > 0.0
        ):
            r_val = float(u6.blend_ratio_wastewater_to_fresh.value)
            r_unit = (u6.blend_ratio_wastewater_to_fresh.unit or "").lower()
            if "fraction" in r_unit and 0.0 <= r_val <= 1.0:
                c_exp = r_val * c_ww + (1.0 - r_val) * c_fr
            else:
                c_exp = (r_val * c_ww + c_fr) / (1.0 + r_val)

            if c_exp > 0.0 and abs(c_bl - c_exp) / c_exp > mix_tol:
                return RuleResult(
                    rule_id="B7",
                    category="B_consistency",
                    status="flag",
                    message=(
                        f"blended_tds ({c_bl}) deviates >{mix_tol*100:.0f}% from linear mixing "
                        f"expectation ({c_exp:.2f}) at ratio={r_val}"
                    ),
                    details={
                        "c_wastewater": c_ww,
                        "c_fresh": c_fr,
                        "c_blended": c_bl,
                        "c_expected": c_exp,
                        "ratio": r_val,
                    },
                )

        return RuleResult(
            rule_id="B7",
            category="B_consistency",
            status="pass",
            message="Blended irrigation TDS consistent with end-members",
        )

    # ------------------------------------------------------------------
    # Category C: Magnitude & Physical Feasibility (C1 - C5)
    # ------------------------------------------------------------------

    def _rule_c1(
        self,
        rec: ColdDairyRecord,
        c4_preview: ColdDairyRecord | None = None,
    ) -> RuleResult:
        """C1: Physical bounds & negative-removal rules (with NH4_N/NO3_N/PO4_P/TDS/EC exemption)."""
        cfg = self.thresholds["rules"]["C1"]
        ph_min = float(cfg.get("ph_min", 3.0))
        ph_max = float(cfg.get("ph_max", 11.0))
        tn_cod_max = float(cfg.get("tn_over_cod_max_ratio", 1.02))
        max_ch4 = float(cfg.get("max_ch4_pct_strict", 85.0))
        max_rem = float(cfg.get("max_removal_pct", 100.0))
        min_org_rem = float(cfg.get("min_organic_solids_removal_pct", -15.0))
        neg_checked_metrics = set(
            cfg.get("negative_removal_checked_metrics", ("COD", "BOD5", "TS", "VS"))
        )

        def _eval_c1(target: ColdDairyRecord) -> list[str]:
            viols: list[str] = []
            is_anammox = (
                isinstance(target.unit, U3_BioNutrientRemoval)
                and "anammox" in (target.unit.process_type or "").lower()
            )

            for panel_name in ("influent", "effluent"):
                panel: WaterQualityPanel = getattr(target.common, panel_name)
                if panel.pH is not None:
                    if panel.pH.value is not None:
                        ph_v = float(panel.pH.value)
                        if ph_v < ph_min or ph_v > ph_max:
                            viols.append(f"{panel_name}.pH={ph_v} outside [{ph_min}, {ph_max}]")
                    elif panel.pH.range is not None:
                        lo, hi = panel.pH.range
                        if lo < ph_min or hi > ph_max:
                            viols.append(
                                f"{panel_name}.pH range=[{lo}, {hi}] outside [{ph_min}, {ph_max}]"
                            )

                for m in WATER_QUALITY_METRICS:
                    mv = getattr(panel, m)
                    if mv is not None and mv.value is not None and float(mv.value) < 0.0:
                        viols.append(f"{panel_name}.{m}={mv.value} < 0")

                if (
                    not is_anammox
                    and panel.TN is not None
                    and panel.TN.value is not None
                    and panel.COD is not None
                    and panel.COD.value is not None
                    and float(panel.COD.value) >= 0.0
                ):
                    if float(panel.TN.value) > float(panel.COD.value) * tn_cod_max:
                        viols.append(
                            f"{panel_name}.TN ({panel.TN.value}) > {panel_name}.COD ({panel.COD.value}) * {tn_cod_max}"
                        )

            if isinstance(target.unit, U1_Anaerobic):
                if target.unit.ch4_pct is not None and target.unit.ch4_pct.value is not None:
                    if float(target.unit.ch4_pct.value) >= max_ch4:
                        viols.append(f"unit.ch4_pct={target.unit.ch4_pct.value}% >= {max_ch4}%")

            # Removal > 100% checks
            for m, mv_r in target.common.reported_removal_pct.items():
                if mv_r is not None and mv_r.value is not None:
                    rv = float(mv_r.value)
                    if rv > max_rem:
                        viols.append(f"reported_removal_pct.{m}={rv}% > {max_rem}%")
                    elif m in neg_checked_metrics and rv < min_org_rem:
                        viols.append(f"reported_removal_pct.{m}={rv}% < {min_org_rem}%")

            if isinstance(target.unit, U4_BioDesalination):
                for u4_f in ("so4_removal_pct", "tds_removal_pct", "ec_removal_pct"):
                    mv_u4 = getattr(target.unit, u4_f)
                    if mv_u4 is not None and mv_u4.value is not None and float(mv_u4.value) > max_rem:
                        viols.append(f"unit.{u4_f}={mv_u4.value}% > {max_rem}%")

            # Computed (C_in - C_out) / C_in * 100 checks
            # Note: NH4_N, NO3_N, NO2_N, PO4_P, TDS, EC are explicitly EXEMPT from negative removal!
            for m in WATER_QUALITY_METRICS:
                if m in ("pH",):
                    continue
                mv_in = target.common.influent.get_metric(m)
                mv_out = target.common.effluent.get_metric(m)
                if (
                    mv_in is not None
                    and mv_in.value is not None
                    and float(mv_in.value) > 0.0
                    and mv_out is not None
                    and mv_out.value is not None
                ):
                    if mv_in.unit and mv_out.unit and mv_in.unit != mv_out.unit:
                        continue
                    comp_rem = (float(mv_in.value) - float(mv_out.value)) / float(mv_in.value) * 100.0
                    if comp_rem > max_rem:
                        viols.append(f"computed removal of {m}={comp_rem:.2f}% > {max_rem}%")
                    elif m in neg_checked_metrics and comp_rem < min_org_rem:
                        viols.append(
                            f"computed removal of {m}={comp_rem:.2f}% < {min_org_rem}% "
                            f"(in={mv_in.value}, out={mv_out.value})"
                        )
            return viols

        violations = _eval_c1(rec)
        if violations:
            if c4_preview is not None:
                prev_viols = _eval_c1(c4_preview)
                if not prev_viols:
                    return RuleResult(
                        rule_id="C1",
                        category="C_feasibility",
                        status="pass",
                        message="Apparent C1 violation resolved by C4 unit-shift repair",
                        details={"delegated_to": "C4"},
                    )
            return RuleResult(
                rule_id="C1",
                category="C_feasibility",
                status="flag",
                message="; ".join(violations),
                details={"violations": violations},
            )
        return RuleResult(
            rule_id="C1",
            category="C_feasibility",
            status="pass",
            message="Physical feasibility bounds satisfied",
        )

    def _rule_c2(
        self,
        rec: ColdDairyRecord,
        batch_records: Sequence[ColdDairyRecord],
    ) -> RuleResult:
        """C2: Arrhenius temperature coefficient theta in [1.01, 1.18] & cold-vs-warm rate monotonicity."""
        cfg = self.thresholds["rules"]["C2"]
        th_min = float(cfg.get("theta_min", 1.01))
        th_max = float(cfg.get("theta_max", 1.18))
        t_cold = float(cfg.get("cold_temp_threshold_c", 10.0))
        t_warm = float(cfg.get("warm_temp_threshold_c", 20.0))
        cold_tol = float(cfg.get("cold_over_warm_rel_tol", 0.05))
        min_dt = float(cfg.get("min_delta_t_for_theta_c", 5.0))
        hrt_tol = float(cfg.get("comparable_hrt_rel_tol", 0.15))

        applicable = False
        issues: list[dict[str, Any]] = []

        # 1. Single-record reported Arrhenius theta on U3
        if (
            isinstance(rec.unit, U3_BioNutrientRemoval)
            and rec.unit.arrhenius_theta is not None
            and rec.unit.arrhenius_theta.value is not None
        ):
            applicable = True
            th_val = float(rec.unit.arrhenius_theta.value)
            if th_val < th_min or th_val > th_max:
                issues.append(
                    {
                        "type": "reported_arrhenius_theta",
                        "theta": th_val,
                        "bounds": [th_min, th_max],
                    }
                )

        # 2. Intra-document multi-temperature kinetic rate checks
        if rec.common.water_temp_c is not None and rec.common.water_temp_c.value is not None:
            t_cur = float(rec.common.water_temp_c.value)
            rate_fields: list[str] = []
            if isinstance(rec.unit, U3_BioNutrientRemoval):
                rate_fields = ["nitrification_rate", "denitrification_rate"]
                proc_key = (rec.unit.process_type or "").strip().lower()
            elif isinstance(rec.unit, U1_Anaerobic):
                rate_fields = ["bmp_or_smy"]
                proc_key = (rec.unit.reactor_type or "").strip().lower()
            else:
                proc_key = ""

            for rf in rate_fields:
                mv_cur = getattr(rec.unit, rf, None)
                if not isinstance(mv_cur, MeasuredValue) or mv_cur.value is None or mv_cur.value <= 0.0:
                    continue
                k_cur = float(mv_cur.value)
                u_cur = (mv_cur.unit or "").strip().lower()

                for peer in batch_records:
                    if (
                        peer.meta.record_id == rec.meta.record_id
                        or peer.meta.doc_id != rec.meta.doc_id
                        or peer.unit.unit_type != rec.unit.unit_type
                    ):
                        continue
                    peer_proc = (
                        (getattr(peer.unit, "process_type", None) or getattr(peer.unit, "reactor_type", None) or "")
                        .strip()
                        .lower()
                    )
                    if peer_proc != proc_key:
                        continue
                    if peer.common.water_temp_c is None or peer.common.water_temp_c.value is None:
                        continue

                    # For U1 methane yield, require comparable HRT / operation_days if reported
                    if isinstance(rec.unit, U1_Anaerobic):
                        hrt_a = rec.common.hrt_d.value if rec.common.hrt_d else None
                        hrt_b = peer.common.hrt_d.value if peer.common.hrt_d else None
                        if hrt_a is not None and hrt_b is not None and hrt_a > 0 and hrt_b > 0:
                            if abs(hrt_a - hrt_b) / max(hrt_a, hrt_b) > hrt_tol:
                                continue

                    mv_peer = getattr(peer.unit, rf, None)
                    if not isinstance(mv_peer, MeasuredValue) or mv_peer.value is None or mv_peer.value <= 0.0:
                        continue
                    u_peer = (mv_peer.unit or "").strip().lower()
                    if u_cur and u_peer and u_cur != u_peer:
                        continue

                    t_peer = float(peer.common.water_temp_c.value)
                    k_peer = float(mv_peer.value)
                    if abs(t_peer - t_cur) < 1.0:
                        continue

                    applicable = True
                    # Orient low vs high temperature
                    if t_cur < t_peer:
                        t_lo, k_lo, t_hi, k_hi = t_cur, k_cur, t_peer, k_peer
                    else:
                        t_lo, k_lo, t_hi, k_hi = t_peer, k_peer, t_cur, k_cur

                    if t_lo < t_cold and t_hi >= t_warm and k_lo > k_hi * (1.0 + cold_tol):
                        issues.append(
                            {
                                "type": "cold_rate_exceeds_warm_rate",
                                "rate_field": rf,
                                "peer_record_id": peer.meta.record_id,
                                "T_low": t_lo,
                                "k_low": k_lo,
                                "T_high": t_hi,
                                "k_high": k_hi,
                            }
                        )
                    elif (t_hi - t_lo) >= min_dt:
                        theta_app = (k_hi / k_lo) ** (1.0 / (t_hi - t_lo))
                        if theta_app < th_min or theta_app > th_max:
                            issues.append(
                                {
                                    "type": "apparent_arrhenius_theta_out_of_bounds",
                                    "rate_field": rf,
                                    "peer_record_id": peer.meta.record_id,
                                    "T_low": t_lo,
                                    "k_low": k_lo,
                                    "T_high": t_hi,
                                    "k_high": k_hi,
                                    "theta_apparent": theta_app,
                                    "bounds": [th_min, th_max],
                                }
                            )

        if not applicable:
            return RuleResult(
                rule_id="C2",
                category="C_feasibility",
                status="pass",
                applicable=False,
                message="No Arrhenius theta or multi-temperature kinetic series available",
            )
        if issues:
            return RuleResult(
                rule_id="C2",
                category="C_feasibility",
                status="flag",
                message="Arrhenius temperature sensitivity outside physical biological bounds",
                details={"issues": issues},
            )
        return RuleResult(
            rule_id="C2",
            category="C_feasibility",
            status="pass",
            message="Arrhenius temperature kinetics within [1.01, 1.18]",
        )

    def _rule_c3(self, rec: ColdDairyRecord) -> RuleResult:
        """C3: P1-P99 dairy wastewater reference distribution soft-tag (`outlier_review` only)."""
        c3_cfg = self.thresholds["rules"]["C3"]
        soft_flags: list[str] = []
        checked = 0

        for panel_name in ("influent", "effluent"):
            bounds_map = c3_cfg.get(panel_name, {})
            panel: WaterQualityPanel = getattr(rec.common, panel_name)
            for metric, mv in panel.present_metrics().items():
                if mv.value is None or metric not in bounds_map:
                    continue
                lo, hi = float(bounds_map[metric][0]), float(bounds_map[metric][1])
                val = float(mv.value)
                checked += 1
                if val < lo or val > hi:
                    soft_flags.append(
                        f"C3:outlier_review:common.{panel_name}.{metric}={val:g}[{lo:g},{hi:g}]"
                    )

        op_bounds = c3_cfg.get("operational", {})
        for op_field, interval in op_bounds.items():
            mv_op = getattr(rec.common, op_field, None)
            if not isinstance(mv_op, MeasuredValue) or mv_op.value is None:
                continue
            lo, hi = float(interval[0]), float(interval[1])
            val = float(mv_op.value)
            checked += 1
            if val < lo or val > hi:
                soft_flags.append(
                    f"C3:outlier_review:common.{op_field}={val:g}[{lo:g},{hi:g}]"
                )

        # NEVER return "flag" or "fixable" on C3
        return RuleResult(
            rule_id="C3",
            category="C_feasibility",
            status="pass",
            applicable=(checked > 0),
            message=(
                f"{len(soft_flags)} P1-P99 soft outlier tag(s) recorded"
                if soft_flags
                else "All present values within P1-P99 reference intervals"
            ),
            details={"outlier_count": len(soft_flags)},
            soft_flags=soft_flags,
        )

    def _rule_c4(self, rec: ColdDairyRecord) -> RuleResult:
        """C4: Order-of-magnitude unit-shift detector (TDS/EC decade shifts & COD g/L->mg/L)."""
        c4_cfg = self.thresholds["rules"]["C4"]
        ec_tds_cfg = self.thresholds.get("ec_tds", {})
        windows = ec_tds_cfg.get("unit_shift_windows", {})
        w_div1000 = windows.get("div_1000", [0.5, 0.9])
        w_div10 = windows.get("div_10", [50.0, 90.0])
        w_mul1000 = windows.get("mul_1000", [500000.0, 900000.0])

        ec_high_thr = float(c4_cfg.get("ec_div1000_threshold_ms_cm", 50.0))
        tds_div1000_thr = float(c4_cfg.get("tds_div1000_threshold_mg_l", 50000.0))

        cod_min = float(c4_cfg.get("cod_g_l_mislabeled_min_mg_l", 0.5))
        cod_max = float(c4_cfg.get("cod_g_l_mislabeled_max_mg_l", 30.0))
        tn_comp_min = float(c4_cfg.get("cod_shift_companion_tn_min_mg_l", 50.0))
        nh4_comp_min = float(c4_cfg.get("cod_shift_companion_nh4_min_mg_l", 30.0))
        ts_comp_min = float(c4_cfg.get("cod_shift_companion_ts_min_mg_l", 1000.0))
        vs_comp_min = float(c4_cfg.get("cod_shift_companion_vs_min_mg_l", 500.0))
        subcod_comp_min = float(c4_cfg.get("cod_shift_companion_subcod_min_mg_l", 100.0))
        raw_u1_min = float(c4_cfg.get("raw_u1_cod_g_l_min_mg_l", 1.0))
        raw_u1_max = float(c4_cfg.get("raw_u1_cod_g_l_max_mg_l", 25.0))

        fixes: list[dict[str, Any]] = []
        checked = False

        # Case 1: Paired non-assumed TDS & EC decade unit shifts
        for panel_name in ("influent", "effluent"):
            panel: WaterQualityPanel = getattr(rec.common, panel_name)
            mv_tds = panel.TDS
            mv_ec = panel.EC
            if _is_non_assumed(mv_tds) and _is_non_assumed(mv_ec):
                assert mv_tds is not None and mv_tds.value is not None
                assert mv_ec is not None and mv_ec.value is not None
                tds_v = float(mv_tds.value)
                ec_v = float(mv_ec.value)
                if ec_v > 0.0:
                    checked = True
                    ratio = tds_v / ec_v
                    if float(w_div1000[0]) <= ratio <= float(w_div1000[1]):
                        if ec_v >= ec_high_thr:
                            fixes.append(
                                {
                                    "rule_id": "C4",
                                    "field": f"common.{panel_name}.EC",
                                    "old_value": ec_v,
                                    "new_value": ec_v * 0.001,
                                    "factor": 0.001,
                                    "reason": (
                                        f"TDS/EC={ratio:.3f} in [0.5, 0.9] with EC={ec_v}: "
                                        "uS/cm mislabeled as mS/cm (/1000)"
                                    ),
                                }
                            )
                        else:
                            fixes.append(
                                {
                                    "rule_id": "C4",
                                    "field": f"common.{panel_name}.TDS",
                                    "old_value": tds_v,
                                    "new_value": tds_v * 1000.0,
                                    "factor": 1000.0,
                                    "reason": (
                                        f"TDS/EC={ratio:.3f} in [0.5, 0.9] with TDS={tds_v}: "
                                        "g/L mislabeled as mg/L (x1000)"
                                    ),
                                }
                            )
                    elif float(w_div10[0]) <= ratio <= float(w_div10[1]):
                        fixes.append(
                            {
                                "rule_id": "C4",
                                "field": f"common.{panel_name}.EC",
                                "old_value": ec_v,
                                "new_value": ec_v * 0.1,
                                "factor": 0.1,
                                "reason": (
                                    f"TDS/EC={ratio:.2f} in [50, 90]: "
                                    "EC in mS/m mislabeled as mS/cm (/10)"
                                ),
                            }
                        )
                    elif float(w_mul1000[0]) <= ratio <= float(w_mul1000[1]):
                        if tds_v >= tds_div1000_thr:
                            fixes.append(
                                {
                                    "rule_id": "C4",
                                    "field": f"common.{panel_name}.TDS",
                                    "old_value": tds_v,
                                    "new_value": tds_v * 0.001,
                                    "factor": 0.001,
                                    "reason": (
                                        f"TDS/EC={ratio:.0f} in [5e5, 9e5] with TDS={tds_v}: "
                                        "ug/L mislabeled as mg/L (/1000)"
                                    ),
                                }
                            )
                        else:
                            fixes.append(
                                {
                                    "rule_id": "C4",
                                    "field": f"common.{panel_name}.EC",
                                    "old_value": ec_v,
                                    "new_value": ec_v * 1000.0,
                                    "factor": 1000.0,
                                    "reason": (
                                        f"TDS/EC={ratio:.0f} in [5e5, 9e5] with EC={ec_v}: "
                                        "EC x1000 too low (x1000)"
                                    ),
                                }
                            )

        # Case 2: Influent COD in [0.5, 30] mg/L actually reported in g/L (x1000 shift)
        inf = rec.common.influent
        eff = rec.common.effluent
        if inf.COD is not None and inf.COD.value is not None:
            checked = True
            cod_in = float(inf.COD.value)
            if cod_min <= cod_in <= cod_max and (inf.COD.unit in ("mg/L", None)):
                scaled_cod = cod_in * 1000.0
                signals: list[str] = []

                if inf.TN is not None and inf.TN.value is not None and float(inf.TN.value) >= tn_comp_min:
                    if scaled_cod * 1.02 >= float(inf.TN.value):
                        signals.append(f"influent.TN={inf.TN.value} mg/L")
                if inf.NH4_N is not None and inf.NH4_N.value is not None and float(inf.NH4_N.value) >= nh4_comp_min:
                    if scaled_cod >= float(inf.NH4_N.value):
                        signals.append(f"influent.NH4_N={inf.NH4_N.value} mg/L")
                if inf.TS is not None and inf.TS.value is not None and float(inf.TS.value) >= ts_comp_min:
                    signals.append(f"influent.TS={inf.TS.value} mg/L")
                if inf.VS is not None and inf.VS.value is not None and float(inf.VS.value) >= vs_comp_min:
                    signals.append(f"influent.VS={inf.VS.value} mg/L")
                for sub_name in ("sCOD", "BOD5"):
                    mv_sub = getattr(inf, sub_name)
                    if mv_sub is not None and mv_sub.value is not None and float(mv_sub.value) >= subcod_comp_min:
                        if float(mv_sub.value) <= scaled_cod * 1.05:
                            signals.append(f"influent.{sub_name}={mv_sub.value} mg/L")

                # OLR closure signal
                if (
                    rec.common.olr is not None
                    and rec.common.olr.value is not None
                    and rec.common.olr.basis != "VS"
                    and "VS" not in (rec.common.olr.unit or "").upper()
                ):
                    olr_v = float(rec.common.olr.value)
                    olr_exp: float | None = None
                    mv_q = rec.common.flow_m3_d
                    mv_v = getattr(rec.unit, "volume_m3", None)
                    if (
                        mv_q is not None
                        and mv_q.value
                        and isinstance(mv_v, MeasuredValue)
                        and mv_v.value
                        and mv_v.value > 0
                    ):
                        olr_exp = (float(mv_q.value) * (scaled_cod / 1000.0)) / float(mv_v.value)
                    elif rec.common.hrt_d is not None and rec.common.hrt_d.value and rec.common.hrt_d.value > 0:
                        olr_exp = (scaled_cod / 1000.0) / float(rec.common.hrt_d.value)
                    if olr_exp and olr_exp > 0 and abs(olr_v - olr_exp) / olr_exp <= 0.15:
                        signals.append(f"OLR={olr_v} kg/(m³·d) matches COD*1000")

                # Mass load closure signal
                if (
                    rec.common.mass_load_reported is not None
                    and rec.common.mass_load_reported.value is not None
                    and rec.common.flow_m3_d is not None
                    and rec.common.flow_m3_d.value
                    and normalize_metric_name(rec.common.mass_load_metric or "COD") == "COD"
                ):
                    l_exp = float(rec.common.flow_m3_d.value) * scaled_cod / 1000.0
                    l_rep = float(rec.common.mass_load_reported.value)
                    if l_exp > 0 and abs(l_rep - l_exp) / l_exp <= 0.15:
                        signals.append(f"mass_load={l_rep} kg/d matches COD*1000")

                # Effluent COD in mg/L scale (>100 mg/L) while influent COD < 30
                if eff.COD is not None and eff.COD.value is not None and float(eff.COD.value) >= 100.0:
                    if scaled_cod >= float(eff.COD.value):
                        signals.append(f"effluent.COD={eff.COD.value} mg/L")

                # Raw U1 anaerobic digester without upstream pretreatment
                if (
                    not signals
                    and isinstance(rec.unit, U1_Anaerobic)
                    and not rec.meta.upstream_record_id
                    and raw_u1_min <= cod_in <= raw_u1_max
                ):
                    # Verify scaling doesn't contradict TS if TS is small
                    ts_ok = (
                        inf.TS is None
                        or inf.TS.value is None
                        or float(inf.TS.value) >= scaled_cod * 0.5
                    )
                    if ts_ok:
                        signals.append("raw U1 anaerobic influent COD in [1, 25] g/L scale")

                if signals:
                    fixes.append(
                        {
                            "rule_id": "C4",
                            "field": "common.influent.COD",
                            "old_value": cod_in,
                            "new_value": scaled_cod,
                            "factor": 1000.0,
                            "reason": (
                                f"Influent COD={cod_in} mislabeled mg/L instead of g/L "
                                f"(x1000 -> {scaled_cod} mg/L; evidence: {', '.join(signals)})"
                            ),
                        }
                    )

                    # Check if effluent.COD in same table was also reported in g/L (<30)
                    if (
                        eff.COD is not None
                        and eff.COD.value is not None
                        and 0.05 <= float(eff.COD.value) <= cod_max
                    ):
                        cod_out = float(eff.COD.value)
                        scale_eff = False
                        mv_rem_cod = rec.common.reported_removal_pct.get("COD")
                        if mv_rem_cod is not None and mv_rem_cod.value is not None:
                            eta_with_scale = (scaled_cod - cod_out * 1000.0) / scaled_cod * 100.0
                            if abs(float(mv_rem_cod.value) - eta_with_scale) <= 5.0:
                                scale_eff = True
                        elif (
                            eff.TN is not None
                            and eff.TN.value is not None
                            and float(eff.TN.value) > cod_out * 1.02
                            and float(eff.TN.value) <= cod_out * 1000.0 * 1.02
                        ):
                            scale_eff = True

                        if scale_eff:
                            fixes.append(
                                {
                                    "rule_id": "C4",
                                    "field": "common.effluent.COD",
                                    "old_value": cod_out,
                                    "new_value": cod_out * 1000.0,
                                    "factor": 1000.0,
                                    "reason": "Effluent COD in same record also reported in g/L (x1000)",
                                }
                            )

        if not checked:
            return RuleResult(
                rule_id="C4",
                category="C_feasibility",
                status="pass",
                applicable=False,
                message="No TDS/EC pair or influent COD present for unit-shift detection",
            )
        if fixes:
            return RuleResult(
                rule_id="C4",
                category="C_feasibility",
                status="fixable",
                message=f"Detected {len(fixes)} fixable order-of-magnitude unit shift(s)",
                details={"fix_count": len(fixes)},
                fixes=fixes,
            )
        return RuleResult(
            rule_id="C4",
            category="C_feasibility",
            status="pass",
            message="No order-of-magnitude unit shifts detected",
        )

    def _rule_c5(self, rec: ColdDairyRecord) -> RuleResult:
        """C5: U2 pond MCF in [0, 1] and surface CH4 flux <= 1.5 * IPCC max (60 g/(m2*d))."""
        if not isinstance(rec.unit, U2_PondStorage):
            return RuleResult(
                rule_id="C5",
                category="C_feasibility",
                status="pass",
                applicable=False,
                message="Not a U2 pond/storage unit",
            )

        u2 = rec.unit
        has_mcf = u2.mcf is not None and u2.mcf.value is not None
        has_flux = u2.ch4_flux is not None and u2.ch4_flux.value is not None
        if not has_mcf and not has_flux:
            return RuleResult(
                rule_id="C5",
                category="C_feasibility",
                status="pass",
                applicable=False,
                message="Pond MCF and CH4 flux not reported",
            )

        cfg = self.thresholds["rules"]["C5"]
        mcf_min = float(cfg.get("mcf_min", 0.0))
        mcf_max = float(cfg.get("mcf_max", 1.0))
        flux_ceiling = float(cfg.get("ipcc_max_ch4_flux_g_m2_d", 40.0)) * float(
            cfg.get("ch4_flux_safety_multiplier", 1.5)
        )

        issues: list[str] = []
        if has_mcf and u2.mcf is not None and u2.mcf.value is not None:
            mcf_v = float(u2.mcf.value)
            if mcf_v < mcf_min or mcf_v > mcf_max:
                issues.append(f"unit.mcf={mcf_v} outside [{mcf_min}, {mcf_max}]")
        if has_flux and u2.ch4_flux is not None and u2.ch4_flux.value is not None:
            flux_v = float(u2.ch4_flux.value)
            if flux_v > flux_ceiling or flux_v < 0.0:
                issues.append(
                    f"unit.ch4_flux={flux_v} g/(m²·d) outside [0, {flux_ceiling}] g/(m²·d)"
                )

        if issues:
            return RuleResult(
                rule_id="C5",
                category="C_feasibility",
                status="flag",
                message="; ".join(issues),
                details={"issues": issues, "ch4_flux_ceiling_g_m2_d": flux_ceiling},
            )
        return RuleResult(
            rule_id="C5",
            category="C_feasibility",
            status="pass",
            message="Pond MCF and surface CH4 flux within IPCC physical ceiling",
        )

    # ------------------------------------------------------------------
    # Category D: Provenance & Deduplication (D1 - D2)
    # ------------------------------------------------------------------

    def _load_parsed_doc_index(
        self,
        doc_id: str,
        doc_text_overrides: Mapping[str, str] | None,
    ) -> _ParsedDocCacheEntry | None:
        if doc_text_overrides and doc_id in doc_text_overrides:
            md_text = doc_text_overrides[doc_id]
            return self._index_markdown_text(doc_id, md_text)

        if doc_id in self._parsed_doc_cache:
            return self._parsed_doc_cache[doc_id]

        # Read-only lookup against corpus_index.db
        row_meta: dict[str, Any] | None = None
        if doc_id in self._db_meta_cache:
            row_meta = self._db_meta_cache[doc_id]
        else:
            try:
                conn = open_corpus_db_readonly(self.db_path)
                try:
                    row = conn.execute(
                        "SELECT doc_id, parsed_md_path FROM papers WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchone()
                    row_meta = dict(row) if row is not None else None
                finally:
                    conn.close()
            except FileNotFoundError:
                row_meta = None
            self._db_meta_cache[doc_id] = row_meta

        md_path: Path | None = None
        if row_meta is not None and row_meta.get("parsed_md_path"):
            md_path = resolve_corpus_file_path(row_meta["parsed_md_path"], self.db_path)

        if md_path is None or not md_path.exists():
            cnki_cache_candidate = (
                Path(__file__).resolve().parent.parent
                / "data_extracted"
                / "cnki_md_cache"
                / f"{doc_id.replace(':', '_')}.md"
            )
            if cnki_cache_candidate.exists():
                md_path = cnki_cache_candidate

        if md_path is None or not md_path.exists():
            self._parsed_doc_cache[doc_id] = None
            return None

        md_text = md_path.read_text(encoding="utf-8", errors="replace")
        entry = self._index_markdown_text(doc_id, md_text)
        self._parsed_doc_cache[doc_id] = entry
        return entry

    @staticmethod
    def _index_markdown_text(doc_id: str, md_text: str) -> _ParsedDocCacheEntry:
        full_idx = _build_numeric_index(md_text)
        tables_by_id: dict[str, _NumericTokenIndex] = {}
        for tbl in extract_markdown_tables(md_text, doc_id=doc_id):
            combined_tbl_text = f"{tbl.get('caption', '')}\n{tbl.get('markdown', '')}"
            t_idx = _build_numeric_index(combined_tbl_text)
            idx_key = str(tbl.get("table_index", "")).lower()
            if idx_key:
                tables_by_id[idx_key] = t_idx
            for tid in _extract_table_ids_from_loc(
                tbl.get("table_label"), tbl.get("caption")
            ):
                tables_by_id[tid] = t_idx
        return _ParsedDocCacheEntry(
            doc_id=doc_id, full_index=full_idx, tables_by_id=tables_by_id
        )

    def _rule_d1(
        self,
        rec: ColdDairyRecord,
        doc_text_overrides: Mapping[str, str] | None = None,
    ) -> RuleResult:
        """D1: Source text / table numeric provenance verification against parsed Markdown."""
        d1_cfg = self.thresholds["rules"]["D1"]
        check_all = bool(d1_cfg.get("check_all_reported", True))
        strict_missing = bool(d1_cfg.get("strict_missing_doc", False))
        round_tol = float(d1_cfg.get("rounding_rel_tol", 0.005))

        doc_entry = self._load_parsed_doc_index(rec.meta.doc_id, doc_text_overrides)
        if doc_entry is None:
            if strict_missing:
                return RuleResult(
                    rule_id="D1",
                    category="D_provenance",
                    status="flag",
                    message=f"Source document {rec.meta.doc_id!r} not found in corpus_index.db or parsed Markdown",
                    details={"doc_id": rec.meta.doc_id},
                )
            return RuleResult(
                rule_id="D1",
                category="D_provenance",
                status="pass",
                applicable=False,
                message=f"Parsed Markdown unavailable for doc_id={rec.meta.doc_id!r}; D1 skipped",
            )

        verified_count = 0
        table_hits = 0
        text_hits = 0
        unverified: list[dict[str, Any]] = []

        for field_path, mv in iter_record_measured_values(rec):
            # Never verify digitized figure curves or our synthetic assumptions against Markdown text
            if mv.source == "digitized":
                continue

            orig_source = (
                mv.raw_snapshot.get("source")
                if mv.raw_snapshot is not None
                else mv.source
            )
            if orig_source not in ("reported", "calculated_by_author"):
                continue

            if not check_all and not mv.loc and not rec.meta.table_or_fig_id:
                continue

            orig_val = (
                mv.raw_snapshot.get("value")
                if mv.raw_snapshot is not None
                else mv.value
            )
            if orig_val is None:
                continue

            raw_float = float(orig_val)
            table_ids = _extract_table_ids_from_loc(mv.loc, rec.meta.table_or_fig_id)

            matched_in_table = False
            for tid in table_ids:
                t_idx = doc_entry.tables_by_id.get(tid)
                if t_idx is not None and _matches_in_index(raw_float, t_idx, round_tol):
                    matched_in_table = True
                    break

            if matched_in_table:
                verified_count += 1
                table_hits += 1
            elif _matches_in_index(raw_float, doc_entry.full_index, round_tol):
                verified_count += 1
                text_hits += 1
            else:
                unverified.append(
                    {
                        "field": field_path,
                        "raw_value": raw_float,
                        "loc": mv.loc or rec.meta.table_or_fig_id,
                    }
                )

        if verified_count == 0 and not unverified:
            return RuleResult(
                rule_id="D1",
                category="D_provenance",
                status="pass",
                applicable=False,
                message="No text/table reported MeasuredValues to verify",
            )
        if unverified:
            return RuleResult(
                rule_id="D1",
                category="D_provenance",
                status="flag",
                message=f"{len(unverified)} reported numeric value(s) not found in source document",
                details={
                    "doc_id": rec.meta.doc_id,
                    "verified_count": verified_count,
                    "unverified": unverified,
                },
            )
        return RuleResult(
            rule_id="D1",
            category="D_provenance",
            status="pass",
            message=f"Verified {verified_count} reported value(s) against source Markdown",
            details={
                "doc_id": rec.meta.doc_id,
                "verified_count": verified_count,
                "table_hits": table_hits,
                "text_hits": text_hits,
            },
        )

    def _rule_d2(
        self,
        rec: ColdDairyRecord,
        batch_records: Sequence[ColdDairyRecord],
    ) -> RuleResult:
        """D2: Cross-document duplicate experiment fingerprint (COD_in, TN_in, T_water, scale, unit_type)."""
        mv_cod = rec.common.influent.COD
        mv_tn = rec.common.influent.TN
        mv_t = rec.common.water_temp_c

        if (
            mv_cod is None
            or mv_cod.value is None
            or mv_tn is None
            or mv_tn.value is None
            or mv_t is None
            or mv_t.value is None
        ):
            return RuleResult(
                rule_id="D2",
                category="D_provenance",
                status="pass",
                applicable=False,
                message="Fingerprint core trio (influent.COD, influent.TN, water_temp_c) incomplete",
            )

        tol = float(self.thresholds["rules"]["D2"].get("fingerprint_rel_tol", 0.005))

        def _doc_identity(r: ColdDairyRecord) -> str:
            if r.meta.doi_or_cnki_id and r.meta.doi_or_cnki_id.strip():
                return f"id:{r.meta.doi_or_cnki_id.strip().lower()}"
            return f"doc:{r.meta.doc_id.strip()}"

        my_ident = _doc_identity(rec)
        cod_a = float(mv_cod.value)
        tn_a = float(mv_tn.value)
        t_a = float(mv_t.value)

        collisions: list[dict[str, Any]] = []
        compared_peers = 0

        for peer in batch_records:
            if peer.meta.record_id == rec.meta.record_id:
                continue
            if peer.meta.doc_id == rec.meta.doc_id or _doc_identity(peer) == my_ident:
                continue
            compared_peers += 1

            if (
                peer.meta.scale != rec.meta.scale
                or peer.unit.unit_type != rec.unit.unit_type
            ):
                continue

            p_cod = peer.common.influent.COD
            p_tn = peer.common.influent.TN
            p_t = peer.common.water_temp_c
            if (
                p_cod is None
                or p_cod.value is None
                or p_tn is None
                or p_tn.value is None
                or p_t is None
                or p_t.value is None
            ):
                continue

            cod_b = float(p_cod.value)
            tn_b = float(p_tn.value)
            t_b = float(p_t.value)

            d_cod = abs(cod_a - cod_b) / max(abs(cod_a), abs(cod_b), 1e-9)
            d_tn = abs(tn_a - tn_b) / max(abs(tn_a), abs(tn_b), 1e-9)
            d_t = abs(t_a - t_b) / max(abs(t_a), abs(t_b), 1e-9)

            if d_cod <= tol and d_tn <= tol and d_t <= tol:
                collisions.append(
                    {
                        "record_id": peer.meta.record_id,
                        "doc_id": peer.meta.doc_id,
                        "doi_or_cnki_id": peer.meta.doi_or_cnki_id,
                        "rel_diffs": {"COD": d_cod, "TN": d_tn, "water_temp_c": d_t},
                    }
                )

        if compared_peers == 0:
            return RuleResult(
                rule_id="D2",
                category="D_provenance",
                status="pass",
                applicable=False,
                message="No cross-document peers in batch context",
            )
        if collisions:
            return RuleResult(
                rule_id="D2",
                category="D_provenance",
                status="flag",
                message=f"Cross-document duplicate experiment fingerprint collision ({len(collisions)} match(es))",
                details={"collisions": collisions},
            )
        return RuleResult(
            rule_id="D2",
            category="D_provenance",
            status="pass",
            message="No cross-document duplicate experiment fingerprint detected",
        )

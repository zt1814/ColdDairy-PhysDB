"""Non-destructive physical-chemistry standardization pipeline (S1-S8).

Preserves every pre-standardization measurement in `MeasuredValue.raw_snapshot`
and emits a structured audit trace for each transformation.
Strictly isolated from `dairy_wastewater_llm` and `src/engine_v2`.
"""

from __future__ import annotations

import copy
import re
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from ..schema import (
    WATER_QUALITY_METRICS,
    BasisType,
    ColdDairyRecord,
    MeasuredValue,
    U1_Anaerobic,
    U2_PondStorage,
    U3_BioNutrientRemoval,
    U4_BioDesalination,
    U5_SolidProcessing,
    U6_LandApplication,
    U7_GHG_LCA,
    WaterQualityPanel,
)

DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parent / "thresholds.yaml"

_KEEP_BASIS = object()

_CONCENTRATION_PANEL_METRICS: tuple[str, ...] = tuple(
    m for m in WATER_QUALITY_METRICS if m not in ("pH", "EC")
)

_PERCENT_WV_ALLOWED_METRICS: frozenset[str] = frozenset({"TS", "TDS", "SS", "VS"})

_FIG_MARKER_RE = re.compile(
    r"(?i)(?:\bfig(?:ure|s)?\.?(?:\s*[0-9A-Za-z]+)?\b|图\s*[0-9一二三四五六七八九十]+)"
)
_TABLE_MARKER_RE = re.compile(
    r"(?i)(?:\btab(?:le|s)?\.?(?:\s*[0-9A-Za-z]+)?\b|表\s*[0-9一二三四五六七八九十]+)"
)

# Optional chemical species qualifiers inside generic concentration units (excluding N/P ions handled separately)
_GENERIC_CONC_QUALIFIERS = (
    r"(?:COD|tCOD|sCOD|BOD5?|TS|VS|TSS|SS|VSS|MLSS|MLVSS|TDS|VFA|HAc|Ac|"
    r"O2|CaCO3|SO4(?:2-)?|Cl-?|Na\+?|\bS\b|S2-|H2S|Cu(?:2\+)?|Zn(?:2\+)?)"
)


class StandardizationTrace(BaseModel):
    """Audit trace record emitted whenever S1-S8 modifies or derives a field."""

    step: str
    field: str
    before: Any
    after: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "field": self.field,
            "before": self.before,
            "after": self.after,
            "reason": self.reason,
        }


def _deep_merge_dict(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def apply_tolerance_scale(thresholds: Mapping[str, Any], tolerance_scale: float) -> dict[str, Any]:
    """Scale tunable tolerance parameters by `tolerance_scale` (e.g. 0.5..1.5 sensitivity scans)."""
    cfg = copy.deepcopy(dict(thresholds))
    if abs(tolerance_scale - 1.0) <= 1e-12:
        return cfg
    if tolerance_scale <= 0.0:
        raise ValueError(f"tolerance_scale must be > 0, got {tolerance_scale}")

    for dotted_path in cfg.get("scalable_tolerance_paths", []):
        parts = dotted_path.split(".")
        cursor: Any = cfg
        for p in parts[:-1]:
            if isinstance(cursor, dict) and p in cursor:
                cursor = cursor[p]
            else:
                cursor = None
                break
        last_key = parts[-1]
        if isinstance(cursor, dict) and isinstance(cursor.get(last_key), (int, float)):
            cursor[last_key] = float(cursor[last_key]) * float(tolerance_scale)
    return cfg


def load_thresholds(
    thresholds_path: str | Path | None = None,
    thresholds_override: Mapping[str, Any] | None = None,
    *,
    tolerance_scale: float = 1.0,
) -> dict[str, Any]:
    """Load centralized thresholds YAML with optional dict override and sensitivity multiplier."""
    path = Path(thresholds_path) if thresholds_path is not None else DEFAULT_THRESHOLDS_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if thresholds_override:
        data = _deep_merge_dict(data, thresholds_override)
    if abs(tolerance_scale - 1.0) > 1e-12:
        data = apply_tolerance_scale(data, tolerance_scale)
    return data


def _clean_unit_text(unit: str) -> str:
    """Normalize unicode minus, micro symbols, superscripts, middle dots, and spaces in units."""
    s = unit.strip()
    for ch in ("\xa0", "\u202f", "\u2009", "\t"):
        s = s.replace(ch, " ")
    for ch in ("\u2212", "\u2013", "\u2014", "\uff0d"):
        s = s.replace(ch, "-")
    for ch in ("\u03bc", "\u00b5"):
        s = s.replace(ch, "u")
    s = (
        s.replace("⁻¹", "-1")
        .replace("⁻²", "-2")
        .replace("⁻³", "-3")
        .replace("¹", "1")
        .replace("²", "2")
        .replace("³", "3")
        .replace("⁴", "4")
    )
    for ch in ("·", "•", "⋅"):
        s = s.replace(ch, ".")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _mv_state(mv: MeasuredValue | None) -> dict[str, Any] | None:
    if mv is None:
        return None
    return {
        "value": mv.value,
        "unit": mv.unit,
        "basis": mv.basis,
        "source": mv.source,
        "sd": mv.sd,
        "range": list(mv.range) if mv.range is not None else None,
    }


def _apply_mv_transform(
    mv: MeasuredValue,
    *,
    step: str,
    field_path: str,
    traces: list[dict[str, Any]],
    reason: str,
    factor: float = 1.0,
    new_unit: str | None = None,
    new_basis: Any = _KEEP_BASIS,
    new_source: str | None = None,
) -> bool:
    """Non-destructively snapshot raw MV, apply scaling/metadata update, and append trace if changed."""
    cur_unit = mv.unit
    target_unit = new_unit if new_unit is not None else cur_unit
    target_basis = mv.basis if new_basis is _KEEP_BASIS else new_basis
    target_source = new_source if new_source is not None else mv.source

    factor_changed = abs(factor - 1.0) > 1e-12 and (
        mv.value is not None or mv.sd is not None or mv.range is not None
    )
    meta_changed = (
        (target_unit != cur_unit)
        or (target_basis != mv.basis)
        or (target_source != mv.source)
    )
    if not factor_changed and not meta_changed:
        return False

    before = _mv_state(mv)
    mv.snapshot_raw()

    if abs(factor - 1.0) > 1e-12:
        if mv.value is not None:
            mv.value = float(mv.value) * factor
        if mv.sd is not None:
            mv.sd = float(mv.sd) * abs(factor)
        if mv.range is not None:
            lo, hi = mv.range
            scaled_lo, scaled_hi = float(lo) * factor, float(hi) * factor
            mv.range = (min(scaled_lo, scaled_hi), max(scaled_lo, scaled_hi))

    if new_unit is not None:
        mv.unit = new_unit
    if new_basis is not _KEEP_BASIS:
        mv.basis = new_basis
    if new_source is not None:
        mv.source = new_source  # type: ignore[assignment]

    after = _mv_state(mv)
    traces.append(
        StandardizationTrace(
            step=step,
            field=field_path,
            before=before,
            after=after,
            reason=reason,
        ).to_dict()
    )
    return True


# ---------------------------------------------------------------------------
# Stage S1 & S2 unit parsers
# ---------------------------------------------------------------------------

_ION_SPECIES_PATTERNS: dict[str, tuple[re.Pattern[str], re.Pattern[str]]] = {
    # (explicit_ion_without_element_re, explicit_element_re)
    "NH4_N": (
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:NH4\+|NH4)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:NH4\+|NH4))$"
        ),
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:NH4\+?-N|NH3-N|TAN|N)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:NH4\+?-N|NH3-N|N))$"
        ),
    ),
    "NO3_N": (
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:NO3-|NO3)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:NO3-|NO3))$"
        ),
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:NO3-?-N|N)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:NO3-?-N|N))$"
        ),
    ),
    "NO2_N": (
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:NO2-|NO2)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:NO2-|NO2))$"
        ),
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:NO2-?-N|N)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:NO2-?-N|N))$"
        ),
    ),
    "PO4_P": (
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:PO4\^?3-|PO43-|PO4)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:PO4\^?3-|PO43-|PO4))$"
        ),
        re.compile(
            r"(?i)^(?:(mg|g|ug)\s*(?:PO4(?:3-|\^3-)?-P|SRP|P)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)|"
            r"(mg|g|ug)\s*(?:/\s*[Ll]|[\s.]*[Ll]-1)\s*(?:as\s+)?(?:PO4(?:3-|\^3-)?-P|P))$"
        ),
    ),
}

_MASS_PREFIX_TO_MG_FACTOR: dict[str, float] = {
    "mg": 1.0,
    "g": 1000.0,
    "ug": 0.001,
}


def _match_ion_or_element_unit(
    metric_name: str, cleaned_unit: str
) -> tuple[str, float, str] | None:
    """Inspect N/P species units for explicit ion vs element declarations.

    Returns:
      - `("ion", mass_to_mg_factor, preserved_mg_ion_unit)` if explicit ion without -N/-P
      - `("element", mass_to_mg_factor, "N_element"|"P_element")` if explicit -N/-P
      - `None` otherwise
    """
    if metric_name not in _ION_SPECIES_PATTERNS:
        return None
    ion_re, elem_re = _ION_SPECIES_PATTERNS[metric_name]

    m_elem = elem_re.match(cleaned_unit)
    if m_elem:
        prefix = (m_elem.group(1) or m_elem.group(2) or "mg").lower()
        elem_basis = "P_element" if metric_name == "PO4_P" else "N_element"
        return ("element", _MASS_PREFIX_TO_MG_FACTOR[prefix], elem_basis)

    m_ion = ion_re.match(cleaned_unit)
    if m_ion:
        prefix = (m_ion.group(1) or m_ion.group(2) or "mg").lower()
        ion_tag = {
            "NH4_N": "mg NH4+/L",
            "NO3_N": "mg NO3-/L",
            "NO2_N": "mg NO2-/L",
            "PO4_P": "mg PO43-/L",
        }[metric_name]
        return ("ion", _MASS_PREFIX_TO_MG_FACTOR[prefix], ion_tag)

    return None


_CONC_MG_L_RE = re.compile(
    rf"(?i)^(?:mg(?:\s+{_GENERIC_CONC_QUALIFIERS})?\s*(?:/\s*[Ll]|[\s.]+[Ll]-1|/\s*dm3|[\s.]+dm-3)"
    rf"(?:\s+(?:as\s+)?{_GENERIC_CONC_QUALIFIERS})?|"
    rf"g(?:\s+{_GENERIC_CONC_QUALIFIERS})?\s*(?:/\s*m3|[\s.]+m-3)|"
    rf"ppm)$"
)
_CONC_G_L_RE = re.compile(
    rf"(?i)^(?:g(?:\s+{_GENERIC_CONC_QUALIFIERS})?\s*(?:/\s*[Ll]|[\s.]+[Ll]-1|/\s*dm3|[\s.]+dm-3)"
    rf"(?:\s+(?:as\s+)?{_GENERIC_CONC_QUALIFIERS})?|"
    rf"kg(?:\s+{_GENERIC_CONC_QUALIFIERS})?\s*(?:/\s*m3|[\s.]+m-3)|"
    rf"mg\s*(?:/\s*m[Ll]|[\s.]+m[Ll]-1))$"
)
_CONC_UG_L_RE = re.compile(
    rf"(?i)^(?:ug(?:\s+{_GENERIC_CONC_QUALIFIERS})?\s*(?:/\s*[Ll]|[\s.]+[Ll]-1|/\s*dm3|[\s.]+dm-3)"
    rf"(?:\s+(?:as\s+)?{_GENERIC_CONC_QUALIFIERS})?|"
    rf"mg(?:\s+{_GENERIC_CONC_QUALIFIERS})?\s*(?:/\s*m3|[\s.]+m-3)|"
    rf"ppb)$"
)
_PLAIN_PCT_WV_UNITS: frozenset[str] = frozenset({"%", "% (w/v)", "%(w/v)", "% w/v"})


def _standardize_concentration_s1(
    mv: MeasuredValue | None,
    *,
    metric_name: str,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit)
    if not cleaned:
        return

    # Special check for NH4_N, NO3_N, NO2_N, PO4_P so S1 preserves explicit ionic tags for S2
    ion_elem = _match_ion_or_element_unit(metric_name, cleaned)
    if ion_elem is not None:
        kind, mass_factor, tag_or_basis = ion_elem
        if kind == "ion":
            # Only scale mass prefix (e.g. g NO3-/L -> mg NO3-/L), leaving ion conversion to S2
            if abs(mass_factor - 1.0) > 1e-12:
                _apply_mv_transform(
                    mv,
                    step="S1",
                    field_path=field_path,
                    traces=traces,
                    factor=mass_factor,
                    new_unit=tag_or_basis,
                    reason=f"Scaled ionic concentration {mv.unit!r} to {tag_or_basis!r} prior to S2",
                )
            return
        # Explicit elemental unit (-N or -P) -> canonicalize directly to mg/L + elemental basis
        new_basis = tag_or_basis if mv.basis is None else _KEEP_BASIS
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=mass_factor,
            new_unit="mg/L",
            new_basis=new_basis,
            reason=f"Canonicalized elemental concentration unit {mv.unit!r} to 'mg/L'",
        )
        return

    # Generic TN / TP with "mg N/L", "g N/L", "mg P/L", "g P/L"
    if metric_name in ("TN", "TP"):
        m_np = re.match(
            r"(?i)^(mg|g|ug)\s*(?:N|P|TN|TP)\s*(?:/\s*[Ll]|[\s.]+[Ll]-1)$",
            cleaned,
        )
        if m_np:
            fac = _MASS_PREFIX_TO_MG_FACTOR[m_np.group(1).lower()]
            _apply_mv_transform(
                mv,
                step="S1",
                field_path=field_path,
                traces=traces,
                factor=fac,
                new_unit="mg/L",
                reason=f"Canonicalized {mv.unit!r} to 'mg/L'",
            )
            return

    if _CONC_MG_L_RE.match(cleaned):
        if mv.unit != "mg/L":
            _apply_mv_transform(
                mv,
                step="S1",
                field_path=field_path,
                traces=traces,
                factor=1.0,
                new_unit="mg/L",
                reason=f"Canonicalized equivalent concentration unit {mv.unit!r} to 'mg/L'",
            )
        return

    if _CONC_G_L_RE.match(cleaned):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=1000.0,
            new_unit="mg/L",
            reason=f"Converted {mv.unit!r} to 'mg/L' (x1000)",
        )
        return

    if _CONC_UG_L_RE.match(cleaned):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=0.001,
            new_unit="mg/L",
            reason=f"Converted {mv.unit!r} to 'mg/L' (/1000)",
        )
        return

    # Plain % or % (w/v) on TS, TDS, SS, and VS (only when basis not in ("TS", "dry"))
    if (
        metric_name in _PERCENT_WV_ALLOWED_METRICS
        and cleaned.lower() in _PLAIN_PCT_WV_UNITS
        and mv.basis not in ("TS", "dry", "wet")
    ):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=10000.0,
            new_unit="mg/L",
            reason=f"Converted {mv.unit!r} on {metric_name} to 'mg/L' (1% = 10,000 mg/L)",
        )


def _standardize_volume_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit)
    if cleaned in ("m3", "m³"):
        if mv.unit != "m³":
            _apply_mv_transform(
                mv,
                step="S1",
                field_path=field_path,
                traces=traces,
                factor=1.0,
                new_unit="m³",
                reason=f"Canonicalized volume unit {mv.unit!r} to 'm³'",
            )
    elif cleaned.lower() in ("l", "dm3", "liter", "liters", "litre", "litres"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=1e-3,
            new_unit="m³",
            reason=f"Converted volume unit {mv.unit!r} to 'm³' (/1000)",
        )
    elif cleaned.lower() in ("ml", "cm3"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=1e-6,
            new_unit="m³",
            reason=f"Converted volume unit {mv.unit!r} to 'm³' (/1e6)",
        )


def _standardize_flow_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit).lower()
    flow_map: dict[str, float] = {
        "m3/d": 1.0,
        "m3/day": 1.0,
        "m3 d-1": 1.0,
        "m3.d-1": 1.0,
        "t/d": 1.0,
        "t d-1": 1.0,
        "t.d-1": 1.0,
        "l/d": 1e-3,
        "l/day": 1e-3,
        "l d-1": 1e-3,
        "l.d-1": 1e-3,
        "ml/d": 1e-6,
        "ml/day": 1e-6,
        "ml d-1": 1e-6,
        "ml.d-1": 1e-6,
        "m3/h": 24.0,
        "m3/hr": 24.0,
        "m3 h-1": 24.0,
        "m3.h-1": 24.0,
        "l/h": 0.024,
        "l/hr": 0.024,
        "l h-1": 0.024,
        "l.h-1": 0.024,
        "l/min": 1.44,
        "l min-1": 1.44,
        "l.min-1": 1.44,
        "ml/min": 0.00144,
        "ml min-1": 0.00144,
        "l/s": 86.4,
        "l s-1": 86.4,
        "l.s-1": 86.4,
    }
    if cleaned in flow_map:
        fac = flow_map[cleaned]
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=fac,
            new_unit="m³/d",
            reason=f"Converted flow unit {mv.unit!r} to 'm³/d' (x{fac:g})",
        )


def _standardize_time_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit).lower()
    if cleaned in ("d", "day", "days", "天"):
        if mv.unit != "d":
            _apply_mv_transform(
                mv,
                step="S1",
                field_path=field_path,
                traces=traces,
                factor=1.0,
                new_unit="d",
                reason=f"Canonicalized time unit {mv.unit!r} to 'd'",
            )
    elif cleaned in ("h", "hr", "hrs", "hour", "hours", "小时"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=1.0 / 24.0,
            new_unit="d",
            reason=f"Converted time unit {mv.unit!r} to 'd' (/24)",
        )
    elif cleaned in ("min", "mins", "minute", "minutes", "分钟"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=1.0 / 1440.0,
            new_unit="d",
            reason=f"Converted time unit {mv.unit!r} to 'd' (/1440)",
        )
    elif cleaned in ("wk", "wks", "week", "weeks", "周", "星期"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=7.0,
            new_unit="d",
            reason=f"Converted time unit {mv.unit!r} to 'd' (x7)",
        )
    elif cleaned in ("mo", "mos", "mon", "month", "months", "月", "个月"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=30.0,
            new_unit="d",
            reason=f"Converted time unit {mv.unit!r} to 'd' (x30)",
        )
    elif cleaned in ("y", "yr", "yrs", "year", "years", "a", "年"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=365.0,
            new_unit="d",
            reason=f"Converted time unit {mv.unit!r} to 'd' (x365)",
        )


_OLR_X1_RE = re.compile(
    r"(?i)^(?:kg(?:\s+(?:COD|VS|tCOD))?\s*(?:/\s*\(?\s*m3[\s./]*d\s*\)?|[\s.]+m-3[\s.]+d-1)|"
    r"g(?:\s+(?:COD|VS|tCOD))?\s*(?:/\s*\(?\s*[Ll][\s./]*d\s*\)?|[\s.]+[Ll]-1[\s.]+d-1))$"
)
_OLR_DIV1000_RE = re.compile(
    r"(?i)^(?:mg(?:\s+(?:COD|VS|tCOD))?\s*(?:/\s*\(?\s*[Ll][\s./]*d\s*\)?|[\s.]+[Ll]-1[\s.]+d-1)|"
    r"g(?:\s+(?:COD|VS|tCOD))?\s*(?:/\s*\(?\s*m3[\s./]*d\s*\)?|[\s.]+m-3[\s.]+d-1))$"
)


def _standardize_olr_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit)
    has_vs = bool(re.search(r"(?i)\bVS\b", cleaned))
    new_basis: Any = "VS" if (has_vs and mv.basis is None) else _KEEP_BASIS

    if _OLR_X1_RE.match(cleaned):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=1.0,
            new_unit="kg/(m³·d)",
            new_basis=new_basis,
            reason=f"Canonicalized OLR unit {mv.unit!r} to 'kg/(m³·d)'",
        )
    elif _OLR_DIV1000_RE.match(cleaned):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=0.001,
            new_unit="kg/(m³·d)",
            new_basis=new_basis,
            reason=f"Converted OLR unit {mv.unit!r} to 'kg/(m³·d)' (/1000)",
        )


def _standardize_mass_load_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit)
    m = re.match(
        r"(?i)^(kg|g|mg|t|Mg)(?:\s+[A-Za-z0-9_+-]+)?\s*(?:/\s*(?:d|day)|[\s.]+d-1)$",
        cleaned,
    )
    if not m:
        return
    prefix = m.group(1)
    factor_map = {
        "kg": 1.0,
        "g": 1e-3,
        "mg": 1e-6,
        "t": 1000.0,
        "mg_ton": 1000.0,
    }
    fac = 1000.0 if prefix == "Mg" else factor_map[prefix.lower()]
    _apply_mv_transform(
        mv,
        step="S1",
        field_path=field_path,
        traces=traces,
        factor=fac,
        new_unit="kg/d",
        reason=f"Converted mass load unit {mv.unit!r} to 'kg/d' (x{fac:g})",
    )


def _standardize_mcf_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit).strip().lower()
    if cleaned in ("%", "% mcf", "percent", "pct"):
        _apply_mv_transform(
            mv,
            step="S1",
            field_path=field_path,
            traces=traces,
            factor=0.01,
            new_unit="fraction",
            reason=f"Converted pond MCF percentage {mv.unit!r} to dimensionless fraction (/100)",
        )


def _standardize_ch4_flux_s1(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit)
    m = re.match(
        r"(?i)^(kg|g|mg|ug)(?:\s+CH4)?\s*"
        r"(?:/\s*\(?\s*m2[\s./]*(d|day|h|hr)\s*\)?|"
        r"/\s*(d|day|h|hr)\s*/\s*m2|"
        r"[\s.]+m-2[\s.]+(d|h)-1|"
        r"[\s.]+(d|h)-1[\s.]+m-2)$",
        cleaned,
    )
    if not m:
        return
    mass_u = m.group(1).lower()
    time_u = (m.group(2) or m.group(3) or m.group(4) or m.group(5) or "d").lower()
    mass_to_g = {"kg": 1000.0, "g": 1.0, "mg": 1e-3, "ug": 1e-6}[mass_u]
    per_time_to_per_d = 24.0 if time_u in ("h", "hr") else 1.0
    fac = mass_to_g * per_time_to_per_d
    _apply_mv_transform(
        mv,
        step="S1",
        field_path=field_path,
        traces=traces,
        factor=fac,
        new_unit="g/(m²·d)",
        reason=f"Converted pond CH4 flux unit {mv.unit!r} to 'g/(m²·d)' (x{fac:g})",
    )


def _run_s1(rec: ColdDairyRecord, traces: list[dict[str, Any]]) -> None:
    for panel_name in ("influent", "effluent"):
        panel: WaterQualityPanel = getattr(rec.common, panel_name)
        for metric in _CONCENTRATION_PANEL_METRICS:
            _standardize_concentration_s1(
                getattr(panel, metric),
                metric_name=metric,
                field_path=f"common.{panel_name}.{metric}",
                traces=traces,
            )

    _standardize_flow_s1(
        rec.common.flow_m3_d,
        field_path="common.flow_m3_d",
        traces=traces,
    )
    for t_attr in ("hrt_d", "srt_d", "operation_days"):
        _standardize_time_s1(
            getattr(rec.common, t_attr),
            field_path=f"common.{t_attr}",
            traces=traces,
        )
    _standardize_olr_s1(
        rec.common.olr,
        field_path="common.olr",
        traces=traces,
    )
    _standardize_mass_load_s1(
        rec.common.mass_load_reported,
        field_path="common.mass_load_reported",
        traces=traces,
    )

    u = rec.unit
    if hasattr(u, "volume_m3"):
        _standardize_volume_s1(
            getattr(u, "volume_m3"),
            field_path="unit.volume_m3",
            traces=traces,
        )
    if isinstance(u, U1_Anaerobic):
        _standardize_concentration_s1(
            u.vfa, metric_name="VFA", field_path="unit.vfa", traces=traces
        )
    elif isinstance(u, U2_PondStorage):
        _standardize_time_s1(
            u.storage_days, field_path="unit.storage_days", traces=traces
        )
        _standardize_ch4_flux_s1(
            u.ch4_flux, field_path="unit.ch4_flux", traces=traces
        )
        _standardize_mcf_s1(
            u.mcf, field_path="unit.mcf", traces=traces
        )
    elif isinstance(u, U3_BioNutrientRemoval):
        _standardize_concentration_s1(
            u.do_mg_l, metric_name="DO", field_path="unit.do_mg_l", traces=traces
        )
        _standardize_concentration_s1(
            u.mlss, metric_name="MLSS", field_path="unit.mlss", traces=traces
        )
        _standardize_concentration_s1(
            u.mlvss, metric_name="MLVSS", field_path="unit.mlvss", traces=traces
        )
    elif isinstance(u, U4_BioDesalination):
        _standardize_concentration_s1(
            u.sulfide_or_h2s,
            metric_name="sulfide_or_h2s",
            field_path="unit.sulfide_or_h2s",
            traces=traces,
        )
        _standardize_time_s1(
            u.acclimation_days, field_path="unit.acclimation_days", traces=traces
        )
    elif isinstance(u, U5_SolidProcessing):
        _standardize_time_s1(
            u.composting_days, field_path="unit.composting_days", traces=traces
        )
    elif isinstance(u, U6_LandApplication):
        _standardize_concentration_s1(
            u.freshwater_tds,
            metric_name="TDS",
            field_path="unit.freshwater_tds",
            traces=traces,
        )
        _standardize_concentration_s1(
            u.blended_tds,
            metric_name="TDS",
            field_path="unit.blended_tds",
            traces=traces,
        )
        _standardize_concentration_s1(
            u.soil_cl,
            metric_name="Cl",
            field_path="unit.soil_cl",
            traces=traces,
        )


# ---------------------------------------------------------------------------
# Stage S2: Ion-to-element conversion
# ---------------------------------------------------------------------------


def _run_s2(
    rec: ColdDairyRecord,
    cfg: Mapping[str, Any],
    traces: list[dict[str, Any]],
) -> None:
    factors_cfg = (
        cfg.get("molar_masses", {}).get("ion_to_element_factors", {})
    )
    species_specs: tuple[tuple[str, float, BasisType], ...] = (
        ("NH4_N", float(factors_cfg.get("NH4_N", 14.0 / 18.0)), "N_element"),
        ("NO3_N", float(factors_cfg.get("NO3_N", 14.0 / 62.0)), "N_element"),
        ("NO2_N", float(factors_cfg.get("NO2_N", 14.0 / 46.0)), "N_element"),
        ("PO4_P", float(factors_cfg.get("PO4_P", 31.0 / 95.0)), "P_element"),
    )

    for panel_name in ("influent", "effluent"):
        panel: WaterQualityPanel = getattr(rec.common, panel_name)
        for metric_name, ion_to_elem_factor, target_basis in species_specs:
            mv = getattr(panel, metric_name)
            if mv is None:
                continue

            cleaned_u = _clean_unit_text(mv.unit) if mv.unit else ""
            ion_match = (
                _match_ion_or_element_unit(metric_name, cleaned_u)
                if cleaned_u
                else None
            )

            explicit_ion_unit = ion_match is not None and ion_match[0] == "ion"
            unit_scale = ion_match[1] if explicit_ion_unit and ion_match else 1.0
            explicit_ion_basis = mv.basis == "ion"

            # Trigger ONLY when basis == "ion" OR unit explicitly declares ionic species without -N/-P
            if not explicit_ion_basis and not explicit_ion_unit:
                continue
            # Guard idempotency if already converted
            if mv.basis == target_basis and not explicit_ion_unit:
                continue

            total_factor = unit_scale * ion_to_elem_factor
            target_unit = "mg/L" if (not cleaned_u or cleaned_u.lower() == "mg/l" or explicit_ion_unit) else mv.unit
            _apply_mv_transform(
                mv,
                step="S2",
                field_path=f"common.{panel_name}.{metric_name}",
                traces=traces,
                factor=total_factor,
                new_unit=target_unit,
                new_basis=target_basis,
                reason=(
                    f"Converted {metric_name} from ionic basis (unit={mv.unit!r}, basis={mv.basis!r}) "
                    f"to {target_basis!r} (x{total_factor:.6g})"
                ),
            )


# ---------------------------------------------------------------------------
# Stage S3: Specific methane yield (U1.bmp_or_smy) & STP adjustment
# ---------------------------------------------------------------------------

_SMY_QUAL_PAT = r"(?:[\s_-]*(?:add(?:ed)?|rem(?:oved)?|fed|in(?:itial|fluent)?))?"
_SMY_STP_UNIT_RE = re.compile(
    r"(?i)(?:^N\s*(?:m[Ll]|[Ll]|m3)\b|\b(?:m[Ll]|[Ll]|m3)_?N\b|\b[Ll]STP\b|\bSTP\b)"
)
_SMY_CH4_OPT = r"(?:[\s_-]*(?:\[?CH4\]?))?"

_SMY_COD_DIV1000_RE = re.compile(
    rf"(?i)^(?:N?\s*m[Ll](?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*g[\s_-]*COD{_SMY_QUAL_PAT}\s*\)?|[\s.]+g-1[\s_-]*COD{_SMY_QUAL_PAT}|[\s.]+g[\s_-]*COD{_SMY_QUAL_PAT}-1)|"
    rf"N?\s*[Ll](?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*kg[\s_-]*COD{_SMY_QUAL_PAT}\s*\)?|[\s.]+kg-1[\s_-]*COD{_SMY_QUAL_PAT}|[\s.]+kg[\s_-]*COD{_SMY_QUAL_PAT}-1)|"
    rf"N?\s*m3(?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*t[\s_-]*COD{_SMY_QUAL_PAT}\s*\)?|[\s.]+t-1[\s_-]*COD{_SMY_QUAL_PAT}|[\s.]+t[\s_-]*COD{_SMY_QUAL_PAT}-1))(?:\s*\(?STP\)?)?$"
)
_SMY_COD_X1_RE = re.compile(
    rf"(?i)^(?:N?\s*[Ll](?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*g[\s_-]*COD{_SMY_QUAL_PAT}\s*\)?|[\s.]+g-1[\s_-]*COD{_SMY_QUAL_PAT}|[\s.]+g[\s_-]*COD{_SMY_QUAL_PAT}-1)|"
    rf"N?\s*m3(?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*kg[\s_-]*COD{_SMY_QUAL_PAT}\s*\)?|[\s.]+kg-1[\s_-]*COD{_SMY_QUAL_PAT}|[\s.]+kg[\s_-]*COD{_SMY_QUAL_PAT}-1))(?:\s*\(?STP\)?)?$"
)
_SMY_VS_DIV1000_RE = re.compile(
    rf"(?i)^(?:N?\s*m[Ll](?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*g[\s_-]*VS{_SMY_QUAL_PAT}\s*\)?|[\s.]+g-1[\s_-]*VS{_SMY_QUAL_PAT}|[\s.]+g[\s_-]*VS{_SMY_QUAL_PAT}-1)|"
    rf"N?\s*[Ll](?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*kg[\s_-]*VS{_SMY_QUAL_PAT}\s*\)?|[\s.]+kg-1[\s_-]*VS{_SMY_QUAL_PAT}|[\s.]+kg[\s_-]*VS{_SMY_QUAL_PAT}-1)|"
    rf"N?\s*m3(?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*t[\s_-]*VS{_SMY_QUAL_PAT}\s*\)?|[\s.]+t-1[\s_-]*VS{_SMY_QUAL_PAT}|[\s.]+t[\s_-]*VS{_SMY_QUAL_PAT}-1))(?:\s*\(?STP\)?)?$"
)
_SMY_VS_X1_RE = re.compile(
    rf"(?i)^(?:N?\s*[Ll](?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*g[\s_-]*VS{_SMY_QUAL_PAT}\s*\)?|[\s.]+g-1[\s_-]*VS{_SMY_QUAL_PAT}|[\s.]+g[\s_-]*VS{_SMY_QUAL_PAT}-1)|"
    rf"N?\s*m3(?:_?N|STP)?{_SMY_CH4_OPT}\s*(?:/\s*\(?\s*kg[\s_-]*VS{_SMY_QUAL_PAT}\s*\)?|[\s.]+kg-1[\s_-]*VS{_SMY_QUAL_PAT}|[\s.]+kg[\s_-]*VS{_SMY_QUAL_PAT}-1))(?:\s*\(?STP\)?)?$"
)


def _run_s3(
    rec: ColdDairyRecord,
    cfg: Mapping[str, Any],
    traces: list[dict[str, Any]],
) -> None:
    if not isinstance(rec.unit, U1_Anaerobic) or rec.unit.bmp_or_smy is None:
        return

    mv = rec.unit.bmp_or_smy
    cleaned = _clean_unit_text(mv.unit) if mv.unit else ""
    if cleaned and _SMY_STP_UNIT_RE.search(cleaned):
        rec.unit.is_stp_declared = True

    if cleaned:
        if _SMY_COD_DIV1000_RE.match(cleaned):
            _apply_mv_transform(
                mv,
                step="S3",
                field_path="unit.bmp_or_smy",
                traces=traces,
                factor=0.001,
                new_unit="L CH4/g COD",
                reason=f"Normalized methane yield unit {mv.unit!r} to 'L CH4/g COD' (/1000)",
            )
        elif _SMY_COD_X1_RE.match(cleaned) and mv.unit != "L CH4/g COD":
            _apply_mv_transform(
                mv,
                step="S3",
                field_path="unit.bmp_or_smy",
                traces=traces,
                factor=1.0,
                new_unit="L CH4/g COD",
                reason=f"Canonicalized methane yield unit {mv.unit!r} to 'L CH4/g COD'",
            )
        elif _SMY_VS_DIV1000_RE.match(cleaned):
            _apply_mv_transform(
                mv,
                step="S3",
                field_path="unit.bmp_or_smy",
                traces=traces,
                factor=0.001,
                new_unit="L CH4/g VS",
                new_basis="VS",
                reason=f"Normalized VS methane yield unit {mv.unit!r} to 'L CH4/g VS' (/1000)",
            )
        elif _SMY_VS_X1_RE.match(cleaned) and (mv.unit != "L CH4/g VS" or mv.basis != "VS"):
            _apply_mv_transform(
                mv,
                step="S3",
                field_path="unit.bmp_or_smy",
                traces=traces,
                factor=1.0,
                new_unit="L CH4/g VS",
                new_basis="VS",
                reason=f"Canonicalized VS methane yield unit {mv.unit!r} to 'L CH4/g VS'",
            )

    # STP conversion (273.15 K, 101.325 kPa)
    stp_cfg = cfg.get("stp", {})
    t_stp_k = float(stp_cfg.get("temp_k", 273.15))
    p_stp_kpa = float(stp_cfg.get("pressure_kpa", 101.325))

    if rec.unit.is_stp_declared is True:
        return

    if rec.unit.gas_temp_c is not None or rec.unit.gas_pressure_kpa is not None:
        t_c = float(rec.unit.gas_temp_c) if rec.unit.gas_temp_c is not None else 0.0
        p_kpa = (
            float(rec.unit.gas_pressure_kpa)
            if rec.unit.gas_pressure_kpa is not None
            else p_stp_kpa
        )
        t_k = t_stp_k + t_c
        if t_k > 0.0 and p_kpa > 0.0:
            stp_factor = (p_kpa / p_stp_kpa) * (t_stp_k / t_k)
            _apply_mv_transform(
                mv,
                step="S3",
                field_path="unit.bmp_or_smy",
                traces=traces,
                factor=stp_factor,
                reason=(
                    f"Converted methane yield from T={t_c}°C, P={p_kpa} kPa to STP "
                    f"(0°C, 101.325 kPa) via ideal gas factor {stp_factor:.6g}"
                ),
            )
            rec.unit.is_stp_declared = True
    else:
        if mv.source != "assumed":
            _apply_mv_transform(
                mv,
                step="S3",
                field_path="unit.bmp_or_smy",
                traces=traces,
                factor=1.0,
                new_source="assumed",
                reason="STP status and gas T/P undeclared; preserved value and tagged source='assumed'",
            )


# ---------------------------------------------------------------------------
# Stage S4a & S4: Mandatory EC normalization to mS/cm + optional TDS derivation
# ---------------------------------------------------------------------------

_EC_UNIT_FACTORS: dict[str, float] = {
    "ms/cm": 1.0,
    "ms cm-1": 1.0,
    "ms.cm-1": 1.0,
    "ds/m": 1.0,
    "ds m-1": 1.0,
    "ds.m-1": 1.0,
    "us/cm": 0.001,
    "us cm-1": 0.001,
    "us.cm-1": 0.001,
    "ms/m": 0.1,
    "ms m-1": 0.1,
    "ms.m-1": 0.1,
    "s/m": 10.0,
    "s m-1": 10.0,
    "s.m-1": 10.0,
    "s/cm": 1000.0,
    "s cm-1": 1000.0,
    "s.cm-1": 1000.0,
    "us/m": 0.0001,
    "us m-1": 0.0001,
    "us.m-1": 0.0001,
}


def _normalize_ec_mv_s4a(
    mv: MeasuredValue | None,
    *,
    field_path: str,
    traces: list[dict[str, Any]],
) -> None:
    if mv is None or not mv.unit:
        return
    cleaned = _clean_unit_text(mv.unit).lower()
    if cleaned not in _EC_UNIT_FACTORS:
        return
    fac = _EC_UNIT_FACTORS[cleaned]
    _apply_mv_transform(
        mv,
        step="S4a",
        field_path=field_path,
        traces=traces,
        factor=fac,
        new_unit="mS/cm",
        reason=f"Normalized EC unit {mv.unit!r} to 'mS/cm' (x{fac:g})",
    )


def _extract_ec_ms_cm_and_tds_mg_l(panel: WaterQualityPanel) -> tuple[float, float] | None:
    """Extract reliable non-assumed paired (TDS [mg/L], EC [mS/cm]) from a panel."""
    mv_tds = panel.TDS
    mv_ec = panel.EC
    if mv_tds is None or mv_ec is None:
        return None
    if mv_tds.value is None or mv_ec.value is None:
        return None
    if mv_tds.source in ("assumed", "derived_by_us") or mv_ec.source in ("assumed", "derived_by_us"):
        return None

    # Normalize on-the-fly if same_doc_records passed unstandardized peers
    tds_val = float(mv_tds.value)
    if mv_tds.unit:
        u_tds = _clean_unit_text(mv_tds.unit)
        if _CONC_G_L_RE.match(u_tds):
            tds_val *= 1000.0
        elif _CONC_UG_L_RE.match(u_tds):
            tds_val *= 0.001
        elif u_tds.lower() in _PLAIN_PCT_WV_UNITS and mv_tds.basis not in ("TS", "dry"):
            tds_val *= 10000.0
        elif not _CONC_MG_L_RE.match(u_tds):
            return None

    ec_val = float(mv_ec.value)
    if mv_ec.unit:
        u_ec = _clean_unit_text(mv_ec.unit).lower()
        if u_ec not in _EC_UNIT_FACTORS:
            return None
        ec_val *= _EC_UNIT_FACTORS[u_ec]

    if ec_val <= 0.0 or tds_val <= 0.0:
        return None
    return (tds_val, ec_val)


def _run_s4a_and_s4(
    rec: ColdDairyRecord,
    *,
    same_doc_records: Sequence[ColdDairyRecord] | None,
    impute_missing_tds: bool,
    cfg: Mapping[str, Any],
    traces: list[dict[str, Any]],
) -> None:
    _normalize_ec_mv_s4a(
        rec.common.influent.EC, field_path="common.influent.EC", traces=traces
    )
    _normalize_ec_mv_s4a(
        rec.common.effluent.EC, field_path="common.effluent.EC", traces=traces
    )
    if isinstance(rec.unit, U6_LandApplication):
        _normalize_ec_mv_s4a(
            rec.unit.soil_ece, field_path="unit.soil_ece", traces=traces
        )

    if not impute_missing_tds:
        return

    ec_cfg = cfg.get("ec_tds", {})
    default_k = float(ec_cfg.get("default_tds_per_ec_ms_cm", 640.0))
    min_k = float(ec_cfg.get("valid_ratio_min", 500.0))
    max_k = float(ec_cfg.get("valid_ratio_max", 900.0))

    # Gather intra-document non-assumed TDS/EC ratios
    candidate_ratios: list[float] = []
    peer_list: list[ColdDairyRecord] = [rec]
    if same_doc_records:
        for peer in same_doc_records:
            if peer.meta.doc_id == rec.meta.doc_id and peer.meta.record_id != rec.meta.record_id:
                peer_list.append(peer)

    for r in peer_list:
        for p_name in ("influent", "effluent"):
            pair = _extract_ec_ms_cm_and_tds_mg_l(getattr(r.common, p_name))
            if pair is not None:
                ratio = pair[0] / pair[1]
                if min_k <= ratio <= max_k:
                    candidate_ratios.append(ratio)

    k_factor = statistics.median(candidate_ratios) if candidate_ratios else default_k
    k_source_note = (
        f"intra-doc median k={k_factor:.2f} (n={len(candidate_ratios)})"
        if candidate_ratios
        else f"default k={default_k:.1f}"
    )

    for panel_name in ("influent", "effluent"):
        panel: WaterQualityPanel = getattr(rec.common, panel_name)
        if (
            panel.TDS is None
            and panel.EC is not None
            and panel.EC.value is not None
            and panel.EC.value >= 0.0
            and (panel.EC.unit in ("mS/cm", None))
        ):
            derived_tds = MeasuredValue(
                value=float(panel.EC.value) * k_factor,
                unit="mg/L",
                source="assumed",
            )
            panel.TDS = derived_tds
            traces.append(
                StandardizationTrace(
                    step="S4",
                    field=f"common.{panel_name}.TDS",
                    before=None,
                    after=_mv_state(derived_tds),
                    reason=f"Derived missing TDS from EC ({panel.EC.value} mS/cm) using {k_source_note}",
                ).to_dict()
            )


# ---------------------------------------------------------------------------
# Stage S5: Dry/wet basis & VS (% TS) -> mg/L conversion
# ---------------------------------------------------------------------------

_VS_PCT_TS_UNITS: frozenset[str] = frozenset(
    {"% ts", "% of ts", "%ts", "% vs/ts", "g/100g ts", "% (ts)"}
)
_SOLID_WET_CONC_UNITS: frozenset[str] = frozenset(
    {"g/kg", "mg/kg", "%", "% (w/w)", "%(w/w)"}
)


def _run_s5(rec: ColdDairyRecord, traces: list[dict[str, Any]]) -> None:
    # 1. VS expressed as % of TS when intra-panel TS is present in mg/L
    for panel_name in ("influent", "effluent"):
        panel: WaterQualityPanel = getattr(rec.common, panel_name)
        mv_vs = panel.VS
        mv_ts = panel.TS
        if mv_vs is None:
            continue
        u_vs = _clean_unit_text(mv_vs.unit).lower() if mv_vs.unit else ""
        is_pct_ts = (u_vs in _VS_PCT_TS_UNITS) or (
            mv_vs.basis == "TS" and (u_vs in ("%", "") or u_vs in _VS_PCT_TS_UNITS)
        )
        if (
            is_pct_ts
            and mv_ts is not None
            and mv_ts.value is not None
            and mv_ts.unit == "mg/L"
        ):
            ts_factor = float(mv_ts.value) / 100.0
            _apply_mv_transform(
                mv_vs,
                step="S5",
                field_path=f"common.{panel_name}.VS",
                traces=traces,
                factor=ts_factor,
                new_unit="mg/L",
                new_basis="total",
                reason=f"Converted VS from % TS to 'mg/L' using {panel_name} TS={mv_ts.value} mg/L",
            )
        elif (
            is_pct_ts
            and mv_ts is None
            and isinstance(rec.unit, U5_SolidProcessing)
            and rec.unit.solid_moisture_pct is not None
            and rec.unit.solid_moisture_pct.value is not None
        ):
            moisture = float(rec.unit.solid_moisture_pct.value)
            if 0.0 <= moisture < 100.0:
                # Express as g/kg dry matter (1% TS = 10 g/kg dry)
                _apply_mv_transform(
                    mv_vs,
                    step="S5",
                    field_path=f"common.{panel_name}.VS",
                    traces=traces,
                    factor=10.0,
                    new_unit="g/kg",
                    new_basis="dry",
                    reason=(
                        f"Converted solid VS from % TS to 'g/kg' (dry basis) with "
                        f"solid_moisture_pct={moisture}%"
                    ),
                )

    # 2. Wet-to-dry basis conversion on U5_SolidProcessing when intra-record moisture exists
    if (
        isinstance(rec.unit, U5_SolidProcessing)
        and rec.unit.solid_moisture_pct is not None
        and rec.unit.solid_moisture_pct.value is not None
    ):
        moisture = float(rec.unit.solid_moisture_pct.value)
        if 0.0 <= moisture < 100.0:
            f_dry = 1.0 - (moisture / 100.0)
            inv_dry = 1.0 / f_dry

            for panel_name in ("influent", "effluent"):
                panel = getattr(rec.common, panel_name)
                for metric in WATER_QUALITY_METRICS:
                    mv = getattr(panel, metric)
                    if mv is None or mv.basis != "wet" or not mv.unit:
                        continue
                    u_clean = _clean_unit_text(mv.unit).lower()
                    if u_clean in _SOLID_WET_CONC_UNITS:
                        _apply_mv_transform(
                            mv,
                            step="S5",
                            field_path=f"common.{panel_name}.{metric}",
                            traces=traces,
                            factor=inv_dry,
                            new_basis="dry",
                            reason=(
                                f"Converted wet-basis solid concentration ({mv.unit}) to dry basis "
                                f"using solid_moisture_pct={moisture}% (/(1 - M/100) = x{inv_dry:.4g})"
                            ),
                        )

            if (
                rec.unit.nh3_volatilization is not None
                and rec.unit.nh3_volatilization.basis == "wet"
                and rec.unit.nh3_volatilization.unit
                and _clean_unit_text(rec.unit.nh3_volatilization.unit).lower()
                in _SOLID_WET_CONC_UNITS
            ):
                _apply_mv_transform(
                    rec.unit.nh3_volatilization,
                    step="S5",
                    field_path="unit.nh3_volatilization",
                    traces=traces,
                    factor=inv_dry,
                    new_basis="dry",
                    reason=(
                        f"Converted wet-basis nh3_volatilization to dry basis using "
                        f"solid_moisture_pct={moisture}%"
                    ),
                )


# ---------------------------------------------------------------------------
# Stage S6: Semantic temperature interval mapping
# ---------------------------------------------------------------------------


def _lookup_semantic_temperature(
    raw_label: str, sem_map: Mapping[str, Any]
) -> tuple[str, float, tuple[float, float]] | None:
    cleaned = raw_label.strip()
    if not cleaned:
        return None
    norm_key = re.sub(r"[\s\-]+", "_", cleaned.lower())

    # 1. Direct lookup
    for candidate in (cleaned, cleaned.lower(), norm_key):
        if candidate in sem_map:
            entry = sem_map[candidate]
            rng = entry["range"]
            return (candidate, float(entry["midpoint"]), (float(rng[0]), float(rng[1])))

    # 2. Substring fallback (longest key first so "严冬" beats "冬季" and "room_temperature" beats "room_temp")
    lower_text = cleaned.lower()
    sorted_keys = sorted(sem_map.keys(), key=lambda k: len(str(k)), reverse=True)
    for key in sorted_keys:
        k_str = str(key)
        k_plain = k_str.lower().replace("_", " ")
        if k_str.lower() in lower_text or k_plain in lower_text:
            entry = sem_map[key]
            rng = entry["range"]
            return (k_str, float(entry["midpoint"]), (float(rng[0]), float(rng[1])))
    return None


def _run_s6(
    rec: ColdDairyRecord,
    cfg: Mapping[str, Any],
    traces: list[dict[str, Any]],
) -> None:
    if rec.common.water_temp_c is not None:
        return
    label = rec.common.semantic_temp_label
    if not label or not label.strip():
        return

    sem_map = cfg.get("semantic_temperatures", {})
    matched = _lookup_semantic_temperature(label, sem_map)
    if matched is None:
        return

    matched_key, midpoint, (lo, hi) = matched
    mv_temp = MeasuredValue(
        value=midpoint,
        unit="°C",
        stat="range",
        range=(lo, hi),
        source="assumed",
    )
    rec.common.water_temp_c = mv_temp
    traces.append(
        StandardizationTrace(
            step="S6",
            field="common.water_temp_c",
            before=None,
            after=_mv_state(mv_temp),
            reason=(
                f"Mapped semantic_temp_label={label!r} (key={matched_key!r}) "
                f"to midpoint={midpoint}°C, range=[{lo}, {hi}]°C"
            ),
        ).to_dict()
    )


# ---------------------------------------------------------------------------
# Stage S7: IPCC AR6 GWP100 alignment
# ---------------------------------------------------------------------------

_GHG_MASS_PREFIX_RE = re.compile(r"^\s*(Gg|Mg|kt|kg|t|g|mg)\b")
_GHG_MASS_TO_KG: dict[str, float] = {
    "mg": 1e-6,
    "g": 1e-3,
    "kg": 1.0,
    "t": 1000.0,
    "Mg": 1000.0,
    "kt": 1e6,
    "Gg": 1e6,
}


def _extract_ghg_mass_and_denom(unit: str | None) -> tuple[float, str] | None:
    """Parse leading mass unit factor (to kg) and normalized denominator (e.g. '/d', '/t milk') for GHG units."""
    if not unit:
        return (1.0, "")
    cleaned = _clean_unit_text(unit)
    m = _GHG_MASS_PREFIX_RE.match(cleaned)
    if not m:
        return None
    prefix = m.group(1)
    fac = _GHG_MASS_TO_KG.get(prefix) or _GHG_MASS_TO_KG.get(prefix.lower())
    if fac is None:
        return None
    rest = cleaned[m.end() :].strip()
    # Strip gas species label (CO2eq, CO2-eq, CO2e, CH4, N2O) to compare functional denominators
    rest = re.sub(
        r"(?i)^(?:CO2\s*-?\s*eq\.?|CO2e|CH4|N2O)\b\s*",
        "",
        rest,
    ).strip()
    return (fac, rest.lower())


def _run_s7(
    rec: ColdDairyRecord,
    cfg: Mapping[str, Any],
    traces: list[dict[str, Any]],
) -> None:
    if not isinstance(rec.unit, U7_GHG_LCA):
        return
    u7 = rec.unit
    if u7.gwp_version not in ("AR4", "AR5"):
        return

    old_ver = u7.gwp_version
    gwp_table = cfg.get("gwp_100", {})
    old_gwp = gwp_table.get(old_ver)
    ar6_gwp = gwp_table.get("AR6")
    if not old_gwp or not ar6_gwp:
        return

    old_ch4_gwp = float(old_gwp["CH4"])
    old_n2o_gwp = float(old_gwp["N2O"])
    ar6_ch4_gwp = float(ar6_gwp["CH4"])
    ar6_n2o_gwp = float(ar6_gwp["N2O"])

    if u7.co2eq_total is not None and u7.co2eq_total.value is not None:
        co2_parsed = _extract_ghg_mass_and_denom(u7.co2eq_total.unit)
        has_ch4 = u7.ch4_emission is not None and u7.ch4_emission.value is not None
        has_n2o = u7.n2o_emission is not None and u7.n2o_emission.value is not None

        if co2_parsed is not None and (has_ch4 or has_n2o):
            co2_to_kg, co2_denom = co2_parsed
            compatible = True
            ch4_in_co2_unit = 0.0
            n2o_in_co2_unit = 0.0

            if has_ch4 and u7.ch4_emission is not None and u7.ch4_emission.value is not None:
                ch4_parsed = _extract_ghg_mass_and_denom(u7.ch4_emission.unit)
                if ch4_parsed is None or (
                    co2_denom and ch4_parsed[1] and ch4_parsed[1] != co2_denom
                ):
                    compatible = False
                else:
                    ch4_in_co2_unit = float(u7.ch4_emission.value) * (
                        ch4_parsed[0] / co2_to_kg
                    )

            if has_n2o and u7.n2o_emission is not None and u7.n2o_emission.value is not None:
                n2o_parsed = _extract_ghg_mass_and_denom(u7.n2o_emission.unit)
                if n2o_parsed is None or (
                    co2_denom and n2o_parsed[1] and n2o_parsed[1] != co2_denom
                ):
                    compatible = False
                else:
                    n2o_in_co2_unit = float(u7.n2o_emission.value) * (
                        n2o_parsed[0] / co2_to_kg
                    )

            if compatible:
                old_non_co2 = (
                    ch4_in_co2_unit * old_ch4_gwp + n2o_in_co2_unit * old_n2o_gwp
                )
                new_non_co2 = (
                    ch4_in_co2_unit * ar6_ch4_gwp + n2o_in_co2_unit * ar6_n2o_gwp
                )
                old_total = float(u7.co2eq_total.value)

                # Preserve any invariant fossil/biogenic CO2 term (GWP=1 across AR4/AR5/AR6)
                if abs(old_total - old_non_co2) <= 0.01 * max(abs(old_total), 1e-9):
                    new_total = new_non_co2
                else:
                    new_total = old_total - old_non_co2 + new_non_co2

                mv_co2 = u7.co2eq_total
                before = _mv_state(mv_co2)
                mv_co2.snapshot_raw()
                scale_ratio = (
                    new_total / old_total if abs(old_total) > 1e-12 else 1.0
                )
                mv_co2.value = new_total
                if mv_co2.sd is not None and abs(old_total) > 1e-12:
                    mv_co2.sd = float(mv_co2.sd) * abs(scale_ratio)
                if mv_co2.range is not None and abs(old_total) > 1e-12:
                    r0, r1 = mv_co2.range
                    s0, s1 = float(r0) * scale_ratio, float(r1) * scale_ratio
                    mv_co2.range = (min(s0, s1), max(s0, s1))

                u7.gwp_version = "AR6"
                traces.append(
                    StandardizationTrace(
                        step="S7",
                        field="unit.co2eq_total",
                        before={"co2eq_total": before, "gwp_version": old_ver},
                        after={"co2eq_total": _mv_state(mv_co2), "gwp_version": "AR6"},
                        reason=(
                            f"Aligned GHG accounting from {old_ver} (CH4={old_ch4_gwp}, N2O={old_n2o_gwp}) "
                            f"to IPCC AR6 (CH4={ar6_ch4_gwp}, N2O={ar6_n2o_gwp})"
                        ),
                    ).to_dict()
                )
                return

        # Single-gas boundary fallback when ch4_emission & n2o_emission are absent
        boundary_txt = f"{u7.system_boundary or ''} {u7.co2eq_total.unit or ''}".lower()
        has_ch4_kw = ("ch4" in boundary_txt) or ("methane" in boundary_txt)
        has_n2o_kw = ("n2o" in boundary_txt) or ("nitrous" in boundary_txt)
        if has_ch4_kw and not has_n2o_kw and "co2+" not in boundary_txt:
            ratio = ar6_ch4_gwp / old_ch4_gwp
            _apply_mv_transform(
                u7.co2eq_total,
                step="S7",
                field_path="unit.co2eq_total",
                traces=traces,
                factor=ratio,
                reason=f"Scaled CH4-only CO2eq from {old_ver} to AR6 (x{ratio:.6g})",
            )
            u7.gwp_version = "AR6"
        elif has_n2o_kw and not has_ch4_kw:
            ratio = ar6_n2o_gwp / old_n2o_gwp
            _apply_mv_transform(
                u7.co2eq_total,
                step="S7",
                field_path="unit.co2eq_total",
                traces=traces,
                factor=ratio,
                reason=f"Scaled N2O-only CO2eq from {old_ver} to AR6 (x{ratio:.6g})",
            )
            u7.gwp_version = "AR6"


# ---------------------------------------------------------------------------
# Stage S8: Figure digitization provenance tagging
# ---------------------------------------------------------------------------


def iter_record_measured_values(
    rec: ColdDairyRecord,
) -> list[tuple[str, MeasuredValue]]:
    """Return `(dotted_field_path, MeasuredValue)` for all populated `MeasuredValue` objects on a record."""
    items: list[tuple[str, MeasuredValue]] = []

    # 1. CommonLayer scalar MeasuredValues
    for fname in type(rec.common).model_fields:
        if fname in ("influent", "effluent", "reported_removal_pct"):
            continue
        val = getattr(rec.common, fname)
        if isinstance(val, MeasuredValue):
            items.append((f"common.{fname}", val))

    # 2. Influent & effluent WaterQualityPanels
    for panel_name in ("influent", "effluent"):
        panel: WaterQualityPanel = getattr(rec.common, panel_name)
        for metric in WATER_QUALITY_METRICS:
            mv = getattr(panel, metric)
            if mv is not None:
                items.append((f"common.{panel_name}.{metric}", mv))

    # 3. Author-reported removal dict
    for metric_key, mv in rec.common.reported_removal_pct.items():
        if isinstance(mv, MeasuredValue):
            items.append((f"common.reported_removal_pct.{metric_key}", mv))

    # 4. UnitLayer MeasuredValues & dicts
    for fname in type(rec.unit).model_fields:
        val = getattr(rec.unit, fname)
        if isinstance(val, MeasuredValue):
            items.append((f"unit.{fname}", val))
        elif isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if isinstance(sub_v, MeasuredValue):
                    items.append((f"unit.{fname}.{sub_k}", sub_v))

    return items


def _run_s8(rec: ColdDairyRecord, traces: list[dict[str, Any]]) -> None:
    meta_loc = rec.meta.table_or_fig_id or ""
    for field_path, mv in iter_record_measured_values(rec):
        if mv.source != "reported":
            continue
        effective_loc = mv.loc if (mv.loc and mv.loc.strip()) else meta_loc
        if not effective_loc:
            continue
        if _FIG_MARKER_RE.search(effective_loc) and not _TABLE_MARKER_RE.search(effective_loc):
            _apply_mv_transform(
                mv,
                step="S8",
                field_path=field_path,
                traces=traces,
                factor=1.0,
                new_source="digitized",
                reason=f"Tagged figure-derived value (loc={effective_loc!r}) as source='digitized'",
            )


# ---------------------------------------------------------------------------
# Public Standardization Entry Point
# ---------------------------------------------------------------------------


def standardize_record(
    record: ColdDairyRecord,
    *,
    same_doc_records: Sequence[ColdDairyRecord] | None = None,
    impute_missing_tds: bool = False,
    thresholds: dict[str, Any] | None = None,
) -> tuple[ColdDairyRecord, list[dict[str, Any]]]:
    """Run non-destructive S1-S8 standardization on a deep copy of `record`.

    Never mutates `record` in place. Every modified `MeasuredValue` preserves its
    original pre-standardization payload in `mv.raw_snapshot`.

    Note: During Physics QC verification (`checker.py`), `impute_missing_tds` MUST remain
    `False` so derived TDS values are never checked against themselves.
    """
    cfg = thresholds if thresholds is not None else load_thresholds()
    rec = record.model_copy(deep=True)
    traces: list[dict[str, Any]] = []

    _run_s1(rec, traces)
    _run_s2(rec, cfg, traces)
    _run_s3(rec, cfg, traces)
    _run_s4a_and_s4(
        rec,
        same_doc_records=same_doc_records,
        impute_missing_tds=impute_missing_tds,
        cfg=cfg,
        traces=traces,
    )
    _run_s5(rec, traces)
    _run_s6(rec, cfg, traces)
    _run_s7(rec, cfg, traces)
    _run_s8(rec, traces)

    return rec, traces

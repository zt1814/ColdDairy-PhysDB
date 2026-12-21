"""Three-layer Pydantic v2 literature extraction schema for cold-region dairy wastewater (ES&T v3).

Layers:
  1. `MetaLayer`   — bibliographic & provenance metadata (`doc_id` -> `corpus_index.db`)
  2. `CommonLayer` — scenario/climate, herd/flow scale, operation, 21-metric `WaterQualityPanel`
                     (influent/effluent), and strictly separated `reported_removal_pct`
  3. `UnitLayer`   — 7 discriminated union process unit schemas (`U1`..`U7` on `unit_type`)

Top-level container `ColdDairyRecord` adds non-destructive Physics QC audit fields (`v1.1`).
`export_llm_extraction_schemas()` exports compact LLM Structured Output JSON Schemas excluding
internal QC audit fields and `raw_snapshot`.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .value_types import CompactMeasuredValue, MeasuredValue

WATER_QUALITY_METRICS: tuple[str, ...] = (
    "COD",
    "sCOD",
    "BOD5",
    "TS",
    "VS",
    "SS",
    "TN",
    "NH4_N",
    "NO3_N",
    "NO2_N",
    "TP",
    "PO4_P",
    "TDS",
    "EC",
    "pH",
    "alkalinity",
    "Cl",
    "Na",
    "SO4",
    "Cu",
    "Zn",
)

_CANONICAL_METRIC_BY_LOWER: dict[str, str] = {
    m.lower(): m for m in WATER_QUALITY_METRICS
}

_METRIC_ALIASES: dict[str, str] = {
    "tcod": "COD",
    "codcr": "COD",
    "cod_cr": "COD",
    "total_cod": "COD",
    "dcod": "sCOD",
    "fcod": "sCOD",
    "soluble_cod": "sCOD",
    "bod": "BOD5",
    "bod_5": "BOD5",
    "tss": "SS",
    "suspended_solids": "SS",
    "total_n": "TN",
    "total_nitrogen": "TN",
    "nh4-n": "NH4_N",
    "nh4+-n": "NH4_N",
    "nh4+_n": "NH4_N",
    "nh3-n": "NH4_N",
    "nh3_n": "NH4_N",
    "tan": "NH4_N",
    "nh4+": "NH4_N",
    "nh4": "NH4_N",
    "no3-n": "NO3_N",
    "no3--n": "NO3_N",
    "no3-_n": "NO3_N",
    "no3-": "NO3_N",
    "no3": "NO3_N",
    "no2-n": "NO2_N",
    "no2--n": "NO2_N",
    "no2-_n": "NO2_N",
    "no2-": "NO2_N",
    "no2": "NO2_N",
    "total_p": "TP",
    "total_phosphorus": "TP",
    "po4-p": "PO4_P",
    "po43--p": "PO4_P",
    "po43-_p": "PO4_P",
    "po4_3-_p": "PO4_P",
    "srp": "PO4_P",
    "drp": "PO4_P",
    "po43-": "PO4_P",
    "po4": "PO4_P",
    "alk": "alkalinity",
    "cl-": "Cl",
    "chloride": "Cl",
    "na+": "Na",
    "sodium": "Na",
    "so42-": "SO4",
    "so4-2": "SO4",
    "so4_2-": "SO4",
    "sulfate": "SO4",
    "sulphate": "SO4",
    "cu2+": "Cu",
    "copper": "Cu",
    "zn2+": "Zn",
    "zinc": "Zn",
}

_COLD_REGION_SUBSTRINGS_LOWER: tuple[str, ...] = (
    # English province / region / country / climate markers
    "inner mongolia",
    "nei mongol",
    "neimenggu",
    "heilongjiang",
    "heilong",
    "jilin",
    "liaoning",
    "xinjiang",
    "gansu",
    "ningxia",
    "qinghai",
    "hebei north",
    "northern hebei",
    "zhangjiakou",
    "chengde",
    "harbin",
    "changchun",
    "shenyang",
    "hohhot",
    "urumqi",
    "lanzhou",
    "yinchuan",
    "xining",
    "tibet",
    "xizang",
    "northeast china",
    "northwest china",
    "cold region",
    "cold-region",
    "cold climate",
    "alpine",
    "subarctic",
    "boreal",
    "canada",
    "alberta",
    "saskatchewan",
    "manitoba",
    "ontario",
    "quebec",
    "finland",
    "sweden",
    "norway",
    "iceland",
    "russia",
    "siberia",
    "hokkaido",
    "minnesota",
    "wisconsin",
    "north dakota",
    "south dakota",
    "montana",
    "vermont",
    "maine",
    # Chinese province / region / climate markers
    "内蒙古",
    "内蒙",
    "黑龙江",
    "吉林",
    "辽宁",
    "新疆",
    "甘肃",
    "宁夏",
    "青海",
    "冀北",
    "河北北部",
    "张家口",
    "承德",
    "哈尔滨",
    "长春",
    "沈阳",
    "呼和浩特",
    "包头",
    "鄂尔多斯",
    "通辽",
    "赤峰",
    "呼伦贝尔",
    "乌鲁木齐",
    "兰州",
    "银川",
    "西宁",
    "西藏",
    "东北",
    "西北",
    "寒区",
    "高寒",
    "严寒",
    "寒冷地区",
    "冰封",
    "加拿大",
    "北海道",
)

# Koppen cold continental / cold semi-arid / cold desert codes (case-insensitive word boundary)
_KOPPEN_COLD_CI_RE = re.compile(
    r"\b(?:Dwa|Dwb|Dwc|Dwd|Dfa|Dfb|Dfc|Dfd|Dsa|Dsb|Dsc|Dsd|BSk|BWk)\b",
    flags=re.IGNORECASE,
)
# Polar tundra / ice-cap Koppen codes kept case-sensitive so "et" (e.g., "et al.") never matches
_KOPPEN_POLAR_CS_RE = re.compile(r"\b(?:ET|EF)\b")

_INTERNAL_QC_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "qc_status",
        "qc_rules_failed",
        "qc_fixes",
        "qc_soft_flags",
        "qc_version",
        "raw_snapshot",
    }
)


def normalize_metric_name(name: str) -> str:
    """Normalize a water quality metric name or alias to canonical `WATER_QUALITY_METRICS` form.

    Unrecognized non-empty parameter names (e.g. `"VFA"`, `"TOC"`) are returned stripped.
    """
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Metric name must not be empty")
    if cleaned in WATER_QUALITY_METRICS:
        return cleaned
    lower = cleaned.lower()
    if lower in _CANONICAL_METRIC_BY_LOWER:
        return _CANONICAL_METRIC_BY_LOWER[lower]
    if lower in _METRIC_ALIASES:
        return _METRIC_ALIASES[lower]
    return cleaned


class _SchemaBase(BaseModel):
    """Shared base model tolerating explicit JSON nulls on optional defaulted fields."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def _drop_nulls_for_non_nullable_defaults(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        cleaned: dict[str, Any] = {}
        for k, v in data.items():
            if v is None and k in cls.model_fields:
                field_info = cls.model_fields[k]
                if not field_info.is_required() and (
                    field_info.default is not None
                    or field_info.default_factory is not None
                ):
                    continue
            cleaned[k] = v
        return cleaned


class MetaLayer(_SchemaBase):
    """Bibliographic provenance and experimental scale linking each record to `corpus_index.db`."""

    record_id: str
    doc_id: str
    doi_or_cnki_id: str | None = None
    title: str
    year: int | None = None
    journal_or_source: str | None = None
    lang: Literal["en", "zh"]
    table_or_fig_id: str | None = None
    scale: Literal["lab", "pilot", "full_scale", "unknown"] = "unknown"
    upstream_record_id: str | None = None
    extractor_model: str = "unspecified"


class WaterQualityPanel(_SchemaBase):
    """Standardized 21-metric dairy wastewater quality panel (organics, solids, N/P, salinity, metals)."""

    COD: MeasuredValue | None = None
    sCOD: MeasuredValue | None = None
    BOD5: MeasuredValue | None = None
    TS: MeasuredValue | None = None
    VS: MeasuredValue | None = None
    SS: MeasuredValue | None = None
    TN: MeasuredValue | None = None
    NH4_N: MeasuredValue | None = None
    NO3_N: MeasuredValue | None = None
    NO2_N: MeasuredValue | None = None
    TP: MeasuredValue | None = None
    PO4_P: MeasuredValue | None = None
    TDS: MeasuredValue | None = None
    EC: MeasuredValue | None = None
    pH: MeasuredValue | None = None
    alkalinity: MeasuredValue | None = None
    Cl: MeasuredValue | None = None
    Na: MeasuredValue | None = None
    SO4: MeasuredValue | None = None
    Cu: MeasuredValue | None = None
    Zn: MeasuredValue | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_alias_keys(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        remapped: dict[str, Any] = {}
        for raw_key, val in data.items():
            if isinstance(raw_key, str) and raw_key.strip():
                canonical = normalize_metric_name(raw_key)
                if canonical in WATER_QUALITY_METRICS:
                    if canonical not in remapped or remapped[canonical] is None:
                        remapped[canonical] = val
                    continue
            remapped[raw_key] = val
        return super()._drop_nulls_for_non_nullable_defaults(remapped)

    def get_metric(self, name: str) -> MeasuredValue | None:
        """Return the `MeasuredValue` for a canonical or aliased metric name, or `None` if absent/unknown."""
        if not name or not name.strip():
            return None
        canonical = normalize_metric_name(name)
        if canonical not in WATER_QUALITY_METRICS:
            return None
        return getattr(self, canonical)

    def set_metric(
        self,
        name: str,
        val: MeasuredValue | CompactMeasuredValue | Mapping[str, Any] | float | int | None,
    ) -> None:
        """Set a canonical or aliased metric on this panel; raises `KeyError` if not in the 21 metrics."""
        canonical = normalize_metric_name(name) if name and name.strip() else ""
        if canonical not in WATER_QUALITY_METRICS:
            raise KeyError(
                f"Unknown water quality metric {name!r}; expected one of {WATER_QUALITY_METRICS}"
            )
        coerced = (
            None
            if val is None or isinstance(val, MeasuredValue)
            else MeasuredValue.model_validate(val)
        )
        if isinstance(val, MeasuredValue):
            coerced = val
        setattr(self, canonical, coerced)

    def present_metrics(self) -> dict[str, MeasuredValue]:
        """Return all non-None metrics on this panel in canonical `WATER_QUALITY_METRICS` order."""
        out: dict[str, MeasuredValue] = {}
        for metric in WATER_QUALITY_METRICS:
            mv = getattr(self, metric)
            if mv is not None:
                out[metric] = mv
        return out


def _has_cold_region_marker(*texts: str | None) -> bool:
    for text in texts:
        if not text:
            continue
        lower = text.lower()
        if any(marker in lower for marker in _COLD_REGION_SUBSTRINGS_LOWER):
            return True
        if _KOPPEN_COLD_CI_RE.search(text) or _KOPPEN_POLAR_CS_RE.search(text):
            return True
    return False


class CommonLayer(_SchemaBase):
    """Cross-unit scenario, climate, farm scale, operating regime, influent/effluent, and removal."""

    # Scenario & climate
    country: str | None = None
    region_or_province: str | None = None
    climate_zone: str | None = None
    freezing_days: MeasuredValue | None = None
    mean_annual_temp_c: MeasuredValue | None = None
    is_cold_region: bool | None = None

    # Farm scale & manure collection
    herd_size_heads: MeasuredValue | None = None
    flow_m3_d: MeasuredValue | None = None
    manure_collection: Literal[
        "dry_scrape",
        "flush",
        "mechanical_scraper",
        "mixed",
        "unknown",
    ] = "unknown"

    # Operating conditions
    water_temp_c: MeasuredValue | None = None
    air_temp_c: MeasuredValue | None = None
    semantic_temp_label: str | None = None
    hrt_d: MeasuredValue | None = None
    srt_d: MeasuredValue | None = None
    olr: MeasuredValue | None = None
    mass_load_reported: MeasuredValue | None = None
    mass_load_metric: str = "COD"
    dilution_or_chemical_precip: bool = False
    operation_days: MeasuredValue | None = None
    is_steady_state: bool | None = None

    # Water quality & strictly separated author-reported removal percentages
    influent: WaterQualityPanel = Field(default_factory=WaterQualityPanel)
    effluent: WaterQualityPanel = Field(default_factory=WaterQualityPanel)
    reported_removal_pct: dict[str, MeasuredValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _post_normalize_and_derive_cold_region(self) -> CommonLayer:
        # Normalize mass_load_metric to canonical metric name if applicable
        if self.mass_load_metric and self.mass_load_metric.strip():
            norm_load_metric = normalize_metric_name(self.mass_load_metric)
            if norm_load_metric != self.mass_load_metric:
                object.__setattr__(self, "mass_load_metric", norm_load_metric)

        # Normalize reported_removal_pct keys to canonical metric names without mutating values
        if self.reported_removal_pct:
            normalized_removals: dict[str, MeasuredValue] = {}
            changed = False
            for raw_k, mv in self.reported_removal_pct.items():
                norm_k = normalize_metric_name(raw_k)
                if norm_k != raw_k:
                    changed = True
                normalized_removals[norm_k] = mv
            if changed:
                object.__setattr__(self, "reported_removal_pct", normalized_removals)

        # Auto-derive is_cold_region ONLY when None
        if self.is_cold_region is None:
            fd_val = (
                self.freezing_days.value
                if self.freezing_days is not None
                else None
            )
            mat_val = (
                self.mean_annual_temp_c.value
                if self.mean_annual_temp_c is not None
                else None
            )
            has_cold_marker = _has_cold_region_marker(
                self.region_or_province,
                self.climate_zone,
                self.country,
            )

            if (
                (fd_val is not None and fd_val >= 90.0)
                or (mat_val is not None and mat_val <= 8.0)
                or has_cold_marker
            ):
                object.__setattr__(self, "is_cold_region", True)
            elif mat_val is not None and mat_val >= 15.0 and (
                fd_val is None or fd_val < 30.0
            ):
                object.__setattr__(self, "is_cold_region", False)

        return self


# ---------------------------------------------------------------------------
# UnitLayer: 7 discriminated union process unit schemas (U1 .. U7)
# ---------------------------------------------------------------------------


class U1_Anaerobic(_SchemaBase):
    """U1: Anaerobic digestion / biogas reactors (CSTR, USR, UASB, IC, AnMBR, covered lagoon AD, BMP)."""

    unit_type: Literal["U1"] = "U1"
    reactor_type: str | None = None
    volume_m3: MeasuredValue | None = None
    biogas_production: MeasuredValue | None = None
    ch4_pct: MeasuredValue | None = None
    co2_pct: MeasuredValue | None = None
    bmp_or_smy: MeasuredValue | None = None
    gas_temp_c: float | None = None
    gas_pressure_kpa: float | None = None
    is_stp_declared: bool | None = None
    vfa: MeasuredValue | None = None
    vfa_alk_ratio: MeasuredValue | None = None
    heating_insulation_mode: Literal[
        "active_heating",
        "passive_insulation",
        "unheated",
        "solar_assisted",
        "chp_heat_recovery",
        "unknown",
    ] = "unknown"
    energy_input: MeasuredValue | None = None


class U2_PondStorage(_SchemaBase):
    """U2: Slurry storage ponds, lagoons, overwinter freeze-storage, and surface GHG flux."""

    unit_type: Literal["U2"] = "U2"
    pond_depth_m: MeasuredValue | None = None
    surface_area_m2: MeasuredValue | None = None
    volume_m3: MeasuredValue | None = None
    ice_thickness_m: MeasuredValue | None = None
    storage_days: MeasuredValue | None = None
    cover_type: Literal[
        "open",
        "straw_crust",
        "natural_crust",
        "hdpe_geomembrane",
        "floating_cover",
        "ice_cover",
        "unknown",
    ] = "unknown"
    scum_coverage_pct: MeasuredValue | None = None
    ch4_flux: MeasuredValue | None = None
    n2o_flux: MeasuredValue | None = None
    flux_measurement_method: Literal[
        "static_chamber",
        "dynamic_chamber",
        "micrometeorological",
        "eddy_covariance",
        "ipcc_tier",
        "unknown",
    ] = "unknown"
    mcf: MeasuredValue | None = None


class U3_BioNutrientRemoval(_SchemaBase):
    """U3: Aerobic / anoxic biological carbon & nutrient removal (A/O, A2O, SBR, MBR, biofilm, CW)."""

    unit_type: Literal["U3"] = "U3"
    process_type: str | None = None
    volume_m3: MeasuredValue | None = None
    do_mg_l: MeasuredValue | None = None
    cn_ratio: MeasuredValue | None = None
    recycle_ratio: MeasuredValue | None = None
    nitrification_rate: MeasuredValue | None = None
    denitrification_rate: MeasuredValue | None = None
    mlss: MeasuredValue | None = None
    mlvss: MeasuredValue | None = None
    arrhenius_theta: MeasuredValue | None = None


class U4_BioDesalination(_SchemaBase):
    """U4: Sulfate-reducing bacteria (SRB) / biological desalination & salt-ion attenuation."""

    unit_type: Literal["U4"] = "U4"
    inoculum_or_srb_source: str | None = None
    electron_donor: str | None = None
    volume_m3: MeasuredValue | None = None
    cod_so4_ratio: MeasuredValue | None = None
    so4_removal_pct: MeasuredValue | None = None
    sulfide_or_h2s: MeasuredValue | None = None
    tds_removal_pct: MeasuredValue | None = None
    ec_removal_pct: MeasuredValue | None = None
    acclimation_days: MeasuredValue | None = None


class U5_SolidProcessing(_SchemaBase):
    """U5: Solid-liquid separation, manure drying, bedding recovery, and aerobic composting."""

    unit_type: Literal["U5"] = "U5"
    separation_equipment: str | None = None
    solid_moisture_pct: MeasuredValue | None = None
    drying_or_compost_mode: str | None = None
    peak_temp_c: MeasuredValue | None = None
    composting_days: MeasuredValue | None = None
    gi_pct: MeasuredValue | None = None
    cn_ratio: MeasuredValue | None = None
    nh3_volatilization: MeasuredValue | None = None


class U6_LandApplication(_SchemaBase):
    """U6: Farmland return / fertigation, fresh-water blending, soil salinization, and crop response."""

    unit_type: Literal["U6"] = "U6"
    crop_type: str | None = None
    application_quota: MeasuredValue | None = None
    irrigation_mode: Literal[
        "drip",
        "sprinkler",
        "furrow",
        "flood_open",
        "subsurface",
        "injection",
        "unknown",
    ] = "unknown"
    application_season: Literal[
        "spring",
        "summer",
        "autumn",
        "winter_frozen",
        "growing_season",
        "unknown",
    ] = "unknown"
    blend_ratio_wastewater_to_fresh: MeasuredValue | None = None
    freshwater_tds: MeasuredValue | None = None
    blended_tds: MeasuredValue | None = None
    soil_ece: MeasuredValue | None = None
    soil_sar: MeasuredValue | None = None
    soil_esp: MeasuredValue | None = None
    soil_cl: MeasuredValue | None = None
    groundwater_depth_m: MeasuredValue | None = None
    leaching_quota: MeasuredValue | None = None
    crop_yield: MeasuredValue | None = None
    monitoring_years: MeasuredValue | None = None


class U7_GHG_LCA(_SchemaBase):
    """U7: Farm/chain-wide greenhouse gas accounting and Life Cycle Assessment (LCA)."""

    unit_type: Literal["U7"] = "U7"
    system_boundary: str | None = None
    functional_unit: str | None = None
    emission_factors: dict[str, MeasuredValue] = Field(default_factory=dict)
    ef_source: Literal[
        "IPCC_2006",
        "IPCC_2019",
        "measured",
        "mixed",
        "literature",
        "unknown",
    ] = "unknown"
    gwp_version: Literal["AR4", "AR5", "AR6", "unknown"] = "unknown"
    ch4_emission: MeasuredValue | None = None
    n2o_emission: MeasuredValue | None = None
    co2eq_total: MeasuredValue | None = None
    net_carbon_emission: MeasuredValue | None = None


UnitLayer = Annotated[
    Union[
        U1_Anaerobic,
        U2_PondStorage,
        U3_BioNutrientRemoval,
        U4_BioDesalination,
        U5_SolidProcessing,
        U6_LandApplication,
        U7_GHG_LCA,
    ],
    Field(discriminator="unit_type"),
]

UNIT_MODELS: dict[str, type[_SchemaBase]] = {
    "U1": U1_Anaerobic,
    "U2": U2_PondStorage,
    "U3": U3_BioNutrientRemoval,
    "U4": U4_BioDesalination,
    "U5": U5_SolidProcessing,
    "U6": U6_LandApplication,
    "U7": U7_GHG_LCA,
}


# ---------------------------------------------------------------------------
# Top-level record & compact LLM extraction wrappers
# ---------------------------------------------------------------------------


class ColdDairyRecord(_SchemaBase):
    """Complete three-layer literature extraction record with Physics QC v1.1 audit fields."""

    meta: MetaLayer
    common: CommonLayer
    unit: UnitLayer
    qc_status: Literal["unverified", "pass", "fixable", "flag"] = "unverified"
    qc_rules_failed: list[str] = Field(default_factory=list)
    qc_fixes: list[dict[str, Any]] = Field(default_factory=list)
    qc_soft_flags: list[str] = Field(default_factory=list)
    qc_version: str = "v1.1"


class ColdDairyExtractionRecord(_SchemaBase):
    """LLM Structured Output extraction record (excludes internal `qc_*` audit fields)."""

    meta: MetaLayer
    common: CommonLayer
    unit: UnitLayer

    def to_record(self) -> ColdDairyRecord:
        """Promote this raw LLM extraction record into a full `ColdDairyRecord`."""
        return ColdDairyRecord(
            meta=self.meta,
            common=self.common,
            unit=self.unit,
        )


class ColdDairyExtractionBatch(_SchemaBase):
    """Object-rooted batch container of extraction records for LLM Structured Outputs."""

    records: list[ColdDairyExtractionRecord] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_bare_list(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"records": data}
        return super()._drop_nulls_for_non_nullable_defaults(data)

    def to_records(self) -> list[ColdDairyRecord]:
        """Convert all extracted items into `ColdDairyRecord` instances."""
        return [item.to_record() for item in self.records]


def _strip_internal_qc_fields_and_compact_mv(
    raw_schema: dict[str, Any],
    compact_mv_def: dict[str, Any],
) -> dict[str, Any]:
    """Replace `$defs.MeasuredValue` with `CompactMeasuredValue` and scrub any internal QC keys."""
    schema = copy.deepcopy(raw_schema)

    def _scrub(node: Any) -> None:
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                for key in list(props.keys()):
                    if key in _INTERNAL_QC_SCHEMA_KEYS:
                        del props[key]
            req = node.get("required")
            if isinstance(req, list):
                node["required"] = [k for k in req if k not in _INTERNAL_QC_SCHEMA_KEYS]
            for val in node.values():
                _scrub(val)
        elif isinstance(node, list):
            for item in node:
                _scrub(item)

    if "$defs" in schema and "MeasuredValue" in schema["$defs"]:
        schema["$defs"]["MeasuredValue"] = copy.deepcopy(compact_mv_def)

    _scrub(schema)
    return schema


def export_llm_extraction_schemas() -> dict[str, dict[str, Any]]:
    """Return compact LLM Structured Output JSON Schemas excluding internal QC & `raw_snapshot` fields.

    Keys returned:
      - `"CompactMeasuredValue"`: compact measurement schema (`val`, `u`, `b`, `stat`, `sd`, `rng`, `src`, `loc`)
      - `"ColdDairyExtractionBatch"`: multi-record extraction batch (`records: list[ColdDairyExtractionRecord]`)
      - `"U1"` .. `"U7"`: per-unit compact schemas for `U1_Anaerobic` .. `U7_GHG_LCA`
    """
    compact_mv_schema = CompactMeasuredValue.model_json_schema()
    compact_mv_def = {
        k: v for k, v in compact_mv_schema.items() if k != "$defs"
    }

    schemas: dict[str, dict[str, Any]] = {
        "CompactMeasuredValue": _strip_internal_qc_fields_and_compact_mv(
            compact_mv_schema, compact_mv_def
        ),
        "ColdDairyExtractionBatch": _strip_internal_qc_fields_and_compact_mv(
            ColdDairyExtractionBatch.model_json_schema(), compact_mv_def
        ),
    }

    for unit_code, unit_cls in UNIT_MODELS.items():
        schemas[unit_code] = _strip_internal_qc_fields_and_compact_mv(
            unit_cls.model_json_schema(), compact_mv_def
        )

    return schemas

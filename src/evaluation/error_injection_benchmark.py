"""Phase 2 Synthetic Error Injection & Clean Gold Recall/FPR Benchmark for PhysicsQCEngine (v1.1).

Constructs:
  1. 56 physically self-consistent Clean Gold `ColdDairyRecord` objects (8 per unit U1..U7)
     covering English & Chinese records, cold & warm regimes, multi-temperature Arrhenius C2 pairs,
     anaerobic ammonification (negative NH4_N removal C1 exemption), U4 SRB bio-desalination (45%+
     TDS/SO4 removal A6 exemption), U6 freshwater-wastewater linear mixing closure (B7), and two
     5-stage serial treatment trains `U5 -> U1 -> U2 -> U3 -> U6` (`upstream_record_id`, A5),
     backed by generated Markdown pipe-table texts so D1 actively verifies 100% of reported values.
  2. Deterministic `seed=202604` 5-category synthetic error injector generating 120 mutated records
     (24 per category across Categories 1-5) testing both `fixable` auto-repairs (and verifying
     post-repair `qc_status == "pass"`) and `flag` violations.
  3. Tolerance sensitivity scan across `tolerance_scale in (0.5, 0.75, 1.0, 1.25, 1.5)` for Fig. 2c.

Writes `paper_est_v3/evaluation/injection_recall_report.json`.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src.physics_qc import (
    ALL_RULE_IDS,
    PhysicsQCEngine,
    RecordQCReport,
    iter_record_measured_values,
)
from src.schema import (
    ColdDairyRecord,
    CommonLayer,
    MeasuredValue,
    MetaLayer,
    U1_Anaerobic,
    U2_PondStorage,
    U3_BioNutrientRemoval,
    U4_BioDesalination,
    U5_SolidProcessing,
    U6_LandApplication,
    U7_GHG_LCA,
    WaterQualityPanel,
)

BENCHMARK_SEED = 202604
TOLERANCE_SCAN_SCALES: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)

CATEGORY_METADATA: dict[str, dict[str, Any]] = {
    "cat1_np_ion_element_confusion": {
        "label": "Category 1: N/P Ion-Mass vs Element-Mass Confusion",
        "target_rules": ["A1", "A2"],
        "description": (
            "English NO3_N*4.43, NO2_N*3.29, PO4_P*3.06 stoichiometric ion-mass confusion "
            "(fixable via A1/A2) and Chinese undeclared N-basis sum > TN*1.15 (flag via A1)."
        ),
    },
    "cat2_unit_magnitude_and_ec_shift": {
        "label": "Category 2: Order-of-Magnitude (x1000 / /1000) & EC Unit Mislabeling",
        "target_rules": ["C4", "B5", "A7"],
        "description": (
            "EC in uS/cm or mS/m mislabeled as mS/cm alongside TDS, raw influent COD in g/L "
            "mislabeled as mg/L (fixable via C4), and mass_load_reported x1000/div1000 vs Q*C (fixable via A7)."
        ),
    },
    "cat3_removal_concentration_mismatch": {
        "label": "Category 3: Reported Removal vs Influent/Effluent Concentration Mismatch",
        "target_rules": ["B1", "C1"],
        "description": (
            "Tampered reported_removal_pct (+15..+30 pct pts, flag via B1), residual ratio C_out/C_in*100 "
            "reported as removal (fixable via B1), and impossible removal >105% (flag via C1/B1)."
        ),
    },
    "cat4_salt_conservation_and_hierarchy_inversion": {
        "label": "Category 4: Non-Desalination Spurious Salt Removal & Component Hierarchy Inversion",
        "target_rules": ["A6", "B4"],
        "description": (
            "Non-U4 units (U1/U2/U3) claiming 40%-65% TDS/EC removal without dilution/chemical dosing "
            "(flag via A6), and sCOD > COD*1.25, BOD5 > COD*1.20, VS > TS*1.20, MLVSS > MLSS*1.20 (flag via B4)."
        ),
    },
    "cat5_serial_mismatch_and_blending_violation": {
        "label": "Category 5: Serial Effluent->Influent Mismatch & U6 Blending End-Member Violation",
        "target_rules": ["A5", "B7"],
        "description": (
            "Downstream influent COD/TDS/TN perturbed by +/-45% vs linked upstream effluent (flag via A5), "
            "and U6 blended_tds outside [C_fresh, C_ww] or violating linear mixing ratio by >30% (flag via B7)."
        ),
    },
}


@dataclass
class InjectedCase:
    """Container pairing a mutated `ColdDairyRecord` with its ground-truth injection provenance."""

    case_id: str
    category: str
    subtype: str
    base_record_id: str
    expected_status: str  # "fixable" or "flag"
    expected_rules: tuple[str, ...]
    mutated_record: ColdDairyRecord
    doc_text_override: str
    mutation_summary: str


def _mv(
    val: float,
    unit: str | None = None,
    *,
    basis: Any = None,
    loc: str = "Table 1",
    source: str = "reported",
) -> MeasuredValue:
    return MeasuredValue(
        value=round(float(val), 4),
        unit=unit,
        basis=basis,
        loc=loc,
        source=source,  # type: ignore[arg-type]
    )


def _pct_rem(c_in: float, c_out: float, offset_pts: float = 0.0) -> float:
    return round((c_in - c_out) / c_in * 100.0 + offset_pts, 2)


def render_backing_markdown_for_records(
    doc_id: str, records: Sequence[ColdDairyRecord]
) -> str:
    """Synthesize realistic pipe-formatted Markdown tables containing all reported values for D1."""
    lines: list[str] = [
        f"# Source Document {doc_id}",
        "",
        "**Table 1.** Experimental operating conditions and wastewater characteristics.",
        "",
        "| Record | Field | Value | Unit |",
        "| --- | --- | --- | --- |",
    ]
    for rec in records:
        for field_path, mv in iter_record_measured_values(rec):
            if mv.source != "reported" or mv.value is None:
                continue
            u_str = mv.unit or "-"
            # Format cleanly without losing precision needed by D1's tight matcher
            v_str = f"{mv.value:.6f}".rstrip("0").rstrip(".")
            lines.append(f"| {rec.meta.record_id} | {field_path} | {v_str} | {u_str} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Clean Gold Dataset Builder (56 physically self-consistent records)
# ---------------------------------------------------------------------------


def build_clean_gold_records() -> tuple[list[ColdDairyRecord], dict[str, str]]:
    """Construct 56 physically self-consistent Clean Gold `ColdDairyRecord` objects (8 per U1..U7)
    and their backing Markdown table map `doc_text_overrides` for D1 provenance verification.
    """
    records: list[ColdDairyRecord] = []

    # ------------------------------------------------------------------
    # Part A: Two complete 5-stage serial trains: U5 -> U1 -> U2 -> U3 -> U6 (10 records)
    # ------------------------------------------------------------------
    for train_idx, (lang, doc_id, region, is_cold, cod_raw, tn_raw, tds_raw) in enumerate(
        [
            ("zh", "gold_doc_train_zh", "内蒙古呼和浩特", True, 32000.0, 1450.0, 5440.0),
            ("en", "gold_doc_train_en", "Wisconsin, USA", True, 26500.0, 1180.0, 4800.0),
        ],
        start=1,
    ):
        tag = f"t{train_idx}"
        ec_raw = round(tds_raw / 640.0, 3)

        # Stage 1: U5 Solid-liquid separation (screw press)
        u5_id = f"gold_u5_{train_idx:02d}"
        cod_u5_out = round(cod_raw * 0.72, 1)
        tn_u5_out = round(tn_raw * 0.86, 1)
        nh4_u5_in = round(tn_raw * 0.52, 1)
        nh4_u5_out = round(tn_u5_out * 0.58, 1)
        tp_u5_in = 240.0 + 25.0 * train_idx
        tp_u5_out = round(tp_u5_in * 0.75, 1)
        tds_u5_out = round(tds_raw * 0.96, 1)
        ec_u5_out = round(tds_u5_out / 640.0, 3)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=u5_id,
                    doc_id=doc_id,
                    doi_or_cnki_id=f"10.1021/est.gold.train{train_idx}",
                    title=f"Full-chain cold-region dairy wastewater treatment train {train_idx}",
                    year=2024 + train_idx,
                    journal_or_source="Environmental Science & Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                ),
                common=CommonLayer(
                    country="China" if lang == "zh" else "USA",
                    region_or_province=region,
                    is_cold_region=is_cold,
                    herd_size_heads=_mv(1800 * train_idx, "heads"),
                    flow_m3_d=_mv(120.0 * train_idx, "m³/d"),
                    manure_collection="mechanical_scraper",
                    water_temp_c=_mv(8.5 + 1.5 * train_idx, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_raw, "mg/L"),
                        sCOD=_mv(round(cod_raw * 0.42, 1), "mg/L"),
                        TS=_mv(round(cod_raw * 1.35, 1), "mg/L"),
                        VS=_mv(round(cod_raw * 0.98, 1), "mg/L"),
                        TN=_mv(tn_raw, "mg/L"),
                        NH4_N=_mv(nh4_u5_in, "mg/L"),
                        TP=_mv(tp_u5_in, "mg/L"),
                        PO4_P=_mv(round(tp_u5_in * 0.55, 1), "mg/L"),
                        TDS=_mv(tds_raw, "mg/L"),
                        EC=_mv(ec_raw, "mS/cm"),
                        pH=_mv(7.3, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_u5_out, "mg/L"),
                        sCOD=_mv(round(cod_u5_out * 0.56, 1), "mg/L"),
                        TS=_mv(round(cod_u5_out * 1.15, 1), "mg/L"),
                        VS=_mv(round(cod_u5_out * 0.80, 1), "mg/L"),
                        TN=_mv(tn_u5_out, "mg/L"),
                        NH4_N=_mv(nh4_u5_out, "mg/L"),
                        TP=_mv(tp_u5_out, "mg/L"),
                        PO4_P=_mv(round(tp_u5_out * 0.65, 1), "mg/L"),
                        TDS=_mv(tds_u5_out, "mg/L"),
                        EC=_mv(ec_u5_out, "mS/cm"),
                        pH=_mv(7.4, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_raw, cod_u5_out), "%"),
                    },
                ),
                unit=U5_SolidProcessing(
                    unit_type="U5",
                    separation_equipment="screw_press",
                    solid_moisture_pct=_mv(68.5, "%"),
                    gi_pct=_mv(86.0, "%"),
                ),
            )
        )

        # Stage 2: U1 Anaerobic digester (upstream = u5_id, negative NH4_N removal via ammonification!)
        u1_id = f"gold_u1_{train_idx:02d}"
        cod_u1_in = round(cod_u5_out * 0.99, 1)  # <1.5% boundary jitter for A5
        cod_u1_out = round(cod_u1_in * 0.28, 1)
        tn_u1_in = round(tn_u5_out * 0.995, 1)
        tn_u1_out = round(tn_u1_in * 0.94, 1)
        nh4_u1_in = round(nh4_u5_out * 1.005, 1)
        # Organic N ammonification increases NH4_N by ~25% while staying <= TN_out * 0.92
        nh4_u1_out = round(min(tn_u1_out * 0.86, nh4_u1_in * 1.26), 1)
        tp_u1_in = tp_u5_out
        tp_u1_out = round(tp_u1_in * 0.93, 1)
        tds_u1_in = tds_u5_out
        tds_u1_out = round(tds_u1_in * 0.95, 1)
        ec_u1_in = round(tds_u1_in / 640.0, 3)
        ec_u1_out = round(tds_u1_out / 640.0, 3)
        q_u1 = 120.0 * train_idx
        hrt_u1 = 20.0
        vol_u1 = q_u1 * hrt_u1
        olr_u1 = round((q_u1 * (cod_u1_in / 1000.0)) / vol_u1, 3)
        load_u1 = round(q_u1 * cod_u1_in / 1000.0, 2)
        # Realistic CH4 yield ~ 0.27 L CH4 / g COD removed -> biogas at 60% CH4
        cod_rem_kg_d = q_u1 * (cod_u1_in - cod_u1_out) / 1000.0
        biogas_m3_d = round((cod_rem_kg_d * 0.27) / 0.60, 1)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=u1_id,
                    doc_id=doc_id,
                    doi_or_cnki_id=f"10.1021/est.gold.train{train_idx}",
                    title=f"Full-chain cold-region dairy wastewater treatment train {train_idx}",
                    year=2024 + train_idx,
                    journal_or_source="Environmental Science & Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                    upstream_record_id=u5_id,
                ),
                common=CommonLayer(
                    country="China" if lang == "zh" else "USA",
                    region_or_province=region,
                    is_cold_region=is_cold,
                    flow_m3_d=_mv(q_u1, "m³/d"),
                    water_temp_c=_mv(36.0 + 0.5 * train_idx, "°C"),
                    air_temp_c=_mv(-11.0 - train_idx, "°C"),
                    hrt_d=_mv(hrt_u1, "d"),
                    olr=_mv(olr_u1, "kg/(m³·d)"),
                    mass_load_reported=_mv(load_u1, "kg/d"),
                    mass_load_metric="COD",
                    influent=WaterQualityPanel(
                        COD=_mv(cod_u1_in, "mg/L"),
                        sCOD=_mv(round(cod_u1_in * 0.55, 1), "mg/L"),
                        TS=_mv(round(cod_u1_in * 1.15, 1), "mg/L"),
                        VS=_mv(round(cod_u1_in * 0.80, 1), "mg/L"),
                        TN=_mv(tn_u1_in, "mg/L"),
                        NH4_N=_mv(nh4_u1_in, "mg/L"),
                        TP=_mv(tp_u1_in, "mg/L"),
                        PO4_P=_mv(round(tp_u1_in * 0.64, 1), "mg/L"),
                        TDS=_mv(tds_u1_in, "mg/L"),
                        EC=_mv(ec_u1_in, "mS/cm"),
                        pH=_mv(7.4, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_u1_out, "mg/L"),
                        sCOD=_mv(round(cod_u1_out * 0.48, 1), "mg/L"),
                        TS=_mv(round(cod_u1_out * 1.30, 1), "mg/L"),
                        VS=_mv(round(cod_u1_out * 0.78, 1), "mg/L"),
                        TN=_mv(tn_u1_out, "mg/L"),
                        NH4_N=_mv(nh4_u1_out, "mg/L"),
                        TP=_mv(tp_u1_out, "mg/L"),
                        PO4_P=_mv(round(tp_u1_out * 0.72, 1), "mg/L"),
                        TDS=_mv(tds_u1_out, "mg/L"),
                        EC=_mv(ec_u1_out, "mS/cm"),
                        pH=_mv(7.7, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_u1_in, cod_u1_out), "%"),
                    },
                ),
                unit=U1_Anaerobic(
                    unit_type="U1",
                    reactor_type="CSTR",
                    volume_m3=_mv(vol_u1, "m³"),
                    biogas_production=_mv(biogas_m3_d, "m³/d"),
                    ch4_pct=_mv(60.0, "%"),
                    co2_pct=_mv(36.0, "%"),
                    is_stp_declared=True,
                    vfa=_mv(420.0, "mg/L"),
                    heating_insulation_mode="active_heating",
                ),
            )
        )

        # Stage 3: U2 Winter storage pond (upstream = u1_id)
        u2_id = f"gold_u2_{train_idx:02d}"
        cod_u2_in = round(cod_u1_out * 0.99, 1)
        cod_u2_out = round(cod_u2_in * 0.82, 1)
        tn_u2_in = round(tn_u1_out * 0.99, 1)
        tn_u2_out = round(tn_u2_in * 0.88, 1)
        nh4_u2_in = round(nh4_u1_out * 0.99, 1)
        nh4_u2_out = round(nh4_u2_in * 0.85, 1)
        tp_u2_in = tp_u1_out
        tp_u2_out = round(tp_u2_in * 0.86, 1)
        tds_u2_in = tds_u1_out
        tds_u2_out = round(tds_u2_in * 0.94, 1)  # 6% <= 15% conservative salt bound
        ec_u2_in = round(tds_u2_in / 640.0, 3)
        ec_u2_out = round(tds_u2_out / 640.0, 3)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=u2_id,
                    doc_id=doc_id,
                    doi_or_cnki_id=f"10.1021/est.gold.train{train_idx}",
                    title=f"Full-chain cold-region dairy wastewater treatment train {train_idx}",
                    year=2024 + train_idx,
                    journal_or_source="Environmental Science & Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                    upstream_record_id=u1_id,
                ),
                common=CommonLayer(
                    country="China" if lang == "zh" else "USA",
                    region_or_province=region,
                    is_cold_region=is_cold,
                    flow_m3_d=_mv(q_u1, "m³/d"),
                    water_temp_c=_mv(2.5 + 0.5 * train_idx, "°C"),
                    air_temp_c=_mv(-9.0 - train_idx, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_u2_in, "mg/L"),
                        sCOD=_mv(round(cod_u2_in * 0.48, 1), "mg/L"),
                        TN=_mv(tn_u2_in, "mg/L"),
                        NH4_N=_mv(nh4_u2_in, "mg/L"),
                        TP=_mv(tp_u2_in, "mg/L"),
                        TDS=_mv(tds_u2_in, "mg/L"),
                        EC=_mv(ec_u2_in, "mS/cm"),
                        pH=_mv(7.7, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_u2_out, "mg/L"),
                        sCOD=_mv(round(cod_u2_out * 0.45, 1), "mg/L"),
                        TN=_mv(tn_u2_out, "mg/L"),
                        NH4_N=_mv(nh4_u2_out, "mg/L"),
                        TP=_mv(tp_u2_out, "mg/L"),
                        TDS=_mv(tds_u2_out, "mg/L"),
                        EC=_mv(ec_u2_out, "mS/cm"),
                        pH=_mv(7.8, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_u2_in, cod_u2_out), "%"),
                    },
                ),
                unit=U2_PondStorage(
                    unit_type="U2",
                    pond_depth_m=_mv(4.5, "m"),
                    surface_area_m2=_mv(3200.0 * train_idx, "m²"),
                    ice_thickness_m=_mv(0.42, "m"),
                    storage_days=_mv(120.0, "d"),
                    cover_type="ice_cover" if train_idx == 1 else "straw_crust",
                    ch4_flux=_mv(2.4 * train_idx, "g/(m²·d)"),
                    mcf=_mv(0.14, None),
                ),
            )
        )

        # Stage 4: U3 Biological nutrient removal A2/O or SBR (upstream = u2_id)
        u3_id = f"gold_u3_{train_idx:02d}"
        cod_u3_in = round(cod_u2_out * 0.99, 1)
        cod_u3_out = round(cod_u3_in * 0.16, 1)
        tn_u3_in = round(tn_u2_out * 0.99, 1)
        tn_u3_out = round(tn_u3_in * 0.22, 1)
        nh4_u3_in = round(nh4_u2_out * 0.99, 1)
        nh4_u3_out = round(tn_u3_out * 0.24, 1)
        no3_u3_out = round(tn_u3_out * 0.68, 1)
        no2_u3_out = round(tn_u3_out * 0.05, 1)
        tp_u3_in = tp_u2_out
        tp_u3_out = round(tp_u3_in * 0.28, 1)
        po4_u3_out = round(tp_u3_out * 0.96, 1)
        tds_u3_in = tds_u2_out
        tds_u3_out = round(tds_u3_in * 0.93, 1)
        ec_u3_in = round(tds_u3_in / 640.0, 3)
        ec_u3_out = round(tds_u3_out / 640.0, 3)
        hrt_u3 = 2.5
        vol_u3 = q_u1 * hrt_u3

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=u3_id,
                    doc_id=doc_id,
                    doi_or_cnki_id=f"10.1021/est.gold.train{train_idx}",
                    title=f"Full-chain cold-region dairy wastewater treatment train {train_idx}",
                    year=2024 + train_idx,
                    journal_or_source="Environmental Science & Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                    upstream_record_id=u2_id,
                ),
                common=CommonLayer(
                    country="China" if lang == "zh" else "USA",
                    region_or_province=region,
                    is_cold_region=is_cold,
                    flow_m3_d=_mv(q_u1, "m³/d"),
                    water_temp_c=_mv(14.0 + train_idx, "°C"),
                    hrt_d=_mv(hrt_u3, "d"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_u3_in, "mg/L"),
                        sCOD=_mv(round(cod_u3_in * 0.45, 1), "mg/L"),
                        BOD5=_mv(round(cod_u3_in * 0.48, 1), "mg/L"),
                        TN=_mv(tn_u3_in, "mg/L"),
                        NH4_N=_mv(nh4_u3_in, "mg/L"),
                        NO3_N=_mv(8.0, "mg/L", basis="N_element"),
                        TP=_mv(tp_u3_in, "mg/L"),
                        PO4_P=_mv(round(tp_u3_in * 0.72, 1), "mg/L", basis="P_element"),
                        TDS=_mv(tds_u3_in, "mg/L"),
                        EC=_mv(ec_u3_in, "mS/cm"),
                        pH=_mv(7.8, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_u3_out, "mg/L"),
                        sCOD=_mv(round(cod_u3_out * 0.52, 1), "mg/L"),
                        BOD5=_mv(round(cod_u3_out * 0.36, 1), "mg/L"),
                        TN=_mv(tn_u3_out, "mg/L"),
                        NH4_N=_mv(nh4_u3_out, "mg/L"),
                        NO3_N=_mv(no3_u3_out, "mg/L"),
                        NO2_N=_mv(no2_u3_out, "mg/L"),
                        TP=_mv(tp_u3_out, "mg/L"),
                        PO4_P=_mv(po4_u3_out, "mg/L"),
                        TDS=_mv(tds_u3_out, "mg/L"),
                        EC=_mv(ec_u3_out, "mS/cm"),
                        pH=_mv(7.5, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_u3_in, cod_u3_out), "%"),
                        "TN": _mv(_pct_rem(tn_u3_in, tn_u3_out), "%"),
                    },
                ),
                unit=U3_BioNutrientRemoval(
                    unit_type="U3",
                    process_type="A2/O" if train_idx == 1 else "SBR",
                    volume_m3=_mv(vol_u3, "m³"),
                    do_mg_l=_mv(2.4, "mg/L"),
                    mlss=_mv(4200.0, "mg/L"),
                    mlvss=_mv(3150.0, "mg/L"),
                    arrhenius_theta=_mv(1.072, None),
                ),
            )
        )

        # Stage 5: U6 Land application with linear freshwater blending (upstream = u3_id)
        u6_id = f"gold_u6_{train_idx:02d}"
        cod_u6_in = round(cod_u3_out * 0.99, 1)
        tn_u6_in = round(tn_u3_out * 0.99, 1)
        tp_u6_in = tp_u3_out
        tds_u6_in = tds_u3_out
        ec_u6_in = round(tds_u6_in / 640.0, 3)
        r_blend = 0.5 if train_idx == 1 else 0.25
        c_fresh = 380.0 if train_idx == 1 else 320.0
        c_blend = round((r_blend * tds_u6_in + c_fresh) / (1.0 + r_blend), 2)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=u6_id,
                    doc_id=doc_id,
                    doi_or_cnki_id=f"10.1021/est.gold.train{train_idx}",
                    title=f"Full-chain cold-region dairy wastewater treatment train {train_idx}",
                    year=2024 + train_idx,
                    journal_or_source="Environmental Science & Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                    upstream_record_id=u3_id,
                ),
                common=CommonLayer(
                    country="China" if lang == "zh" else "USA",
                    region_or_province=region,
                    is_cold_region=is_cold,
                    water_temp_c=_mv(16.0 + train_idx, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_u6_in, "mg/L"),
                        TN=_mv(tn_u6_in, "mg/L"),
                        NH4_N=_mv(nh4_u3_out, "mg/L"),
                        TP=_mv(tp_u6_in, "mg/L"),
                        TDS=_mv(tds_u6_in, "mg/L"),
                        EC=_mv(ec_u6_in, "mS/cm"),
                        pH=_mv(7.5, None),
                    ),
                ),
                unit=U6_LandApplication(
                    unit_type="U6",
                    crop_type="silage_maize" if train_idx == 1 else "alfalfa",
                    application_quota=_mv(450.0 * train_idx, "m³/ha"),
                    irrigation_mode="drip" if train_idx == 1 else "sprinkler",
                    application_season="spring" if train_idx == 1 else "growing_season",
                    blend_ratio_wastewater_to_fresh=_mv(r_blend, "ratio"),
                    freshwater_tds=_mv(c_fresh, "mg/L"),
                    blended_tds=_mv(c_blend, "mg/L"),
                    soil_ece=_mv(2.1, "mS/cm"),
                    soil_sar=_mv(4.6, None),
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part B: 6 additional U1 records (gold_u1_03 .. gold_u1_08), including C2 multi-temp pair
    # ------------------------------------------------------------------
    u1_specs = [
        # Same-doc multi-temperature pair on gold_doc_u1_pair (8C vs 35C, theta ~ 1.048)
        ("gold_u1_03", "gold_doc_u1_pair", "en", "lab", True, "Alberta, Canada", 14200.0, 720.0, 8.0, 25.0, 0.082),
        ("gold_u1_04", "gold_doc_u1_pair", "en", "lab", True, "Alberta, Canada", 14200.0, 720.0, 35.0, 25.0, 0.288),
        ("gold_u1_05", "gold_doc_u1_05", "zh", "pilot", True, "黑龙江哈尔滨", 18600.0, 910.0, 22.0, 18.0, 0.215),
        ("gold_u1_06", "gold_doc_u1_06", "en", "full_scale", False, "California, USA", 21400.0, 1040.0, 37.5, 20.0, 0.305),
        ("gold_u1_07", "gold_doc_u1_07", "en", "pilot", True, "Ontario, Canada", 11800.0, 610.0, 15.0, 16.0, 0.165),
        ("gold_u1_08", "gold_doc_u1_08", "zh", "full_scale", True, "宁夏银川", 24800.0, 1260.0, 38.0, 22.0, 0.295),
    ]
    for idx, (rid, did, lang, scale, cold, reg, cod_in, tn_in, tw, hrt, smy) in enumerate(u1_specs, start=3):
        cod_out = round(cod_in * (0.42 if tw < 16.0 else 0.26), 1)
        tn_out = round(tn_in * 0.95, 1)
        nh4_in = round(tn_in * 0.54, 1)
        nh4_out = round(tn_out * 0.80, 1)  # negative NH4_N removal (ammonification)
        tp_in = round(130.0 + 18.0 * idx, 1)
        tp_out = round(tp_in * 0.92, 1)
        tds_in = round(3100.0 + 260.0 * idx, 1)
        tds_out = round(tds_in * 0.95, 1)
        q_val = round(0.02 * idx if scale == "lab" else 35.0 * idx, 4)
        vol_val = round(q_val * hrt, 4)
        olr_val = round((q_val * (cod_in / 1000.0)) / vol_val, 4)
        # Add realistic minor 3.1 pct-pt author rounding on gold_u1_08 (passes 1.0x tol=5.0, flags 0.5x tol=2.5)
        rem_offset = 3.1 if rid == "gold_u1_08" else 0.0
        # Add realistic minor 8.2% mass_load rounding on gold_u1_07 (passes 1.0x tol=15%, flags 0.5x tol=7.5%)
        load_mult = 1.082 if rid == "gold_u1_07" else 1.0
        load_val = round((q_val * cod_in / 1000.0) * load_mult, 5)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=did,
                    doi_or_cnki_id=f"10.1016/j.watres.2024.{100 + idx}",
                    title=f"Anaerobic digestion study {rid}",
                    year=2023,
                    journal_or_source="Water Research",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale=scale,  # type: ignore[arg-type]
                ),
                common=CommonLayer(
                    region_or_province=reg,
                    is_cold_region=cold,
                    flow_m3_d=_mv(q_val, "m³/d"),
                    water_temp_c=_mv(tw, "°C"),
                    hrt_d=_mv(hrt, "d"),
                    olr=_mv(olr_val, "kg/(m³·d)"),
                    mass_load_reported=_mv(load_val, "kg/d"),
                    mass_load_metric="COD",
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        sCOD=_mv(round(cod_in * 0.46, 1), "mg/L"),
                        BOD5=_mv(round(cod_in * 0.50, 1), "mg/L"),
                        TS=_mv(round(cod_in * 1.28, 1), "mg/L"),
                        VS=_mv(round(cod_in * 0.92, 1), "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(nh4_in, "mg/L"),
                        TP=_mv(tp_in, "mg/L"),
                        PO4_P=_mv(round(tp_in * 0.62, 1), "mg/L"),
                        TDS=_mv(tds_in, "mg/L"),
                        EC=_mv(round(tds_in / 640.0, 3), "mS/cm"),
                        pH=_mv(7.2, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_out, "mg/L"),
                        sCOD=_mv(round(cod_out * 0.44, 1), "mg/L"),
                        BOD5=_mv(round(cod_out * 0.38, 1), "mg/L"),
                        TS=_mv(round(cod_out * 1.35, 1), "mg/L"),
                        VS=_mv(round(cod_out * 0.84, 1), "mg/L"),
                        TN=_mv(tn_out, "mg/L"),
                        NH4_N=_mv(nh4_out, "mg/L"),
                        TP=_mv(tp_out, "mg/L"),
                        PO4_P=_mv(round(tp_out * 0.70, 1), "mg/L"),
                        TDS=_mv(tds_out, "mg/L"),
                        EC=_mv(round(tds_out / 640.0, 3), "mS/cm"),
                        pH=_mv(7.6, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_in, cod_out, rem_offset), "%"),
                    },
                ),
                unit=U1_Anaerobic(
                    unit_type="U1",
                    reactor_type="CSTR",
                    volume_m3=_mv(vol_val, "m³"),
                    bmp_or_smy=_mv(smy, "L CH4/g VS", basis="VS"),
                    ch4_pct=_mv(58.5, "%"),
                    co2_pct=_mv(37.5, "%"),
                    is_stp_declared=True,
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part C: 6 additional U2 Pond/Lagoon records (gold_u2_03 .. gold_u2_08)
    # ------------------------------------------------------------------
    u2_specs = [
        ("gold_u2_03", "en", "full_scale", True, "Manitoba, Canada", 7600.0, 520.0, 1.8, "ice_cover", 0.08, 1.4),
        ("gold_u2_04", "zh", "full_scale", True, "内蒙古通辽", 9200.0, 640.0, 3.2, "natural_crust", 0.15, 2.9),
        ("gold_u2_05", "en", "pilot", True, "Minnesota, USA", 6400.0, 450.0, 11.0, "straw_crust", 0.24, 5.6),
        ("gold_u2_06", "en", "full_scale", False, "Texas, USA", 8300.0, 580.0, 24.5, "open", 0.62, 19.5),
        ("gold_u2_07", "zh", "full_scale", True, "吉林长春", 10500.0, 710.0, 4.0, "hdpe_geomembrane", 0.10, 1.1),
        ("gold_u2_08", "en", "full_scale", True, "Finland", 5800.0, 390.0, 6.5, "floating_cover", 0.12, 2.2),
    ]
    for idx, (rid, lang, scale, cold, reg, cod_in, tn_in, tw, cov, mcf_v, flux_v) in enumerate(u2_specs, start=3):
        cod_out = round(cod_in * 0.68, 1)
        tn_out = round(tn_in * 0.79, 1)
        tds_in = round(2900.0 + 210.0 * idx, 1)
        tds_out = round(tds_in * 0.93, 1)
        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=f"gold_doc_{rid}",
                    doi_or_cnki_id=f"10.1016/j.scitotenv.2024.{200 + idx}",
                    title=f"Dairy wastewater storage lagoon evaluation {rid}",
                    year=2024,
                    journal_or_source="Science of the Total Environment",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale=scale,  # type: ignore[arg-type]
                ),
                common=CommonLayer(
                    region_or_province=reg,
                    is_cold_region=cold,
                    flow_m3_d=_mv(65.0 + 10.0 * idx, "m³/d"),
                    water_temp_c=_mv(tw, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        sCOD=_mv(round(cod_in * 0.45, 1), "mg/L"),
                        BOD5=_mv(round(cod_in * 0.44, 1), "mg/L"),
                        TS=_mv(round(cod_in * 1.30, 1), "mg/L"),
                        VS=_mv(round(cod_in * 0.85, 1), "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(round(tn_in * 0.68, 1), "mg/L"),
                        TP=_mv(95.0 + 6.0 * idx, "mg/L"),
                        TDS=_mv(tds_in, "mg/L"),
                        EC=_mv(round(tds_in / 640.0, 3), "mS/cm"),
                        pH=_mv(7.6, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_out, "mg/L"),
                        sCOD=_mv(round(cod_out * 0.43, 1), "mg/L"),
                        BOD5=_mv(round(cod_out * 0.40, 1), "mg/L"),
                        TS=_mv(round(cod_out * 1.28, 1), "mg/L"),
                        VS=_mv(round(cod_out * 0.80, 1), "mg/L"),
                        TN=_mv(tn_out, "mg/L"),
                        NH4_N=_mv(round(tn_out * 0.65, 1), "mg/L"),
                        TP=_mv(round((95.0 + 6.0 * idx) * 0.82, 1), "mg/L"),
                        TDS=_mv(tds_out, "mg/L"),
                        EC=_mv(round(tds_out / 640.0, 3), "mS/cm"),
                        pH=_mv(7.8, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_in, cod_out), "%"),
                    },
                ),
                unit=U2_PondStorage(
                    unit_type="U2",
                    pond_depth_m=_mv(3.8, "m"),
                    surface_area_m2=_mv(2400.0, "m²"),
                    storage_days=_mv(90.0 + 10.0 * idx, "d"),
                    cover_type=cov,  # type: ignore[arg-type]
                    ch4_flux=_mv(flux_v, "g/(m²·d)"),
                    mcf=_mv(mcf_v, None),
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part D: 6 additional U3 Nutrient Removal records (gold_u3_03 .. gold_u3_08), with 2 C2 pairs
    # ------------------------------------------------------------------
    u3_specs = [
        # Pair 1 on gold_doc_u3_pair1: 7C vs 25C (dt=18, theta=1.072 -> ratio=3.495)
        ("gold_u3_03", "gold_doc_u3_pair1", "en", "lab", True, "Sweden", "MBBR", 2400.0, 260.0, 7.0, 0.042, 0.080),
        ("gold_u3_04", "gold_doc_u3_pair1", "en", "lab", True, "Sweden", "MBBR", 2400.0, 260.0, 25.0, 0.147, 0.280),
        # Pair 2 on gold_doc_u3_pair2: 9C vs 27C (dt=18, theta=1.080 -> ratio=3.996)
        ("gold_u3_05", "gold_doc_u3_pair2", "zh", "pilot", True, "辽宁沈阳", "SBR", 3100.0, 340.0, 9.0, 0.036, 0.072),
        ("gold_u3_06", "gold_doc_u3_pair2", "zh", "pilot", True, "辽宁沈阳", "SBR", 3100.0, 340.0, 27.0, 0.144, 0.288),
        ("gold_u3_07", "gold_doc_u3_07", "en", "pilot", False, "Netherlands", "anammox_SBR", 1650.0, 420.0, 28.0, 0.210, 0.350),
        ("gold_u3_08", "gold_doc_u3_08", "en", "full_scale", True, "Hokkaido, Japan", "A/O", 2850.0, 295.0, 12.5, 0.068, 0.135),
    ]
    for idx, (rid, did, lang, scale, cold, reg, proc, cod_in, tn_in, tw, k_nit, k_denit) in enumerate(u3_specs, start=3):
        cod_out = round(cod_in * (0.24 if tw < 12.0 else 0.14), 1)
        tn_out = round(tn_in * (0.36 if tw < 12.0 else 0.20), 1)
        # Mineral-dominated effluent panel so N/P closure is tight (<2% organic N/P in effluent)
        nh4_out = round(tn_out * 0.20, 2)
        no3_out = round(tn_out * 0.72, 2)
        no2_out = round(tn_out * 0.06, 2)
        tp_in = round(52.0 + 5.0 * idx, 1)
        tp_out = round(tp_in * 0.35, 2)
        po4_out = round(tp_out * 0.97, 2)
        tds_in = round(2650.0 + 180.0 * idx, 1)
        tds_out = round(tds_in * 0.94, 1)
        q_val = 24.0 + 4.0 * idx
        hrt_val = 1.5
        vol_val = round(q_val * hrt_val, 2)
        rem_offset = -2.9 if rid == "gold_u3_08" else 0.0  # passes 1.0x (5.0), flags 0.5x (2.5)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=did,
                    doi_or_cnki_id=f"10.1016/j.biortech.2025.{300 + idx}",
                    title=f"Biological nitrogen and phosphorus removal {rid}",
                    year=2025,
                    journal_or_source="Bioresource Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale=scale,  # type: ignore[arg-type]
                ),
                common=CommonLayer(
                    region_or_province=reg,
                    is_cold_region=cold,
                    flow_m3_d=_mv(q_val, "m³/d"),
                    water_temp_c=_mv(tw, "°C"),
                    hrt_d=_mv(hrt_val, "d"),
                    mass_load_reported=_mv(round(q_val * cod_in / 1000.0, 3), "kg/d"),
                    mass_load_metric="COD",
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        sCOD=_mv(round(cod_in * 0.54, 1), "mg/L"),
                        BOD5=_mv(round(cod_in * 0.52, 1), "mg/L"),
                        TS=_mv(round(cod_in * 1.40, 1), "mg/L"),
                        VS=_mv(round(cod_in * 0.88, 1), "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(round(tn_in * 0.72, 1), "mg/L"),
                        NO3_N=_mv(round(tn_in * 0.04, 2), "mg/L"),
                        NO2_N=_mv(round(tn_in * 0.01, 2), "mg/L"),
                        TP=_mv(tp_in, "mg/L"),
                        PO4_P=_mv(round(tp_in * 0.76, 2), "mg/L"),
                        TDS=_mv(tds_in, "mg/L"),
                        EC=_mv(round(tds_in / 640.0, 3), "mS/cm"),
                        pH=_mv(7.7, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_out, "mg/L"),
                        sCOD=_mv(round(cod_out * 0.55, 1), "mg/L"),
                        BOD5=_mv(round(cod_out * 0.35, 1), "mg/L"),
                        TN=_mv(tn_out, "mg/L"),
                        NH4_N=_mv(nh4_out, "mg/L"),
                        NO3_N=_mv(no3_out, "mg/L"),
                        NO2_N=_mv(no2_out, "mg/L"),
                        TP=_mv(tp_out, "mg/L"),
                        PO4_P=_mv(po4_out, "mg/L"),
                        TDS=_mv(tds_out, "mg/L"),
                        EC=_mv(round(tds_out / 640.0, 3), "mS/cm"),
                        pH=_mv(7.4, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_in, cod_out, rem_offset), "%"),
                        "TN": _mv(_pct_rem(tn_in, tn_out), "%"),
                    },
                ),
                unit=U3_BioNutrientRemoval(
                    unit_type="U3",
                    process_type=proc,
                    volume_m3=_mv(vol_val, "m³"),
                    do_mg_l=_mv(2.2, "mg/L"),
                    nitrification_rate=_mv(k_nit, "kg N/(m³·d)"),
                    denitrification_rate=_mv(k_denit, "kg N/(m³·d)"),
                    mlss=_mv(3800.0 + 100.0 * idx, "mg/L"),
                    mlvss=_mv(round((3800.0 + 100.0 * idx) * 0.76, 1), "mg/L"),
                    arrhenius_theta=_mv(1.075, None),
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part E: 8 U4 SRB Bio-desalination records (gold_u4_01 .. gold_u4_08) with ~45% salt/SO4 removal
    # ------------------------------------------------------------------
    for idx in range(1, 9):
        rid = f"gold_u4_{idx:02d}"
        lang = "zh" if idx in (1, 4, 7) else "en"
        cold = idx % 2 == 1
        cod_in = 4200.0 + 360.0 * idx
        cod_out = round(cod_in * 0.34, 1)
        tn_in = 310.0 + 28.0 * idx
        tn_out = round(tn_in * 0.74, 1)
        tds_in = 5800.0 + 480.0 * idx
        # Valid 45% TDS/EC removal on U4 desalination unit (exempt from A6 15% non-desalination cap)
        tds_rem_frac = 0.45
        tds_out = round(tds_in * (1.0 - tds_rem_frac), 1)
        so4_in = 1450.0 + 110.0 * idx
        so4_out = round(so4_in * 0.32, 1)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=f"gold_doc_{rid}",
                    doi_or_cnki_id=f"10.1021/acs.est.2025.{400 + idx}",
                    title=f"SRB biological desalination and sulfate attenuation {rid}",
                    year=2025,
                    journal_or_source="Environmental Science & Technology",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="pilot" if idx % 2 == 0 else "lab",
                ),
                common=CommonLayer(
                    region_or_province="内蒙古巴彦淖尔" if lang == "zh" else "Saskatchewan, Canada",
                    is_cold_region=cold,
                    flow_m3_d=_mv(1.5 * idx, "m³/d"),
                    water_temp_c=_mv(13.0 + 2.2 * idx, "°C"),
                    hrt_d=_mv(3.0, "d"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        sCOD=_mv(round(cod_in * 0.62, 1), "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(round(tn_in * 0.65, 1), "mg/L"),
                        TP=_mv(64.0 + 4.0 * idx, "mg/L"),
                        TDS=_mv(tds_in, "mg/L"),
                        EC=_mv(round(tds_in / 650.0, 3), "mS/cm"),
                        SO4=_mv(so4_in, "mg/L"),
                        pH=_mv(7.3, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_out, "mg/L"),
                        sCOD=_mv(round(cod_out * 0.55, 1), "mg/L"),
                        TN=_mv(tn_out, "mg/L"),
                        NH4_N=_mv(round(tn_out * 0.72, 1), "mg/L"),
                        TP=_mv(round((64.0 + 4.0 * idx) * 0.80, 1), "mg/L"),
                        TDS=_mv(tds_out, "mg/L"),
                        EC=_mv(round(tds_out / 650.0, 3), "mS/cm"),
                        SO4=_mv(so4_out, "mg/L"),
                        pH=_mv(7.8, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_in, cod_out), "%"),
                        "TDS": _mv(_pct_rem(tds_in, tds_out), "%"),
                        "SO4": _mv(_pct_rem(so4_in, so4_out), "%"),
                    },
                ),
                unit=U4_BioDesalination(
                    unit_type="U4",
                    inoculum_or_srb_source="cold_tolerant_SRB_consortium",
                    electron_donor="lactate_and_vfa",
                    volume_m3=_mv(4.5 * idx, "m³"),
                    cod_so4_ratio=_mv(round(cod_in / so4_in, 2), None),
                    so4_removal_pct=_mv(_pct_rem(so4_in, so4_out), "%"),
                    tds_removal_pct=_mv(_pct_rem(tds_in, tds_out), "%"),
                    ec_removal_pct=_mv(45.0, "%"),
                    sulfide_or_h2s=_mv(48.0, "mg/L"),
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part F: 6 additional U5 Solid Processing records (gold_u5_03 .. gold_u5_08)
    # ------------------------------------------------------------------
    for idx in range(3, 9):
        rid = f"gold_u5_{idx:02d}"
        lang = "zh" if idx in (3, 6) else "en"
        cod_in = 36000.0 + 2400.0 * idx
        cod_out = round(cod_in * 0.64, 1)
        tn_in = 1620.0 + 95.0 * idx
        tn_out = round(tn_in * 0.78, 1)
        tds_in = 4900.0 + 220.0 * idx
        tds_out = round(tds_in * 0.94, 1)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=f"gold_doc_{rid}",
                    doi_or_cnki_id=f"10.1016/j.wasman.2024.{500 + idx}",
                    title=f"Dairy manure solid-liquid separation and biodrying {rid}",
                    year=2024,
                    journal_or_source="Waste Management",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale" if idx % 2 == 0 else "pilot",
                ),
                common=CommonLayer(
                    region_or_province="内蒙古赤峰" if lang == "zh" else "Quebec, Canada",
                    is_cold_region=True,
                    flow_m3_d=_mv(45.0 + 5.0 * idx, "m³/d"),
                    water_temp_c=_mv(10.0 + 1.8 * idx, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        sCOD=_mv(round(cod_in * 0.38, 1), "mg/L"),
                        TS=_mv(round(cod_in * 1.42, 1), "mg/L"),
                        VS=_mv(round(cod_in * 1.02, 1), "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(round(tn_in * 0.52, 1), "mg/L"),
                        TP=_mv(280.0 + 15.0 * idx, "mg/L"),
                        TDS=_mv(tds_in, "mg/L"),
                        EC=_mv(round(tds_in / 640.0, 3), "mS/cm"),
                        pH=_mv(7.4, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_out, "mg/L"),
                        sCOD=_mv(round(cod_out * 0.52, 1), "mg/L"),
                        TS=_mv(round(cod_out * 1.18, 1), "mg/L"),
                        VS=_mv(round(cod_out * 0.82, 1), "mg/L"),
                        TN=_mv(tn_out, "mg/L"),
                        NH4_N=_mv(round(tn_out * 0.60, 1), "mg/L"),
                        TP=_mv(round((280.0 + 15.0 * idx) * 0.68, 1), "mg/L"),
                        TDS=_mv(tds_out, "mg/L"),
                        EC=_mv(round(tds_out / 640.0, 3), "mS/cm"),
                        pH=_mv(7.5, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_in, cod_out), "%"),
                        "TS": _mv(
                            _pct_rem(round(cod_in * 1.42, 1), round(cod_out * 1.18, 1)),
                            "%",
                        ),
                    },
                ),
                unit=U5_SolidProcessing(
                    unit_type="U5",
                    separation_equipment="decanter_centrifuge" if idx % 2 == 0 else "screw_press",
                    solid_moisture_pct=_mv(62.0 + idx, "%"),
                    drying_or_compost_mode="aerobic_biodrying",
                    peak_temp_c=_mv(58.0 + idx, "°C"),
                    composting_days=_mv(28.0, "d"),
                    gi_pct=_mv(88.0 + idx, "%"),
                    cn_ratio=_mv(22.5, None),
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part G: 6 additional U6 Land Application records (gold_u6_03 .. gold_u6_08)
    # ------------------------------------------------------------------
    for idx in range(3, 9):
        rid = f"gold_u6_{idx:02d}"
        lang = "zh" if idx in (3, 5, 8) else "en"
        cod_in = 950.0 + 140.0 * idx
        tn_in = 165.0 + 22.0 * idx
        tds_ww = 2800.0 + 280.0 * idx
        c_fresh = 300.0 + 25.0 * idx
        r_ratio = round(0.20 + 0.15 * (idx - 2), 2)
        c_expected = (r_ratio * tds_ww + c_fresh) / (1.0 + r_ratio)
        # Add minor 6.2% field mixing deviation on gold_u6_08 (passes 1.0x tol=10%, flags 0.5x tol=5%)
        c_blended = round(c_expected * (1.062 if rid == "gold_u6_08" else 1.0), 2)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=f"gold_doc_{rid}",
                    doi_or_cnki_id=f"10.1016/j.agwat.2025.{600 + idx}",
                    title=f"Digested dairy effluent fertigation and soil salinity balance {rid}",
                    year=2025,
                    journal_or_source="Agricultural Water Management",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                ),
                common=CommonLayer(
                    region_or_province="内蒙古鄂尔多斯" if lang == "zh" else "Idaho, USA",
                    is_cold_region=True,
                    water_temp_c=_mv(15.0 + 1.4 * idx, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        sCOD=_mv(round(cod_in * 0.52, 1), "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(round(tn_in * 0.58, 1), "mg/L"),
                        NO3_N=_mv(round(tn_in * 0.28, 1), "mg/L"),
                        TP=_mv(32.0 + 3.0 * idx, "mg/L"),
                        PO4_P=_mv(round((32.0 + 3.0 * idx) * 0.82, 1), "mg/L"),
                        TDS=_mv(tds_ww, "mg/L"),
                        EC=_mv(round(tds_ww / 640.0, 3), "mS/cm"),
                        pH=_mv(7.6, None),
                    ),
                ),
                unit=U6_LandApplication(
                    unit_type="U6",
                    crop_type="silage_maize",
                    application_quota=_mv(360.0 + 30.0 * idx, "m³/ha"),
                    irrigation_mode="drip" if idx % 2 == 0 else "subsurface",
                    application_season="growing_season",
                    blend_ratio_wastewater_to_fresh=_mv(r_ratio, "ratio"),
                    freshwater_tds=_mv(c_fresh, "mg/L"),
                    blended_tds=_mv(c_blended, "mg/L"),
                    soil_ece=_mv(1.8 + 0.15 * idx, "mS/cm"),
                    soil_sar=_mv(3.9 + 0.3 * idx, None),
                ),
            )
        )

    # ------------------------------------------------------------------
    # Part H: 8 U7 Farm/Chain GHG & LCA records (gold_u7_01 .. gold_u7_08)
    # ------------------------------------------------------------------
    for idx in range(1, 9):
        rid = f"gold_u7_{idx:02d}"
        lang = "zh" if idx in (2, 5, 8) else "en"
        cod_in = 15400.0 + 1350.0 * idx
        cod_out = round(cod_in * 0.22, 1)
        tn_in = 840.0 + 68.0 * idx
        tn_out = round(tn_in * 0.35, 1)
        tds_in = 3950.0 + 230.0 * idx
        tds_out = round(tds_in * 0.94, 1)

        records.append(
            ColdDairyRecord(
                meta=MetaLayer(
                    record_id=rid,
                    doc_id=f"gold_doc_{rid}",
                    doi_or_cnki_id=f"10.1016/j.jclepro.2025.{700 + idx}",
                    title=f"Life cycle greenhouse gas accounting of cold-region dairy manure chain {rid}",
                    year=2025,
                    journal_or_source="Journal of Cleaner Production",
                    lang=lang,  # type: ignore[arg-type]
                    table_or_fig_id="Table 1",
                    scale="full_scale",
                ),
                common=CommonLayer(
                    region_or_province="内蒙古呼伦贝尔" if lang == "zh" else "Norway",
                    is_cold_region=True,
                    herd_size_heads=_mv(1200.0 + 250.0 * idx, "heads"),
                    flow_m3_d=_mv(85.0 + 12.0 * idx, "m³/d"),
                    water_temp_c=_mv(11.0 + 1.9 * idx, "°C"),
                    influent=WaterQualityPanel(
                        COD=_mv(cod_in, "mg/L"),
                        TN=_mv(tn_in, "mg/L"),
                        NH4_N=_mv(round(tn_in * 0.56, 1), "mg/L"),
                        TP=_mv(145.0 + 10.0 * idx, "mg/L"),
                        TDS=_mv(tds_in, "mg/L"),
                        EC=_mv(round(tds_in / 640.0, 3), "mS/cm"),
                        pH=_mv(7.4, None),
                    ),
                    effluent=WaterQualityPanel(
                        COD=_mv(cod_out, "mg/L"),
                        TN=_mv(tn_out, "mg/L"),
                        NH4_N=_mv(round(tn_out * 0.42, 1), "mg/L"),
                        TP=_mv(round((145.0 + 10.0 * idx) * 0.38, 1), "mg/L"),
                        TDS=_mv(tds_out, "mg/L"),
                        EC=_mv(round(tds_out / 640.0, 3), "mS/cm"),
                        pH=_mv(7.6, None),
                    ),
                    reported_removal_pct={
                        "COD": _mv(_pct_rem(cod_in, cod_out), "%"),
                        "TN": _mv(_pct_rem(tn_in, tn_out), "%"),
                    },
                ),
                unit=U7_GHG_LCA(
                    unit_type="U7",
                    system_boundary="cradle_to_farm_gate_manure_management",
                    functional_unit="1 t FPCM",
                    ef_source="IPCC_2019" if idx % 2 == 0 else "measured",
                    gwp_version="AR6",
                    ch4_emission=_mv(14.2 + 1.1 * idx, "kg CH4/t FPCM"),
                    n2o_emission=_mv(0.32 + 0.03 * idx, "kg N2O/t FPCM"),
                    co2eq_total=_mv(round((14.2 + 1.1 * idx) * 27.2 + (0.32 + 0.03 * idx) * 273.0, 2), "kg CO2eq/t FPCM"),
                    net_carbon_emission=_mv(360.0 + 22.0 * idx, "kg CO2eq/t FPCM"),
                ),
            )
        )

    assert len(records) == 56, f"Expected 56 Clean Gold records, got {len(records)}"

    # Build doc_text_overrides grouped by doc_id so D1 actively verifies every reported value
    by_doc: dict[str, list[ColdDairyRecord]] = {}
    for rec in records:
        by_doc.setdefault(rec.meta.doc_id, []).append(rec)

    doc_texts = {
        did: render_backing_markdown_for_records(did, doc_recs)
        for did, doc_recs in by_doc.items()
    }
    return records, doc_texts


# ---------------------------------------------------------------------------
# 2. Deterministic 5-Category Synthetic Error Injector (seed = 202604)
# ---------------------------------------------------------------------------


def inject_synthetic_errors(
    clean_records: Sequence[ColdDairyRecord],
    seed: int = BENCHMARK_SEED,
) -> list[InjectedCase]:
    """Deterministically generate 120 mutated records (24 per category across Categories 1-5)."""
    rng = random.Random(seed)
    by_unit: dict[str, list[ColdDairyRecord]] = {}
    for rec in clean_records:
        by_unit.setdefault(rec.unit.unit_type, []).append(rec)

    by_id: dict[str, ColdDairyRecord] = {r.meta.record_id: r for r in clean_records}
    by_doc: dict[str, list[ColdDairyRecord]] = {}
    for r in clean_records:
        by_doc.setdefault(r.meta.doc_id, []).append(r)

    cases: list[InjectedCase] = []

    def _register_case(
        *,
        category: str,
        subtype: str,
        base_rec: ColdDairyRecord,
        mut_rec: ColdDairyRecord,
        expected_status: str,
        expected_rules: tuple[str, ...],
        summary: str,
    ) -> None:
        case_idx = len(cases) + 1
        case_id = f"inj_{case_idx:03d}_{category[:4]}_{subtype}"
        mut_rec.meta.record_id = case_id
        # Reset QC audit fields to unverified prior to engine run
        mut_rec.qc_status = "unverified"
        mut_rec.qc_rules_failed = []
        mut_rec.qc_fixes = []
        mut_rec.qc_soft_flags = []

        # Build backing Markdown table containing all peer records on same doc_id + mutated record
        peers_same_doc = [
            p for p in by_doc.get(mut_rec.meta.doc_id, []) if p.meta.record_id != base_rec.meta.record_id
        ]
        doc_md = render_backing_markdown_for_records(
            mut_rec.meta.doc_id, [*peers_same_doc, mut_rec]
        )
        cases.append(
            InjectedCase(
                case_id=case_id,
                category=category,
                subtype=subtype,
                base_record_id=base_rec.meta.record_id,
                expected_status=expected_status,
                expected_rules=expected_rules,
                mutated_record=mut_rec,
                doc_text_override=doc_md,
                mutation_summary=summary,
            )
        )

    en_standalone = [
        r for r in clean_records if r.meta.lang == "en" and not r.meta.upstream_record_id
    ]
    zh_standalone = [
        r for r in clean_records if r.meta.lang == "zh" and not r.meta.upstream_record_id
    ]

    # ==================================================================
    # Category 1: N/P Ion-Mass vs Element-Mass Confusion (24 cases)
    # ==================================================================
    cat1 = "cat1_np_ion_element_confusion"
    no3_factor = 62.0 / 14.0
    no2_factor = 46.0 / 14.0
    po4_factor = 95.0 / 31.0
    nh4_factor = 18.0 / 14.0

    # 1a. English NO3_N * 4.43 exceeding TN (6 cases -> fixable via A1)
    pool_1a = list(en_standalone)
    rng.shuffle(pool_1a)
    for i in range(6):
        base = pool_1a[i]
        mut = base.model_copy(deep=True)
        tn_eff = round(rng.uniform(85.0, 240.0), 2)
        nh4_eff = round(tn_eff * 0.16, 2)
        no2_eff = round(tn_eff * 0.03, 2)
        no3_true_n = round(tn_eff * 0.795, 2)  # mineral sum = 98.5% of TN (<2% organic N)
        no3_ion_mislabeled = round(no3_true_n * no3_factor, 3)
        mut.common.effluent.TN = _mv(tn_eff, "mg/L")
        mut.common.effluent.NH4_N = _mv(nh4_eff, "mg/L")
        mut.common.effluent.NO2_N = _mv(no2_eff, "mg/L")
        mut.common.effluent.NO3_N = _mv(no3_ion_mislabeled, "mg/L", basis=None)
        if "TN" in mut.common.reported_removal_pct and mut.common.influent.TN and mut.common.influent.TN.value:
            mut.common.reported_removal_pct["TN"] = _mv(
                _pct_rem(float(mut.common.influent.TN.value), tn_eff), "%"
            )
        _register_case(
            category=cat1,
            subtype="en_no3_x4_43",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("A1",),
            summary=f"English effluent.NO3_N multiplied by 62/14 ({no3_true_n} -> {no3_ion_mislabeled} mg/L vs TN={tn_eff})",
        )

    # 1b. English NO2_N * 3.29 exceeding TN (6 cases -> fixable via A1)
    pool_1b = list(en_standalone)
    rng.shuffle(pool_1b)
    for i in range(6):
        base = pool_1b[i]
        mut = base.model_copy(deep=True)
        tn_eff = round(rng.uniform(120.0, 320.0), 2)
        nh4_eff = round(tn_eff * 0.38, 2)
        no3_eff = round(tn_eff * 0.06, 2)
        no2_true_n = round(tn_eff * 0.545, 2)  # mineral sum = 98.5% of TN
        no2_ion_mislabeled = round(no2_true_n * no2_factor, 3)
        mut.common.effluent.TN = _mv(tn_eff, "mg/L")
        mut.common.effluent.NH4_N = _mv(nh4_eff, "mg/L")
        mut.common.effluent.NO3_N = _mv(no3_eff, "mg/L")
        mut.common.effluent.NO2_N = _mv(no2_ion_mislabeled, "mg/L", basis=None)
        if "TN" in mut.common.reported_removal_pct and mut.common.influent.TN and mut.common.influent.TN.value:
            mut.common.reported_removal_pct["TN"] = _mv(
                _pct_rem(float(mut.common.influent.TN.value), tn_eff), "%"
            )
        _register_case(
            category=cat1,
            subtype="en_no2_x3_29",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("A1",),
            summary=f"English effluent.NO2_N multiplied by 46/14 ({no2_true_n} -> {no2_ion_mislabeled} mg/L vs TN={tn_eff})",
        )

    # 1c. English PO4_P * 3.06 exceeding TP (6 cases -> fixable via A2)
    pool_1c = list(en_standalone)
    rng.shuffle(pool_1c)
    for i in range(6):
        base = pool_1c[i]
        mut = base.model_copy(deep=True)
        tp_eff = round(rng.uniform(24.0, 88.0), 2)
        po4_true_p = round(tp_eff * 0.982, 2)
        po4_ion_mislabeled = round(po4_true_p * po4_factor, 3)
        mut.common.effluent.TP = _mv(tp_eff, "mg/L")
        mut.common.effluent.PO4_P = _mv(po4_ion_mislabeled, "mg/L", basis=None)
        _register_case(
            category=cat1,
            subtype="en_po4_x3_06",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("A2",),
            summary=f"English effluent.PO4_P multiplied by 95/31 ({po4_true_p} -> {po4_ion_mislabeled} mg/L vs TP={tp_eff})",
        )

    # 1d. Chinese NH4_N * 1.29 or NO3_N * 4.43 without N-basis declaration (6 cases -> strict flag via A1)
    pool_1d = list(zh_standalone)
    rng.shuffle(pool_1d)
    for i in range(6):
        base = pool_1d[i % len(pool_1d)]
        mut = base.model_copy(deep=True)
        tn_in = float(mut.common.influent.TN.value) if (mut.common.influent.TN and mut.common.influent.TN.value) else 950.0
        mut.common.influent.TN = _mv(tn_in, "mg/L")
        if i < 3:
            nh4_true = round(tn_in * 0.92, 2)
            nh4_ion = round(nh4_true * nh4_factor, 2)
            no3_in = round(tn_in * 0.04, 2)
            mut.common.influent.NH4_N = _mv(nh4_ion, "mg/L", basis=None)
            mut.common.influent.NO3_N = _mv(no3_in, "mg/L", basis=None)
            desc = f"Chinese influent.NH4_N * 18/14 ({nh4_ion} + {no3_in} > TN={tn_in}*1.15)"
        else:
            nh4_in = round(tn_in * 0.55, 2)
            no3_ion = round(tn_in * 0.18 * no3_factor, 2)  # 0.55 + 0.797 = 1.347 * TN > 1.15 * TN
            mut.common.influent.NH4_N = _mv(nh4_in, "mg/L", basis=None)
            mut.common.influent.NO3_N = _mv(no3_ion, "mg/L", basis=None)
            desc = f"Chinese influent.NO3_N * 62/14 ({nh4_in} + {no3_ion} > TN={tn_in}*1.15)"
        _register_case(
            category=cat1,
            subtype="zh_undeclared_n_ion",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("A1",),
            summary=desc,
        )

    # ==================================================================
    # Category 2: Order-of-Magnitude & EC Unit Mislabeling (24 cases)
    # ==================================================================
    cat2 = "cat2_unit_magnitude_and_ec_shift"
    pool_2 = [r for r in clean_records if not r.meta.upstream_record_id]

    # 2a. EC in uS/cm (e.g. 4800) mislabeled as mS/cm alongside TDS ~ 3100 mg/L (6 cases -> fixable via C4)
    cand_2a = list(pool_2)
    rng.shuffle(cand_2a)
    for i in range(6):
        base = cand_2a[i]
        mut = base.model_copy(deep=True)
        tds_v = round(rng.uniform(2800.0, 5200.0), 1)
        ec_us_cm = round(tds_v / rng.uniform(0.62, 0.68), 1)  # TDS/EC in ~[0.62, 0.68] subset of [0.5, 0.9]
        mut.common.influent.TDS = _mv(tds_v, "mg/L")
        mut.common.influent.EC = _mv(ec_us_cm, "mS/cm")
        if mut.common.effluent.TDS is not None:
            out_frac = 0.55 if isinstance(mut.unit, U4_BioDesalination) else 0.94
            tds_out = round(tds_v * out_frac, 1)
            mut.common.effluent.TDS = _mv(tds_out, "mg/L")
            mut.common.effluent.EC = _mv(round(tds_out / 640.0, 3), "mS/cm")
            if "TDS" in mut.common.reported_removal_pct:
                mut.common.reported_removal_pct["TDS"] = _mv(_pct_rem(tds_v, tds_out), "%")
        if isinstance(mut.unit, U6_LandApplication) and mut.unit.blend_ratio_wastewater_to_fresh and mut.unit.freshwater_tds:
            r_b = float(mut.unit.blend_ratio_wastewater_to_fresh.value or 0.4)
            c_f = float(mut.unit.freshwater_tds.value or 350.0)
            mut.unit.blended_tds = _mv(round((r_b * tds_v + c_f) / (1.0 + r_b), 2), "mg/L")
        _register_case(
            category=cat2,
            subtype="ec_us_cm_as_ms_cm",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("C4",),
            summary=f"Influent EC={ec_us_cm} uS/cm mislabeled as mS/cm alongside TDS={tds_v} mg/L",
        )

    # 2b. EC in mS/m (e.g. 48) mislabeled as mS/cm alongside TDS ~ 3100 mg/L (6 cases -> fixable via C4)
    cand_2b = list(pool_2)
    rng.shuffle(cand_2b)
    for i in range(6):
        base = cand_2b[i]
        mut = base.model_copy(deep=True)
        tds_v = round(rng.uniform(2800.0, 5200.0), 1)
        ec_ms_m = round(tds_v / rng.uniform(62.0, 68.0), 2)  # TDS/EC in ~[62, 68] subset of [50, 90]
        mut.common.influent.TDS = _mv(tds_v, "mg/L")
        mut.common.influent.EC = _mv(ec_ms_m, "mS/cm")
        if mut.common.effluent.TDS is not None:
            out_frac = 0.55 if isinstance(mut.unit, U4_BioDesalination) else 0.94
            tds_out = round(tds_v * out_frac, 1)
            mut.common.effluent.TDS = _mv(tds_out, "mg/L")
            mut.common.effluent.EC = _mv(round(tds_out / 640.0, 3), "mS/cm")
            if "TDS" in mut.common.reported_removal_pct:
                mut.common.reported_removal_pct["TDS"] = _mv(_pct_rem(tds_v, tds_out), "%")
        if isinstance(mut.unit, U6_LandApplication) and mut.unit.blend_ratio_wastewater_to_fresh and mut.unit.freshwater_tds:
            r_b = float(mut.unit.blend_ratio_wastewater_to_fresh.value or 0.4)
            c_f = float(mut.unit.freshwater_tds.value or 350.0)
            mut.unit.blended_tds = _mv(round((r_b * tds_v + c_f) / (1.0 + r_b), 2), "mg/L")
        _register_case(
            category=cat2,
            subtype="ec_ms_m_as_ms_cm",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("C4",),
            summary=f"Influent EC={ec_ms_m} mS/m mislabeled as mS/cm alongside TDS={tds_v} mg/L",
        )

    # 2c. Raw influent COD in g/L (e.g. 12.5) mislabeled as mg/L (6 cases -> fixable via C4)
    cand_2c = [
        r
        for r in pool_2
        if r.common.influent.COD is not None
        and r.common.influent.COD.value is not None
        and 2000.0 <= float(r.common.influent.COD.value) <= 28000.0
    ]
    rng.shuffle(cand_2c)
    for i in range(6):
        base = cand_2c[i]
        mut = base.model_copy(deep=True)
        assert mut.common.influent.COD is not None and mut.common.influent.COD.value is not None
        orig_cod = float(mut.common.influent.COD.value)
        cod_g_l = round(orig_cod / 1000.0, 4)
        mut.common.influent.COD = _mv(cod_g_l, "mg/L")
        _register_case(
            category=cat2,
            subtype="cod_g_l_as_mg_l",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("C4",),
            summary=f"Influent COD={cod_g_l} g/L mislabeled as mg/L (true {orig_cod} mg/L)",
        )

    # 2d. Mass load mass_load_reported shifted by x1000 (or /1000) vs Q * C (6 cases -> fixable via A7)
    cand_2d = [
        r
        for r in pool_2
        if r.common.flow_m3_d is not None
        and r.common.flow_m3_d.value
        and r.common.influent.COD is not None
        and r.common.influent.COD.value
    ]
    rng.shuffle(cand_2d)
    for i in range(6):
        base = cand_2d[i]
        mut = base.model_copy(deep=True)
        assert mut.common.flow_m3_d and mut.common.flow_m3_d.value
        assert mut.common.influent.COD and mut.common.influent.COD.value
        q_v = float(mut.common.flow_m3_d.value)
        c_v = float(mut.common.influent.COD.value)
        true_load = q_v * c_v / 1000.0
        shifted_load = round(true_load * (1000.0 if i < 4 else 0.001), 6)
        mut.common.mass_load_metric = "COD"
        mut.common.mass_load_reported = _mv(shifted_load, "kg/d")
        _register_case(
            category=cat2,
            subtype="mass_load_x1000_shift",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("A7",),
            summary=f"mass_load_reported={shifted_load} kg/d shifted 1000x vs Q*C={true_load:.4g} kg/d",
        )

    # ==================================================================
    # Category 3: Removal vs Concentration Mismatch (24 cases)
    # ==================================================================
    cat3 = "cat3_removal_concentration_mismatch"
    cand_3 = [
        r
        for r in clean_records
        if r.common.influent.COD is not None
        and r.common.influent.COD.value
        and r.common.effluent.COD is not None
        and r.common.effluent.COD.value
    ]

    # 3a. Tamper reported_removal_pct["COD"] or ["TN"] by +15 to +30 pct pts (<= 99%, 8 cases -> flag via B1)
    cand_3a = list(cand_3)
    rng.shuffle(cand_3a)
    for i in range(8):
        base = cand_3a[i]
        mut = base.model_copy(deep=True)
        use_tn = (
            i % 2 == 1
            and mut.common.influent.TN is not None
            and mut.common.influent.TN.value
            and mut.common.effluent.TN is not None
            and mut.common.effluent.TN.value
        )
        m_key = "TN" if use_tn else "COD"
        c_in = float(mut.common.influent.get_metric(m_key).value)  # type: ignore[union-attr]
        c_out = float(mut.common.effluent.get_metric(m_key).value)  # type: ignore[union-attr]
        eta_true = (c_in - c_out) / c_in * 100.0
        delta = rng.uniform(16.0, 27.0)
        tampered = round(eta_true + delta if eta_true + delta <= 98.5 else eta_true - delta, 2)
        # Ensure tampered is nowhere near residual C_out/C_in*100
        res_pct = (c_out / c_in) * 100.0
        if abs(tampered - res_pct) < 5.0:
            tampered = round(min(98.5, eta_true + 18.0), 2)
        mut.common.reported_removal_pct[m_key] = _mv(tampered, "%")
        _register_case(
            category=cat3,
            subtype="tampered_removal_15_30_pts",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B1",),
            summary=f"Tampered reported_removal_pct[{m_key}]={tampered}% vs true {eta_true:.2f}%",
        )

    # 3b. Residual percentage C_out/C_in*100 reported as removal (8 cases -> fixable via B1)
    cand_3b = [
        r
        for r in cand_3
        if (
            (float(r.common.influent.COD.value) - float(r.common.effluent.COD.value))  # type: ignore[union-attr]
            / float(r.common.influent.COD.value)  # type: ignore[union-attr]
        )
        >= 0.65
    ]
    rng.shuffle(cand_3b)
    for i in range(8):
        base = cand_3b[i % len(cand_3b)]
        mut = base.model_copy(deep=True)
        c_in = float(mut.common.influent.COD.value)  # type: ignore[union-attr]
        c_out = float(mut.common.effluent.COD.value)  # type: ignore[union-attr]
        residual = round((c_out / c_in) * 100.0, 2)
        true_rem = round((c_in - c_out) / c_in * 100.0, 2)
        mut.common.reported_removal_pct = {"COD": _mv(residual, "%")}
        _register_case(
            category=cat3,
            subtype="residual_ratio_as_removal",
            base_rec=base,
            mut_rec=mut,
            expected_status="fixable",
            expected_rules=("B1",),
            summary=f"Residual ratio C_out/C_in={residual}% reported instead of COD removal={true_rem}%",
        )

    # 3c. Impossible removal > 105% (8 cases -> flag via C1 and B1)
    cand_3c = list(cand_3)
    rng.shuffle(cand_3c)
    for i in range(8):
        base = cand_3c[i]
        mut = base.model_copy(deep=True)
        imp_rem = round(rng.uniform(106.0, 118.0), 2)
        mut.common.reported_removal_pct["COD"] = _mv(imp_rem, "%")
        _register_case(
            category=cat3,
            subtype="impossible_removal_gt_105",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("C1", "B1"),
            summary=f"Impossible reported_removal_pct[COD]={imp_rem}% > 100%",
        )

    # ==================================================================
    # Category 4: Non-Desalination Salt Removal & Hierarchy Inversion (24 cases)
    # ==================================================================
    cat4 = "cat4_salt_conservation_and_hierarchy_inversion"

    # 4a. Non-U4 units (U1, U2, U3) claiming 40%-65% TDS/EC removal (6 cases -> flag via A6)
    cand_4a = [
        r
        for r in clean_records
        if r.unit.unit_type in ("U1", "U2", "U3")
        and r.common.influent.TDS is not None
        and r.common.influent.TDS.value
    ]
    rng.shuffle(cand_4a)
    for i in range(6):
        base = cand_4a[i]
        mut = base.model_copy(deep=True)
        mut.common.dilution_or_chemical_precip = False
        tds_in = float(mut.common.influent.TDS.value)  # type: ignore[union-attr]
        spurious_rem = round(rng.uniform(0.42, 0.63), 3)
        tds_out = round(tds_in * (1.0 - spurious_rem), 1)
        mut.common.effluent.TDS = _mv(tds_out, "mg/L")
        mut.common.effluent.EC = _mv(round(tds_out / 640.0, 3), "mS/cm")
        mut.common.reported_removal_pct["TDS"] = _mv(round(spurious_rem * 100.0, 2), "%")
        _register_case(
            category=cat4,
            subtype="non_u4_spurious_salt_removal",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("A6",),
            summary=f"Non-U4 unit ({mut.unit.unit_type}) claiming {spurious_rem*100:.1f}% TDS/EC removal",
        )

    # 4b. sCOD > COD * 1.25 (6 cases -> flag via B4)
    cand_4b = [r for r in pool_2 if r.common.influent.COD and r.common.influent.COD.value]
    rng.shuffle(cand_4b)
    for i in range(6):
        base = cand_4b[i]
        mut = base.model_copy(deep=True)
        cod_v = float(mut.common.influent.COD.value)  # type: ignore[union-attr]
        bad_scod = round(cod_v * rng.uniform(1.28, 1.42), 1)
        mut.common.influent.sCOD = _mv(bad_scod, "mg/L")
        _register_case(
            category=cat4,
            subtype="scod_gt_cod",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B4",),
            summary=f"Component hierarchy inversion: influent.sCOD ({bad_scod}) > influent.COD ({cod_v}) * 1.25",
        )

    # 4c. BOD5 > COD * 1.20 (6 cases -> flag via B4)
    cand_4c = [r for r in pool_2 if r.common.influent.COD and r.common.influent.COD.value]
    rng.shuffle(cand_4c)
    for i in range(6):
        base = cand_4c[i]
        mut = base.model_copy(deep=True)
        cod_v = float(mut.common.influent.COD.value)  # type: ignore[union-attr]
        if cod_v > 35000.0:
            cod_v = 12000.0
            mut.common.influent.COD = _mv(cod_v, "mg/L")
            if mut.common.effluent.COD and mut.common.effluent.COD.value:
                c_out = round(cod_v * 0.30, 1)
                mut.common.effluent.COD = _mv(c_out, "mg/L")
                mut.common.reported_removal_pct["COD"] = _mv(_pct_rem(cod_v, c_out), "%")
            if mut.common.olr and mut.common.flow_m3_d and getattr(mut.unit, "volume_m3", None):
                q_v = float(mut.common.flow_m3_d.value or 1.0)
                v_v = float(getattr(mut.unit, "volume_m3").value or 1.0)
                mut.common.olr = _mv(round((q_v * (cod_v / 1000.0)) / v_v, 4), "kg/(m³·d)")
            if mut.common.mass_load_reported and mut.common.flow_m3_d:
                q_v = float(mut.common.flow_m3_d.value or 1.0)
                mut.common.mass_load_reported = _mv(round(q_v * cod_v / 1000.0, 3), "kg/d")
        bad_bod = round(cod_v * rng.uniform(1.24, 1.38), 1)
        mut.common.influent.BOD5 = _mv(bad_bod, "mg/L")
        _register_case(
            category=cat4,
            subtype="bod5_gt_cod",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B4",),
            summary=f"Component hierarchy inversion: influent.BOD5 ({bad_bod}) > influent.COD ({cod_v}) * 1.20",
        )

    # 4d. VS > TS * 1.20 (3 cases) and U3.mlvss > U3.mlss * 1.20 (3 cases) -> flag via B4
    cand_4d_vs = [r for r in pool_2 if r.common.influent.TS and r.common.influent.TS.value]
    rng.shuffle(cand_4d_vs)
    for i in range(3):
        base = cand_4d_vs[i]
        mut = base.model_copy(deep=True)
        ts_v = float(mut.common.influent.TS.value)  # type: ignore[union-attr]
        bad_vs = round(ts_v * rng.uniform(1.24, 1.35), 1)
        mut.common.influent.VS = _mv(bad_vs, "mg/L")
        _register_case(
            category=cat4,
            subtype="vs_gt_ts",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B4",),
            summary=f"Component hierarchy inversion: influent.VS ({bad_vs}) > influent.TS ({ts_v}) * 1.20",
        )

    cand_4d_u3 = list(by_unit["U3"])
    rng.shuffle(cand_4d_u3)
    for i in range(3):
        base = cand_4d_u3[i]
        mut = base.model_copy(deep=True)
        assert isinstance(mut.unit, U3_BioNutrientRemoval)
        mlss_v = float(mut.unit.mlss.value) if (mut.unit.mlss and mut.unit.mlss.value) else 4000.0
        bad_mlvss = round(mlss_v * rng.uniform(1.24, 1.36), 1)
        mut.unit.mlss = _mv(mlss_v, "mg/L")
        mut.unit.mlvss = _mv(bad_mlvss, "mg/L")
        _register_case(
            category=cat4,
            subtype="mlvss_gt_mlss",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B4",),
            summary=f"Component hierarchy inversion: U3.mlvss ({bad_mlvss}) > U3.mlss ({mlss_v}) * 1.20",
        )

    # ==================================================================
    # Category 5: Serial Effluent->Influent Mismatch & U6 Blending Violation (24 cases)
    # ==================================================================
    cat5 = "cat5_serial_mismatch_and_blending_violation"

    # 5a. Cross-unit upstream_record_id effluent->influent +/-45% perturbation (12 cases -> flag via A5)
    serial_downstream = [r for r in clean_records if r.meta.upstream_record_id]
    # 8 serial downstream records exist across Train 1 & Train 2; cycle deterministically across +45% and -45%
    for i in range(12):
        base = serial_downstream[i % len(serial_downstream)]
        up_rec = by_id[str(base.meta.upstream_record_id)]
        mut = base.model_copy(deep=True)
        sign_mult = 1.45 if i % 2 == 0 else 0.55

        # Perturb shared boundary metrics (COD, TN, TDS, EC) consistently with downstream internals so ONLY A5 fails
        if up_rec.common.effluent.TDS and up_rec.common.effluent.TDS.value:
            new_tds_in = round(float(up_rec.common.effluent.TDS.value) * sign_mult, 1)
            mut.common.influent.TDS = _mv(new_tds_in, "mg/L")
            mut.common.influent.EC = _mv(round(new_tds_in / 640.0, 3), "mS/cm")
            if mut.common.effluent.TDS and mut.common.effluent.TDS.value:
                new_tds_out = round(new_tds_in * 0.94, 1)
                mut.common.effluent.TDS = _mv(new_tds_out, "mg/L")
                mut.common.effluent.EC = _mv(round(new_tds_out / 640.0, 3), "mS/cm")
            if isinstance(mut.unit, U6_LandApplication) and mut.unit.blend_ratio_wastewater_to_fresh and mut.unit.freshwater_tds:
                r_b = float(mut.unit.blend_ratio_wastewater_to_fresh.value or 0.5)
                c_f = float(mut.unit.freshwater_tds.value or 350.0)
                mut.unit.blended_tds = _mv(round((r_b * new_tds_in + c_f) / (1.0 + r_b), 2), "mg/L")

        if up_rec.common.effluent.TN and up_rec.common.effluent.TN.value:
            new_tn_in = round(float(up_rec.common.effluent.TN.value) * sign_mult, 1)
            mut.common.influent.TN = _mv(new_tn_in, "mg/L")
            mut.common.influent.NH4_N = _mv(round(new_tn_in * 0.55, 1), "mg/L")
            if "TN" in mut.common.reported_removal_pct and mut.common.effluent.TN and mut.common.effluent.TN.value:
                new_tn_out = round(new_tn_in * 0.25, 1)
                mut.common.effluent.TN = _mv(new_tn_out, "mg/L")
                mut.common.effluent.NH4_N = _mv(round(new_tn_out * 0.25, 2), "mg/L")
                mut.common.effluent.NO3_N = _mv(round(new_tn_out * 0.65, 2), "mg/L")
                mut.common.effluent.NO2_N = _mv(round(new_tn_out * 0.05, 2), "mg/L")
                mut.common.reported_removal_pct["TN"] = _mv(_pct_rem(new_tn_in, new_tn_out), "%")

        _register_case(
            category=cat5,
            subtype="serial_boundary_45pct_mismatch",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("A5",),
            summary=(
                f"Downstream influent TDS/TN perturbed by {'+45%' if sign_mult > 1 else '-45%'} "
                f"vs upstream {up_rec.meta.record_id} effluent"
            ),
        )

    # 5b. U6 blended_tds outside end-members (6 cases) or violating blend_ratio by >30% (6 cases) -> flag via B7
    u6_pool = list(by_unit["U6"])
    for i in range(6):
        base = u6_pool[i % len(u6_pool)]
        mut = base.model_copy(deep=True)
        assert isinstance(mut.unit, U6_LandApplication)
        c_ww = float(mut.common.influent.TDS.value) if (mut.common.influent.TDS and mut.common.influent.TDS.value) else 3000.0
        c_fr = float(mut.unit.freshwater_tds.value) if (mut.unit.freshwater_tds and mut.unit.freshwater_tds.value) else 350.0
        bad_blend = round(max(c_ww, c_fr) * 1.28 if i % 2 == 0 else min(c_ww, c_fr) * 0.62, 2)
        mut.unit.blended_tds = _mv(bad_blend, "mg/L")
        _register_case(
            category=cat5,
            subtype="u6_blended_outside_endmembers",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B7",),
            summary=f"U6 blended_tds={bad_blend} mg/L outside end-member interval [{c_fr}, {c_ww}]",
        )

    for i in range(6):
        base = u6_pool[(i + 2) % len(u6_pool)]
        mut = base.model_copy(deep=True)
        assert isinstance(mut.unit, U6_LandApplication)
        c_ww = 3600.0 + 150.0 * i
        c_fr = 350.0
        r_val = 0.25
        c_exp = (r_val * c_ww + c_fr) / (1.0 + r_val)  # ~1000..1150 mg/L
        # Perturb by +42% while staying strictly inside [c_fr, c_ww] so linear mixing closure (>30%) triggers B7
        bad_mix = round(c_exp * 1.42, 2)
        mut.meta.upstream_record_id = None  # isolate B7 cleanly
        mut.common.influent.TDS = _mv(c_ww, "mg/L")
        mut.common.influent.EC = _mv(round(c_ww / 640.0, 3), "mS/cm")
        mut.unit.freshwater_tds = _mv(c_fr, "mg/L")
        mut.unit.blend_ratio_wastewater_to_fresh = _mv(r_val, "ratio")
        mut.unit.blended_tds = _mv(bad_mix, "mg/L")
        _register_case(
            category=cat5,
            subtype="u6_mixing_ratio_gt30pct_error",
            base_rec=base,
            mut_rec=mut,
            expected_status="flag",
            expected_rules=("B7",),
            summary=f"U6 blended_tds={bad_mix} mg/L deviates +42% from linear mixing expectation {c_exp:.1f} mg/L",
        )

    assert len(cases) == 120, f"Expected 120 injected error cases, got {len(cases)}"
    return cases


# ---------------------------------------------------------------------------
# 3. Benchmark Evaluation & Sensitivity Scan
# ---------------------------------------------------------------------------


def _pct(num: float, den: float) -> float:
    return round((num / den * 100.0) if den > 0 else 0.0, 4)


def _f1_pct(prec_pct: float, rec_pct: float) -> float:
    return round((2.0 * prec_pct * rec_pct / (prec_pct + rec_pct)) if (prec_pct + rec_pct) > 0 else 0.0, 4)


def evaluate_at_tolerance_scale(
    clean_records: Sequence[ColdDairyRecord],
    clean_doc_texts: dict[str, str],
    injected_cases: Sequence[InjectedCase],
    *,
    tolerance_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate Clean Gold FPR and 5-category Injection Recall/Precision/F1 at a given `tolerance_scale`."""
    engine = PhysicsQCEngine(tolerance_scale=tolerance_scale)

    # 1. Clean Gold batch verification (full A5, C2, D1, D2 batch context)
    clean_reports = engine.check_batch(
        [r.model_copy(deep=True) for r in clean_records],
        doc_text_overrides=clean_doc_texts,
    )
    clean_fp_reports = [rep for rep in clean_reports if rep.qc_status in ("flag", "fixable")]
    n_clean = len(clean_reports)
    n_clean_fp = len(clean_fp_reports)
    clean_fpr_pct = _pct(n_clean_fp, n_clean)

    clean_fp_by_rule: Counter[str] = Counter()
    clean_applicable_rules: Counter[str] = Counter()
    for rep in clean_reports:
        for rid, rr in rep.rule_results.items():
            if rr.applicable:
                clean_applicable_rules[rid] += 1
            if rr.status in ("flag", "fixable"):
                clean_fp_by_rule[rid] += 1

    # 2. Injected Error evaluation (each case replaces its base record inside the 56-record batch context)
    per_cat_stats: dict[str, dict[str, Any]] = {}
    for cat_key, meta in CATEGORY_METADATA.items():
        per_cat_stats[cat_key] = {
            "label": meta["label"],
            "target_rules": meta["target_rules"],
            "injected_count": 0,
            "detected_count": 0,
            "flagged_count": 0,
            "fixable_count": 0,
            "fixable_repaired_pass_count": 0,
            "target_rule_hit_count": 0,
            "missed_case_ids": [],
            "triggered_rules": Counter(),
            "subtype_breakdown": Counter(),
        }

    total_injected = len(injected_cases)
    total_detected = 0
    total_flagged = 0
    total_fixable = 0
    total_fixable_repaired_pass = 0
    global_triggered_rules: Counter[str] = Counter()

    for case in injected_cases:
        peer_context = [
            r.model_copy(deep=True)
            for r in clean_records
            if r.meta.record_id != case.base_record_id
        ]
        doc_overrides = dict(clean_doc_texts)
        doc_overrides[case.mutated_record.meta.doc_id] = case.doc_text_override

        report: RecordQCReport = engine.check_record(
            case.mutated_record.model_copy(deep=True),
            context_records=peer_context,
            doc_text_overrides=doc_overrides,
        )

        st = per_cat_stats[case.category]
        st["injected_count"] += 1
        st["subtype_breakdown"][case.subtype] += 1

        failed_rules = [
            rid
            for rid in ALL_RULE_IDS
            if report.rule_results[rid].status in ("flag", "fixable")
        ]
        for rid in failed_rules:
            st["triggered_rules"][rid] += 1
            global_triggered_rules[rid] += 1

        if any(rid in failed_rules for rid in st["target_rules"]):
            st["target_rule_hit_count"] += 1

        if report.qc_status in ("flag", "fixable"):
            total_detected += 1
            st["detected_count"] += 1
            if report.qc_status == "flag":
                total_flagged += 1
                st["flagged_count"] += 1
            else:
                total_fixable += 1
                st["fixable_count"] += 1
                if report.repaired_record is not None:
                    rep_after = engine.check_record(
                        report.repaired_record.model_copy(deep=True),
                        context_records=peer_context,
                        doc_text_overrides=doc_overrides,
                    )
                    if rep_after.qc_status == "pass":
                        total_fixable_repaired_pass += 1
                        st["fixable_repaired_pass_count"] += 1
        else:
            st["missed_case_ids"].append(case.case_id)

    # Compute per-category and overall Precision, Recall, F1
    categories_output: dict[str, Any] = {}
    for cat_key, st in per_cat_stats.items():
        inj_n = st["injected_count"]
        det_n = st["detected_count"]
        # False positives attributable to this category's target rules on Clean Gold
        cat_clean_fp = sum(
            1
            for rep in clean_fp_reports
            if any(
                rep.rule_results[rid].status in ("flag", "fixable")
                for rid in st["target_rules"]
            )
        )
        rec_pct = _pct(det_n, inj_n)
        prec_pct = _pct(det_n, det_n + cat_clean_fp)
        f1_val = _f1_pct(prec_pct, rec_pct)
        categories_output[cat_key] = {
            "label": st["label"],
            "target_rules": st["target_rules"],
            "injected_count": inj_n,
            "detected_count": det_n,
            "flagged_count": st["flagged_count"],
            "fixable_count": st["fixable_count"],
            "fixable_repaired_pass_count": st["fixable_repaired_pass_count"],
            "target_rule_hit_count": st["target_rule_hit_count"],
            "recall_pct": rec_pct,
            "precision_pct": prec_pct,
            "f1_pct": f1_val,
            "triggered_rules": dict(sorted(st["triggered_rules"].items())),
            "subtype_counts": dict(sorted(st["subtype_breakdown"].items())),
            "missed_case_ids": st["missed_case_ids"],
        }

    overall_recall_pct = _pct(total_detected, total_injected)
    overall_precision_pct = _pct(total_detected, total_detected + n_clean_fp)
    overall_f1_pct = _f1_pct(overall_precision_pct, overall_recall_pct)
    youden_j = round((overall_recall_pct - clean_fpr_pct) / 100.0, 6)

    return {
        "tolerance_scale": tolerance_scale,
        "clean_gold_count": n_clean,
        "clean_gold_false_positives": n_clean_fp,
        "clean_gold_fpr_pct": clean_fpr_pct,
        "clean_gold_false_positive_ids": [r.record_id for r in clean_fp_reports],
        "clean_gold_applicable_rule_counts": dict(sorted(clean_applicable_rules.items())),
        "clean_gold_fp_by_rule": dict(sorted(clean_fp_by_rule.items())),
        "total_injected": total_injected,
        "total_detected": total_detected,
        "total_flagged": total_flagged,
        "total_fixable": total_fixable,
        "total_fixable_repaired_pass": total_fixable_repaired_pass,
        "overall_recall_pct": overall_recall_pct,
        "overall_precision_pct": overall_precision_pct,
        "overall_f1_pct": overall_f1_pct,
        "youden_j": youden_j,
        "triggered_rules_overall": dict(sorted(global_triggered_rules.items())),
        "categories": categories_output,
    }


def run_error_injection_benchmark(
    output_path: Path | None = None,
    seed: int = BENCHMARK_SEED,
) -> dict[str, Any]:
    """Run baseline (`tolerance_scale=1.0`) benchmark, 5-point sensitivity scan, assertions, and JSON export."""
    clean_gold, gold_texts = build_clean_gold_records()
    injected_cases = inject_synthetic_errors(clean_gold, seed=seed)

    baseline = evaluate_at_tolerance_scale(
        clean_gold, gold_texts, injected_cases, tolerance_scale=1.0
    )

    # Hard Gate 3 assertions at calibrated baseline (tolerance_scale = 1.0)
    assert baseline["clean_gold_count"] >= 50, (
        f"Clean Gold count {baseline['clean_gold_count']} < 50"
    )
    assert baseline["clean_gold_false_positives"] == 0 and baseline["clean_gold_fpr_pct"] == 0.0, (
        f"Clean Gold FPR must be 0.0%, got {baseline['clean_gold_fpr_pct']}% "
        f"(ids={baseline['clean_gold_false_positive_ids']})"
    )
    assert baseline["total_injected"] >= 100, (
        f"Total injected {baseline['total_injected']} < 100"
    )
    assert baseline["overall_recall_pct"] >= 95.0, (
        f"Overall recall {baseline['overall_recall_pct']}% < 95.0%"
    )
    assert baseline["total_fixable"] > 0 and (
        baseline["total_fixable_repaired_pass"] == baseline["total_fixable"]
    ), (
        f"Not all fixable records passed post-repair QC: "
        f"{baseline['total_fixable_repaired_pass']} / {baseline['total_fixable']}"
    )

    # Sensitivity scan across tolerance_scale in (0.5, 0.75, 1.0, 1.25, 1.5) supporting Fig. 2c
    sensitivity_scan: list[dict[str, Any]] = []
    for scale in TOLERANCE_SCAN_SCALES:
        eval_res = (
            baseline
            if abs(scale - 1.0) < 1e-12
            else evaluate_at_tolerance_scale(
                clean_gold, gold_texts, injected_cases, tolerance_scale=scale
            )
        )
        sensitivity_scan.append(
            {
                "tolerance_scale": scale,
                "clean_gold_count": eval_res["clean_gold_count"],
                "clean_gold_false_positives": eval_res["clean_gold_false_positives"],
                "clean_gold_fpr_pct": eval_res["clean_gold_fpr_pct"],
                "total_injected": eval_res["total_injected"],
                "total_detected": eval_res["total_detected"],
                "total_flagged": eval_res["total_flagged"],
                "total_fixable": eval_res["total_fixable"],
                "total_fixable_repaired_pass": eval_res["total_fixable_repaired_pass"],
                "overall_recall_pct": eval_res["overall_recall_pct"],
                "overall_precision_pct": eval_res["overall_precision_pct"],
                "overall_f1_pct": eval_res["overall_f1_pct"],
                "youden_j": eval_res["youden_j"],
                "category_recall_pct": {
                    ck: cv["recall_pct"] for ck, cv in eval_res["categories"].items()
                },
            }
        )

    unit_dist = Counter(r.unit.unit_type for r in clean_gold)
    lang_dist = Counter(r.meta.lang for r in clean_gold)
    cold_cnt = sum(1 for r in clean_gold if r.common.is_cold_region is True)

    report_payload: dict[str, Any] = {
        "benchmark_version": "paper_est_v3.synthetic_error_injection_v1.1",
        "seed": seed,
        "clean_gold_profile": {
            "clean_gold_count": baseline["clean_gold_count"],
            "unit_distribution": dict(sorted(unit_dist.items())),
            "language_distribution": dict(sorted(lang_dist.items())),
            "cold_region_count": cold_cnt,
            "warm_region_count": len(clean_gold) - cold_cnt,
            "serial_linked_records": sum(
                1 for r in clean_gold if r.meta.upstream_record_id is not None
            ),
            "applicable_rule_coverage_on_clean_gold": baseline[
                "clean_gold_applicable_rule_counts"
            ],
        },
        "clean_gold_count": baseline["clean_gold_count"],
        "clean_gold_false_positives": baseline["clean_gold_false_positives"],
        "clean_gold_fpr_pct": baseline["clean_gold_fpr_pct"],
        "total_injected": baseline["total_injected"],
        "total_detected": baseline["total_detected"],
        "total_flagged": baseline["total_flagged"],
        "total_fixable": baseline["total_fixable"],
        "total_fixable_repaired_pass": baseline["total_fixable_repaired_pass"],
        "overall_recall_pct": baseline["overall_recall_pct"],
        "overall_precision_pct": baseline["overall_precision_pct"],
        "overall_f1_pct": baseline["overall_f1_pct"],
        "youden_j": baseline["youden_j"],
        "triggered_rules_overall": baseline["triggered_rules_overall"],
        "categories": baseline["categories"],
        "tolerance_sensitivity_scan": sensitivity_scan,
        "gate3_assertions_passed": True,
    }

    target_path = (
        output_path
        if output_path is not None
        else (Path(__file__).resolve().parent / "injection_recall_report.json")
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run PhysicsQCEngine Clean Gold FPR & 5-category Synthetic Error Injection Benchmark."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path (defaults to paper_est_v3/evaluation/injection_recall_report.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BENCHMARK_SEED,
        help=f"Deterministic injection seed (default: {BENCHMARK_SEED}).",
    )
    args = parser.parse_args(argv)
    report = run_error_injection_benchmark(output_path=args.output, seed=args.seed)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

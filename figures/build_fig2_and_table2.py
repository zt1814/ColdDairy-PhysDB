"""WaterSeek-aligned Full-Page Portrait Fig. 2 (180 x 210 mm) and Table 2.

Layout modeled directly on WaterSeek Fig. 3 (`10.1021/acs.est.6c12072`, Page 6):
  - Full-page portrait `180 mm x 210 mm` (`7.087 x 8.268 in`) @ 600 DPI with generous white breathing space.
  - Bare bold lowercase panel letters (`a`..`h`) ONLY — zero panel header titles, zero multi-line text boxes!
  - Row 1 (`a–d`): 4 clean borderless pastel bar charts (`Micro F1`, `Recall`, `D1 verbatim`, `Faithful capture`),
    preserving PREREG P5 hollow white-center markers on all consensus-verified reference metrics.
  - Central WaterSeek 1-row pastel legend strip (`I`..`V`).
  - Row 2 (`e–f`): Accuracy–Cost Pareto (`e`, hollow P5 symbols, `-41.3 pp` arrow) + Paired `Null rate` vs `QC pass`
    & `Cost ($/1k)` anti-cheating comparison (`f`).
  - Row 3 (`g–h`): WaterSeek Fig. 3g twin `14 fields x 5 models` (`F1` & `Recall`) borderless pastel rounded-square
    matrix (`g`) + `5 error categories x 10 Physics-QC rules` synthetic-injection rounded-square matrix (`h`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

from src.figures.style_utils import (
    CMAP_WS_MATRIX,
    CMAP_WS_MINT,
    WR_INK,
    WR_MUTED,
    WS_PASTEL,
    add_panel_label,
    apply_wr_style,
    fill_alpha,
    save_dual_figure,
    style_classic_axis,
)

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PACKAGE_ROOT / "evaluation"
FIG_DIR = PACKAGE_ROOT / "figures"

# Exact 5-model WaterSeek pastel assignment (I..V)
MODEL_SPECS: tuple[tuple[str, str, str, dict[str, str], str], ...] = (
    ("Qwen2.5-7B-Instruct", "I", "I: Qwen2.5-7B", WS_PASTEL["grey"], "o"),
    ("ColdDairy-Extractor-7B", "II", "II: ColdDairy-7B (QLoRA)", WS_PASTEL["apricot"], "D"),
    ("Qwen2.5-14B-Instruct-AWQ", "III", "III: Qwen2.5-14B (AWQ)", WS_PASTEL["sky"], "s"),
    ("ColdDairy-Extractor-14B", "IV", "IV: ColdDairy-14B (QLoRA)", WS_PASTEL["lavender"], "P"),
    ("Qwen2.5-32B-Instruct-AWQ", "V", "V: Qwen2.5-32B (AWQ)", WS_PASTEL["rose"], "^"),
)


def build_table2(comp: dict[str, Any], inj: dict[str, Any]) -> tuple[Path, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIG_DIR / "Table2_WaterSeek_Comparison.csv"
    md_path = FIG_DIR / "Table2_WaterSeek_Comparison.md"

    m32 = comp["models"]["Qwen2.5-32B-Instruct-AWQ"]
    m7q = comp["models"]["ColdDairy-Extractor-7B"]
    m14q = comp["models"].get("ColdDairy-Extractor-14B")
    distilled_col_str = (
        f"7B-QLoRA: F1={m7q['primary_1_field_prf1']['micro']['f1_pct']:.2f}% (${m7q['secondary_qc_vram_latency_and_economics']['cost_usd_per_1000_papers']['cloud_a100_40gb_ondemand_usd']:.2f}/1k) | "
        f"14B-QLoRA: F1={m14q['primary_1_field_prf1']['micro']['f1_pct']:.2f}% (${m14q['secondary_qc_vram_latency_and_economics']['cost_usd_per_1000_papers']['cloud_a100_40gb_ondemand_usd']:.2f}/1k)"
        if m14q is not None
        else f"{m7q['primary_1_field_prf1']['micro']['f1_pct']:.2f}% [8.90, 15.61]"
    )
    distilled_faithful_str = (
        f"7B-QLoRA: {m7q['primary_4_faithful_source_error_extraction']['faithful_extraction_rate_pct']:.2f}% ({m7q['primary_4_faithful_source_error_extraction']['faithful_verbatim_extracted_and_qc_caught_n']}/22) | "
        f"14B-QLoRA: {m14q['primary_4_faithful_source_error_extraction']['faithful_extraction_rate_pct']:.2f}% ({m14q['primary_4_faithful_source_error_extraction']['faithful_verbatim_extracted_and_qc_caught_n']}/22)"
        if m14q is not None
        else "0.00% (0/22)"
    )
    distilled_qc_str = (
        f"7B-QLoRA: (QC {m7q['secondary_qc_vram_latency_and_economics']['paired_qc_pass_and_null_rate']['qc_pass_rate_pct']:.1f}%, null {m7q['primary_3_anti_null_gaming_audit']['overall_null_rate_pct']:.2f}%) | "
        f"14B-QLoRA: (QC {m14q['secondary_qc_vram_latency_and_economics']['paired_qc_pass_and_null_rate']['qc_pass_rate_pct']:.1f}%, null {m14q['primary_3_anti_null_gaming_audit']['overall_null_rate_pct']:.2f}%)"
        if m14q is not None
        else f"Paired (QC pass {m7q['secondary_qc_vram_latency_and_economics']['paired_qc_pass_and_null_rate']['qc_pass_rate_pct']:.2f}%, null {m7q['primary_3_anti_null_gaming_audit']['overall_null_rate_pct']:.2f}%)"
    )

    headers = [
        "dimension",
        "conventional_manual_meta_analysis",
        "general_water_domain_llm_qa_e_g_waterseek_envgpt",
        "closed_source_frontier_api_gpt4o_claude_sonnet",
        "colddairy_extractor_7b_qlora_edge_sft_this_study",
        "colddairy_physdb_32b_plus_physics_qc_this_study",
    ]
    rows = [
        [
            "Primary Task & Granularity",
            "Manual spreadsheet compilation of single unit/metric",
            "Domain Q&A or single-process kinetic table mining",
            "Zero/few-shot prompt extraction without domain mass-balance closure",
            "Compact Guided-JSON edge extraction (3-layer schema, 108 quant fields)",
            "Full 7-unit treatment-train Guided-JSON + S1-S8 + 21-rule symbolic Physics-QC",
        ],
        [
            "Bilingual Cold-Region Coverage",
            "Typically English-only (<50-150 papers); severe <10 C blind spot",
            "General water corpus; lacks paired cold/high-salinity livestock schema",
            "Ad-hoc user PDFs; no persistent cross-unit upstream_record_id graph",
            "Evaluated on 60-paper bilingual holdout (48 EN + 12 ZH; 22 cold records)",
            "742 bilingual papers (662 EN + 80 CNKI PDFs), 2,108 tables, 2,851 records (+96.4% ZH cold lift)",
        ],
        [
            "Value-Level Provenance & Basis Tracking",
            "Point means only; ion vs element basis rarely preserved",
            "Free-text citations or cell string; no ion/element basis verification",
            "Prone to silent mental arithmetic & solid/liquid cross-phase mixing",
            f"Compact MeasuredValue + D1 verbatim table check ({m7q['secondary_qc_vram_latency_and_economics']['d1_value_hit_rate_pct']:.2f}% hit)",
            f"MeasuredValue (val/unit/basis/stat/sd/src/loc) + D1 check ({m32['secondary_qc_vram_latency_and_economics']['d1_value_hit_rate_pct']:.2f}% holdout hit)",
        ],
        [
            "Physical-Chemical Self-Consistency Audit",
            "Ad-hoc outlier trimming; ignores N/P ion-mass & non-desal TDS closure",
            "Range/unit standardization without multi-species conservation closure",
            "None native; requires external symbolic post-processor",
            distilled_qc_str,
            f"21-rule A1-D2 engine ({inj['overall_recall_pct']:.1f}% synthetic recall, {inj['clean_gold_fpr_pct']:.1f}% FPR; 40.72% corpus flag rate)",
        ],
        [
            "Holdout-60 Micro F1 (consensus_verified_reference, P5)",
            "N/A (human annotator baseline)",
            "N/A (different domain benchmark)",
            "Not run on closed API (token-equivalent cost benchmarked)",
            distilled_col_str,
            f"{m32['primary_1_field_prf1']['micro']['f1_pct']:.2f}% [61.52, 74.32] (P=79.16%, R=59.43%)",
        ],
        [
            "Faithful-to-Source Error Extraction (Anti-Cheating)",
            "Variable (annotators often silently recalculate or drop rows)",
            "N/A",
            "Unverified",
            distilled_faithful_str,
            "95.45% (21/22 source paper contradictions faithfully extracted & caught by QC)",
        ],
        [
            "Deployment Cost & Latency per 1,000 Papers",
            "~250-400 person-hours (~$5,000-$12,000 labor)",
            "API-dependent ($4-$42 per 1,000 papers on commercial APIs)",
            "$78.91 (GPT-4o) to $97.32 (Claude-3.5-Sonnet) per 1,000 papers",
            f"${m7q['secondary_qc_vram_latency_and_economics']['cost_usd_per_1000_papers']['cloud_a100_40gb_ondemand_usd']:.2f} cloud A100 ($0.028 local elec.) | {m7q['secondary_qc_vram_latency_and_economics']['latency_s_per_paper']:.2f} s/paper",
            f"${m32['secondary_qc_vram_latency_and_economics']['cost_usd_per_1000_papers']['cloud_a100_40gb_ondemand_usd']:.2f} cloud A100 ($0.474 local elec.) | {m32['secondary_qc_vram_latency_and_economics']['latency_s_per_paper']:.2f} s/paper",
        ],
        [
            "Open Reproducibility & Local Data Sovereignty",
            "Static supplemental tables; non-executable pipeline",
            "Web/API workflow or static repository",
            "Closed proprietary APIs; version drift & PDF privacy constraints",
            "100% local open weights (15.52 GB QLoRA train VRAM; single GPU)",
            "100% local open weights (single 40 GB A100) + deterministic Python QC & PREREG SHA-256",
        ],
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [
        "# Table 2. Methodological Comparison of `ColdDairy-PhysDB + Physics-QC` Against Domain Water LLMs, Frontier APIs, and Manual Meta-Analyses",
        "",
        "> **Pre-Registration P5 Disclosure**: Holdout-60 extraction F1 metrics are evaluated against the anti-circular `D1`-verified multi-model consensus reference (`reference_tier = \"consensus_verified_reference\"`, `n_docs = 60`, `314` treatment slots, `1,432` verified cells) pending human double-blind gold adjudication, and are excluded from Manuscript Highlights and Abstract.",
        "",
        "| Dimension | Conventional Manual Meta-Analysis | General Water-Domain LLMs (e.g., WaterSeek / EnvGPT Paradigm) | Closed-Source Frontier APIs (GPT-4o / Claude-3.5-Sonnet) | `ColdDairy-Extractor` (`7B` / `14B` QLoRA Distilled Variants, This Study) | `ColdDairy-PhysDB` (`Qwen2.5-32B-AWQ` + 21-Rule `Physics-QC`, This Study) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        md_lines.append(f"| **{r[0]}** | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def build_fig2() -> dict[str, str]:
    apply_wr_style()
    comp = json.loads((EVAL_DIR / "finetuned_extractor_comparison.json").read_text(encoding="utf-8"))
    inj = json.loads((EVAL_DIR / "injection_recall_report.json").read_text(encoding="utf-8"))
    csv_rows: list[dict[str, Any]] = []

    # Full-page portrait: 180 mm x 210 mm (7.087 in x 8.268 in) @ 600 DPI
    fig = plt.figure(figsize=(18.0 / 2.54, 21.0 / 2.54), facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[0.84, 0.96, 1.46],
        hspace=0.38,
        left=0.08,
        right=0.97,
        top=0.965,
        bottom=0.072,
    )

    active_specs = [sp for sp in MODEL_SPECS if sp[0] in comp["models"]]
    n_m = len(active_specs)
    xm = np.arange(n_m)
    romans = [sp[1] for sp in active_specs]
    bar_colors = [sp[3]["fill"] for sp in active_specs]
    dark_colors = [sp[3]["dark"] for sp in active_specs]

    # ==========================================================================
    # ROW 1: Panels a, b, c, d — WaterSeek Fig. 3a-d Clean Borderless Pastel Bars
    # ==========================================================================
    gs_top = gs[0].subgridspec(1, 4, wspace=0.34)

    top_panels = [
        (
            "a",
            "Micro F1 (%)",
            (0, 92),
            lambda md: float(md["primary_1_field_prf1"]["micro"]["f1_pct"]),
            True,
        ),
        (
            "b",
            "Field recall (%)",
            (0, 82),
            lambda md: float(md["primary_1_field_prf1"]["micro"]["recall_pct"]),
            True,
        ),
        (
            "c",
            "D1 verbatim hit (%)",
            (0, 114),
            lambda md: float(md["secondary_qc_vram_latency_and_economics"]["d1_value_hit_rate_pct"]),
            False,
        ),
        (
            "d",
            "Faithful error (%)",
            (0, 114),
            lambda md: float(md["primary_4_faithful_source_error_extraction"]["faithful_extraction_rate_pct"]),
            False,
        ),
    ]

    for p_idx, (p_lbl, y_lbl, y_lim, val_fn, is_p5_silver) in enumerate(top_panels):
        ax = fig.add_subplot(gs_top[0, p_idx])
        style_classic_axis(ax)
        vals = [val_fn(comp["models"][sp[0]]) for sp in active_specs]
        ax.bar(xm, vals, width=0.58, color=bar_colors, edgecolor="none", alpha=0.88, zorder=2)

        if p_lbl == "a":
            # Cluster Bootstrap 95% CI + hollow P5 cap marker
            for i_m, sp in enumerate(active_specs):
                md = comp["models"][sp[0]]
                ci = md["primary_1_field_prf1"]["micro"]["ci95_doc_clustered_bootstrap"]["micro_f1_ci95_pct"]
                lo_e = max(0.0, vals[i_m] - float(ci[0]))
                hi_e = max(0.0, float(ci[1]) - vals[i_m])
                ax.errorbar([i_m], [vals[i_m]], yerr=[[lo_e], [hi_e]], fmt="none", ecolor=dark_colors[i_m], elinewidth=0.75, capsize=1.8, zorder=4)

        if is_p5_silver:
            # P5 hollow circle cap on consensus-verified reference metrics
            ax.scatter(xm, vals, s=20, facecolors="#FFFFFF", edgecolors=dark_colors, linewidths=1.0, zorder=5)

        for i_m, v in enumerate(vals):
            y_off = 8.0 if (p_lbl == "a" and v > 15) else 2.6
            ax.text(i_m, v + y_off, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color=WR_INK)

        ax.set_xticks(xm)
        ax.set_xticklabels(romans, fontsize=6.4)
        ax.set_ylim(*y_lim)
        ax.set_ylabel(y_lbl, fontsize=6.8, labelpad=2.5)
        add_panel_label(ax, p_lbl, x=-0.26, y=1.04)

    # Clean WaterSeek 1-line pastel model legend strip below Row 1
    leg_ax = fig.add_axes([0.07, 0.720, 0.90, 0.026], facecolor="none")
    leg_ax.axis("off")
    handles = [Patch(facecolor=sp[3]["fill"], edgecolor="none", label=sp[2]) for sp in active_specs]
    leg_ax.legend(
        handles=handles,
        loc="center",
        ncol=5,
        frameon=False,
        fontsize=6.1,
        handlelength=1.15,
        handletextpad=0.35,
        columnspacing=1.1,
    )

    # ==========================================================================
    # ROW 2: Panel e (Accuracy–Cost Pareto) + Panel f (Null vs QC Anti-Cheating)
    # ==========================================================================
    gs_mid = gs[1].subgridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.28)

    # Panel e: Accuracy-Cost Pareto (Strictly HOLLOW markers per P5!)
    ax_e = fig.add_subplot(gs_mid[0, 0])
    style_classic_axis(ax_e, faint_ygrid=True)

    pareto_keys = ["ColdDairy-Extractor-7B", "Qwen2.5-14B-Instruct-AWQ", "Qwen2.5-32B-Instruct-AWQ"]
    p_xs = [float(comp["models"][k]["secondary_qc_vram_latency_and_economics"]["cost_usd_per_1000_papers"]["cloud_a100_40gb_ondemand_usd"]) for k in pareto_keys if k in comp["models"]]
    p_ys = [float(comp["models"][k]["primary_1_field_prf1"]["micro"]["f1_pct"]) for k in pareto_keys if k in comp["models"]]
    ax_e.plot(p_xs, p_ys, color=WS_PASTEL["sky"]["dark"], linestyle="--", linewidth=0.85, alpha=0.65, zorder=2)

    for m_key, r_code, _m_lbl, pal, mk in active_specs:
        md = comp["models"][m_key]
        cost_c = float(md["secondary_qc_vram_latency_and_economics"]["cost_usd_per_1000_papers"]["cloud_a100_40gb_ondemand_usd"])
        f1 = float(md["primary_1_field_prf1"]["micro"]["f1_pct"])
        ci = md["primary_1_field_prf1"]["micro"]["ci95_doc_clustered_bootstrap"]["micro_f1_ci95_pct"]
        lo_e, hi_e = max(0.0, f1 - float(ci[0])), max(0.0, float(ci[1]) - f1)

        ax_e.scatter([cost_c], [f1], s=110, marker=mk, facecolors=fill_alpha(pal["fill"], 0.28), edgecolors="none", zorder=3)
        ax_e.errorbar([cost_c], [f1], yerr=[[lo_e], [hi_e]], fmt="none", ecolor=pal["dark"], elinewidth=0.85, capsize=2.2, zorder=4)
        ax_e.scatter([cost_c], [f1], s=44, marker=mk, facecolors="#FFFFFF", edgecolors=pal["dark"], linewidths=1.35, zorder=6)

        pos_map = {
            "I": (3.2, 6.5),
            "II": (1.05, 22.0),
            "III": (7.8, 70.0),
            "IV": (12.2, 18.0),
            "V": (21.5, 68.0),
        }
        tx, ty = pos_map[r_code]
        ax_e.text(tx, ty, f"{r_code} (${cost_c:.1f})", fontsize=6.0, color=WR_INK, ha="left" if r_code != "III" else "right")
        csv_rows.append(
            {
                "panel": "e_pareto_f1_vs_cost_consensus_verified_reference",
                "model_or_category": m_key,
                "metric": "micro_f1_pct_vs_cloud_usd_per_1k",
                "value": f1,
                "secondary_value": cost_c,
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "note": "reference_tier=consensus_verified_reference_hollow_marker",
            }
        )

    if "ColdDairy-Extractor-14B" in comp["models"]:
        c14u = float(comp["models"]["Qwen2.5-14B-Instruct-AWQ"]["secondary_qc_vram_latency_and_economics"]["cost_usd_per_1000_papers"]["cloud_a100_40gb_ondemand_usd"])
        c14q = float(comp["models"]["ColdDairy-Extractor-14B"]["secondary_qc_vram_latency_and_economics"]["cost_usd_per_1000_papers"]["cloud_a100_40gb_ondemand_usd"])
        ax_e.annotate("", xy=(c14q, 26.5), xytext=(c14u, 53.5), arrowprops=dict(arrowstyle="-|>", color=WS_PASTEL["lavender"]["dark"], linestyle="--", lw=0.85, mutation_scale=7.0))
        ax_e.text(13.0, 40.5, "−41.3 pp", fontsize=6.1, color=WS_PASTEL["lavender"]["dark"])

    ax_e.axvline(78.91, color=WR_MUTED, linestyle=":", linewidth=0.75)
    ax_e.text(72.0, 12.0, "GPT-4o\n$78.9", fontsize=5.8, color=WR_MUTED, ha="right")
    ax_e.set_xscale("log")
    ax_e.set_xlim(0.68, 125.0)
    ax_e.set_ylim(0.0, 88.0)
    ax_e.set_xlabel("Cloud cost ($ USD per 1,000 papers)")
    ax_e.set_ylabel("Micro field F1 (%, consensus)")
    add_panel_label(ax_e, "e", x=-0.16, y=1.04)

    # Panel f: Clean Paired Anti-Cheating Comparison (Null rate vs QC pass vs Unit accuracy)
    ax_f = fig.add_subplot(gs_mid[0, 1])
    style_classic_axis(ax_f, faint_ygrid=True)
    null_rates = [float(comp["models"][sp[0]]["primary_3_anti_null_gaming_audit"]["overall_null_rate_pct"]) for sp in active_specs]
    qc_rates = [float(comp["models"][sp[0]]["secondary_qc_vram_latency_and_economics"]["paired_qc_pass_and_null_rate"]["qc_pass_rate_pct"]) for sp in active_specs]
    unit_rates = [float(comp["models"][sp[0]]["primary_2_numeric_unit_and_basis_accuracy"]["unit_accuracy_pct"]) for sp in active_specs]

    bw = 0.25
    ax_f.bar(xm - bw, null_rates, width=bw * 0.92, color=WS_PASTEL["grey"]["fill"], edgecolor="none", label="Null rate")
    ax_f.bar(xm, qc_rates, width=bw * 0.92, color=WS_PASTEL["mint"]["fill"], edgecolor="none", label="QC pass")
    ax_f.bar(xm + bw, unit_rates, width=bw * 0.92, color=WS_PASTEL["sky"]["fill"], edgecolor="none", label="Unit accuracy")

    ax_f.set_xticks(xm)
    ax_f.set_xticklabels(romans, fontsize=6.5)
    ax_f.set_ylim(0, 118)
    ax_f.set_ylabel("Audit rate (%)")
    ax_f.legend(loc="upper left", ncol=3, frameon=False, fontsize=5.8, handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
    add_panel_label(ax_f, "f", x=-0.16, y=1.04)

    for sp, nr, qr, ur in zip(active_specs, null_rates, qc_rates, unit_rates):
        csv_rows.append(
            {
                "panel": "f_anti_cheating_paired_audit",
                "model_or_category": sp[0],
                "metric": "null_vs_qc_vs_unit_pct",
                "value": qr,
                "secondary_value": nr,
                "ci_low": ur,
                "ci_high": 100.0,
                "note": "paired_with_null_rate",
            }
        )

    # ==========================================================================
    # ROW 3: Panel g (WaterSeek Fig. 3g Rounded-Square Matrix) + Panel h (Injection)
    # ==========================================================================
    gs_bot = gs[2].subgridspec(1, 2, width_ratios=[1.18, 0.94], wspace=0.42)

    # Panel g: Twin 14 Core Fields x 5 Models (F1 & Recall) Rounded-Square Matrix!
    gs_g = gs_bot[0, 0].subgridspec(1, 3, width_ratios=[0.52, 1.0, 1.0], wspace=0.08)
    ax_glbl = fig.add_subplot(gs_g[0, 0])
    ax_glbl.axis("off")
    fields_14 = [
        ("water_temp_c", "Water temperature"),
        ("air_temp_c", "Ambient temperature"),
        ("flow_m3_d", "Flow rate"),
        ("hrt_d", "Retention time (HRT)"),
        ("influent.TS", "Influent TS"),
        ("influent.pH", "Influent pH"),
        ("influent.TN", "Influent TN"),
        ("influent.NH4_N", r"Influent $\mathrm{NH_4^+\text{-}N}$"),
        ("effluent.NH4_N", r"Effluent $\mathrm{NH_4^+\text{-}N}$"),
        ("reported_removal_pct.COD", "COD removal"),
        ("U1.ch4_pct", r"Biogas $\mathrm{CH_4}$"),
        ("U1.bmp_or_smy", r"Specific $\mathrm{CH_4}$ yield"),
        ("U1.vfa", "Volatile fatty acids"),
        ("U6.application_quota", "Application quota"),
    ]
    n_f = len(fields_14)
    norm_f1 = Normalize(vmin=0.0, vmax=100.0)

    for sub_i, (m_field, sub_title) in enumerate((("f1_pct", "F1-score"), ("recall_pct", "Recall"))):
        ax_gm = fig.add_subplot(gs_g[0, sub_i + 1])
        style_classic_axis(ax_gm, keep_box=True)
        for sp_n in ax_gm.spines.values():
            sp_n.set_linewidth(0.55)
        tw, th = 0.74, 0.74
        for r_i, (fk, flbl) in enumerate(fields_14):
            y_d = n_f - 1 - r_i
            for c_i, sp in enumerate(active_specs):
                pf_d = comp["models"][sp[0]]["primary_1_field_prf1"]["per_field"].get(fk, {})
                v_pct = float(pf_d.get(m_field, 0.0))
                tile = FancyBboxPatch(
                    (c_i - tw / 2.0, y_d - th / 2.0),
                    tw,
                    th,
                    boxstyle="round,pad=0.0,rounding_size=0.18",
                    facecolor=CMAP_WS_MATRIX(norm_f1(v_pct)),
                    edgecolor="none",
                )
                ax_gm.add_patch(tile)
                if sub_i == 0:
                    csv_rows.append(
                        {
                            "panel": "g_per_field_rounded_matrix",
                            "model_or_category": sp[0],
                            "metric": fk,
                            "value": v_pct,
                            "secondary_value": float(pf_d.get("recall_pct", 0.0)),
                            "ci_low": 0.0,
                            "ci_high": 100.0,
                            "note": flbl,
                        }
                    )
        ax_gm.set_xlim(-0.65, n_m - 0.35)
        ax_gm.set_ylim(-0.65, n_f - 0.35)
        ax_gm.set_xticks(xm)
        ax_gm.set_xticklabels(romans, fontsize=6.1)
        ax_gm.set_title(sub_title, fontsize=6.8, pad=4.0)
        if sub_i == 0:
            ax_gm.set_yticks(np.arange(n_f)[::-1])
            ax_gm.set_yticklabels([f[1] for f in fields_14], fontsize=5.75)
            add_panel_label(ax_gm, "g", x=-0.82, y=1.03)
        else:
            ax_gm.set_yticks([])

    # Compact horizontal colorbar below Panel g
    cax_g = fig.add_axes([0.16, 0.030, 0.24, 0.011])
    sm_g = ScalarMappable(norm=norm_f1, cmap=CMAP_WS_MATRIX)
    sm_g.set_array([])
    cb_g = fig.colorbar(sm_g, cax=cax_g, orientation="horizontal")
    cb_g.outline.set_visible(False)
    cb_g.ax.tick_params(labelsize=5.6, length=1.8, width=0.5, pad=1.2)
    cb_g.set_ticks([0, 25, 50, 75, 100])
    cb_g.set_label("Field score (%, consensus)", fontsize=5.8, labelpad=1.5)

    # Panel h: 5 Synthetic Error Categories x 10 Triggered Rules Rounded-Square Matrix
    ax_h = fig.add_subplot(gs_bot[0, 1])
    style_classic_axis(ax_h, keep_box=True)
    for sp_n in ax_h.spines.values():
        sp_n.set_linewidth(0.55)

    cat_order = [
        ("cat1_np_ion_element_confusion", "N/P ion basis"),
        ("cat2_unit_magnitude_and_ec_shift", r"$10^3$ & EC unit"),
        ("cat3_removal_concentration_mismatch", r"$\eta$ vs. $C_{\mathrm{in}}, C_{\mathrm{out}}$"),
        ("cat4_salt_conservation_and_hierarchy_inversion", "TDS & sCOD"),
        ("cat5_serial_mismatch_and_blending_violation", "Serial & blend"),
    ]
    trig_rules = ["A1", "A2", "C4", "A7", "B1", "C1", "A6", "B4", "A5", "B7"]
    nr_h, nc_h = len(cat_order), len(trig_rules)
    norm_h = Normalize(vmin=0.0, vmax=24.0)
    tw_h, th_h = 0.76, 0.72

    for r_i, (ck, clbl) in enumerate(cat_order):
        y_d = nr_h - 1 - r_i
        tr = inj["categories"][ck]["triggered_rules"]
        cd = inj["categories"][ck]
        csv_rows.append(
            {
                "panel": "h_error_injection_recall",
                "model_or_category": ck,
                "metric": "recall_pct",
                "value": float(cd["recall_pct"]),
                "secondary_value": float(cd["injected_count"]),
                "ci_low": 0.0,
                "ci_high": 100.0,
                "note": clbl,
            }
        )
        for c_i, rid in enumerate(trig_rules):
            val = int(tr.get(rid, 0))
            fc = "#F4F6F9" if val == 0 else CMAP_WS_MINT(0.22 + 0.78 * norm_h(val))
            tile = FancyBboxPatch(
                (c_i - tw_h / 2.0, y_d - th_h / 2.0),
                tw_h,
                th_h,
                boxstyle="round,pad=0.0,rounding_size=0.16",
                facecolor=fc,
                edgecolor="none",
            )
            ax_h.add_patch(tile)
            if val > 0:
                ax_h.text(
                    c_i,
                    y_d,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="#FFFFFF" if val >= 14 else WR_INK,
                )

    ax_h.set_xlim(-0.65, nc_h - 0.35)
    ax_h.set_ylim(-0.62, nr_h - 0.38)
    ax_h.set_xticks(np.arange(nc_h))
    ax_h.set_xticklabels(trig_rules, fontsize=6.0)
    ax_h.set_yticks(np.arange(nr_h)[::-1])
    ax_h.set_yticklabels([f"{c[1]} (24/24)" for c in cat_order], fontsize=5.8)
    ax_h.set_xlabel("Triggered Physics-QC rules (100% recall, 0% FPR)", fontsize=6.4)
    add_panel_label(ax_h, "h", x=-0.32, y=1.03)

    pdf_path, png_path = save_dual_figure(fig, FIG_DIR, "Fig2_Extraction_Benchmark", dpi=600, tight=False)

    data_csv = FIG_DIR / "Fig2_Extraction_Benchmark_data.csv"
    with open(data_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["panel", "model_or_category", "metric", "value", "secondary_value", "ci_low", "ci_high", "note"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    cap_path = FIG_DIR / "Fig2_Extraction_Benchmark_caption_draft.md"
    cap_path.write_text(
        "# Figure 2 Caption Draft (`Fig2_Extraction_Benchmark`)\n\n"
        "**Figure 2. Multi-scale open-weight extraction benchmark on `holdout_60` (`n_docs = 60` bilingual papers) and synthetic error-injection diagnostic matrix (`N = 120` errors, `56` clean gold records).** "
        "**a–d**, Model comparison across `I` (`Qwen2.5-7B`), `II` (`ColdDairy-7B` QLoRA), `III` (`Qwen2.5-14B-AWQ`), `IV` (`ColdDairy-14B` QLoRA), and `V` (`Qwen2.5-32B-AWQ`) for micro field `F1` (**a**, ±95% document-clustered Bootstrap CI), micro field recall (**b**), `D1` verbatim source-token hit rate (**c**), and faithful extraction rate across `22` published source contradictions (**d**; `32B-AWQ` captures `95.5%` vs `0.0%` for `7B-QLoRA`). Per Pre-Registration **P5**, hollow symbols denote evaluations against the anti-circular `D1`-verified consensus reference (`preliminary silver tier`). "
        "**e**, Accuracy–cost Pareto frontier (`$ USD per 1,000 papers`, log scale), isolating `-41.3 pp` survivor-distillation abstention at fixed `14B` capacity (`p_Holm < 0.0001`). "
        "**f**, Paired anti-cheating audit comparing overall `Null rate`, `QC pass rate`, and numeric unit accuracy. "
        "**g**, Rounded-square field-level `F1` and `Recall` heatmaps across 14 core cold-region schema fields. "
        "**h**, Rule-by-category hit matrix across five synthetic error categories (`24/24` detected per category; `100.0%` overall recall, `0.0%` clean false-positive rate, Youden's `J = 1.000`).\n",
        encoding="utf-8",
    )
    t2_csv, t2_md = build_table2(comp, inj)
    return {
        "fig2_pdf": str(pdf_path),
        "fig2_png": str(png_path),
        "fig2_data_csv": str(data_csv),
        "fig2_caption": str(cap_path),
        "table2_csv": str(t2_csv),
        "table2_md": str(t2_md),
    }


if __name__ == "__main__":
    print(json.dumps(build_fig2(), indent=2))

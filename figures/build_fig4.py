"""WaterSeek-aligned Full-Page Portrait Fig. 4 (180 x 225 mm): Hybrid & Monotone ML Governance.

Modeled directly on WaterSeek Fig. 5 (`10.1021/acs.est.6c12072`, Page 9):
  - Full-page portrait `180 mm x 225 mm` (`7.087 x 8.858 in`) @ 600 DPI with generous white air.
  - Bare bold lowercase panel letters (`a`..`i`) ONLY — zero panel header titles, zero multi-line text blocks!
  - Row 1 (`a–c`): 3 flat pastel algorithmic micro-schematics (`M-mech` Arrhenius kinetics, `M-mono`
    monotone-constrained boosting tree, `M-hyb` mechanistic baseline + residual boosting tree).
  - Row 2 (`d–e`): 4 splits x 6 models RMSE pastel bars (`d`) + `<15 °C` cold-extrapolation dumbbell (`e`).
  - Row 3 (`f–g`): `P3` `20x` random-drop half-violin permutation (`f`) + Group Conformal `90%` PICP &
    Mahalanobis `95%` Applicability Domain (`g`).
  - Row 4 (`h–i`): WaterSeek Fig. 5m pastel horizontal `Mean |SHAP value|` importance (`h`) + diverging
    `TreeSHAP` Spearman directional sign audit (`i`).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch
import numpy as np
from scipy.stats import gaussian_kde

from src.figures.style_utils import (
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
MOD_JSON = PACKAGE_ROOT / "modeling" / "h1_h2_modeling_results.json"
FIG_DIR = PACKAGE_ROOT / "figures"

MODEL_ORDER: tuple[str, ...] = ("M-mech", "M-xgb", "M-rf", "M-mono", "M-gam_linear", "M-hyb")
MODEL_SHORT: dict[str, str] = {
    "M-mech": "M-mech",
    "M-xgb": "M-xgb",
    "M-rf": "M-rf",
    "M-mono": "M-mono",
    "M-gam_linear": "M-gam",
    "M-hyb": "M-hyb",
}
MODEL_PALS: dict[str, dict[str, str]] = {
    "M-mech": WS_PASTEL["grey"],
    "M-xgb": WS_PASTEL["rose"],
    "M-rf": WS_PASTEL["apricot"],
    "M-mono": WS_PASTEL["sky"],
    "M-gam_linear": WS_PASTEL["lavender"],
    "M-hyb": WS_PASTEL["mint"],
}


def _draw_tree_schematic(ax: Any, cx: float, y_top: float, w: float, leaf_col: str, monotone_tag: bool = False) -> None:
    """Draw a clean WaterSeek Fig. 5b/c-style flat pastel decision tree."""
    root = (cx, y_top)
    l1_l, l1_r = (cx - w * 0.48, y_top - 0.24), (cx + w * 0.48, y_top - 0.24)
    leaves = [
        (cx - w * 0.72, y_top - 0.50),
        (cx - w * 0.24, y_top - 0.50),
        (cx + w * 0.24, y_top - 0.50),
        (cx + w * 0.72, y_top - 0.50),
    ]
    for dst in (l1_l, l1_r):
        ax.plot([root[0], dst[0]], [root[1], dst[1]], color="#475569", lw=0.70, zorder=2)
    for src, pair in ((l1_l, leaves[:2]), (l1_r, leaves[2:])):
        for dst in pair:
            ax.plot([src[0], dst[0]], [src[1], dst[1]], color="#475569", lw=0.70, zorder=2)

    ax.add_patch(Circle(root, radius=0.068, facecolor="#F5F3EC", edgecolor="#334155", lw=0.75, zorder=4))
    for nd in (l1_l, l1_r):
        ax.add_patch(Circle(nd, radius=0.065, facecolor=WS_PASTEL["sky"]["fill"], edgecolor="#334155", lw=0.65, zorder=4))
    for lf in leaves:
        ax.add_patch(Circle(lf, radius=0.060, facecolor=leaf_col, edgecolor="#334155", lw=0.60, zorder=4))
    if monotone_tag:
        ax.annotate("", xy=(cx + w * 0.72, y_top - 0.63), xytext=(cx - w * 0.72, y_top - 0.63), arrowprops=dict(arrowstyle="-|>", color=WS_PASTEL["sky"]["dark"], lw=0.8, mutation_scale=6.5))


def build_fig4() -> dict[str, str]:
    apply_wr_style()
    data = json.loads(MOD_JSON.read_text(encoding="utf-8"))
    b23 = data["step_b2_b3_splits_and_hybrid_modeling"]
    b4 = data["step_b4_h1_downstream_permutation_test"]
    b5 = data["step_b5_uncertainty_ad_treeshap_and_holm"]
    csv_rows: list[dict[str, Any]] = []

    # Full-page portrait: 180 mm x 225 mm (7.087 in x 8.858 in) @ 600 DPI
    fig = plt.figure(figsize=(18.0 / 2.54, 22.5 / 2.54), facecolor="#FFFFFF")
    gs = fig.add_gridspec(
        4,
        1,
        height_ratios=[0.66, 1.00, 0.96, 1.04],
        hspace=0.40,
        left=0.09,
        right=0.97,
        top=0.965,
        bottom=0.050,
    )

    # ==========================================================================
    # ROW 1: Panels a, b, c — WaterSeek Fig. 5a-c Flat Pastel Model Schematics
    # ==========================================================================
    gs_r1 = gs[0].subgridspec(1, 3, wspace=0.28)

    # Panel a: M-mech (Arrhenius Smooth Kinetic Envelope)
    ax_a = fig.add_subplot(gs_r1[0, 0])
    ax_a.set_xlim(0.0, 1.15)
    ax_a.set_ylim(0.0, 1.05)
    ax_a.axis("off")
    add_panel_label(ax_a, "a", x=-0.10, y=0.96)
    ax_a.annotate("", xy=(1.04, 0.14), xytext=(0.12, 0.14), arrowprops=dict(arrowstyle="-|>", color=WR_INK, lw=0.75, mutation_scale=6.5))
    ax_a.annotate("", xy=(0.12, 0.90), xytext=(0.12, 0.14), arrowprops=dict(arrowstyle="-|>", color=WR_INK, lw=0.75, mutation_scale=6.5))
    xs_m = np.linspace(0.18, 0.96, 80)
    ys_m = 0.24 + 0.56 * (1.0 - np.exp(-3.1 * (xs_m - 0.15)))
    ax_a.fill_between(xs_m, ys_m - 0.11, ys_m + 0.11, color=WS_PASTEL["rose"]["bg"], alpha=0.95)
    ax_a.plot(xs_m, ys_m - 0.11, color=WS_PASTEL["rose"]["fill"], ls="--", lw=0.75)
    ax_a.plot(xs_m, ys_m + 0.11, color=WS_PASTEL["rose"]["fill"], ls="--", lw=0.75)
    ax_a.plot(xs_m, ys_m, color=WS_PASTEL["rose"]["dark"], lw=1.25)
    pts_x = [0.24, 0.34, 0.44, 0.55, 0.67, 0.78, 0.89]
    pts_y = [0.39, 0.41, 0.58, 0.61, 0.75, 0.69, 0.80]
    ax_a.scatter(pts_x, pts_y, s=36, facecolors=WS_PASTEL["sky"]["fill"], edgecolors="#334155", linewidths=0.55, zorder=5)
    ax_a.text(0.56, 0.02, r"M-mech ($\theta^{T - 20}$)", fontsize=6.4, ha="center", color=WR_INK)

    # Panel b: M-mono (Temperature-Monotone Boosting Ensemble)
    ax_b = fig.add_subplot(gs_r1[0, 1])
    ax_b.set_xlim(0.0, 1.35)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.set_aspect("equal", adjustable="datalim")
    ax_b.axis("off")
    add_panel_label(ax_b, "b", x=-0.10, y=0.96)
    _draw_tree_schematic(ax_b, 0.36, 0.82, 0.25, WS_PASTEL["rose"]["fill"], monotone_tag=True)
    ax_b.text(0.675, 0.56, "+", fontsize=8.5, ha="center", va="center", color=WR_INK)
    _draw_tree_schematic(ax_b, 0.99, 0.82, 0.25, WS_PASTEL["rose"]["fill"], monotone_tag=True)
    ax_b.text(0.675, 0.02, r"M-mono ($\partial \hat{y}/\partial T \geq 0$)", fontsize=6.4, ha="center", color=WR_INK)

    # Panel c: M-hyb (Mechanistic Baseline + Residual Boosting Tree)
    ax_c = fig.add_subplot(gs_r1[0, 2])
    ax_c.set_xlim(0.0, 1.35)
    ax_c.set_ylim(0.0, 1.05)
    ax_c.set_aspect("equal", adjustable="datalim")
    ax_c.axis("off")
    add_panel_label(ax_c, "c", x=-0.10, y=0.96)
    # Mini Arrhenius curve on left + '+' + residual tree on right
    ax_c.plot([0.08, 0.08, 0.52], [0.84, 0.30, 0.30], color=WR_INK, lw=0.70)
    xs_h = np.linspace(0.11, 0.49, 40)
    ys_h = 0.36 + 0.42 * (1.0 - np.exp(-3.4 * (xs_h - 0.10)))
    ax_c.plot(xs_h, ys_h, color=WS_PASTEL["navy"]["base"], lw=1.35)
    ax_c.text(0.62, 0.56, "+", fontsize=8.5, ha="center", va="center", color=WR_INK)
    _draw_tree_schematic(ax_c, 0.98, 0.82, 0.25, WS_PASTEL["mint"]["fill"], monotone_tag=False)
    ax_c.text(0.675, 0.02, r"M-hyb ($f_{\mathrm{mech}} + \hat{r}_{\mathrm{tree}}$)", fontsize=6.4, ha="center", color=WR_INK)

    # ==========================================================================
    # ROW 2: Panel d (4 Splits x 6 Models RMSE) + Panel e (Cold Extrapolation)
    # ==========================================================================
    gs_r2 = gs[1].subgridspec(1, 2, width_ratios=[1.12, 0.96], wspace=0.30)

    ax_d = fig.add_subplot(gs_r2[0, 0])
    style_classic_axis(ax_d, faint_ygrid=True)
    splits_meta = [
        ("Split 1\nRecord-CV", b23["split_1_record_random_5fold"]["models"]),
        ("Split 2\nDoc-grouped", b23["split_2_publication_grouped_5fold"]["models"]),
        ("Split 3\n2026 (20%)", b23["split_3_temporal_holdout_latest20pct"]["models"]),
        (r"Split 4*" + "\n" + r"$<15\ ^\circ\mathrm{C}$", b23["split_4_psychrophilic_lt15c_exploratory_sensitivity"]["models"]),
    ]
    sx = np.arange(len(splits_meta))
    n_m = len(MODEL_ORDER)
    bw = 0.128

    mech_s1 = float(b23["split_1_record_random_5fold"]["models"]["M-mech"]["rmse"])
    ax_d.axhline(mech_s1, color=WR_MUTED, linestyle=":", linewidth=0.70, alpha=0.65, zorder=1)

    for m_idx, m_key in enumerate(MODEL_ORDER):
        offset = (m_idx - (n_m - 1) / 2.0) * bw
        pal = MODEL_PALS[m_key]
        rmses = [float(s_dict[m_key]["rmse"]) for _, s_dict in splits_meta]
        ci_lo = [max(0.0, float(s_dict[m_key]["rmse"]) - float(s_dict[m_key]["rmse_ci95"][0])) for _, s_dict in splits_meta]
        ci_hi = [max(0.0, float(s_dict[m_key]["rmse_ci95"][1]) - float(s_dict[m_key]["rmse"])) for _, s_dict in splits_meta]
        ax_d.bar(
            sx + offset,
            rmses,
            width=bw * 0.88,
            color=pal["fill"],
            edgecolor="none",
            alpha=0.90,
            label=MODEL_SHORT[m_key],
            zorder=3,
        )
        ax_d.errorbar(sx + offset, rmses, yerr=[ci_lo, ci_hi], fmt="none", ecolor=pal["dark"], elinewidth=0.62, capsize=1.3, zorder=4)
        for s_lbl, s_dict in splits_meta:
            csv_rows.append(
                {
                    "panel": "d_splits_x_models_rmse",
                    "group": s_lbl.replace("\n", " "),
                    "model_or_feature": m_key,
                    "metric": "rmse_pct_ch4",
                    "value": float(s_dict[m_key]["rmse"]),
                    "ci_low": float(s_dict[m_key]["rmse_ci95"][0]),
                    "ci_high": float(s_dict[m_key]["rmse_ci95"][1]),
                    "extra": f"r2={s_dict[m_key]['r2']:.4f}",
                }
            )

    # Single ultra-clean short arrow label — zero paragraph!
    ax_d.annotate(
        "+1.45–2.51 pp",
        xy=(1.02, 10.2),
        xytext=(0.12, 13.4),
        arrowprops=dict(arrowstyle="-|>", color=WS_PASTEL["rose"]["dark"], lw=0.75, mutation_scale=6.5),
        fontsize=5.9,
        color=WS_PASTEL["rose"]["dark"],
    )
    ax_d.set_xticks(sx)
    ax_d.set_xticklabels([s[0] for s in splits_meta], fontsize=6.0)
    ax_d.set_ylim(0, 17.2)
    ax_d.set_ylabel(r"U1 $\mathrm{CH_4}$ RMSE (% vol)")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.50, 1.03), ncol=6, frameon=False, fontsize=5.2, columnspacing=0.55, handlelength=0.9, handletextpad=0.25)
    add_panel_label(ax_d, "d", x=-0.16, y=1.04)

    # Panel e: Clean Cold-Extrapolation Dumbbell (ZERO gray footnote paragraph!)
    ax_e = fig.add_subplot(gs_r2[0, 1])
    style_classic_axis(ax_e, faint_xgrid=True)
    s4_strict = b23["split_4_cold_extrapolation_strict_doc_isolated_P1_primary"]
    s4_exp = b23["split_4_psychrophilic_lt15c_exploratory_sensitivity"]
    focus_models = ["M-gam_linear", "M-mech", "M-mono", "M-hyb", "M-xgb"]
    fy = np.arange(len(focus_models))[::-1]
    s4_rmses = [float(s4_exp["models"][m]["rmse"]) for m in focus_models]
    s4_lo = [max(0.0, float(s4_exp["models"][m]["rmse"]) - float(s4_exp["models"][m]["rmse_ci95"][0])) for m in focus_models]
    s4_hi = [max(0.0, float(s4_exp["models"][m]["rmse_ci95"][1]) - float(s4_exp["models"][m]["rmse"])) for m in focus_models]
    s2_ref = [float(b23["split_2_publication_grouped_5fold"]["models"][m]["rmse"]) for m in focus_models]

    for idx, m in enumerate(focus_models):
        pal = MODEL_PALS[m]
        yi = fy[idx]
        ax_e.annotate("", xy=(s4_rmses[idx], yi), xytext=(s2_ref[idx], yi), arrowprops=dict(arrowstyle="-|>", color="#8A94A0", lw=0.80, linestyle="--", mutation_scale=6.0), zorder=2)
        ax_e.errorbar([s4_rmses[idx]], [yi], xerr=[[s4_lo[idx]], [s4_hi[idx]]], fmt="none", ecolor=pal["dark"], elinewidth=0.9, capsize=2.2, zorder=3)
        ax_e.scatter([s2_ref[idx]], [yi], marker="D", s=28, facecolors="#FFFFFF", edgecolors=WR_INK, linewidths=0.85, label="Split 2 all-temp" if idx == 0 else None, zorder=4)
        ax_e.scatter([s4_rmses[idx]], [yi], marker="o", s=44, facecolors=pal["fill"], edgecolors=pal["dark"], linewidths=0.80, label=r"Cold $<15\ ^\circ\mathrm{C}$" if idx == 0 else None, zorder=5)

        if s4_rmses[idx] <= s2_ref[idx]:
            ax_e.text(max(0.4, s4_rmses[idx] - s4_lo[idx] - 0.25), yi, f"{s4_rmses[idx]:.2f}", va="center", ha="right", fontsize=5.8, color=WR_INK)
        else:
            ax_e.text(s4_rmses[idx] + s4_hi[idx] + 0.25, yi, f"{s4_rmses[idx]:.2f}", va="center", ha="left", fontsize=5.8, color=WR_INK)

        csv_rows.append(
            {
                "panel": "e_cold_extrapolation",
                "group": "exploratory_lt15C_doc_isolated",
                "model_or_feature": m,
                "metric": "rmse_pct_ch4",
                "value": s4_rmses[idx],
                "ci_low": float(s4_exp["models"][m]["rmse_ci95"][0]),
                "ci_high": float(s4_exp["models"][m]["rmse_ci95"][1]),
                "extra": f"strict_lt10C_test_n={s4_strict['test_n_records']}",
            }
        )

    ax_e.set_yticks(fy)
    ax_e.set_yticklabels([MODEL_SHORT[m] for m in focus_models], fontsize=6.3)
    ax_e.set_xlim(1.5, 15.2)
    ax_e.set_ylim(-0.65, len(focus_models) - 0.15)
    ax_e.set_xlabel(r"Cold-extrapolation RMSE (% $\mathrm{CH_4}$)")
    ax_e.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=5.5, columnspacing=1.0, handletextpad=0.25)
    add_panel_label(ax_e, "e", x=-0.20, y=1.04)

    # ==========================================================================
    # ROW 3: Panel f (P3 Permutation Half-Violin) + Panel g (Conformal & AD)
    # ==========================================================================
    gs_r3 = gs[2].subgridspec(1, 2, width_ratios=[0.92, 1.24], wspace=0.32)

    ax_f = fig.add_subplot(gs_r3[0, 0])
    style_classic_axis(ax_f, faint_ygrid=True)
    h1_s2_hyb = b4["split2_outer_d1_literal_reported_unfiltered_primary"]["by_model"]["M-hyb"]
    h1_h60_mono = b4["holdout60_external_d1_literal_reported_unfiltered"]["by_model"]["M-mono"]

    rnd_s2 = np.array(h1_s2_hyb["random_drop_x20_rmses"], dtype=float)
    rnd_h60 = np.array(h1_h60_mono["random_drop_x20_rmses"], dtype=float)
    q05_s2 = float(np.quantile(rnd_s2, 0.05))
    q05_h60 = float(np.quantile(rnd_h60, 0.05))
    rng_j = np.random.default_rng(20261214)

    for x_pos, rnd_arr, hd, q5 in ((0.0, rnd_s2, h1_s2_hyb, q05_s2), (1.0, rnd_h60, h1_h60_mono, q05_h60)):
        y_sup = np.linspace(float(rnd_arr.min()) - 0.35, float(rnd_arr.max()) + 0.35, 100)
        dens = gaussian_kde(rnd_arr, bw_method=0.45)(y_sup)
        dens = 0.25 * dens / max(float(dens.max()), 1e-9)
        ax_f.fill_betweenx(y_sup, x_pos + 0.03, x_pos + 0.03 + dens, color=fill_alpha(WS_PASTEL["grey"]["fill"], 0.60), zorder=2)
        ax_f.plot(x_pos + 0.03 + dens, y_sup, color=WS_PASTEL["grey"]["dark"], linewidth=0.70, zorder=3)
        ax_f.scatter(
            x_pos - 0.09 + rng_j.uniform(-0.05, 0.05, len(rnd_arr)),
            rnd_arr,
            s=13,
            facecolors=WS_PASTEL["grey"]["fill"],
            edgecolors=WS_PASTEL["grey"]["dark"],
            linewidths=0.45,
            label=r"20$\times$ random drop" if x_pos == 0 else None,
            zorder=3,
        )
        ax_f.hlines(q5, x_pos - 0.21, x_pos + 0.26, colors=WS_PASTEL["sky"]["dark"], linestyles="--", linewidth=0.85, label=r"$q_{0.05}$" if x_pos == 0 else None, zorder=4)
        ax_f.scatter([x_pos], [float(hd["rmse_full_uncleaned"])], marker="s", s=34, facecolors=WS_PASTEL["rose"]["fill"], edgecolors=WS_PASTEL["rose"]["dark"], linewidths=0.75, label="Full DB" if x_pos == 0 else None, zorder=5)
        ax_f.scatter([x_pos], [float(hd["rmse_physics_clean"])], marker="o", s=38, facecolors=WS_PASTEL["mint"]["fill"], edgecolors=WS_PASTEL["mint"]["dark"], linewidths=0.80, label="Clean-DB" if x_pos == 0 else None, zorder=6)

    ax_f.text(0.0, 24.0, "$p = 0.19$", ha="center", fontsize=5.6, color=WR_MUTED)
    ax_f.text(1.0, 9.5, "$p = 0.048^*$", ha="center", fontsize=5.8, color=WS_PASTEL["mint"]["dark"])
    ax_f.set_xticks([0.0, 1.0])
    ax_f.set_xticklabels(["Split 2 D1\n($n = 197$)", "Holdout D1\n($n = 6$)"], fontsize=6.0)
    ax_f.set_xlim(-0.42, 1.44)
    ax_f.set_ylim(8.2, 26.8)
    ax_f.set_ylabel("Unfiltered D1 RMSE (%)")
    ax_f.legend(loc="center left", bbox_to_anchor=(0.0, 0.34), frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="none", fontsize=5.3, handletextpad=0.25, labelspacing=0.20)
    add_panel_label(ax_f, "f", x=-0.20, y=1.04)

    # Panel g: Twin Clean Pastel Bars for Group Conformal 90% PICP & Mahalanobis 95% AD
    gs_g = gs_r3[0, 1].subgridspec(1, 2, wspace=0.36)
    ax_g1 = fig.add_subplot(gs_g[0, 0])
    style_classic_axis(ax_g1, faint_ygrid=True)
    conf_s2 = b5["group_conformal_90pct"]["split_2_publication_grouped_5fold"]
    conf_s4 = b5["group_conformal_90pct"]["split_4_psychrophilic_lt_15c_exploratory"]
    c_models = ["M-mech", "M-gam_linear", "M-rf", "M-mono", "M-hyb", "M-xgb"]
    cx = np.arange(len(c_models))
    picp_s2 = [100.0 * float(conf_s2[m]["picp"]) for m in c_models]
    picp_s4 = [100.0 * float(conf_s4[m]["picp"]) for m in c_models]

    ax_g1.bar(cx - 0.17, picp_s2, width=0.32, color=WS_PASTEL["sky"]["fill"], edgecolor="none", label="Split 2")
    ax_g1.bar(cx + 0.17, picp_s4, width=0.32, color=WS_PASTEL["apricot"]["fill"], edgecolor="none", label=r"$<15\ ^\circ\mathrm{C}$")
    ax_g1.axhline(90.0, color=WS_PASTEL["rose"]["dark"], linestyle="--", linewidth=0.80)
    ax_g1.set_xticks(cx)
    ax_g1.set_xticklabels([MODEL_SHORT[m] for m in c_models], rotation=32, ha="right", fontsize=5.8)
    ax_g1.set_ylim(0, 128)
    ax_g1.set_ylabel("Conformal PICP (%)")
    ax_g1.legend(loc="upper left", ncol=2, frameon=False, fontsize=5.2, columnspacing=0.6, handlelength=0.95)
    add_panel_label(ax_g1, "g", x=-0.32, y=1.04)

    ax_g2 = fig.add_subplot(gs_g[0, 1])
    style_classic_axis(ax_g2, faint_ygrid=True)
    ad_s2 = b5["mahalanobis_applicability_domain_95pct"]["split_2_publication_grouped_5fold"]["by_model"]
    rmse_in = [float(ad_s2[m]["rmse_in_ad"]) for m in c_models]
    rmse_out = [float(ad_s2[m]["rmse_out_of_ad"]) for m in c_models]
    ax_g2.bar(cx - 0.17, rmse_in, width=0.32, color=WS_PASTEL["mint"]["fill"], edgecolor="none", label="In-AD (64%)")
    ax_g2.bar(cx + 0.17, rmse_out, width=0.32, color=WS_PASTEL["lavender"]["fill"], edgecolor="none", label="Out-AD (36%)")
    ax_g2.set_xticks(cx)
    ax_g2.set_xticklabels([MODEL_SHORT[m] for m in c_models], rotation=32, ha="right", fontsize=5.8)
    ax_g2.set_ylim(0, 14.5)
    ax_g2.set_ylabel(r"Mahalanobis RMSE (% $\mathrm{CH_4}$)")
    ax_g2.legend(loc="upper left", frameon=False, fontsize=5.2, handlelength=0.95)

    # ==========================================================================
    # ROW 4: Panel h (WaterSeek Fig. 5m Pastel SHAP Bars) + Panel i (Sign Audit)
    # ==========================================================================
    gs_r4 = gs[3].subgridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.38)

    shap_models = b5["p6_exact_treeshap_sign_audit"]["models"]
    mono_aud = shap_models["M-mono"]["per_prereg_feature_audit"]
    short_f = {
        "water_temp_c": r"Water $T$ ($+$)",
        "hrt_d": r"HRT ($+$)",
        "olr": r"OLR ($-$)",
        "influent_VS_to_TS_ratio": r"VS / TS ($+$)",
        "influent_NH4_N": r"$\mathrm{NH_4^+\text{-}N}$ ($-$)",
        "influent_EC_or_TDS": r"EC / TDS ($-$)",
        "is_cold_region": r"Cold region ($-$)",
    }
    feat_cat_col = {
        "water_temp_c": WS_PASTEL["sky"]["fill"],
        "is_cold_region": WS_PASTEL["sky"]["fill"],
        "hrt_d": WS_PASTEL["apricot"]["fill"],
        "olr": WS_PASTEL["apricot"]["fill"],
        "influent_VS_to_TS_ratio": WS_PASTEL["rose"]["fill"],
        "influent_NH4_N": WS_PASTEL["rose"]["fill"],
        "influent_EC_or_TDS": WS_PASTEL["rose"]["fill"],
    }

    # Panel h: WaterSeek Fig. 5m-style Sorted Borderless Pastel Mean |SHAP| Horizontal Bars
    ax_h = fig.add_subplot(gs_r4[0, 0])
    style_classic_axis(ax_h)
    sorted_aud = sorted(mono_aud, key=lambda d: float(d.get("mean_abs_shap_all_records", 0.0)))
    yh = np.arange(len(sorted_aud))
    vals_shap = [float(d.get("mean_abs_shap_all_records", 0.0)) for d in sorted_aud]
    cols_shap = [feat_cat_col.get(d["feature_name"], WS_PASTEL["sky"]["fill"]) for d in sorted_aud]

    ax_h.barh(yh, vals_shap, height=0.62, color=cols_shap, edgecolor="none", alpha=0.92)
    ax_h.set_yticks(yh)
    ax_h.set_yticklabels([short_f.get(d["feature_name"], d["feature_name"]) for d in sorted_aud], fontsize=6.0)
    ax_h.set_xlabel("Mean |TreeSHAP value| (M-mono)")

    cat_handles = [
        Patch(facecolor=WS_PASTEL["sky"]["fill"], edgecolor="none", label="Thermal & climate"),
        Patch(facecolor=WS_PASTEL["apricot"]["fill"], edgecolor="none", label="Hydraulic & loading"),
        Patch(facecolor=WS_PASTEL["rose"]["fill"], edgecolor="none", label="Substrate & salinity"),
    ]
    ax_h.legend(handles=cat_handles, loc="lower right", frameon=False, fontsize=5.4, handlelength=1.1)
    add_panel_label(ax_h, "h", x=-0.20, y=1.04)

    # Panel i: Diverging TreeSHAP Directional Sign Agreement (Spearman rho)
    ax_i = fig.add_subplot(gs_r4[0, 1])
    style_classic_axis(ax_i)
    prereg_feats = [f["feature_name"] for f in mono_aud]
    exp_signs = [f["expected_sign"] for f in mono_aud]
    fy_s = np.arange(len(prereg_feats))[::-1]
    ax_i.axvline(0.0, color=WR_INK, linewidth=0.65, linestyle=":")

    for mk, pal, dy, mkr in (
        ("M-mono", WS_PASTEL["sky"], 0.21, "o"),
        ("M-xgb", WS_PASTEL["rose"], 0.0, "s"),
        ("M-hyb", WS_PASTEL["mint"], -0.21, "^"),
    ):
        aud_list = shap_models[mk]["per_prereg_feature_audit"]
        rhos = [0.0 if a["spearman_rho_non_missing"] is None else float(a["spearman_rho_non_missing"]) for a in aud_list]
        agrees = [bool(a["agrees_with_prereg"]) for a in aud_list]
        frac_str = shap_models[mk]["strict_sign_agreement_fraction"]
        ax_i.hlines(fy_s + dy, 0.0, rhos, color=pal["dark"], linewidth=0.85, alpha=0.78, zorder=2)
        ax_i.scatter(rhos, fy_s + dy, s=26, marker=mkr, facecolors=pal["fill"], edgecolors=pal["dark"], linewidths=0.70, label=f"{mk} ({frac_str})", zorder=4)
        for idx_f, (rh, ag) in enumerate(zip(rhos, agrees)):
            if not ag:
                ax_i.scatter([rh], [fy_s[idx_f] + dy], marker="x", s=20, color=WR_INK, linewidths=0.80, zorder=5)
            csv_rows.append(
                {
                    "panel": "i_treeshap_sign_audit",
                    "group": mk,
                    "model_or_feature": prereg_feats[idx_f],
                    "metric": "spearman_rho_x_shap",
                    "value": rh,
                    "ci_low": 1.0 if ag else 0.0,
                    "ci_high": float(aud_list[idx_f]["n_non_missing"]),
                    "extra": f"expected={exp_signs[idx_f]};empirical={aud_list[idx_f]['empirical_sign']}",
                }
            )

    ax_i.set_yticks(fy_s)
    ax_i.set_yticklabels([short_f.get(f, f) for f in prereg_feats], fontsize=6.0)
    ax_i.set_xlim(-1.12, 1.12)
    ax_i.set_ylim(-0.75, len(prereg_feats) - 0.25)
    ax_i.set_xlabel(r"Spearman $\rho(x_j, \phi_j)$")
    ax_i.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False, fontsize=5.2, columnspacing=0.6, handletextpad=0.2)
    add_panel_label(ax_i, "i", x=-0.28, y=1.04)

    pdf_path, png_path = save_dual_figure(fig, FIG_DIR, "Fig4_Hybrid_Modeling", dpi=600, tight=False)

    data_csv = FIG_DIR / "Fig4_Hybrid_Modeling_data.csv"
    with open(data_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["panel", "group", "model_or_feature", "metric", "value", "ci_low", "ci_high", "extra"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    cap_path = FIG_DIR / "Fig4_Hybrid_Modeling_caption_draft.md"
    cap_path.write_text(
        "# Figure 4 Caption Draft (`Fig4_Hybrid_Modeling`)\n\n"
        "**Figure 4. Algorithmic architectures, publication-grouped leakage quantification, cold-extrapolation audit, Group Conformal coverage, and exact TreeSHAP physical sign consistency on `U1_biogas_ch4_pct` (Clean-DB `n_docs = 54`, `n_records = 150`; Full-DB unfiltered `D1` test `n_docs = 70`, `n_records = 197`).** "
        "**a–c**, Conceptual schematics of the 3-parameter Arrhenius mechanistic baseline (`M-mech`, **a**), temperature-monotone gradient-boosted trees (`M-mono`, $\\partial \\hat{y}/\\partial T \\ge 0$, **b**), and hybrid residual learning (`M-hyb`, mechanistic baseline plus unconstrained residual tree, **c**). "
        "**d**, Out-of-sample `RMSE` across four validation splits and six model classes (±95% document-clustered Bootstrap CI, `B = 2,000`), revealing `+1.45–2.51` percentage-point optimistic leakage inflation from record-random CV (`Split 1`) to publication-grouped CV (`Split 2`, `p_Holm <= 0.033`), whereas `M-mech` is leakage-invariant (`+0.06` pp). "
        "**e**, Cold-extrapolation shift from `Split 2` all-temperature reference (`◇`) to DOI-purged psychrophilic `<15 °C` test (`● ± 95% CI`, `n = 6`, `2` isolated docs; strict P1 `<10 °C` yields `n_test = 0` with `min T = 12.0 °C`, rendering P1 unestimable; exploratory `<15 °C` $\\Delta\\mathrm{RMSE}(\\mathrm{M_{hyb}} - \\mathrm{M_{mono}}) = +1.09$ pp). "
        "**f**, Pre-Registration **P3** permutation test comparing Full-DB, Clean-DB, and `20×` random-drop null distributions on unfiltered `D1`-verified records (`Split 2` `p = 0.19`; external `holdout_60` `p = 0.048*`). "
        "**g**, Document-grouped `90%` conformal prediction coverage (`PICP`, left) and 95th-percentile Mahalanobis Applicability Domain (`In-AD` vs `Out-AD`) error decomposition (right). "
        "**h, i**, Mean absolute `TreeSHAP` importance grouped by physical category (**h**) and Spearman directional sign agreement against locked `prereg_shap_signs.csv` (**i**, `'×'` indicates sign mismatch or inactive zero attribution).\n",
        encoding="utf-8",
    )
    return {
        "fig4_pdf": str(pdf_path),
        "fig4_png": str(png_path),
        "fig4_data_csv": str(data_csv),
        "fig4_caption": str(cap_path),
    }


if __name__ == "__main__":
    print(json.dumps(build_fig4(), indent=2))

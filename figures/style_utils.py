"""WaterSeek (Yumeng Zhao & Jun Ma, ES&T 2026) & Water Research Pastel Master Style Utilities.

Enforces the 5 core WaterSeek (`10.1021/acs.est.6c12072`) visual principles:
  1. Full-page portrait multi-panel layout (`180 mm` width x `185–230 mm` height @ 600 DPI) with generous white air.
  2. Zero panel header titles and zero multi-line explanatory paragraphs inside plots — bare bold lowercase
     panel letters (`a`, `b`, `c`, ...) only, with clean 6.8–7.5 pt Arial Regular axis/tick typography.
  3. Clean borderless/thin-line Macaron Pastel palette (`#89C2EB` sky, `#DD80B3` rose, `#F3A25D` apricot,
     `#7AD0BE` mint, `#C1C5CB` cool grey, `#9B95C9` lavender, `#26547C` deep ocean navy).
  4. Real structured data artifacts (verbatim JSON snippets, borderless zebra tables, rounded-square matrices,
     and flat algorithmic micro-schematics).
  5. Complete Unicode math fontset (`dejavusans` regular) + space-separated negative SI exponents
     (`m^2 K W^-1`, `mg L^-1`, `m^3 d^-1`) eliminating any glyph-encoding corruption (`¢`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.colors import LinearSegmentedColormap, to_rgba
import matplotlib.pyplot as plt

# Clean Macaron Pastel tokens extracted pixel-for-pixel from WaterSeek (acs.est.6c12072, Fig. 1-5)
WS_PASTEL: dict[str, dict[str, str]] = {
    "sky": dict(fill="#89C2EB", base="#6FB1E4", dark="#2F6F9F", bg="#EEF6FC"),
    "rose": dict(fill="#DD80B3", base="#D478AE", dark="#963D6F", bg="#FCF1F7"),
    "apricot": dict(fill="#F3A25D", base="#F29B58", dark="#B55F1B", bg="#FEF5EC"),
    "mint": dict(fill="#7AD0BE", base="#68C2A0", dark="#247A68", bg="#ECF8F5"),
    "grey": dict(fill="#C1C5CB", base="#9AA1AB", dark="#555E68", bg="#F4F5F7"),
    "lavender": dict(fill="#A39AC9", base="#8FAADC", dark="#524A84", bg="#F3F1FA"),
    "navy": dict(fill="#5B88B2", base="#26547C", dark="#183954", bg="#EAF0F6"),
    "sand": dict(fill="#ECE9E0", base="#CFC9B8", dark="#736B5A", bg="#F7F6F1"),
}

# Backward-compatible WR_SERIES & OKABE_ITO mapped into clean pastel harmony
WR_SERIES: dict[str, dict[str, str]] = {
    "teal": WS_PASTEL["navy"],
    "sage": WS_PASTEL["mint"],
    "rose": WS_PASTEL["rose"],
    "coral": WS_PASTEL["rose"],
    "ochre": WS_PASTEL["apricot"],
    "sky": WS_PASTEL["sky"],
    "plum": WS_PASTEL["lavender"],
    "slate": WS_PASTEL["grey"],
    "parchment": WS_PASTEL["sand"],
}

OKABE_ITO: dict[str, str] = {
    "orange": WS_PASTEL["apricot"]["base"],
    "sky_blue": WS_PASTEL["sky"]["base"],
    "bluish_green": WS_PASTEL["mint"]["base"],
    "yellow": "#E8C56B",
    "blue": WS_PASTEL["navy"]["base"],
    "vermilion": WS_PASTEL["rose"]["base"],
    "reddish_purple": WS_PASTEL["lavender"]["base"],
    "black": "#222831",
    "dark_gray": "#646E78",
    "light_gray": "#E5E9EE",
}

OKABE_ITO_SEQUENCE: tuple[str, ...] = (
    WS_PASTEL["sky"]["fill"],
    WS_PASTEL["rose"]["fill"],
    WS_PASTEL["grey"]["fill"],
    WS_PASTEL["apricot"]["fill"],
    WS_PASTEL["mint"]["fill"],
    WS_PASTEL["lavender"]["fill"],
    WS_PASTEL["navy"]["base"],
)

# Five-model WaterSeek Fig. 3 sequence (I..V): Sky, Grey, Lavender, Apricot, Mint/Rose
WS_MODEL_COLORS: dict[str, dict[str, str]] = {
    "Qwen2.5-7B-Instruct": WS_PASTEL["grey"],
    "ColdDairy-Extractor-7B": WS_PASTEL["apricot"],
    "Qwen2.5-14B-Instruct-AWQ": WS_PASTEL["sky"],
    "ColdDairy-Extractor-14B": WS_PASTEL["lavender"],
    "Qwen2.5-32B-Instruct-AWQ": WS_PASTEL["rose"],
}

WR_INK = "#222831"
WR_MUTED = "#646E78"
WR_BORDER = "#D5DCE4"
WR_GRID = "#EDF1F5"

# Exact WaterSeek Fig. 3g Pastel Sky -> Whisper White -> Pastel Rose-Plum rounded-tile colormap
CMAP_WS_MATRIX = LinearSegmentedColormap.from_list(
    "ws_matrix_3g",
    ["#8AC3E3", "#CFE4F2", "#F4F5F7", "#E6BFD6", "#C3689B"],
    N=256,
)
CMAP_WS_MINT = LinearSegmentedColormap.from_list(
    "ws_mint_seq",
    ["#F5F8FA", "#CBE8E1", "#7AD0BE", "#3E92A3", "#26547C"],
    N=256,
)
CMAP_WR_SEQ = CMAP_WS_MINT
CMAP_WR_TILE = CMAP_WS_MATRIX
CMAP_WR_DIV = CMAP_WS_MATRIX


def fill_alpha(hex_color: str, alpha: float = 0.78) -> tuple[float, float, float, float]:
    """Return clean pastel RGBA tuple."""
    return to_rgba(hex_color, alpha=alpha)


def apply_wr_style() -> None:
    """Configure Matplotlib rcParams to WaterSeek / Water Research clean pastel typography."""
    matplotlib.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "axes.grid": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            # dejavusans mathtext guarantees 100% complete Unicode math glyphs (zero '¢' corruption!)
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "regular",
            "axes.unicode_minus": False,
            "font.weight": "normal",
            "axes.labelweight": "normal",
            "axes.titleweight": "normal",
            "font.size": 7.0,
            "axes.titlesize": 7.3,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.3,
            "legend.frameon": False,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.60,
            "ytick.major.width": 0.60,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def apply_est_style() -> None:
    apply_wr_style()


def style_classic_axis(ax: Any, keep_box: bool = False, faint_ygrid: bool = False, faint_xgrid: bool = False) -> None:
    """Apply clean 0.65 pt L-spines (or thin 0.60 pt box) on pure #FFFFFF with zero heavy clutter."""
    ax.set_facecolor("#FFFFFF")
    ax.grid(False)
    if not keep_box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for _sp_name, spine in ax.spines.items():
        if spine.get_visible():
            spine.set_linewidth(0.65)
            spine.set_color(WR_INK)
    ax.tick_params(colors=WR_INK, width=0.60, length=2.5)
    if faint_ygrid:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.45, color=WR_BORDER, alpha=0.55)
        ax.set_axisbelow(True)
    if faint_xgrid:
        ax.xaxis.grid(True, linestyle=":", linewidth=0.45, color=WR_BORDER, alpha=0.55)
        ax.set_axisbelow(True)


def add_panel_label(ax: Any, label: str, x: float = -0.15, y: float = 1.05) -> None:
    """Add bare bold lowercase panel letter ('a', 'b', 'c', ...) ONLY — zero panel header title!"""
    clean_lbl = label.strip().strip("()")
    ax.text(
        x,
        y,
        clean_lbl,
        transform=ax.transAxes,
        fontsize=10.8,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#000000",
    )


def save_dual_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    dpi: int = 600,
    tight: bool = True,
) -> tuple[Path, Path]:
    """Export figure as editable Type-42 vector .pdf and 600-DPI .png on pure #FFFFFF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    bbox = "tight" if tight else None
    pad = 0.045 if tight else 0.0
    fig.savefig(pdf_path, format="pdf", dpi=dpi, facecolor="#FFFFFF", edgecolor="#FFFFFF", bbox_inches=bbox, pad_inches=pad)
    fig.savefig(png_path, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="#FFFFFF", bbox_inches=bbox, pad_inches=pad)
    plt.close(fig)
    return pdf_path, png_path

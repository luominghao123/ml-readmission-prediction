"""绘图工具：统一风格、统一保存路径。图中标签使用英文，避免字体缺失问题。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import FIGURES  # noqa: E402

PALETTE = {
    "blue": "#2F6DB5",
    "orange": "#E08A2E",
    "green": "#3E8E5A",
    "red": "#C0392B",
    "purple": "#7A5AA8",
    "grey": "#7F8C8D",
    "teal": "#1F8A8A",
}
COLORS = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"],
          PALETTE["purple"], PALETTE["teal"], PALETTE["grey"]]


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "font.family": "DejaVu Sans",
        "figure.autolayout": False,
    })


def save(fig, name: str, tight: bool = True):
    """保存到 results/figures/<name>.png。"""
    if tight:
        fig.tight_layout()
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {path}")
    return path


def new_fig(nrows: int = 1, ncols: int = 1, figsize: tuple | None = None, **kw):
    set_style()
    if figsize is None:
        figsize = (5.2 * ncols, 3.9 * nrows)
    return plt.subplots(nrows, ncols, figsize=figsize, **kw)

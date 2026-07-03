"""
Single matplotlib style for the entire evidence package — every figure imports this so the set reads as ONE paper.
Colour-blind-safe palette (Wong 2011); vector PDF + PNG export; consistent fonts/sizes.

    from plotstyle import setfig, PAL, savefig, barlabels, GAME_C
"""
from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIGDIR, exist_ok=True)

# Wong colour-blind-safe palette
PAL = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00",
           purple="#CC79A7", sky="#56B4E9", yellow="#F0E442", grey="#999999", ink="#222222")
GAME_C = {"combat": PAL["blue"], "pong": PAL["orange"], "breakout": PAL["green"], "all-3": PAL["purple"]}
OK_C, BAD_C, BASE_C = PAL["green"], PAL["red"], PAL["grey"]


def _rc():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 300, "font.size": 11, "font.family": "DejaVu Sans",
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 9.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "figure.constrained_layout.use": True,
    })


_rc()


def setfig(w=5.2, h=3.4, n=1, **kw):
    _rc()
    fig, ax = plt.subplots(1, n, figsize=(w, h), **kw) if n > 1 else plt.subplots(figsize=(w, h))
    return fig, ax


def barlabels(ax, bars, fmt="{:.2f}", dy=0.0, fs=9.5):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h + dy),
                    ha="center", va="bottom" if h >= 0 else "top", fontsize=fs, fontweight="bold")


def savefig(fig, fid, title=None):
    if title:
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{fid}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    return fid

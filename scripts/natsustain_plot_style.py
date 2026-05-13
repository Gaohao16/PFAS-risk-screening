from __future__ import annotations

import matplotlib as mpl


COVERAGE_COLORS = {
    "no data": "#BBBBBB",
    "exposure only": "#EE7733",
    "toxicity only": "#0077BB",
    "both exposure and toxicity": "#009988",
    "high-confidence both": "#CC3311",
}

CLUSTER_COLORS = {
    0: "#4477AA",
    1: "#EE6677",
    2: "#228833",
    3: "#CCBB44",
    4: "#66CCEE",
    5: "#AA3377",
}

SINGLE_COL = (3.46, 3.46)
DOUBLE_COL = (7.09, 3.54)
DOUBLE_COL_TALL = (7.09, 7.09)


def apply_natsustain_style() -> None:
    mpl.rcParams["font.family"] = "Arial"
    mpl.rcParams["font.size"] = 7
    mpl.rcParams["axes.linewidth"] = 0.5
    mpl.rcParams["xtick.major.width"] = 0.5
    mpl.rcParams["ytick.major.width"] = 0.5
    mpl.rcParams["xtick.major.size"] = 3
    mpl.rcParams["ytick.major.size"] = 3
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.spines.right"] = False
    mpl.rcParams["legend.frameon"] = False
    mpl.rcParams["legend.fontsize"] = 6
    mpl.rcParams["figure.dpi"] = 300
    mpl.rcParams["savefig.dpi"] = 300
    mpl.rcParams["savefig.bbox"] = "tight"
    mpl.rcParams["savefig.pad_inches"] = 0.05


def style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.5, length=3)

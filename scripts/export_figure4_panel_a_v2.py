from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from natsustain_plot_style import apply_natsustain_style
from project_paths import MODEL_RESULTS_DIR


apply_natsustain_style()
matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 6,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 5,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "savefig.pad_inches": 0.03,
    }
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figues"
TABLE_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "tables"
OUT_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v2" / "figures"

CLUSTER_COLORS = {
    "C0": "#E41A1C",
    "C1": "#377EB8",
    "C2": "#4DAF4A",
    "C3": "#984EA3",
    "C4": "#FF7F00",
    "C5": "#A65628",
}
QUADRANT_COLORS = {
    "upper_right": "#FEE0D2",
    "upper_left": "#DEEBF7",
    "lower_right": "#FFF7BC",
    "lower_left": "#E5F5E0",
}
COLOR_HIGHLIGHT = "#D73027"
COLOR_BACKGROUND = "#D9D9D9"

LEGACY_ABBRS = {"PFOS", "PFOA", "PFNA", "PFDA", "PFHxS", "PFBS", "PFBA", "PFHxA"}

SHORT_LABELS = {
    "1,6-Diiodoperfluorohexane": "1,6-Diiodo-C6",
    "Perfluoropinacol": "PF-pinacol",
    "Perfluorononanoyl chloride": "PF-nonanoyl chloride",
    "1H,1H,5H,5H-Perfluoro-1,5-pentanediol diacrylate": "PF-pentanediol DA",
    "2,2,3,3-Tetrafluoropropyl acrylate": "TFP acrylate",
    "Perfluorobutanesulfonic acid": "PFBS",
    "Perfluorobutanoic acid": "PFBA",
    "Perfluorohexanoic acid": "PFHxA",
    "Perfluorohexanesulfonic acid": "PFHxS",
    "Perfluorooctanoic acid": "PFOA",
    "Perfluorooctanesulfonic acid": "PFOS",
    "Perfluorononanoic acid": "PFNA",
    "Perfluorodecanoic acid": "PFDA",
}

LEGACY_OFFSETS = {
    "PFOS": (18, 6),
    "PFOA": (16, 0),
    "PFNA": (18, 8),
    "PFDA": (22, 4),
    "PFHxS": (-28, 6),
    "PFBS": (-28, -6),
    "PFBA": (18, -2),
    "PFHxA": (16, 6),
}

TOP5_OFFSETS = {
    "1,6-Diiodo-C6": (20, 22),
    "PF-pinacol": (18, 8),
    "PF-nonanoyl chloride": (12, -18),
    "PF-pentanediol DA": (-64, 12),
    "TFP acrylate": (12, 12),
}


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_outputs(fig: plt.Figure, stem: str) -> None:
    jpg = OUT_DIR / f"{stem}.jpg"
    pdf = OUT_DIR / f"{stem}.pdf"
    tiff = OUT_DIR / f"{stem}.tiff"
    svg = OUT_DIR / f"{stem}.svg"
    fig.savefig(jpg, dpi=300, format="jpeg", bbox_inches=None, facecolor="white")
    fig.savefig(pdf, dpi=300, format="pdf", bbox_inches=None, facecolor="white")
    fig.savefig(tiff, dpi=300, format="tiff", bbox_inches=None, facecolor="white")
    fig.savefig(svg, format="svg", bbox_inches=None, facecolor="white")
    for src in [jpg, pdf, tiff, svg]:
        (FIG_DIR / src.name).write_bytes(src.read_bytes())
    plt.close(fig)


def canonical_cluster(val) -> str:
    try:
        return f"C{int(float(val))}"
    except Exception:
        return "C0"


def display_name(row: pd.Series) -> str:
    abbr = str(row.get("common_abbreviation", "") or "").strip()
    preferred = str(row.get("preferredName", "") or "").strip()
    if abbr in SHORT_LABELS:
        return SHORT_LABELS[abbr]
    if preferred in SHORT_LABELS:
        return SHORT_LABELS[preferred]
    if abbr:
        return abbr
    return preferred


def add_quadrant_background(ax, x_cut: float, y_cut: float, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    x_min, x_max = xlim
    y_min, y_max = ylim
    ax.fill_between([x_cut, x_max], y_min, y_cut, color=QUADRANT_COLORS["lower_right"], alpha=0.3, zorder=0)
    ax.fill_between([x_min, x_cut], y_min, y_cut, color=QUADRANT_COLORS["lower_left"], alpha=0.3, zorder=0)
    ax.fill_between([x_cut, x_max], y_cut, y_max, color=QUADRANT_COLORS["upper_right"], alpha=0.3, zorder=0)
    ax.fill_between([x_min, x_cut], y_cut, y_max, color=QUADRANT_COLORS["upper_left"], alpha=0.3, zorder=0)


def add_density(ax, lower_left: pd.DataFrame, x_cut: float, y_cut: float, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    if len(lower_left) < 12:
        return
    xy = np.vstack([lower_left["exposure_potential_score"], lower_left["toxicity_potential_score"]])
    kde = gaussian_kde(xy)
    xgrid = np.linspace(xlim[0], x_cut, 60)
    ygrid = np.linspace(ylim[0], y_cut, 60)
    xx, yy = np.meshgrid(xgrid, ygrid)
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax.contour(xx, yy, zz, levels=4, colors="#A7A7A7", linewidths=0.4, alpha=0.55, zorder=2)


def add_quadrant_labels(ax, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    x_min, x_max = xlim
    y_min, y_max = ylim
    labels = [
        ((x_max - 0.015), (y_max - 0.02), "Priority for\nregulation", "right", "top", "#A50F15"),
        ((x_min + 0.015), (y_max - 0.02), "Priority for\ntoxicity testing", "left", "top", "#08519C"),
        ((x_max - 0.015), (y_min + 0.05), "Priority for\nexposure assessment", "right", "bottom", "#7F6D00"),
        ((x_min + 0.015), (y_min + 0.05), "Potential safer\nalternative", "left", "bottom", "#006D2C"),
    ]
    for x, y, txt, ha, va, color in labels:
        ax.text(
            x,
            y,
            txt,
            fontsize=5.6,
            fontstyle="italic",
            fontweight="bold",
            color=color,
            ha=ha,
            va=va,
            alpha=0.82,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.6},
            zorder=1,
        )


def main() -> None:
    ensure_dirs()
    risk_df = pd.read_csv(TABLE_DIR / "figure4_risk_matrix_data_v1.csv")
    overlooked_df = pd.read_csv(TABLE_DIR / "figure4_overlooked_high_risk_v1.csv")

    risk_df = risk_df.dropna(subset=["exposure_potential_score", "toxicity_potential_score"]).copy()
    risk_df["cluster_code"] = risk_df["cluster_id"].map(canonical_cluster)
    overlooked_ids = set(overlooked_df["dtxsid"].astype(str))
    risk_df["is_overlooked_high_risk"] = risk_df["dtxsid"].astype(str).isin(overlooked_ids)
    risk_df["is_legacy"] = risk_df["common_abbreviation"].fillna("").isin(LEGACY_ABBRS) | risk_df["preferredName"].fillna("").isin(LEGACY_ABBRS)

    x_cut = float(risk_df["exposure_potential_score"].median())
    y_cut = float(risk_df["toxicity_potential_score"].median())

    xlim = (0.15, 0.75)
    ylim = (-0.02, 0.75)

    fig = plt.figure(figsize=(118 / 25.4, 86 / 25.4))
    ax = fig.add_axes([0.11, 0.14, 0.58, 0.76])
    add_quadrant_background(ax, x_cut, y_cut, xlim, ylim)
    ax.axhline(y_cut, color="grey", linestyle="--", linewidth=0.6, zorder=1)
    ax.axvline(x_cut, color="grey", linestyle="--", linewidth=0.6, zorder=1)

    # Layer 1: all points as background cloud
    ax.scatter(
        risk_df["exposure_potential_score"],
        risk_df["toxicity_potential_score"],
        s=10,
        c=COLOR_BACKGROUND,
        alpha=0.28,
        edgecolors="none",
        zorder=2,
    )

    # Layer 2: density contours in crowded low-risk zone
    lower_left = risk_df[(risk_df["exposure_potential_score"] < x_cut) & (risk_df["toxicity_potential_score"] < y_cut)]
    add_density(ax, lower_left, x_cut, y_cut, xlim, ylim)

    # Layer 3: non-highlighted cluster-colored points
    regular = risk_df[~risk_df["is_overlooked_high_risk"] & ~risk_df["is_legacy"]].copy()
    for cluster_code, group in regular.groupby("cluster_code"):
        color = CLUSTER_COLORS.get(cluster_code, "#999999")
        epa = group[group["regulatory_status"] == "epa_priority_75"]
        inv = group[group["regulatory_status"] == "epa_inventory_only"]
        ax.scatter(
            epa["exposure_potential_score"],
            epa["toxicity_potential_score"],
            s=18,
            c=color,
            marker="o",
            edgecolors="white",
            linewidths=0.25,
            alpha=0.72,
            zorder=3,
        )
        ax.scatter(
            inv["exposure_potential_score"],
            inv["toxicity_potential_score"],
            s=15,
            c=color,
            marker="^",
            edgecolors="white",
            linewidths=0.2,
            alpha=0.62,
            zorder=3,
        )

    # Layer 4: legacy anchors
    legacy = risk_df[risk_df["is_legacy"]].copy()
    for _, row in legacy.iterrows():
        color = CLUSTER_COLORS.get(row["cluster_code"], "#777777")
        ax.scatter(
            row["exposure_potential_score"],
            row["toxicity_potential_score"],
            s=42,
            c=color,
            marker="D",
            edgecolors="black",
            linewidths=0.45,
            zorder=5,
        )
        label = display_name(row)
        offset = LEGACY_OFFSETS.get(label, (14, 6))
        ax.annotate(
            label,
            xy=(row["exposure_potential_score"], row["toxicity_potential_score"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=5.3,
            fontweight="bold",
            color="black",
            ha="left" if offset[0] >= 0 else "right",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "#7A7A7A",
                "linewidth": 0.35,
                "connectionstyle": "arc3,rad=0.08",
            },
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.72},
            zorder=6,
        )

    # Layer 5: overlooked high-risk
    overlooked = risk_df[risk_df["is_overlooked_high_risk"]].copy()
    ax.scatter(
        overlooked["exposure_potential_score"],
        overlooked["toxicity_potential_score"],
        s=68,
        c=COLOR_HIGHLIGHT,
        marker="*",
        edgecolors="black",
        linewidths=0.45,
        zorder=7,
    )

    top5 = (
        overlooked.sort_values("combined_risk_score", ascending=False)
        .head(5)
        .copy()
    )
    for _, row in top5.iterrows():
        label = display_name(row)
        offset = TOP5_OFFSETS.get(label, (10, 10))
        ax.annotate(
            label,
            xy=(row["exposure_potential_score"], row["toxicity_potential_score"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=4.7,
            color=COLOR_HIGHLIGHT,
            fontstyle="italic",
            ha="left" if offset[0] >= 0 else "right",
            va="center",
            arrowprops={
                "arrowstyle": "->",
                "color": COLOR_HIGHLIGHT,
                "linewidth": 0.4,
                "shrinkA": 2,
                "shrinkB": 2,
            },
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.74},
            zorder=8,
        )

    add_quadrant_labels(ax, xlim, ylim)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Exposure Potential Score")
    ax.set_ylabel("Toxicity Potential Score")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    marker_handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=COLOR_HIGHLIGHT, markeredgecolor="black", markersize=7, label="Overlooked high-risk (n=16)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="grey", markeredgecolor="black", markersize=5, label="Legacy regulated"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="grey", markeredgecolor="white", markersize=4, label="EPA priority-75"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="grey", markeredgecolor="white", markersize=4, label="Inventory only"),
    ]
    cluster_handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=CLUSTER_COLORS[f"C{i}"], markeredgecolor="none", markersize=4, label=label)
        for i, label in enumerate(
            [
                "C0 long-chain",
                "C1 mid-chain ether",
                "C2 sulfonates",
                "C3 alcohols/FT",
                "C4 ether-carboxylates",
                "C5 long-chain ether",
            ]
        )
    ]
    leg1 = fig.legend(
        handles=marker_handles,
        loc="upper left",
        bbox_to_anchor=(0.73, 0.90),
        frameon=True,
        framealpha=0.84,
        edgecolor="grey",
        fancybox=False,
        handletextpad=0.3,
        borderpad=0.25,
        title="Marker / status",
        title_fontsize=5.2,
    )
    fig.add_artist(leg1)
    fig.legend(
        handles=cluster_handles,
        loc="upper left",
        bbox_to_anchor=(0.73, 0.48),
        frameon=True,
        framealpha=0.84,
        edgecolor="grey",
        fancybox=False,
        handletextpad=0.3,
        borderpad=0.25,
        ncol=1,
        title="Chemical cluster",
        title_fontsize=5.2,
    )

    fig.text(0.06, 0.94, "a", fontsize=8, fontweight="bold", va="top")

    save_outputs(fig, "figure4_panel_a_risk_matrix_v2")
    print("saved figure4_panel_a_risk_matrix_v2")


if __name__ == "__main__":
    main()

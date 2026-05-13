from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from natsustain_plot_style import (
    CLUSTER_COLORS,
    COVERAGE_COLORS,
    SINGLE_COL,
    DOUBLE_COL,
    apply_natsustain_style,
    style_axis,
)
from project_paths import MODEL_RESULTS_DIR, PROJECT_DIR


FIG1_TABLE_DIR = MODEL_RESULTS_DIR / "natsustain_figure1_v1" / "tables"
FIG1_FIG_DIR = MODEL_RESULTS_DIR / "natsustain_figure1_v1" / "figures"
FIG4_TABLE_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "tables"
FIG4_FIG_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "figures"

PROJECT_IMAGE_DIRS = [PROJECT_DIR.parent / "figues", PROJECT_DIR.parent / "figue"]

COVERAGE_ORDER = [
    "no data",
    "exposure only",
    "toxicity only",
    "both exposure and toxicity",
    "high-confidence both",
]

FIG1_CLUSTER_LABELS = {
    0: "C0: long-chain unsubstituted",
    1: "C1: mid-chain ether-containing",
    2: "C2: sulfonates & sulfonamides",
    3: "C3: alcohols & fluorotelomers",
    4: "C4: carboxylates with ether motifs",
    5: "C5: long-chain ether-containing",
}
SHORT_LABELS = {
    "1,6-Diiodoperfluorohexane": "1,6-Diiodo-C6",
    "1H,1H,5H,5H-Perfluoro-1,5-pentanediol diacrylate": "PF-pentanediol DA",
    "Perfluorononanoyl chloride": "PF-nonanoyl chloride",
    "2,2,3,3-Tetrafluoropropyl acrylate": "TFP acrylate",
    "Perfluoropinacol": "PF-pinacol",
    "N-Methyl-N-(2-hydroxyethyl)perfluorooctanesulfonamide": "N-MeFOSE ethanol",
}
LABEL_OFFSETS = {
    "1,6-Diiodoperfluorohexane": (-44, -2),
    "Perfluoropinacol": (8, 10),
    "1H,1H,5H,5H-Perfluoro-1,5-pentanediol diacrylate": (10, 10),
    "Perfluorononanoyl chloride": (0, 8),
    "2,2,3,3-Tetrafluoropropyl acrylate": (6, 10),
    "PFNA": (4, 6),
    "PFOS": (4, 6),
}


def ensure_dirs() -> None:
    FIG1_FIG_DIR.mkdir(parents=True, exist_ok=True)
    FIG4_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for d in PROJECT_IMAGE_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def save_and_sync(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, format="jpeg", bbox_inches="tight")
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=300, format="pdf", bbox_inches="tight")
    plt.close(fig)
    for project_dir in PROJECT_IMAGE_DIRS:
        target = project_dir / output_path.name
        target.write_bytes(output_path.read_bytes())
        pdf_target = project_dir / pdf_path.name
        pdf_target.write_bytes(pdf_path.read_bytes())


def export_figure1_panels() -> None:
    pca_df = pd.read_csv(FIG1_TABLE_DIR / "figure1_pca_plot_table_v1.csv")
    spotlight_df = pd.read_csv(FIG1_TABLE_DIR / "figure1_spotlight_plot_table_v1.csv")
    coverage_df = pd.read_csv(FIG1_TABLE_DIR / "figure1_coverage_counts_v1.csv")

    # panel a: coverage scatter
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for coverage in COVERAGE_ORDER:
        subset = pca_df.loc[pca_df["coverage_class"].eq(coverage)].copy()
        if subset.empty:
            continue
        ax.scatter(
            subset["pca1"],
            subset["pca2"],
            s=18,
            color=COVERAGE_COLORS.get(coverage, "#999999"),
            alpha=0.85 if coverage != "no data" else 0.7,
            edgecolors="none",
            label=coverage,
        )

    label_subset = spotlight_df.loc[spotlight_df["label"].isin(["PFBA", "PFOA", "PFNA", "PFOS", "PFHxS", "PFBS"])].copy()
    for _, row in label_subset.iterrows():
        ax.scatter(
            row["pca1"],
            row["pca2"],
            s=80,
            facecolors="none",
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
        )
        ax.annotate(
            row["label"],
            xy=(row["pca1"], row["pca2"]),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=7,
            ha="left",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.1},
        )

    ax.set_xlabel("PC1 (27% variance)")
    ax.set_ylabel("PC2 (19% variance)")
    style_axis(ax)
    ax.legend(title="Data coverage", loc="upper right", fontsize=6, title_fontsize=7)
    save_and_sync(fig, FIG1_FIG_DIR / "figure1_panel_a_coverage_original_v1.jpg")

    # panel b: cluster scatter
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for cluster_id, label in FIG1_CLUSTER_LABELS.items():
        subset = pca_df.loc[pd.to_numeric(pca_df["cluster_id"], errors="coerce").eq(cluster_id)].copy()
        if subset.empty:
            continue
        ax.scatter(
            subset["pca1"],
            subset["pca2"],
            s=18,
            color=CLUSTER_COLORS.get(cluster_id, "#999999"),
            alpha=0.85,
            edgecolors="none",
            label=label,
        )

    for _, row in label_subset.iterrows():
        ax.scatter(
            row["pca1"],
            row["pca2"],
            s=80,
            facecolors="none",
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
        )

    ax.set_xlabel("PC1 (27% variance)")
    ax.set_ylabel("PC2 (19% variance)")
    style_axis(ax)
    ax.legend(title="Cluster", loc="upper right", fontsize=6, title_fontsize=7)
    save_and_sync(fig, FIG1_FIG_DIR / "figure1_panel_b_cluster_original_v1.jpg")

    # panel c: coverage bar
    fig, ax = plt.subplots(figsize=(3.0, 3.3))
    coverage_df["pfas_count"] = pd.to_numeric(coverage_df["pfas_count"], errors="coerce")
    coverage_df["coverage_class"] = pd.Categorical(coverage_df["coverage_class"], categories=[
        "high-confidence both",
        "both exposure and toxicity",
        "exposure only",
        "toxicity only",
        "no data",
    ], ordered=True)
    coverage_df = coverage_df.sort_values("coverage_class")
    bars = ax.barh(
        coverage_df["coverage_class"].astype(str),
        coverage_df["pfas_count"],
        color=[COVERAGE_COLORS.get(c, "#999999") for c in coverage_df["coverage_class"].astype(str)],
        edgecolor="none",
    )
    total = coverage_df["pfas_count"].sum()
    for bar, (_, row) in zip(bars, coverage_df.iterrows()):
        pct = 100 * row["pfas_count"] / total if total else 0
        ax.text(
            row["pfas_count"] + 3,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['pfas_count'])} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=7,
        )
    ax.set_xlabel("Number of PFAS")
    ax.set_ylabel("")
    style_axis(ax)
    save_and_sync(fig, FIG1_FIG_DIR / "figure1_panel_c_coverage_bar_original_v1.jpg")


def confidence_to_alpha(flag: str) -> float:
    return {
        "high_confidence": 0.95,
        "medium_confidence": 0.7,
        "low_confidence": 0.45,
    }.get(flag, 0.3)


def export_figure4_panels() -> None:
    risk_df = pd.read_csv(FIG4_TABLE_DIR / "figure4_risk_matrix_data_v1.csv")
    overlooked_df = pd.read_csv(FIG4_TABLE_DIR / "figure4_overlooked_high_risk_v1.csv")
    lowrisk_df = pd.read_csv(FIG4_TABLE_DIR / "figure4_potential_lower_risk_v1.csv")

    valid = risk_df.dropna(subset=["exposure_potential_score", "toxicity_potential_score"]).copy()
    x_cut = float(valid["exposure_potential_score"].median())
    y_cut = float(valid["toxicity_potential_score"].median())

    # panel a: risk matrix
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    markers = {"epa_priority_75": "o", "epa_inventory_only": "^"}
    for status, marker in markers.items():
        subset = valid.loc[valid["regulatory_status"].eq(status)].copy()
        colors = subset["cluster_id"].map(lambda x: CLUSTER_COLORS.get(int(x), "#999999") if pd.notna(x) else "#999999")
        alphas = subset["combined_confidence_flag"].map(confidence_to_alpha)
        for (_, row), color, alpha in zip(subset.iterrows(), colors, alphas):
            ax.scatter(
                row["exposure_potential_score"],
                row["toxicity_potential_score"],
                s=28,
                marker=marker,
                color=color,
                alpha=alpha,
                edgecolors="none",
            )

    ax.scatter(
        overlooked_df["exposure_potential_score"],
        overlooked_df["toxicity_potential_score"],
        s=60,
        marker="^",
        facecolors="none",
        edgecolors="#CC3311",
        linewidths=0.9,
        zorder=6,
    )

    ax.axvline(x_cut, color="#666666", linestyle="--", linewidth=0.8)
    ax.axhline(y_cut, color="#666666", linestyle="--", linewidth=0.8)

    quadrant_labels = [
        (0.985, 0.985, "Priority for\nregulation", "right", "top"),
        (0.015, 0.985, "Priority for\ntoxicity testing", "left", "top"),
        (0.985, 0.02, "Priority for\nexposure assessment", "right", "bottom"),
        (0.015, 0.02, "Potential safer\nalternative", "left", "bottom"),
    ]
    for x, y, text, ha, va in quadrant_labels:
        ax.text(
            x, y, text,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=8.2,
            color="#909090",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.68, "pad": 0.3},
        )

    label_df = pd.concat(
        [
            valid.loc[valid["common_abbreviation"].isin(["PFOS", "PFOA", "PFHxS", "PFNA", "PFBS", "PFBA", "PFHxA", "PFDoA"])],
            overlooked_df.head(5),
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["dtxsid"])
    for _, row in label_df.iterrows():
        label = row["common_abbreviation"] if pd.notna(row["common_abbreviation"]) and str(row["common_abbreviation"]).strip() else row["preferredName"]
        label = SHORT_LABELS.get(label, SHORT_LABELS.get(row["preferredName"], label))
        offset_x, offset_y = LABEL_OFFSETS.get(row["preferredName"], LABEL_OFFSETS.get(row["common_abbreviation"], ((-8 if row["exposure_potential_score"] > 0.58 else 6), 6)))
        ha = "right" if offset_x < 0 else "left"
        ax.annotate(
            label,
            xy=(row["exposure_potential_score"], row["toxicity_potential_score"]),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontsize=6.5,
            ha=ha,
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.1},
        )

    ax.set_xlabel("Exposure Potential Score")
    ax.set_ylabel("Toxicity Potential Score")
    style_axis(ax)
    save_and_sync(fig, FIG4_FIG_DIR / "figure4_panel_a_risk_matrix_original_v1.jpg")

    # panel b: ranked lollipop
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    top_high = risk_df.dropna(subset=["combined_risk_score"]).sort_values("combined_risk_score", ascending=False).head(10).copy()
    top_low = risk_df.dropna(subset=["combined_risk_score"]).sort_values("combined_risk_score", ascending=True).head(10).copy()
    top_high["plot_label"] = top_high["common_abbreviation"].fillna(top_high["preferredName"]).map(lambda v: SHORT_LABELS.get(v, v))
    top_low["plot_label"] = top_low["common_abbreviation"].fillna(top_low["preferredName"]).map(lambda v: SHORT_LABELS.get(v, v))

    high_y = np.arange(len(top_high))[::-1] + len(top_low) + 2
    low_y = np.arange(len(top_low))[::-1]
    for y, (_, row) in zip(high_y, top_high.iterrows()):
        color = CLUSTER_COLORS.get(int(row["cluster_id"]), "#999999") if pd.notna(row["cluster_id"]) else "#999999"
        ax.hlines(y=y, xmin=0, xmax=row["combined_risk_score"], color=color, linewidth=1.4)
        ax.scatter(row["combined_risk_score"], y, color=color, s=28)
    for y, (_, row) in zip(low_y, top_low.iterrows()):
        color = CLUSTER_COLORS.get(int(row["cluster_id"]), "#999999") if pd.notna(row["cluster_id"]) else "#999999"
        ax.hlines(y=y, xmin=0, xmax=row["combined_risk_score"], color=color, linewidth=1.4)
        ax.scatter(row["combined_risk_score"], y, color=color, s=28)

    ax.set_yticks(list(high_y) + list(low_y))
    ax.set_yticklabels(top_high["plot_label"].tolist() + top_low["plot_label"].tolist())
    ax.tick_params(axis="y", labelsize=6.6)
    ax.set_xlabel("Combined Risk Score")
    style_axis(ax)
    save_and_sync(fig, FIG4_FIG_DIR / "figure4_panel_b_lollipop_original_v1.jpg")


def main() -> None:
    ensure_dirs()
    apply_natsustain_style()
    export_figure1_panels()
    export_figure4_panels()
    print("Standalone original panels exported.")


if __name__ == "__main__":
    main()

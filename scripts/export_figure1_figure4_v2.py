from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import pandas as pd

from natsustain_plot_style import (
    CLUSTER_COLORS,
    COVERAGE_COLORS,
    SINGLE_COL,
    apply_natsustain_style,
    style_axis,
)
from project_paths import MODEL_RESULTS_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figues"
FIG1_TABLE_DIR = MODEL_RESULTS_DIR / "natsustain_figure1_v1" / "tables"
FIG1_FIG_DIR = MODEL_RESULTS_DIR / "natsustain_figure1_v1" / "figures"
FIG4_TABLE_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "tables"
FIG4_FIG_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "figures"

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
    "Perfluoro-1,4-diiodobutane": "1,4-Diiodo-C4",
    "Perfluorooctanoyl fluoride": "PF-octanoyl fluoride",
    "Perfluoroheptanoyl chloride": "PF-heptanoyl chloride",
    "1H,1H,5H,5H-Perfluoro-1,5-pentanediol diacrylate": "PF-pentanediol DA",
    "Perfluorononanoyl chloride": "PF-nonanoyl chloride",
    "2,2,3,3-Tetrafluoropropyl acrylate": "TFP acrylate",
    "2-(Perfluorobutyl)ethyl acrylate": "PF-butyl ethyl acrylate",
    "Pentadecafluorooctanoyl chloride": "C8 acyl chloride",
    "1,6-Dibromododecafluorohexane": "1,6-Dibromo-C6",
    "1-Iodo-1H,1H,2H,2H-perfluorononane": "Iodo-H4-PF-nonane",
    "Ethyl pentafluoropropionyl acetate": "Ethyl PF-propionyl acetate",
    "1H-Perfluoro-1,1-propanediol": "1H-PF-propanediol",
    "1-(Perfluorohexyl)octane": "PF-hexyl octane",
    "(Perfluorohexyl)ethyl acrylate": "PF-hexyl ethyl acrylate",
    "Perfluoropinacol": "PF-pinacol",
    "N-Methyl-N-(2-hydroxyethyl)perfluorooctanesulfonamide": "N-MeFOSE ethanol",
    "Potassium perfluorobutanesulfonate": "PFBS",
    "Potassium perfluorohexanesulfonate": "PFHxS",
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
    for path in [FIG_DIR, FIG1_FIG_DIR, FIG4_FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def save_jpg_pdf(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, dpi=300, format="jpeg")
    fig.savefig(out.with_suffix(".pdf"), dpi=300, format="pdf")
    plt.close(fig)


def sync_to_user_folders(src: Path, numeric_name: str | None = None) -> None:
    targets = [FIG_DIR / src.name, FIG_DIR / src.with_suffix(".pdf").name]
    if numeric_name:
        targets.append(FIG_DIR / numeric_name)
    for target in targets:
        if target.suffix.lower() == ".pdf" and src.suffix.lower() != ".pdf":
            target.write_bytes(src.with_suffix(".pdf").read_bytes())
        else:
            target.write_bytes(src.read_bytes())


def wrap_label(text: str, width: int = 22) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def canonical_rank_name(row: pd.Series) -> str:
    pref = str(row.get("preferredName", "") or "")
    abbr = str(row.get("common_abbreviation", "") or "").strip()
    if pref in SHORT_LABELS:
        return SHORT_LABELS[pref]
    if abbr:
        return SHORT_LABELS.get(abbr, abbr)
    return pref


def export_figure1() -> None:
    pca_df = pd.read_csv(FIG1_TABLE_DIR / "figure1_pca_plot_table_v1.csv")
    spotlight_df = pd.read_csv(FIG1_TABLE_DIR / "figure1_spotlight_plot_table_v1.csv")
    coverage_df = pd.read_csv(FIG1_TABLE_DIR / "figure1_coverage_counts_v1.csv")

    spotlight_keep = ["PFBA", "PFOA", "PFNA", "PFOS", "PFHxS", "PFBS", "PFDoA"]
    label_subset = spotlight_df.loc[spotlight_df["label"].isin(spotlight_keep)].copy()

    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for coverage in ["no data", "exposure only", "toxicity only", "both exposure and toxicity", "high-confidence both"]:
        sub = pca_df.loc[pca_df["coverage_class"].eq(coverage)]
        if sub.empty:
            continue
        ax.scatter(
            sub["pca1"],
            sub["pca2"],
            s=18,
            color=COVERAGE_COLORS.get(coverage, "#999999"),
            alpha=0.85 if coverage != "no data" else 0.70,
            edgecolors="none",
            label=coverage,
        )
    for _, row in label_subset.iterrows():
        ax.scatter(row["pca1"], row["pca2"], s=82, facecolors="none", edgecolors="black", linewidths=0.9, zorder=5)
        offset = (6, 6)
        if row["label"] == "PFDoA":
            offset = (8, -10)
        ax.annotate(
            row["label"],
            xy=(row["pca1"], row["pca2"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            ha="left",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.1},
        )
    ax.set_xlabel("PC1 (27% variance)")
    ax.set_ylabel("PC2 (19% variance)")
    style_axis(ax)
    ax.legend(title="Data coverage", loc="upper right", fontsize=6, title_fontsize=7)
    out = FIG1_FIG_DIR / "figure1_panel_a_coverage_original_v1.jpg"
    save_jpg_pdf(fig, out)
    sync_to_user_folders(out, "1.jpg")

    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for cluster_id, label in FIG1_CLUSTER_LABELS.items():
        sub = pca_df.loc[pd.to_numeric(pca_df["cluster_id"], errors="coerce").eq(cluster_id)]
        if sub.empty:
            continue
        ax.scatter(
            sub["pca1"],
            sub["pca2"],
            s=18,
            color=CLUSTER_COLORS.get(cluster_id, "#999999"),
            alpha=0.85,
            edgecolors="none",
            label=label,
        )
    for _, row in label_subset.iterrows():
        ax.scatter(row["pca1"], row["pca2"], s=82, facecolors="none", edgecolors="black", linewidths=0.9, zorder=5)
    ax.set_xlabel("PC1 (27% variance)")
    ax.set_ylabel("PC2 (19% variance)")
    style_axis(ax)
    ax.legend(title="Cluster", loc="upper right", fontsize=6, title_fontsize=7)
    out = FIG1_FIG_DIR / "figure1_panel_b_cluster_original_v1.jpg"
    save_jpg_pdf(fig, out)
    sync_to_user_folders(out, "2.jpg")

    fig, ax = plt.subplots(figsize=(3.0, 3.3))
    coverage_df["pfas_count"] = pd.to_numeric(coverage_df["pfas_count"], errors="coerce")
    coverage_df["coverage_class"] = pd.Categorical(
        coverage_df["coverage_class"],
        categories=["high-confidence both", "both exposure and toxicity", "exposure only", "toxicity only", "no data"],
        ordered=True,
    )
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
        ax.text(row["pfas_count"] + 3, bar.get_y() + bar.get_height() / 2, f"{int(row['pfas_count'])} ({pct:.1f}%)", va="center", ha="left", fontsize=7)
    ax.set_xlabel("Number of PFAS")
    ax.set_ylabel("")
    style_axis(ax)
    out = FIG1_FIG_DIR / "figure1_panel_c_coverage_bar_original_v1.jpg"
    save_jpg_pdf(fig, out)
    sync_to_user_folders(out, "3.jpg")


def export_figure4() -> None:
    risk_df = pd.read_csv(FIG4_TABLE_DIR / "figure4_risk_matrix_data_v1.csv")
    overlooked_df = pd.read_csv(FIG4_TABLE_DIR / "figure4_overlooked_high_risk_v1.csv")
    robust_df = pd.read_csv(FIG4_TABLE_DIR / "figure4_robust_high_risk_presence_v1.csv")

    valid = risk_df.dropna(subset=["exposure_potential_score", "toxicity_potential_score"]).copy()
    x_cut = float(valid["exposure_potential_score"].median())
    y_cut = float(valid["toxicity_potential_score"].median())

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for status, marker in {"epa_priority_75": "o", "epa_inventory_only": "^"}.items():
        sub = valid.loc[valid["regulatory_status"].eq(status)].copy()
        colors = sub["cluster_id"].map(lambda v: CLUSTER_COLORS.get(int(v), "#999999") if pd.notna(v) else "#999999")
        alphas = sub["combined_confidence_flag"].map(
            {"high_confidence": 0.95, "medium_confidence": 0.70, "low_confidence": 0.45}
        ).fillna(0.30)
        for (_, row), color, alpha in zip(sub.iterrows(), colors, alphas):
            ax.scatter(row["exposure_potential_score"], row["toxicity_potential_score"], s=28, marker=marker, color=color, alpha=alpha, edgecolors="none")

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
        (0.985, 0.975, "Priority for\nregulation", "right", "top"),
        (0.015, 0.975, "Priority for\ntoxicity testing", "left", "top"),
        (0.985, 0.145, "Priority for\nexposure assessment", "right", "bottom"),
        (0.015, 0.145, "Potential safer\nalternative", "left", "bottom"),
    ]
    for x, y, text, ha, va in quadrant_labels:
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha=ha,
            va=va,
            fontsize=8.0,
            color="#8A8A8A",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.25},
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
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.1},
        )
    ax.set_xlabel("Exposure Potential Score")
    ax.set_ylabel("Toxicity Potential Score")
    style_axis(ax)
    out = FIG4_FIG_DIR / "figure4_panel_a_risk_matrix_original_v1.jpg"
    save_jpg_pdf(fig, out)
    sync_to_user_folders(out, "4.jpg")

    overlooked_rank = overlooked_df.merge(
        robust_df[["dtxsid", "stability_flag"]],
        on="dtxsid",
        how="left",
    ).copy()
    overlooked_rank["canonical_label"] = overlooked_rank.apply(canonical_rank_name, axis=1)
    overlooked_rank["plot_label"] = overlooked_rank["canonical_label"].map(lambda x: SHORT_LABELS.get(x, x))
    overlooked_rank["plot_label"] = overlooked_rank["plot_label"].map(lambda x: wrap_label(x, 22))
    overlooked_rank = overlooked_rank.sort_values("combined_risk_score", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(4.9, 4.8))
    y_pos = list(range(len(overlooked_rank)))[::-1]
    for y, (_, row) in zip(y_pos, overlooked_rank.iterrows()):
        color = CLUSTER_COLORS.get(int(row["cluster_id"]), "#999999") if pd.notna(row["cluster_id"]) else "#999999"
        ax.hlines(y=y, xmin=0, xmax=float(row["combined_risk_score"]), color=color, linewidth=1.6, alpha=0.95)
        if str(row.get("stability_flag", "")) == "robust_high_risk":
            ax.scatter(
                float(row["combined_risk_score"]),
                y,
                color=color,
                s=36,
                edgecolors="black",
                linewidths=0.5,
                zorder=4,
            )
        else:
            ax.scatter(
                float(row["combined_risk_score"]),
                y,
                color=color,
                s=30,
                edgecolors="white",
                linewidths=0.4,
                zorder=4,
            )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(overlooked_rank["plot_label"].tolist())
    ax.tick_params(axis="y", labelsize=6.2)
    ax.set_xlabel("Combined Risk Score")
    ax.set_title("16 overlooked high-risk PFAS", fontsize=7.2, loc="left")
    style_axis(ax)
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="black", markersize=5, label="conditional"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="black", markeredgecolor="black", markersize=5, label="robust"),
    ]
    ax.legend(handles=legend_handles, title="Stability", loc="lower right", fontsize=5.7, title_fontsize=6.2, frameon=False)
    out = FIG4_FIG_DIR / "figure4_panel_b_overlooked16_v2.jpg"
    save_jpg_pdf(fig, out)
    sync_to_user_folders(out, "5.jpg")

    overlooked_rank.to_csv(FIG4_TABLE_DIR / "figure4_overlooked_high_risk_ranked_v2.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    ensure_dirs()
    apply_natsustain_style()
    export_figure1()
    export_figure4()


if __name__ == "__main__":
    main()

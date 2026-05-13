from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from natsustain_plot_style import CLUSTER_COLORS, DOUBLE_COL_TALL, apply_natsustain_style, style_axis
from project_paths import MODEL_RESULTS_DIR, PROCESSED_DIR


EXPOSURE_INPUT = PROCESSED_DIR / "pfas_exposure_potential_score_v2.csv"
TOXICITY_INPUT = PROCESSED_DIR / "pfas_toxicity_potential_score_v1.csv"
MASTER_INPUT = PROCESSED_DIR / "pfas_master_policy_index_v1.csv"

RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1"
FIGURE_DIR = RESULT_DIR / "figures"
TABLE_DIR = RESULT_DIR / "tables"

SPOTLIGHTS = ["PFOS", "PFOA", "PFHxS", "PFNA", "PFBS", "PFBA", "PFHxA", "PFDoA"]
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


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.1, 1.03, label, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")


def classify_quadrant(x: float, y: float, x_cut: float, y_cut: float) -> str:
    if pd.isna(x) or pd.isna(y):
        return "insufficient_data"
    if x >= x_cut and y >= y_cut:
        return "priority_for_regulation"
    if x < x_cut and y < y_cut:
        return "potential_safer_alternative"
    if x >= x_cut and y < y_cut:
        return "priority_for_exposure_assessment"
    return "priority_for_toxicity_testing"


def confidence_to_alpha(flag: str) -> float:
    return {
        "high_confidence": 0.95,
        "medium_confidence": 0.7,
        "low_confidence": 0.45,
    }.get(flag, 0.3)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    exposure_df = pd.read_csv(EXPOSURE_INPUT)
    toxicity_df = pd.read_csv(TOXICITY_INPUT)
    master_df = pd.read_csv(MASTER_INPUT)

    merged = master_df[
        ["dtxsid", "preferredName", "casrn", "common_abbreviation", "cluster_id", "cluster_label", "regulatory_status", "spotlight_category", "is_priority_75"]
    ].merge(
        exposure_df[
            [
                "dtxsid",
                "exposure_potential_score",
                "exposure_potential_score_no_tier_c",
                "exposure_potential_score_with_sorption_partial",
                "quality_flag",
                "physchem_component_count",
                "any_tier_c_flag",
            ]
        ],
        on="dtxsid",
        how="left",
    ).merge(
        toxicity_df[
            [
                "dtxsid",
                "toxicity_potential_score",
                "toxicity_confidence_flag",
                "pathway_coverage",
            ]
        ],
        on="dtxsid",
        how="left",
    )

    merged["cluster_id"] = pd.to_numeric(merged["cluster_id"], errors="coerce")
    merged["combined_confidence_flag"] = np.where(
        merged["quality_flag"].eq("high_confidence") & merged["toxicity_confidence_flag"].eq("high_confidence"),
        "high_confidence",
        np.where(
            merged["exposure_potential_score"].notna() & merged["toxicity_potential_score"].notna(),
            "medium_confidence",
            "low_confidence",
        ),
    )
    merged["combined_risk_score"] = merged[["exposure_potential_score", "toxicity_potential_score"]].mean(axis=1, skipna=True)

    valid = merged.dropna(subset=["exposure_potential_score", "toxicity_potential_score"]).copy()
    x_cut = float(valid["exposure_potential_score"].median())
    y_cut = float(valid["toxicity_potential_score"].median())

    merged["risk_quadrant"] = merged.apply(
        lambda row: classify_quadrant(row["exposure_potential_score"], row["toxicity_potential_score"], x_cut, y_cut),
        axis=1,
    )
    merged["recommended_action"] = merged["risk_quadrant"].map(
        {
            "priority_for_regulation": "prioritize for regulation or immediate validation",
            "potential_safer_alternative": "candidate lower-risk alternative pending validation",
            "priority_for_exposure_assessment": "prioritize fate and exposure assessment",
            "priority_for_toxicity_testing": "prioritize toxicology testing",
            "insufficient_data": "insufficient combined evidence",
        }
    )

    overlooked = (
        merged.loc[
            merged["risk_quadrant"].eq("priority_for_regulation")
            & ~merged["is_priority_75"].fillna(False)
            & merged["combined_risk_score"].notna()
        ]
        .sort_values("combined_risk_score", ascending=False)
        .head(20)
    )
    low_risk = (
        merged.loc[
            merged["risk_quadrant"].eq("potential_safer_alternative")
            & merged["combined_risk_score"].notna()
        ]
        .sort_values("combined_risk_score", ascending=True)
        .head(20)
    )

    merged.to_csv(TABLE_DIR / "figure4_risk_matrix_data_v1.csv", index=False, encoding="utf-8-sig")
    overlooked.to_csv(TABLE_DIR / "figure4_overlooked_high_risk_v1.csv", index=False, encoding="utf-8-sig")
    low_risk.to_csv(TABLE_DIR / "figure4_potential_lower_risk_v1.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(TABLE_DIR / "figure4_risk_matrix_tables_v1.xlsx") as writer:
        merged.to_excel(writer, sheet_name="RiskMatrixData", index=False)
        overlooked.to_excel(writer, sheet_name="OverlookedHighRisk", index=False)
        low_risk.to_excel(writer, sheet_name="PotentialLowerRisk", index=False)

    apply_natsustain_style()
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL_TALL, constrained_layout=True)

    ax = axes[0]
    add_panel_label(ax, "a")
    markers = {"epa_priority_75": "o", "epa_inventory_only": "^"}
    for status, marker in markers.items():
        subset = merged.loc[
            merged["regulatory_status"].eq(status)
            & merged["exposure_potential_score"].notna()
            & merged["toxicity_potential_score"].notna()
        ].copy()
        if subset.empty:
            continue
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

    overlooked_plot = merged.loc[
        merged["risk_quadrant"].eq("priority_for_regulation")
        & ~merged["is_priority_75"].fillna(False)
        & merged["exposure_potential_score"].notna()
        & merged["toxicity_potential_score"].notna()
    ].copy()
    ax.scatter(
        overlooked_plot["exposure_potential_score"],
        overlooked_plot["toxicity_potential_score"],
        s=60,
        marker="^",
        facecolors="none",
        edgecolors="#CC3311",
        linewidths=0.9,
        zorder=5,
    )

    ax.axvline(x_cut, color="#666666", linestyle="--", linewidth=0.7)
    ax.axhline(y_cut, color="#666666", linestyle="--", linewidth=0.7)
    quad_bbox = {"facecolor": "white", "edgecolor": "none", "alpha": 0.68, "pad": 0.3}
    ax.text(0.985, 0.985, "Priority for\nregulation", transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color="#909090", bbox=quad_bbox)
    ax.text(0.015, 0.985, "Priority for\ntoxicity testing", transform=ax.transAxes, ha="left", va="top", fontsize=8.2, color="#909090", bbox=quad_bbox)
    ax.text(0.985, 0.02, "Priority for\nexposure assessment", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, color="#909090", bbox=quad_bbox)
    ax.text(0.015, 0.02, "Potential safer\nalternative", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.2, color="#909090", bbox=quad_bbox)

    spotlight_df = merged.loc[
        merged["common_abbreviation"].isin(SPOTLIGHTS)
        & merged["exposure_potential_score"].notna()
        & merged["toxicity_potential_score"].notna()
    ].copy()
    top_unregulated = overlooked.head(5)
    label_df = pd.concat([spotlight_df, top_unregulated], ignore_index=True).drop_duplicates(subset=["dtxsid"])
    for _, row in label_df.iterrows():
        label = row["common_abbreviation"] if pd.notna(row["common_abbreviation"]) and str(row["common_abbreviation"]).strip() else row["preferredName"]
        label = SHORT_LABELS.get(label, SHORT_LABELS.get(row["preferredName"], label))
        offset = LABEL_OFFSETS.get(row["preferredName"], LABEL_OFFSETS.get(row["common_abbreviation"], (6, 6)))
        ax.annotate(
            label,
            xy=(row["exposure_potential_score"], row["toxicity_potential_score"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=6,
            ha="right" if offset[0] < 0 else "left",
            va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.15},
        )
    ax.set_xlabel("Exposure Potential Score")
    ax.set_ylabel("Toxicity Potential Score")
    style_axis(ax)

    ax = axes[1]
    add_panel_label(ax, "b")
    top_high = merged.dropna(subset=["combined_risk_score"]).sort_values("combined_risk_score", ascending=False).head(10).copy()
    top_low = merged.dropna(subset=["combined_risk_score"]).sort_values("combined_risk_score", ascending=True).head(10).copy()

    high_labels = [
        SHORT_LABELS.get(v, v)
        for v in top_high["common_abbreviation"].fillna(top_high["preferredName"]).tolist()
    ]
    low_labels = [
        SHORT_LABELS.get(v, v)
        for v in top_low["common_abbreviation"].fillna(top_low["preferredName"]).tolist()
    ]
    high_y = np.arange(len(top_high))[::-1] + len(top_low) + 2
    low_y = np.arange(len(top_low))[::-1]

    for y, (_, row) in zip(high_y, top_high.iterrows()):
        color = CLUSTER_COLORS.get(int(row["cluster_id"]), "#999999") if pd.notna(row["cluster_id"]) else "#999999"
        ax.hlines(y=y, xmin=0, xmax=row["combined_risk_score"], color=color, linewidth=1.2)
        ax.scatter(row["combined_risk_score"], y, color=color, s=20)
    for y, (_, row) in zip(low_y, top_low.iterrows()):
        color = CLUSTER_COLORS.get(int(row["cluster_id"]), "#999999") if pd.notna(row["cluster_id"]) else "#999999"
        ax.hlines(y=y, xmin=0, xmax=row["combined_risk_score"], color=color, linewidth=1.2)
        ax.scatter(row["combined_risk_score"], y, color=color, s=20)

    ax.set_yticks(list(high_y) + list(low_y))
    ax.set_yticklabels(high_labels + low_labels)
    ax.tick_params(axis="y", labelsize=6.6)
    ax.set_xlabel("Combined Risk Score")
    style_axis(ax)

    fig.savefig(FIGURE_DIR / "figure4_risk_matrix_v1.jpg", dpi=300, format="jpeg")
    plt.close(fig)

    summary = {
        "rows_total": int(len(merged)),
        "rows_with_both_scores": int(valid.shape[0]),
        "exposure_median_cut": x_cut,
        "toxicity_median_cut": y_cut,
        "quadrant_counts": merged["risk_quadrant"].value_counts(dropna=False).to_dict(),
        "overlooked_high_risk_count": int(len(overlooked)),
        "potential_lower_risk_count": int(len(low_risk)),
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

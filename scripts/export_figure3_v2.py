from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.backends.backend_pdf import PdfPages

from natsustain_plot_style import CLUSTER_COLORS, DOUBLE_COL, apply_natsustain_style, style_axis
from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR, PROCESSED_DIR, PROJECT_DIR


TOX_MATRIX = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v2.csv"
TOX_SCORE = PROCESSED_DIR / "pfas_toxicity_potential_score_v1.csv"
CLUSTER_ASSIGN = MODEL_RESULTS_DIR / "pfas_cluster_classes_v1" / "tables" / "pfas_cluster_assignments_v1.csv"

RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure3_v2"
FIGURE_DIR = RESULT_DIR / "figures"
TABLE_DIR = RESULT_DIR / "tables"
FIGUES_DIR = PROJECT_DIR / "figues"
PDF_DIR = FIGUES_DIR / "pdf"

PATHWAYS = ["liver", "endocrine", "immune", "neuro"]
PATHWAY_LABELS = {
    "liver": "Liver",
    "endocrine": "Endocrine",
    "immune": "Immune",
    "neuro": "Neuro",
}
PATHWAY_BAR_COLORS = {
    "liver": "#EE7733",
    "endocrine": "#0077BB",
    "immune": "#009988",
    "neuro": "#AA3377",
}
CLUSTER_SHORT = {
    0: "C0",
    1: "C1",
    2: "C2",
    3: "C3",
    4: "C4",
    5: "C5",
}


def ensure_dirs() -> None:
    for path in [RESULT_DIR, FIGURE_DIR, TABLE_DIR, FIGUES_DIR, PDF_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.04, label, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")


def shorten_name(name: str, max_len: int = 25) -> str:
    if not isinstance(name, str):
        return ""
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tox_matrix = pd.read_csv(TOX_MATRIX)
    tox_score = pd.read_csv(TOX_SCORE)
    cluster = pd.read_csv(CLUSTER_ASSIGN)
    return tox_matrix, tox_score, cluster


def build_tables(
    tox_matrix: pd.DataFrame, tox_score: pd.DataFrame, cluster: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    merged = tox_score.merge(
        cluster[["dtxsid", "cluster_id", "cluster_label"]],
        on="dtxsid",
        how="left",
    )

    long_df = merged.melt(
        id_vars=["dtxsid", "preferredName", "common_abbreviation", "cluster_id", "cluster_label"],
        value_vars=[f"{p}_score" for p in PATHWAYS],
        var_name="pathway",
        value_name="activity_score",
    )
    long_df["pathway"] = long_df["pathway"].str.replace("_score", "", regex=False)
    long_df = long_df.dropna(subset=["activity_score"]).copy()

    summary = (
        long_df.groupby(["cluster_id", "cluster_label", "pathway"], dropna=False)
        .agg(
            median_activity=("activity_score", "median"),
            n_compounds=("dtxsid", "nunique"),
        )
        .reset_index()
    )
    summary["cluster_short"] = summary["cluster_id"].map(CLUSTER_SHORT)
    summary["pathway_label"] = summary["pathway"].map(PATHWAY_LABELS)

    top_df = merged.copy()
    score_cols = [f"{p}_score" for p in PATHWAYS]
    top_df["max_pathway_score"] = top_df[score_cols].max(axis=1, skipna=True)
    top_df["combined_pathway_score"] = top_df[score_cols].sum(axis=1, skipna=True)
    top_df = top_df.loc[top_df["max_pathway_score"] > 0.1].copy()
    top_df = top_df.sort_values(["combined_pathway_score", "max_pathway_score"], ascending=False).head(10).copy()
    top_df["plot_name"] = top_df["common_abbreviation"].fillna(top_df["preferredName"])
    top_df["plot_name"] = top_df["plot_name"].map(shorten_name)

    summary.to_csv(TABLE_DIR / "figure3_cluster_pathway_summary_v2.csv", index=False, encoding="utf-8-sig")
    long_df.to_csv(TABLE_DIR / "figure3_pathway_long_v2.csv", index=False, encoding="utf-8-sig")
    top_df.to_csv(TABLE_DIR / "figure3_top_compounds_v2.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(TABLE_DIR / "figure3_toxicity_tables_v2.xlsx") as writer:
        summary.to_excel(writer, sheet_name="ClusterPathwaySummary", index=False)
        long_df.to_excel(writer, sheet_name="PathwayLong", index=False)
        top_df.to_excel(writer, sheet_name="TopCompounds", index=False)
    return summary, long_df, top_df


def draw_panel_a(ax: plt.Axes, summary: pd.DataFrame) -> None:
    add_panel_label(ax, "a")
    cluster_order = sorted(summary["cluster_id"].dropna().astype(int).unique().tolist())
    matrix = (
        summary.assign(cluster_id=summary["cluster_id"].astype(int))
        .pivot(index="cluster_id", columns="pathway", values="median_activity")
        .reindex(index=cluster_order, columns=PATHWAYS)
    )
    nmat = (
        summary.assign(cluster_id=summary["cluster_id"].astype(int))
        .pivot(index="cluster_id", columns="pathway", values="n_compounds")
        .reindex(index=cluster_order, columns=PATHWAYS)
    )

    cmap = LinearSegmentedColormap.from_list("white_purple", ["#FFFFFF", "#F1E4F6", "#CF9EDD", "#8E3B76"])
    vmax = max(0.001, float(np.nanmax(matrix.to_numpy())))
    im = ax.imshow(matrix.to_numpy(), aspect="auto", cmap=cmap, norm=Normalize(vmin=0.0, vmax=vmax))

    ax.set_xticks(np.arange(len(PATHWAYS)))
    ax.set_xticklabels(["Liver", "Endo.", "Immune", "Neuro"])
    ax.set_yticks(np.arange(len(cluster_order)))
    ax.set_yticklabels([CLUSTER_SHORT[c] for c in cluster_order])
    ax.tick_params(length=0)

    for i, cid in enumerate(cluster_order):
        color = CLUSTER_COLORS.get(cid, "#999999")
        rect = mpatches.Rectangle((-0.72, i - 0.42), 0.14, 0.84, color=color, transform=ax.transData, clip_on=False)
        ax.add_patch(rect)

    for i in range(len(cluster_order)):
        for j in range(len(PATHWAYS)):
            val = matrix.iloc[i, j]
            n = nmat.iloc[i, j]
            text_color = "white" if pd.notna(val) and val >= 0.55 * vmax else "#4D4D4D"
            if pd.isna(val):
                txt = "NA\nn=0"
            else:
                txt = f"{val:.3f}\n" + f"n={int(n)}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.0, color=text_color, linespacing=1.2)

    style_axis(ax)
    ax.set_title("Median pathway activity by cluster", fontsize=7, loc="left", pad=6)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Median activity", fontsize=6)
    cbar.ax.tick_params(labelsize=6)


def draw_panel_b(ax: plt.Axes, long_df: pd.DataFrame) -> None:
    add_panel_label(ax, "b")
    pathway_order = ["liver", "endocrine", "immune", "neuro"]
    y_positions = np.arange(len(pathway_order))[::-1]
    rng = np.random.default_rng(42)

    for y, pathway in zip(y_positions, pathway_order):
        sub = long_df.loc[long_df["pathway"].eq(pathway)].copy()
        sub["cluster_id"] = pd.to_numeric(sub["cluster_id"], errors="coerce")
        jitter = rng.normal(0, 0.06, size=len(sub))
        yvals = np.full(len(sub), y) + jitter
        colors = sub["cluster_id"].map(lambda v: CLUSTER_COLORS.get(int(v), "#999999") if pd.notna(v) else "#999999")
        ax.scatter(
            sub["activity_score"],
            yvals,
            s=10,
            c=colors,
            alpha=0.5,
            edgecolors="none",
            zorder=2,
        )
        vals = sub["activity_score"].dropna().to_numpy()
        if len(vals):
            bp = ax.boxplot(
                vals,
                positions=[y],
                vert=False,
                widths=0.34,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                zorder=3,
            )
            for patch in bp["boxes"]:
                patch.set(facecolor="white", edgecolor="#555555", linewidth=0.7)
            for key in ["whiskers", "caps", "medians"]:
                for line in bp[key]:
                    line.set(color="#555555", linewidth=0.7)
            med = float(np.median(vals))
            ax.vlines(med, y - 0.28, y + 0.28, colors="#777777", linestyles="--", linewidth=0.9, zorder=4)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([PATHWAY_LABELS[p] for p in pathway_order])
    ax.set_xlim(0, 0.4)
    ax.set_xlabel("Pathway activity score")
    ax.set_title("Distribution of pathway activity", fontsize=7, loc="left", pad=6)
    style_axis(ax)


def draw_panel_c(ax: plt.Axes, top_df: pd.DataFrame) -> None:
    add_panel_label(ax, "c")
    plot_df = top_df.copy().reset_index(drop=True)
    score_cols = [f"{p}_score" for p in PATHWAYS]
    plot_df = plot_df.sort_values("combined_pathway_score", ascending=True)
    base_y = np.arange(len(plot_df))
    offsets = np.array([-0.27, -0.09, 0.09, 0.27])
    height = 0.16

    for offset, pathway in zip(offsets, PATHWAYS):
        vals = plot_df[f"{pathway}_score"].fillna(0.0)
        ax.barh(
            base_y + offset,
            vals,
            height=height,
            color=PATHWAY_BAR_COLORS[pathway],
            label=PATHWAY_LABELS[pathway],
        )

    ax.set_yticks(base_y)
    ax.set_yticklabels(plot_df["plot_name"])
    ax.tick_params(axis="y", labelsize=6.1)
    ax.set_xlabel("Pathway activity score")
    ax.set_title("Top compounds with highest activity", fontsize=7, loc="left", pad=6)
    style_axis(ax)
    ax.legend(loc="upper right", ncol=2, fontsize=6, handlelength=1.0, columnspacing=0.8)


def main() -> None:
    ensure_dirs()
    apply_natsustain_style()
    tox_matrix, tox_score, cluster = load_inputs()
    summary, long_df, top_df = build_tables(tox_matrix, tox_score, cluster)

    fig, axes = plt.subplots(1, 3, figsize=(7.09, 3.0), gridspec_kw={"width_ratios": [1.18, 0.9, 1.22], "wspace": 0.45})
    draw_panel_a(axes[0], summary)
    draw_panel_b(axes[1], long_df)
    draw_panel_c(axes[2], top_df)

    jpg_out = FIGURE_DIR / "figure3_toxicity_pathways_v2.jpg"
    pdf_out = FIGURE_DIR / "figure3_toxicity_pathways_v2.pdf"
    fig.savefig(jpg_out, dpi=300, format="jpeg")
    fig.savefig(pdf_out, dpi=300)
    plt.close(fig)

    # sync user-facing copies
    (FIGUES_DIR / "figure3_toxicity_pathways_v2.jpg").write_bytes(jpg_out.read_bytes())
    (PDF_DIR / "figure3_toxicity_pathways_v2.pdf").write_bytes(pdf_out.read_bytes())

    # standalone editable panels
    panel_specs = [
        ("figure3_panel_a_cluster_pathway_matrix_v2", draw_panel_a, (3.0, 2.9), summary),
        ("figure3_panel_b_pathway_distribution_v2", draw_panel_b, (2.4, 2.9), long_df),
        ("figure3_panel_c_top_compounds_v2", draw_panel_c, (3.4, 2.9), top_df),
    ]
    for stem, drawer, figsize, arg in panel_specs:
        pfig, pax = plt.subplots(figsize=figsize)
        drawer(pax, arg)
        pjpg = FIGURE_DIR / f"{stem}.jpg"
        ppdf = FIGURE_DIR / f"{stem}.pdf"
        pfig.savefig(pjpg, dpi=300, format="jpeg")
        pfig.savefig(ppdf, dpi=300, format="pdf")
        plt.close(pfig)
        (FIGUES_DIR / pjpg.name).write_bytes(pjpg.read_bytes())
        (FIGUES_DIR / ppdf.name).write_bytes(ppdf.read_bytes())

    # Also provide numbered panel exports for manual assembly if needed.
    print(f"Saved: {jpg_out}")
    print(f"Saved: {pdf_out}")


if __name__ == "__main__":
    main()

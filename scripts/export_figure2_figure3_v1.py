from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap


PROJECT_DIR = Path(__file__).resolve().parents[1]
TEMP_DIR = Path(r"C:\D\temp_pfas_figures")
FIG2_DIR = PROJECT_DIR / "03_modeling" / "results" / "natsustain_figure2_v1" / "figures"
FIG3_DIR = PROJECT_DIR / "03_modeling" / "results" / "natsustain_figure3_v1" / "figures"
FIGUES_DIR = PROJECT_DIR / "figues"

CLUSTER_COLORS = {
    0: "#4477AA",
    1: "#EE6677",
    2: "#228833",
    3: "#CCBB44",
    4: "#66CCEE",
    5: "#AA3377",
}

PATHWAY_COLORS = {
    "liver": "#D55E00",
    "endocrine": "#0072B2",
    "immune": "#009E73",
    "neuro": "#CC79A7",
}


def apply_style() -> None:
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


def ensure_dirs() -> None:
    for path in [FIG2_DIR, FIG3_DIR, FIGUES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.5, length=3)


def export_figure2_panel_a(pred: pd.DataFrame, model_summary: pd.DataFrame) -> Path:
    # Use a single balanced main-text model across both CV schemes.
    model_by_scheme = {
        "leave_one_pfas_out": "elastic_net",
        "leave_one_soil_out": "elastic_net",
    }
    labels = {
        "leave_one_pfas_out": "Leave-one-PFAS-out (ElasticNet)",
        "leave_one_soil_out": "Leave-one-soil-out (ElasticNet)",
    }
    markers = {
        "leave_one_pfas_out": "^",
        "leave_one_soil_out": "o",
    }
    fig, ax = plt.subplots(figsize=(3.46, 3.46))

    main_lo, main_hi = -0.5, 5.0
    xx = np.linspace(main_lo, main_hi, 200)
    ax.fill_between(xx, xx - 0.3, xx + 0.3, color="#E6E6E6", alpha=0.8, zorder=0)
    ax.plot(xx, xx, linestyle="--", color="black", linewidth=0.8, zorder=1)

    for scheme, model in model_by_scheme.items():
        sub = pred[(pred["cv_scheme"] == scheme) & (pred["model"] == model)].copy()
        colors = sub["functional_group"].map(
            {"carboxylate": "#4477AA", "sulfonate": "#228833"}
        ).fillna("#777777")
        ax.scatter(
            sub["logKd"],
            sub["pred_logKd"],
            s=26 if scheme == "leave_one_soil_out" else 30,
            marker=markers[scheme],
            c=colors,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.3,
            label=labels[scheme],
            zorder=3,
        )

    # Highlight PFDoA extrapolation failure from leave-one-PFAS-out
    pfdoa = pred[
        (pred["cv_scheme"] == "leave_one_pfas_out")
        & (pred["model"] == "elastic_net")
        & (pred["pfas_name"] == "PFDoA")
    ]
    ax.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        s=55,
        marker="^",
        facecolors="none",
        edgecolors="#CC3311",
        linewidths=1.0,
        zorder=4,
    )

    lopo = model_summary[
        (model_summary["model"] == "elastic_net")
        & (model_summary["cv_scheme"] == "leave_one_pfas_out")
    ].iloc[0]
    loso = model_summary[
        (model_summary["model"] == "elastic_net")
        & (model_summary["cv_scheme"] == "leave_one_soil_out")
    ].iloc[0]
    note = (
        f"LOPO SVR: R²={lopo['global_r2']:.3f}, RMSE={lopo['global_rmse']:.3f}\n"
        f"LOSO SVR: R²={loso['global_r2']:.3f}, RMSE={loso['global_rmse']:.3f}"
    )
    ax.text(
        0.03,
        0.97,
        note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2.0),
    )
    ax.set_xlim(main_lo, main_hi)
    ax.set_ylim(main_lo, main_hi)
    ax.set_xlabel("Observed log Kd")
    ax.set_ylabel("Predicted log Kd")
    ax.legend(loc="lower right", fontsize=5.7, handletextpad=0.5)
    style_axis(ax)

    # Inset shows the full-range extrapolation failure for PFDoA.
    inset = ax.inset_axes([0.56, 0.58, 0.38, 0.33])
    all_vals = pred["logKd"].tolist() + pred["pred_logKd"].tolist()
    lo = min(all_vals) - 0.15
    hi = max(all_vals) + 0.15
    xx_full = np.linspace(lo, hi, 200)
    inset.fill_between(xx_full, xx_full - 0.3, xx_full + 0.3, color="#EFEFEF", alpha=0.9, zorder=0)
    inset.plot(xx_full, xx_full, linestyle="--", color="black", linewidth=0.7, zorder=1)
    pfdoa_main = pred[
        (pred["cv_scheme"] == "leave_one_pfas_out")
        & (pred["model"] == "elastic_net")
        & (pred["pfas_name"] == "PFDoA")
    ]
    inset.scatter(
        pfdoa_main["logKd"],
        pfdoa_main["pred_logKd"],
        s=32,
        marker="^",
        facecolors="none",
        edgecolors="#CC3311",
        linewidths=0.9,
        zorder=3,
    )
    inset.set_xlim(lo, hi)
    inset.set_ylim(lo, hi)
    inset.set_title("PFDoA extrapolation", fontsize=5.8, loc="left")
    inset.tick_params(labelsize=5, width=0.4, length=2)
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)

    out = FIG2_DIR / "figure2_panel_a_observed_predicted_original_v1.jpg"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def export_figure2_panel_b(fold_metrics: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(
        2, 1, figsize=(3.46, 3.95), sharex=False, gridspec_kw={"hspace": 0.35}
    )

    top = fold_metrics[
        (fold_metrics["model"] == "elastic_net")
        & (fold_metrics["cv_scheme"] == "leave_one_pfas_out")
    ].copy()
    top = top.sort_values("rmse", ascending=False)
    top_colors = ["#CC3311" if x == "PFDoA" else "#4477AA" for x in top["holdout_group"]]
    axes[0].bar(top["holdout_group"], top["rmse"], color=top_colors, width=0.7)
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("Leave-one-PFAS-out (ElasticNet)", loc="left", fontsize=7)
    axes[0].tick_params(axis="x", labelrotation=45, labelsize=6)
    style_axis(axes[0])

    bottom = fold_metrics[
        (fold_metrics["model"] == "elastic_net")
        & (fold_metrics["cv_scheme"] == "leave_one_soil_out")
    ].copy()
    bottom = bottom.sort_values("rmse", ascending=False)
    axes[1].bar(bottom["holdout_group"], bottom["rmse"], color="#228833", width=0.7)
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Leave-one-soil-out (ElasticNet)", loc="left", fontsize=7)
    axes[1].tick_params(axis="x", labelrotation=45, labelsize=6)
    style_axis(axes[1])

    out = FIG2_DIR / "figure2_panel_b_per_fold_rmse_original_v1.jpg"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def export_figure2_panel_c() -> Path:
    src = (
        PROJECT_DIR
        / "03_modeling"
        / "results"
        / "phase1_review_grade_no_concentration_v1"
        / "figures"
        / "phase1_no_conc_shap_beeswarm_v1.jpg"
    )
    dst = FIG2_DIR / "figure2_panel_c_shap_beeswarm_original_v1.jpg"
    dst.write_bytes(src.read_bytes())
    try:
        from PIL import Image
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfgen import canvas

        with Image.open(dst) as im:
            w, h = im.size
        pdf_path = dst.with_suffix(".pdf")
        c = canvas.Canvas(str(pdf_path), pagesize=(w, h))
        c.drawImage(ImageReader(str(dst)), 0, 0, width=w, height=h, preserveAspectRatio=True, mask="auto")
        c.showPage()
        c.save()
    except Exception:
        pass
    return dst


def export_figure3_panel_a(
    tox_matrix: pd.DataFrame, tox_score: pd.DataFrame, descriptor: pd.DataFrame
) -> Path:
    # 200 x 4 heatmap ordered by cluster then toxicity score
    pathway_order = ["liver", "endocrine", "immune", "neuro"]
    wide = tox_score[
        [
            "dtxsid",
            "preferredName",
            "common_abbreviation",
            "liver_score",
            "endocrine_score",
            "immune_score",
            "neuro_score",
        ]
    ].copy()
    wide = wide.merge(
        descriptor[["dtxsid", "cluster_id", "cluster_label"]],
        on="dtxsid",
        how="left",
    )
    wide = wide.sort_values(
        ["cluster_id", "immune_score", "endocrine_score", "liver_score"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)
    mat = wide[["liver_score", "endocrine_score", "immune_score", "neuro_score"]].to_numpy()
    cluster_ids = wide["cluster_id"].fillna(-1).astype(int).tolist()

    fig = plt.figure(figsize=(3.46, 5.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.12, 1.0], wspace=0.05)
    ax_side = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1])

    side_img = np.array(cluster_ids).reshape(-1, 1)
    cluster_cmap = mpl.colors.ListedColormap([CLUSTER_COLORS[i] for i in sorted(CLUSTER_COLORS)])
    ax_side.imshow(side_img, aspect="auto", cmap=cluster_cmap, vmin=0, vmax=5)
    ax_side.set_xticks([])
    ax_side.set_yticks([])
    for spine in ax_side.spines.values():
        spine.set_visible(False)

    cmap = LinearSegmentedColormap.from_list(
        "pathway_segmented_magenta", ["#FFFFFF", "#FCE6F3", "#F4B6D8", "#CC79A7", "#8E3B76"]
    )
    bounds = [0.0, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.40, 1.0]
    norm = BoundaryNorm(bounds, cmap.N, clip=True)
    im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Liver", "Endocrine", "Immune", "Neuro"], rotation=45, ha="right")
    ax.set_yticks([])
    ax.set_ylabel("PFAS (n = 200), ordered by cluster")
    style_axis(ax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=bounds[1:-1])
    cbar.set_label("Pathway activity score", fontsize=6)
    cbar.ax.tick_params(labelsize=6)

    out = FIG3_DIR / "figure3_panel_a_pathway_heatmap_original_v1.jpg"
    fig.savefig(out)
    plt.close(fig)
    return out


def export_figure3_panel_b(tox_matrix: pd.DataFrame) -> Path:
    summary = (
        tox_matrix.groupby("pathway_group")
        .agg(
            compounds_with_data=("dtxsid", "nunique"),
            median_activity=("pathway_activity_score", "median"),
        )
        .reindex(["liver", "endocrine", "immune", "neuro"])
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(4.2, 2.7), gridspec_kw={"wspace": 0.35})
    x = np.arange(len(summary))
    bar_colors = [PATHWAY_COLORS[p] for p in summary["pathway_group"]]

    axes[0].bar(x, summary["compounds_with_data"], color=bar_colors, alpha=0.92, width=0.68)
    axes[0].set_ylabel("PFAS with data")
    axes[0].set_title("Coverage", fontsize=7, loc="left")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Liver", "Endocrine", "Immune", "Neuro"], rotation=25, ha="right")
    style_axis(axes[0])

    axes[1].bar(x, summary["median_activity"], color=bar_colors, alpha=0.92, width=0.68)
    axes[1].set_ylabel("Median activity score")
    axes[1].set_title("Median activity", fontsize=7, loc="left")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Liver", "Endocrine", "Immune", "Neuro"], rotation=25, ha="right")
    style_axis(axes[1])

    out = FIG3_DIR / "figure3_panel_b_pathway_summary_original_v1.jpg"
    fig.savefig(out)
    plt.close(fig)
    return out


def copy_numbered_outputs(fig2a: Path, fig2b: Path, fig3a: Path, fig3b: Path) -> None:
    mapping = {
        "18.jpg": fig2a,
        "19.jpg": fig2b,
        "20.jpg": fig3a,
        "21.jpg": fig3b,
    }
    for name, src in mapping.items():
        dst = FIGUES_DIR / name
        dst.write_bytes(src.read_bytes())


def main() -> None:
    apply_style()
    ensure_dirs()

    pred = pd.read_csv(TEMP_DIR / "phase1_no_conc_all_predictions_v1.csv")
    fold = pd.read_csv(TEMP_DIR / "phase1_no_conc_all_fold_metrics_v1.csv")
    model_summary = pd.read_csv(TEMP_DIR / "phase1_no_conc_model_comparison_v1.csv")
    tox_matrix = pd.read_csv(TEMP_DIR / "pfas_toxicity_model_matrix_v2.csv")
    tox_score = pd.read_csv(TEMP_DIR / "pfas_toxicity_potential_score_v1.csv")
    descriptor = pd.read_excel(TEMP_DIR / "pfas_descriptor_master_v2.xlsx")

    fig2a = export_figure2_panel_a(pred, model_summary)
    fig2b = export_figure2_panel_b(fold)
    fig2c = export_figure2_panel_c()
    fig3a = export_figure3_panel_a(tox_matrix, tox_score, descriptor)
    fig3b = export_figure3_panel_b(tox_matrix)

    copy_numbered_outputs(fig2a, fig2b, fig3a, fig3b)

    print("Generated:")
    for p in [fig2a, fig2b, fig2c, fig3a, fig3b]:
        print(p)


if __name__ == "__main__":
    main()

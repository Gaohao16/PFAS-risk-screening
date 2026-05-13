from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from adjustText import adjust_text
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR, PROCESSED_DIR


# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figues"
RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure2_final_v2"
FIG_RESULT_DIR = RESULT_DIR / "figures"
TABLE_RESULT_DIR = RESULT_DIR / "tables"
MODEL_DIR = RESULT_DIR / "models"
PDF_DIR = FIG_DIR / "pdf"

PREDICTION_TABLE = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "tables" / "phase1_no_conc_all_predictions_v1.csv"
FOLD_TABLE = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "tables" / "phase1_no_conc_all_fold_metrics_v1.csv"
COMP_TABLE = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "tables" / "phase1_no_conc_model_comparison_v1.csv"
EXPERIMENT_PATH = MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1.csv"
DESCRIPTOR_PATH = PROCESSED_DIR / "pfas_descriptor_master_v2.csv"
MODEL_PATH = MODEL_DIR / "figure2_panel_c_xgboost_no_concentration_v2.json"

OUTPUT_STEM = "figure2_sorption_model_final_v2"


# ============================================================
# Style
# ============================================================
MM_TO_INCH = 1 / 25.4
FIGSIZE = (180 * MM_TO_INCH, 70 * MM_TO_INCH)
COLOR_LOPO = "#2166AC"
COLOR_LOSO = "#B2182B"
COLOR_PFDOA = "#D73027"
COLOR_BAR_PFAS = "#4393C3"
COLOR_BAR_SOIL = "#92C5DE"
COLOR_BAND = "#CCCCCC"
COLOR_TEXT = "#555555"


matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 6,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "figure.dpi": 300,
    }
)


# ============================================================
# Panel c training features
# ============================================================
SOIL_FEATURES = [
    "soil_pH",
    "soil_OC",
    "soil_clay",
    "soil_silt_pct",
    "soil_silt_clay_pct",
    "soil_fe_mg_kg",
    "soil_al_mg_kg",
    "soil_mn_mg_kg",
    "soil_caco3_pct",
    "soil_doc_mg_l",
    "soil_ssa_m2_g",
]

MOLECULAR_FEATURES = [
    "perfluorocarbon_chain_length",
    "MolLogP",
    "TPSA",
    "F_count",
    "heavy_atom_count",
    "hbond_donor_count",
    "hbond_acceptor_count",
    "rotatable_bonds",
    "ring_count",
    "heteroatom_count",
    "fraction_csp3",
    "carbon_count_atom",
    "oxygen_count_atom",
    "sulfur_count_atom",
    "nitrogen_count_atom",
    "carboxylate_flag",
    "sulfonate_flag",
]

TRAIN_FEATURES = MOLECULAR_FEATURES + SOIL_FEATURES
TARGET = "logKd"
MAIN_MODEL = "elastic_net"

FEATURE_NAME_MAP = {
    "perfluorocarbon_chain_length": "Chain length (CF$_2$ units)",
    "soil_OC": "Soil organic carbon (%)",
    "sulfonate_flag": "Sulfonate group",
    "MolLogP": "Molecular log P",
    "soil_clay": "Clay content (%)",
    "F_count": "Fluorine atom count",
    "TPSA": "Polar surface area",
    "soil_pH": "Soil pH",
    "heavy_atom_count": "Heavy atom count",
    "carboxylate_flag": "Carboxylate group",
}

DISPLAY_FEATURES = list(FEATURE_NAME_MAP.keys())


def ensure_dirs() -> None:
    for path in [FIG_DIR, RESULT_DIR, FIG_RESULT_DIR, TABLE_RESULT_DIR, MODEL_DIR, PDF_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(direction="out", length=2, width=0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)


def load_main_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred = pd.read_csv(PREDICTION_TABLE)
    fold = pd.read_csv(FOLD_TABLE)
    comp = pd.read_csv(COMP_TABLE)
    pred = pred[pred["model"] == MAIN_MODEL].copy()
    fold = fold[fold["model"] == MAIN_MODEL].copy()
    comp = comp[comp["model"] == MAIN_MODEL].copy()
    return pred, fold, comp


def load_training_matrix() -> tuple[pd.DataFrame, pd.Series]:
    exp_df = pd.read_csv(EXPERIMENT_PATH)
    desc_df = pd.read_csv(DESCRIPTOR_PATH)

    desc_keep = desc_df[
        [
            "common_abbreviation",
            "chain_length_carbon_count",
            "mol_logp",
            "tpsa",
            "fluorine_count_atom",
            "heavy_atom_count",
            "hbond_donor_count",
            "hbond_acceptor_count",
            "rotatable_bonds",
            "ring_count",
            "heteroatom_count",
            "fraction_csp3",
            "carbon_count_atom",
            "oxygen_count_atom",
            "sulfur_count_atom",
            "nitrogen_count_atom",
            "has_carboxylate_motif",
            "has_sulfonate_motif",
        ]
    ].drop_duplicates(subset=["common_abbreviation"])

    df = exp_df.merge(desc_keep, left_on="pfas_name", right_on="common_abbreviation", how="left", validate="many_to_one")
    df = df.rename(
        columns={
            "chain_length_cf2": "perfluorocarbon_chain_length",
            "soil_oc_pct": "soil_OC",
            "soil_clay_pct": "soil_clay",
            "mol_logp": "MolLogP",
            "tpsa": "TPSA",
            "fluorine_count_atom": "F_count",
            "has_carboxylate_motif": "carboxylate_flag",
            "has_sulfonate_motif": "sulfonate_flag",
        }
    )
    for binary_col in ["carboxylate_flag", "sulfonate_flag"]:
        df[binary_col] = df[binary_col].fillna(False).astype(int)
    X = df[TRAIN_FEATURES].copy()
    y = df[TARGET].astype(float).copy()
    return X, y


def load_or_train_xgb(X: pd.DataFrame, y: pd.Series) -> xgb.XGBRegressor:
    if MODEL_PATH.exists():
        model = xgb.XGBRegressor()
        model.load_model(MODEL_PATH)
        return model

    params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror",
        tree_method="hist",
        device="cuda",
    )
    model = xgb.XGBRegressor(**params)
    try:
        model.fit(X, y)
    except Exception:
        params["device"] = "cpu"
        model = xgb.XGBRegressor(**params)
        model.fit(X, y)
    model.save_model(MODEL_PATH)
    return model


def prepare_shap_explanation(X: pd.DataFrame, model: xgb.XGBRegressor) -> tuple[shap.Explanation, pd.DataFrame]:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    idx = [X.columns.get_loc(c) for c in DISPLAY_FEATURES]
    vals = shap_values[:, idx]
    data = X[DISPLAY_FEATURES].to_numpy()
    mean_abs = np.abs(vals).mean(axis=0)
    order = np.argsort(-mean_abs)

    ordered_cols = [DISPLAY_FEATURES[i] for i in order]
    ordered_vals = vals[:, order]
    ordered_data = data[:, order]
    ordered_names = [FEATURE_NAME_MAP[c] for c in ordered_cols]

    explanation = shap.Explanation(
        values=ordered_vals,
        data=ordered_data,
        feature_names=ordered_names,
    )
    ranking = pd.DataFrame(
        {
            "feature": ordered_cols,
            "feature_readable": ordered_names,
            "mean_abs_shap": mean_abs[order],
        }
    )
    return explanation, ranking


def add_panel_a(ax: plt.Axes, pred: pd.DataFrame, comp: pd.DataFrame) -> None:
    xlo, xhi = 0.0, 5.0
    xx = np.linspace(xlo, xhi, 200)
    ax.fill_between(xx, xx - 0.3, xx + 0.3, color=COLOR_BAND, alpha=0.15, zorder=0)
    ax.plot(xx, xx - 0.3, color="grey", linewidth=0.4, linestyle="--", zorder=1)
    ax.plot(xx, xx + 0.3, color="grey", linewidth=0.4, linestyle="--", zorder=1)
    ax.plot(xx, xx, color="black", linewidth=0.8, zorder=2)

    lopo = pred[pred["cv_scheme"] == "leave_one_pfas_out"].copy()
    loso = pred[pred["cv_scheme"] == "leave_one_soil_out"].copy()

    ax.scatter(
        lopo["logKd"],
        lopo["pred_logKd"],
        marker="^",
        s=25,
        c=COLOR_LOPO,
        edgecolors="white",
        linewidths=0.3,
        alpha=0.88,
        zorder=4,
        label="LOPO",
    )
    ax.scatter(
        loso["logKd"],
        loso["pred_logKd"],
        marker="o",
        s=20,
        c=COLOR_LOSO,
        edgecolors="white",
        linewidths=0.3,
        alpha=0.78,
        zorder=3,
        label="LOSO",
    )

    pfdoa = lopo[lopo["pfas_name"] == "PFDoA"].copy()
    ax.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        marker="^",
        s=32,
        facecolors="none",
        edgecolors=COLOR_PFDOA,
        linewidths=0.9,
        zorder=5,
    )

    # Label PFAS centroids for LOPO only
    centroids = (
        lopo.groupby("pfas_name", as_index=False)[["logKd", "pred_logKd"]]
        .mean()
        .sort_values("logKd")
    )
    texts = []
    for _, row in centroids.iterrows():
        is_pfdoa = row["pfas_name"] == "PFDoA"
        texts.append(
            ax.text(
                row["logKd"],
                row["pred_logKd"],
                row["pfas_name"],
                fontsize=5,
                color=COLOR_PFDOA if is_pfdoa else COLOR_TEXT,
                fontweight="bold" if is_pfdoa else "normal",
                zorder=6,
            )
        )
    adjust_text(
        texts,
        ax=ax,
        expand_points=(1.15, 1.20),
        expand_text=(1.05, 1.15),
        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.3),
        force_text=0.4,
        force_points=0.3,
        only_move={"points": "xy", "text": "xy"},
    )

    lopo_row = comp[comp["cv_scheme"] == "leave_one_pfas_out"].iloc[0]
    loso_row = comp[comp["cv_scheme"] == "leave_one_soil_out"].iloc[0]

    stats_x = 0.05
    stats_y = 0.12
    box = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", alpha=0.85, linewidth=0.3)
    ax.text(stats_x, stats_y + 0.08, f"LOPO: R²={float(lopo_row['global_r2']):.3f}, RMSE={float(lopo_row['global_rmse']):.3f}",
            transform=ax.transAxes, fontsize=5.5, color=COLOR_LOPO, bbox=box)
    ax.text(stats_x, stats_y, f"LOSO: R²={float(loso_row['global_r2']):.3f}, RMSE={float(loso_row['global_rmse']):.3f}",
            transform=ax.transAxes, fontsize=5.5, color=COLOR_LOSO, bbox=box)

    inset = inset_axes(ax, width="38%", height="38%", loc="upper right",
                       bbox_to_anchor=(0.0, 0.0, 1.0, 1.0), bbox_transform=ax.transAxes,
                       borderpad=0.4)
    inset.set_zorder(10)
    inset.plot([0, 20], [0, 20], color="grey", linewidth=0.5)
    inset.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        marker="^",
        s=18,
        c=COLOR_PFDOA,
        edgecolors="white",
        linewidths=0.3,
        zorder=3,
    )
    inset.set_xlim(0, 20)
    inset.set_ylim(0, 20)
    inset.set_title("PFDoA extrapolation", fontsize=5, fontstyle="italic", pad=1.5)
    inset.tick_params(labelsize=4.5, width=0.4, length=1.5)
    inset.patch.set_facecolor("white")
    inset.patch.set_alpha(1.0)
    for spine in inset.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("grey")

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(xlo, xhi)
    ax.set_xlabel("Observed log Kd")
    ax.set_ylabel("Predicted log Kd")
    ax.legend(loc="lower right", frameon=True, framealpha=0.85, edgecolor="#BBBBBB", fancybox=False, handletextpad=0.4)
    ax.set_aspect("equal", adjustable="box")
    style_axis(ax)


def add_panel_b(fig: plt.Figure, parent_spec, fold: pd.DataFrame, comp: pd.DataFrame) -> tuple[plt.Axes, plt.Axes]:
    gs_b = parent_spec.subgridspec(2, 1, hspace=0.38)
    ax_top = fig.add_subplot(gs_b[0])
    ax_bottom = fig.add_subplot(gs_b[1], sharex=ax_top)

    lopo = fold[fold["cv_scheme"] == "leave_one_pfas_out"].copy().sort_values("rmse", ascending=True)
    loso = fold[fold["cv_scheme"] == "leave_one_soil_out"].copy().sort_values("rmse", ascending=True)

    y_top = np.arange(len(lopo))
    colors_top = [COLOR_PFDOA if x == "PFDoA" else COLOR_BAR_PFAS for x in lopo["holdout_group"]]
    ax_top.barh(y_top, lopo["rmse"].astype(float), height=0.6, color=colors_top, edgecolor="none")
    ax_top.set_yticks(y_top)
    ax_top.set_yticklabels(lopo["holdout_group"])
    ax_top.set_title("Leave-one-PFAS-out", fontsize=6, fontweight="bold", loc="left", pad=2)
    ax_top.invert_yaxis()

    pfdoa_row = lopo[lopo["holdout_group"] == "PFDoA"]
    if not pfdoa_row.empty:
        row = pfdoa_row.iloc[0]
        idx = int(np.where(lopo["holdout_group"].to_numpy() == "PFDoA")[0][0])
        ax_top.text(float(row["rmse"]) + 0.015, idx, f"{float(row['rmse']):.3f}", va="center", ha="left",
                    fontsize=5, color=COLOR_PFDOA, fontweight="bold")

    lopo_global = float(comp[comp["cv_scheme"] == "leave_one_pfas_out"]["global_rmse"].iloc[0])
    ax_top.axvline(lopo_global, color="grey", linestyle="--", linewidth=0.5)
    ax_top.text(lopo_global + 0.01, -0.55, f"mean={lopo_global:.3f}", fontsize=4.5, color="grey", va="bottom")

    y_bottom = np.arange(len(loso))
    ax_bottom.barh(y_bottom, loso["rmse"].astype(float), height=0.6, color=COLOR_BAR_SOIL, edgecolor="none")
    ax_bottom.set_yticks(y_bottom)
    ax_bottom.set_yticklabels(loso["holdout_group"])
    ax_bottom.set_title("Leave-one-soil-out", fontsize=6, fontweight="bold", loc="left", pad=2)
    ax_bottom.invert_yaxis()

    loso_global = float(comp[comp["cv_scheme"] == "leave_one_soil_out"]["global_rmse"].iloc[0])
    ax_bottom.axvline(loso_global, color="grey", linestyle="--", linewidth=0.5)
    ax_bottom.text(loso_global + 0.01, -0.55, f"mean={loso_global:.3f}", fontsize=4.5, color="grey", va="bottom")
    ax_bottom.set_xlabel("RMSE (log Kd units)")

    for ax in [ax_top, ax_bottom]:
        ax.set_xlim(0, 0.7)
        style_axis(ax)
        ax.grid(False)

    return ax_top, ax_bottom


def add_panel_c(ax: plt.Axes, explanation: shap.Explanation) -> None:
    cmap = mcolors.LinearSegmentedColormap.from_list("nature_div", [COLOR_LOPO, "#FFFFFF", COLOR_LOSO])
    shap.plots.beeswarm(
        explanation,
        max_display=10,
        ax=ax,
        show=False,
        color=cmap,
        color_bar=False,
        s=9,
        alpha=0.95,
        group_remaining_features=False,
        plot_size=None,
    )
    ax.set_xlabel("SHAP value\n(impact on log Kd prediction)", fontsize=6)
    ax.set_ylabel("")
    style_axis(ax)

    # custom small colorbar
    cax = inset_axes(ax, width="4.5%", height="30%", loc="center right",
                     bbox_to_anchor=(0.07, 0.0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    cbar = plt.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=5, width=0.4, length=1.5)
    cbar.set_label("Feature value", fontsize=5, labelpad=2)


def add_panel_labels(ax_a: plt.Axes, ax_b: plt.Axes, ax_c: plt.Axes) -> None:
    label_specs = [(ax_a, "a", -0.14), (ax_b, "b", -0.30), (ax_c, "c", -0.16)]
    for ax, label, xoff in label_specs:
        ax.text(
            xoff,
            1.08,
            label,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            va="top",
            ha="left",
        )


def save_outputs(fig: plt.Figure) -> tuple[Path, Path]:
    out_pdf = FIG_RESULT_DIR / f"{OUTPUT_STEM}.pdf"
    out_tiff = FIG_RESULT_DIR / f"{OUTPUT_STEM}.tiff"
    fig.savefig(out_pdf, dpi=300, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_tiff, dpi=300, format="tiff", bbox_inches="tight", pad_inches=0.02)

    for target in [
        FIG_DIR / out_pdf.name,
        FIG_DIR / out_tiff.name,
        PDF_DIR / "Fig2_final_v2.pdf",
    ]:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".pdf":
            target.write_bytes(out_pdf.read_bytes())
        else:
            target.write_bytes(out_tiff.read_bytes())
    return out_pdf, out_tiff


def main() -> None:
    ensure_dirs()
    pred, fold, comp = load_main_results()
    X, y = load_training_matrix()
    model = load_or_train_xgb(X, y)
    explanation, ranking = prepare_shap_explanation(X, model)
    ranking.to_csv(TABLE_RESULT_DIR / "figure2_panel_c_shap_feature_ranking_v2.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=FIGSIZE)
    gs_main = GridSpec(1, 3, figure=fig, width_ratios=[1.1, 0.9, 1.0], wspace=0.35)

    ax_a = fig.add_subplot(gs_main[0, 0])
    add_panel_a(ax_a, pred, comp)
    ax_b_top, _ = add_panel_b(fig, gs_main[0, 1], fold, comp)
    ax_c = fig.add_subplot(gs_main[0, 2])
    add_panel_c(ax_c, explanation)
    add_panel_labels(ax_a, ax_b_top, ax_c)

    out_pdf, out_tiff = save_outputs(fig)
    plt.close(fig)

    print(out_pdf)
    print(out_tiff)


if __name__ == "__main__":
    main()

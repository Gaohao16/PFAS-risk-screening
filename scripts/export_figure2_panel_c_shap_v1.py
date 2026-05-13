from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from natsustain_plot_style import apply_natsustain_style
from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR, PROCESSED_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figues"
RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure2_v1" / "figures"
MODEL_DIR = MODEL_RESULTS_DIR / "natsustain_figure2_v1" / "models"
TABLE_DIR = MODEL_RESULTS_DIR / "natsustain_figure2_v1" / "tables"

EXPERIMENT_PATH = MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1.csv"
DESCRIPTOR_PATH = PROCESSED_DIR / "pfas_descriptor_master_v2.csv"
MODEL_PATH = MODEL_DIR / "figure2_panel_c_xgboost_no_concentration_v1.json"

OUTPUT_STEM = "figure2_panel_c_shap_beeswarm_v1"

MM_TO_INCH = 1 / 25.4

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

DISPLAY_FEATURES = [
    "perfluorocarbon_chain_length",
    "soil_OC",
    "sulfonate_flag",
    "MolLogP",
    "soil_clay",
    "F_count",
    "TPSA",
    "soil_pH",
    "heavy_atom_count",
    "carboxylate_flag",
]

FEATURE_NAME_MAP = {
    "perfluorocarbon_chain_length": "Chain length (CF2 units)",
    "soil_OC": "Soil organic carbon (%)",
    "sulfonate_flag": "Sulfonate indicator",
    "MolLogP": "Molecular logP",
    "soil_clay": "Soil clay content (%)",
    "F_count": "Fluorine count",
    "TPSA": "Topological polar surface area",
    "soil_pH": "Soil pH",
    "heavy_atom_count": "Heavy atom count",
    "carboxylate_flag": "Carboxylate indicator",
}


def ensure_dirs() -> None:
    for path in [FIG_DIR, RESULT_DIR, MODEL_DIR, TABLE_DIR]:
        path.mkdir(parents=True, exist_ok=True)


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

    rename_map = {
        "chain_length_cf2": "perfluorocarbon_chain_length",
        "soil_oc_pct": "soil_OC",
        "soil_clay_pct": "soil_clay",
        "mol_logp": "MolLogP",
        "tpsa": "TPSA",
        "fluorine_count_atom": "F_count",
        "has_sulfonate_motif": "sulfonate_flag",
        "has_carboxylate_motif": "carboxylate_flag",
    }
    df = df.rename(columns=rename_map)

    for binary_col in ["sulfonate_flag", "carboxylate_flag"]:
        df[binary_col] = df[binary_col].fillna(False).astype(int)

    missing = [col for col in TRAIN_FEATURES + [TARGET] if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns for Figure 2c training matrix: {missing}")

    X = df[TRAIN_FEATURES].copy()
    y = df[TARGET].astype(float).copy()

    if X.isna().any().any():
        na_cols = X.columns[X.isna().any()].tolist()
        raise ValueError(f"Training matrix contains missing values in columns: {na_cols}")
    return X, y


def load_or_train_model(X: pd.DataFrame, y: pd.Series) -> xgb.XGBRegressor:
    if MODEL_PATH.exists():
        model = xgb.XGBRegressor()
        model.load_model(MODEL_PATH)
        return model

    params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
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


def build_ranked_explanation(model: xgb.XGBRegressor, X: pd.DataFrame) -> tuple[shap.Explanation, pd.DataFrame]:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    requested_idx = [X.columns.get_loc(col) for col in DISPLAY_FEATURES]
    requested_values = shap_values[:, requested_idx]
    requested_data = X[DISPLAY_FEATURES].to_numpy()
    requested_cols = list(DISPLAY_FEATURES)

    mean_abs = np.abs(requested_values).mean(axis=0)
    order = np.argsort(-mean_abs)

    ordered_cols = [requested_cols[i] for i in order]
    ordered_values = requested_values[:, order]
    ordered_data = requested_data[:, order]
    ordered_names = [FEATURE_NAME_MAP[col] for col in ordered_cols]

    importance_df = pd.DataFrame(
        {
            "feature": ordered_cols,
            "feature_readable": ordered_names,
            "mean_abs_shap": mean_abs[order],
        }
    )

    explanation = shap.Explanation(
        values=ordered_values,
        data=ordered_data,
        feature_names=ordered_names,
    )
    return explanation, importance_df


def plot_beeswarm(explanation: shap.Explanation) -> tuple[Path, Path]:
    apply_natsustain_style()
    matplotlib.rcParams["font.family"] = "Arial"
    matplotlib.rcParams["font.size"] = 7
    matplotlib.rcParams["axes.labelsize"] = 7
    matplotlib.rcParams["xtick.labelsize"] = 6
    matplotlib.rcParams["ytick.labelsize"] = 6

    fig = plt.figure(figsize=(60 * MM_TO_INCH, 70 * MM_TO_INCH))
    shap.plots.beeswarm(
        explanation,
        max_display=10,
        color=plt.get_cmap("coolwarm"),
        show=False,
    )
    ax = plt.gca()
    ax.grid(False)
    ax.set_xlabel("SHAP value for log Kd", fontsize=7)
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=6)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    out_pdf = RESULT_DIR / f"{OUTPUT_STEM}.pdf"
    out_jpg = RESULT_DIR / f"{OUTPUT_STEM}.jpg"
    plt.tight_layout(pad=0.2)
    fig.savefig(out_pdf, dpi=300, format="pdf", bbox_inches="tight")
    fig.savefig(out_jpg, dpi=300, format="jpeg", bbox_inches="tight")
    plt.close(fig)
    return out_pdf, out_jpg


def sync_outputs(out_pdf: Path, out_jpg: Path) -> None:
    targets = [
        FIG_DIR / out_pdf.name,
        FIG_DIR / out_jpg.name,
        FIG_DIR / "figure2_panel_c_shap_beeswarm_original_v1.pdf",
        FIG_DIR / "figure2_panel_c_shap_beeswarm_original_v1.jpg",
        FIG_DIR / "7.pdf",
        FIG_DIR / "7.jpg",
    ]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".pdf":
            target.write_bytes(out_pdf.read_bytes())
        else:
            target.write_bytes(out_jpg.read_bytes())


def main() -> None:
    ensure_dirs()
    X, y = load_training_matrix()
    model = load_or_train_model(X, y)
    explanation, importance_df = build_ranked_explanation(model, X)
    out_pdf, out_jpg = plot_beeswarm(explanation)
    importance_df.to_csv(TABLE_DIR / "figure2_panel_c_shap_feature_ranking_v1.csv", index=False, encoding="utf-8-sig")
    sync_outputs(out_pdf, out_jpg)
    print(out_pdf)
    print(out_jpg)


if __name__ == "__main__":
    main()

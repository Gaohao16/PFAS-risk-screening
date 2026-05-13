from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR


INPUT_PATH = MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1.csv"
BASELINE_DIR = MODEL_RESULTS_DIR / "phase1_review_grade_v1"
RESULT_DIR = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
RANDOM_SEED = 42
BOOTSTRAP_N = 1000

NUMERIC_FEATURES = [
    "chain_length_cf2",
    "soil_pH",
    "soil_oc_pct",
    "soil_clay_pct",
    "soil_silt_pct",
    "soil_silt_clay_pct",
    "soil_fe_mg_kg",
    "soil_al_mg_kg",
    "soil_mn_mg_kg",
    "soil_caco3_pct",
    "soil_doc_mg_l",
    "soil_ssa_m2_g",
]
CATEGORICAL_FEATURES = ["functional_group"]
TARGET = "logKd"
CV_SCHEMES = {
    "leave_one_pfas_out": "pfas_name",
    "leave_one_soil_out": "soil_id",
}

MODEL_SPECS = [
    ("xgboost", "xgboost", False),
    ("random_forest", "random_forest", False),
    ("elastic_net", "elastic_net", True),
    ("svr_rbf", "svr_rbf", True),
    ("mlp", "mlp", True),
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_transformer = Pipeline([("scaler", StandardScaler())]) if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_estimator(kind: str):
    if kind == "xgboost":
        import xgboost as xgb

        return xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=RANDOM_SEED,
            tree_method="hist",
            device="cuda",
        )
    if kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    if kind == "elastic_net":
        return ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=RANDOM_SEED, max_iter=10000)
    if kind == "svr_rbf":
        return SVR(C=10.0, epsilon=0.05, kernel="rbf", gamma="scale")
    if kind == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.0005,
            learning_rate_init=0.001,
            max_iter=5000,
            random_state=RANDOM_SEED,
        )
    raise ValueError(f"Unsupported estimator kind: {kind}")


def build_pipeline(kind: str, scale_numeric: bool) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric)),
            ("model", build_estimator(kind)),
        ]
    )


def fit_pipeline_with_fallback(pipeline: Pipeline, train_df: pd.DataFrame) -> tuple[Pipeline, str]:
    X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_df[TARGET].astype(float)
    try:
        pipeline.fit(X_train, y_train)
        return pipeline, "cuda"
    except Exception:
        model = pipeline.named_steps["model"]
        if model.__class__.__name__ == "XGBRegressor":
            import xgboost as xgb

            params = model.get_params()
            params["device"] = "cpu"
            fallback = Pipeline(
                [
                    ("preprocessor", pipeline.named_steps["preprocessor"]),
                    ("model", xgb.XGBRegressor(**params)),
                ]
            )
            fallback.fit(X_train, y_train)
            return fallback, "cpu"
        raise


def evaluate_cv_scheme(df: pd.DataFrame, model_name: str, estimator_kind: str, scale_numeric: bool, scheme_name: str, group_col: str):
    fold_rows: list[dict[str, object]] = []
    pred_rows: list[pd.DataFrame] = []

    for fold_value in sorted(df[group_col].unique()):
        train_df = df[df[group_col] != fold_value].copy()
        test_df = df[df[group_col] == fold_value].copy()
        pipeline = build_pipeline(estimator_kind, scale_numeric)
        pipeline, device = fit_pipeline_with_fallback(pipeline, train_df)
        pred = pipeline.predict(test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        metrics = compute_metrics(test_df[TARGET].to_numpy(), pred)
        fold_rows.append(
            {
                "model": model_name,
                "cv_scheme": scheme_name,
                "holdout_group": fold_value,
                "group_col": group_col,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "r2": metrics["r2"],
                "device": device,
            }
        )
        pred_frame = test_df.copy()
        pred_frame["pred_logKd"] = pred
        pred_frame["model"] = model_name
        pred_frame["cv_scheme"] = scheme_name
        pred_frame["holdout_group"] = fold_value
        pred_rows.append(pred_frame)

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.concat(pred_rows, ignore_index=True)
    overall = compute_metrics(pred_df[TARGET].to_numpy(), pred_df["pred_logKd"].to_numpy())
    summary = {
        "model": model_name,
        "cv_scheme": scheme_name,
        "fold_count": int(len(fold_df)),
        "devices_used": sorted(set(fold_df["device"].tolist())),
        "mean_rmse": float(fold_df["rmse"].mean()),
        "sd_rmse": float(fold_df["rmse"].std(ddof=1)),
        "mean_mae": float(fold_df["mae"].mean()),
        "sd_mae": float(fold_df["mae"].std(ddof=1)),
        "mean_r2": float(fold_df["r2"].mean()),
        "sd_r2": float(fold_df["r2"].std(ddof=1)),
        "global_rmse": overall["rmse"],
        "global_mae": overall["mae"],
        "global_r2": overall["r2"],
    }
    return fold_df, pred_df, summary


def bootstrap_prediction_metrics(pred_df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    y_true = pred_df[TARGET].to_numpy()
    y_pred = pred_df["pred_logKd"].to_numpy()
    n = len(pred_df)
    rows = []
    for i in range(BOOTSTRAP_N):
        idx = rng.integers(0, n, size=n)
        rows.append({"bootstrap_id": i + 1, **compute_metrics(y_true[idx], y_pred[idx])})
    return pd.DataFrame(rows)


def summarize_bootstrap(boot_df: pd.DataFrame, model_name: str, cv_scheme: str) -> pd.DataFrame:
    rows = []
    for metric in ["rmse", "mae", "r2"]:
        vals = boot_df[metric].to_numpy()
        rows.append(
            {
                "model": model_name,
                "cv_scheme": cv_scheme,
                "metric": metric,
                "bootstrap_mean": float(np.mean(vals)),
                "bootstrap_sd": float(np.std(vals, ddof=1)),
                "ci_2_5": float(np.quantile(vals, 0.025)),
                "ci_97_5": float(np.quantile(vals, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def make_tree_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy(),
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
        dtype=float,
    )
    y = df[TARGET].astype(float).to_numpy()
    return X, y


def fit_full_tree_model(df: pd.DataFrame, model_name: str):
    X, y = make_tree_matrix(df)
    if model_name == "xgboost":
        import xgboost as xgb

        params = {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "objective": "reg:squarederror",
            "random_state": RANDOM_SEED,
            "tree_method": "hist",
            "device": "cuda",
        }
        model = xgb.XGBRegressor(**params)
        device = "cuda"
        try:
            model.fit(X, y)
        except xgb.core.XGBoostError:
            params["device"] = "cpu"
            model = xgb.XGBRegressor(**params)
            model.fit(X, y)
            device = "cpu"
        return model, X, y, device
    if model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        model.fit(X, y)
        return model, X, y, "cpu"
    raise RuntimeError(f"Unsupported SHAP model: {model_name}")


def save_jpg(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, format="jpeg", bbox_inches="tight")
    plt.close(fig)


def run_shap_analysis(df: pd.DataFrame, best_tree_model_name: str) -> dict[str, object]:
    import shap

    model, X, y, device = fit_full_tree_model(df, best_tree_model_name)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    feature_names = X.columns.tolist()

    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": np.abs(shap_values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(TABLE_DIR / "phase1_no_conc_shap_feature_importance_v1.csv", index=False, encoding="utf-8-sig")

    plt.rcParams["font.family"] = "Arial"
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = importance_df.head(15).sort_values("mean_abs_shap", ascending=True)
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("Feature")
    ax.set_title("Global SHAP Feature Importance (No Initial Concentration)")
    save_jpg(fig, FIGURE_DIR / "phase1_no_conc_shap_global_importance_v1.jpg")

    shap.summary_plot(shap_values, X, show=False, max_display=15, plot_size=(8, 6))
    save_jpg(plt.gcf(), FIGURE_DIR / "phase1_no_conc_shap_beeswarm_v1.jpg")

    for feature in ["soil_oc_pct", "soil_pH", "chain_length_cf2"]:
        if feature not in feature_names:
            continue
        feature_idx = feature_names.index(feature)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.scatter(X[feature], shap_values[:, feature_idx], s=36, alpha=0.8, color="#2a9d8f", edgecolors="none")
        ax.axhline(0, color="0.4", linewidth=1, linestyle="--")
        ax.set_xlabel(feature)
        ax.set_ylabel(f"SHAP value for {feature}")
        ax.set_title(f"SHAP Dependence: {feature} (No Initial Concentration)")
        save_jpg(fig, FIGURE_DIR / f"phase1_no_conc_shap_dependence_{feature}_v1.jpg")

    interaction_values = explainer.shap_interaction_values(X)
    if isinstance(interaction_values, list):
        interaction_values = interaction_values[0]
    interaction_abs_mean = np.abs(interaction_values).mean(axis=0)
    interaction_rows = []
    for i, left in enumerate(feature_names):
        for j in range(i + 1, len(feature_names)):
            interaction_rows.append(
                {
                    "feature_left": left,
                    "feature_right": feature_names[j],
                    "mean_abs_interaction": float(interaction_abs_mean[i, j]),
                }
            )
    interaction_df = pd.DataFrame(interaction_rows).sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)
    interaction_df["interaction_rank"] = np.arange(1, len(interaction_df) + 1)
    interaction_df["interaction_percentile"] = 1.0 - (interaction_df["interaction_rank"] - 1) / len(interaction_df)
    interaction_df.to_csv(TABLE_DIR / "phase1_no_conc_shap_interaction_ranking_v1.csv", index=False, encoding="utf-8-sig")

    target_rows = []
    for left, right in [("soil_oc_pct", "chain_length_cf2"), ("soil_pH", "functional_group_sulfonate")]:
        mask = (
            ((interaction_df["feature_left"] == left) & (interaction_df["feature_right"] == right))
            | ((interaction_df["feature_left"] == right) & (interaction_df["feature_right"] == left))
        )
        if mask.any():
            target_rows.append(interaction_df.loc[mask].iloc[0].to_dict())
    target_interaction_df = pd.DataFrame(target_rows)
    target_interaction_df.to_csv(TABLE_DIR / "phase1_no_conc_target_interactions_v1.csv", index=False, encoding="utf-8-sig")

    return {
        "best_tree_model": best_tree_model_name,
        "device": device,
        "top_features": importance_df.head(10).to_dict(orient="records"),
        "target_interactions": target_rows,
    }


def save_tables_to_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def build_comparison_to_baseline(new_comp_df: pd.DataFrame, new_shap_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_comp = pd.read_csv(BASELINE_DIR / "tables" / "phase1_model_comparison_v1.csv")
    baseline_shap = pd.read_csv(BASELINE_DIR / "tables" / "phase1_shap_feature_importance_v1.csv")

    base = baseline_comp.copy()
    base["feature_set"] = "with_initial_concentration"
    new = new_comp_df.copy()
    new["feature_set"] = "without_initial_concentration"
    comparison_long = pd.concat([base, new], ignore_index=True)

    top_base = baseline_shap.head(10).copy()
    top_base["feature_set"] = "with_initial_concentration"
    top_new = new_shap_df.head(10).copy()
    top_new["feature_set"] = "without_initial_concentration"
    shap_top = pd.concat([top_base, top_new], ignore_index=True)
    return comparison_long, shap_top


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    all_fold_tables = []
    all_pred_tables = []
    comparison_rows = []

    for model_name, estimator_kind, scale_numeric in MODEL_SPECS:
        for scheme_name, group_col in CV_SCHEMES.items():
            fold_df, pred_df, summary = evaluate_cv_scheme(
                df, model_name, estimator_kind, scale_numeric, scheme_name, group_col
            )
            all_fold_tables.append(fold_df)
            all_pred_tables.append(pred_df)
            comparison_rows.append(summary)

    fold_metrics_df = pd.concat(all_fold_tables, ignore_index=True)
    predictions_df = pd.concat(all_pred_tables, ignore_index=True)
    comparison_df = pd.DataFrame(comparison_rows).sort_values(["cv_scheme", "global_rmse", "global_mae", "model"])

    xgb_lopo_pred = predictions_df[
        (predictions_df["model"] == "xgboost") & (predictions_df["cv_scheme"] == "leave_one_pfas_out")
    ].copy()
    xgb_lopo_fold = fold_metrics_df[
        (fold_metrics_df["model"] == "xgboost") & (fold_metrics_df["cv_scheme"] == "leave_one_pfas_out")
    ].copy()
    xgb_lopo_boot = bootstrap_prediction_metrics(xgb_lopo_pred)
    xgb_lopo_boot_summary = summarize_bootstrap(xgb_lopo_boot, "xgboost", "leave_one_pfas_out")

    fold_summary_rows = []
    for metric in ["rmse", "mae", "r2"]:
        fold_summary_rows.append(
            {
                "model": "xgboost",
                "cv_scheme": "leave_one_pfas_out",
                "metric": metric,
                "fold_mean": float(xgb_lopo_fold[metric].mean()),
                "fold_sd": float(xgb_lopo_fold[metric].std(ddof=1)),
            }
        )
    xgb_lopo_fold_summary = pd.DataFrame(fold_summary_rows)
    xgb_lopo_si_summary = xgb_lopo_fold_summary.merge(
        xgb_lopo_boot_summary[["metric", "bootstrap_mean", "bootstrap_sd", "ci_2_5", "ci_97_5"]],
        on="metric",
        how="left",
    )

    fold_metrics_df.to_csv(TABLE_DIR / "phase1_no_conc_all_fold_metrics_v1.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(TABLE_DIR / "phase1_no_conc_all_predictions_v1.csv", index=False, encoding="utf-8-sig")
    comparison_df.to_csv(TABLE_DIR / "phase1_no_conc_model_comparison_v1.csv", index=False, encoding="utf-8-sig")
    xgb_lopo_fold.to_csv(TABLE_DIR / "phase1_no_conc_xgboost_leave_one_pfas_fold_metrics_v1.csv", index=False, encoding="utf-8-sig")
    xgb_lopo_boot.to_csv(TABLE_DIR / "phase1_no_conc_xgboost_leave_one_pfas_bootstrap_v1.csv", index=False, encoding="utf-8-sig")
    xgb_lopo_si_summary.to_csv(TABLE_DIR / "phase1_no_conc_xgboost_leave_one_pfas_si_summary_v1.csv", index=False, encoding="utf-8-sig")

    best_model_name = comparison_df.loc[comparison_df["cv_scheme"] == "leave_one_pfas_out", "model"].iloc[0]
    tree_candidates = comparison_df[
        (comparison_df["cv_scheme"] == "leave_one_pfas_out")
        & (comparison_df["model"].isin(["xgboost", "random_forest"]))
    ].copy()
    best_tree_model_name = tree_candidates.iloc[0]["model"]
    shap_summary = run_shap_analysis(df, best_tree_model_name)
    shap_importance_df = pd.read_csv(TABLE_DIR / "phase1_no_conc_shap_feature_importance_v1.csv")

    comparison_long, shap_top = build_comparison_to_baseline(comparison_df, shap_importance_df)
    comparison_long.to_csv(TABLE_DIR / "phase1_with_vs_without_initial_concentration_model_comparison_v1.csv", index=False, encoding="utf-8-sig")
    shap_top.to_csv(TABLE_DIR / "phase1_with_vs_without_initial_concentration_shap_top_v1.csv", index=False, encoding="utf-8-sig")

    save_tables_to_workbook(
        {
            "no_conc_model_comparison": comparison_df,
            "no_conc_all_fold_metrics": fold_metrics_df,
            "no_conc_lopo_fold": xgb_lopo_fold,
            "no_conc_lopo_bootstrap": xgb_lopo_boot,
            "no_conc_lopo_summary": xgb_lopo_si_summary,
            "no_conc_shap_importance": shap_importance_df,
            "no_conc_interactions": pd.read_csv(TABLE_DIR / "phase1_no_conc_shap_interaction_ranking_v1.csv"),
            "no_conc_target_pairs": pd.read_csv(TABLE_DIR / "phase1_no_conc_target_interactions_v1.csv"),
            "with_vs_without_models": comparison_long,
            "with_vs_without_shap": shap_top,
        },
        TABLE_DIR / "phase1_review_grade_no_concentration_tables_v1.xlsx",
    )

    summary = {
        "input_path": str(INPUT_PATH),
        "dataset_rows": int(len(df)),
        "removed_feature": "initial_concentration_ng_ml",
        "numeric_features": NUMERIC_FEATURES,
        "best_model_leave_one_pfas_out": best_model_name,
        "best_tree_model_leave_one_pfas_out": best_tree_model_name,
        "xgboost_leave_one_pfas_out_si_summary": xgb_lopo_si_summary.to_dict(orient="records"),
        "shap_summary": shap_summary,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from dataclasses import dataclass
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
RESULT_DIR = MODEL_RESULTS_DIR / "phase1_review_grade_v1"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
RANDOM_SEED = 42
BOOTSTRAP_N = 1000

NUMERIC_FEATURES = [
    "chain_length_cf2",
    "initial_concentration_ng_ml",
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


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator_kind: str
    scale_numeric: bool


MODEL_SPECS = [
    ModelSpec("xgboost", "xgboost", False),
    ModelSpec("random_forest", "random_forest", False),
    ModelSpec("elastic_net", "elastic_net", True),
    ModelSpec("svr_rbf", "svr_rbf", True),
    ModelSpec("mlp", "mlp", True),
]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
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


def build_estimator(spec: ModelSpec):
    if spec.estimator_kind == "xgboost":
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
    if spec.estimator_kind == "random_forest":
        return RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=1,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    if spec.estimator_kind == "elastic_net":
        return ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=RANDOM_SEED, max_iter=10000)
    if spec.estimator_kind == "svr_rbf":
        return SVR(C=10.0, epsilon=0.05, kernel="rbf", gamma="scale")
    if spec.estimator_kind == "mlp":
        return MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.0005,
            learning_rate_init=0.001,
            max_iter=5000,
            random_state=RANDOM_SEED,
        )
    raise ValueError(f"Unsupported estimator kind: {spec.estimator_kind}")


def build_pipeline(spec: ModelSpec) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(scale_numeric=spec.scale_numeric)),
            ("model", build_estimator(spec)),
        ]
    )


def fit_pipeline_with_fallback(pipeline: Pipeline, train_df: pd.DataFrame) -> tuple[Pipeline, str]:
    try:
        pipeline.fit(train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], train_df[TARGET].astype(float))
        return pipeline, "cuda"
    except Exception:
        model = pipeline.named_steps["model"]
        if model.__class__.__name__ == "XGBRegressor":
            import xgboost as xgb

            params = model.get_params()
            params["device"] = "cpu"
            fallback_pipeline = Pipeline(
                [
                    ("preprocessor", pipeline.named_steps["preprocessor"]),
                    ("model", xgb.XGBRegressor(**params)),
                ]
            )
            fallback_pipeline.fit(
                train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
                train_df[TARGET].astype(float),
            )
            return fallback_pipeline, "cpu"
        raise


def evaluate_cv_scheme(df: pd.DataFrame, spec: ModelSpec, scheme_name: str, group_col: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fold_rows: list[dict[str, object]] = []
    pred_rows: list[pd.DataFrame] = []
    devices: set[str] = set()

    for fold_value in sorted(df[group_col].unique()):
        train_df = df[df[group_col] != fold_value].copy()
        test_df = df[df[group_col] == fold_value].copy()

        pipeline = build_pipeline(spec)
        pipeline, device = fit_pipeline_with_fallback(pipeline, train_df)
        devices.add(device)
        pred = pipeline.predict(test_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

        metric_dict = compute_metrics(test_df[TARGET].to_numpy(), pred)
        fold_rows.append(
            {
                "model": spec.name,
                "cv_scheme": scheme_name,
                "holdout_group": fold_value,
                "group_col": group_col,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "rmse": metric_dict["rmse"],
                "mae": metric_dict["mae"],
                "r2": metric_dict["r2"],
                "device": device,
            }
        )

        pred_frame = test_df.copy()
        pred_frame["pred_logKd"] = pred
        pred_frame["model"] = spec.name
        pred_frame["cv_scheme"] = scheme_name
        pred_frame["holdout_group"] = fold_value
        pred_rows.append(pred_frame)

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.concat(pred_rows, ignore_index=True)
    overall = compute_metrics(pred_df[TARGET].to_numpy(), pred_df["pred_logKd"].to_numpy())

    summary = {
        "model": spec.name,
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


def bootstrap_prediction_metrics(pred_df: pd.DataFrame, n_bootstrap: int = BOOTSTRAP_N) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    y_true = pred_df[TARGET].to_numpy()
    y_pred = pred_df["pred_logKd"].to_numpy()
    n = len(pred_df)
    rows: list[dict[str, float]] = []
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        rows.append(
            {
                "bootstrap_id": i + 1,
                **compute_metrics(y_true[idx], y_pred[idx]),
            }
        )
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


def make_xgboost_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = pd.get_dummies(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy(), columns=CATEGORICAL_FEATURES, drop_first=True, dtype=float)
    y = df[TARGET].astype(float).to_numpy()
    return X, y


def fit_full_tree_model(df: pd.DataFrame, model_name: str):
    X, y = make_xgboost_matrix(df)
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
    raise RuntimeError(f"Tree-based SHAP currently supports xgboost or random_forest, got {model_name}.")


def save_jpg(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, format="jpeg", bbox_inches="tight")
    plt.close(fig)


def run_shap_analysis(df: pd.DataFrame, best_model_name: str) -> dict[str, object]:
    import shap

    model, X, y, device = fit_full_tree_model(df, best_model_name)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    feature_names = X.columns.tolist()

    shap_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": shap_abs}
    ).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(TABLE_DIR / "phase1_shap_feature_importance_v1.csv", index=False, encoding="utf-8-sig")

    plt.rcParams["font.family"] = "Arial"
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 5))
    plot_df = importance_df.head(15).sort_values("mean_abs_shap", ascending=True)
    ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("Feature")
    ax.set_title("Global SHAP Feature Importance")
    save_jpg(fig, FIGURE_DIR / "phase1_shap_global_importance_v1.jpg")

    shap.summary_plot(shap_values, X, show=False, max_display=15, plot_size=(8, 6))
    save_jpg(plt.gcf(), FIGURE_DIR / "phase1_shap_beeswarm_v1.jpg")

    for feature in ["soil_oc_pct", "soil_pH"]:
        feature_idx = feature_names.index(feature)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.scatter(X[feature], shap_values[:, feature_idx], s=36, alpha=0.8, color="#2a9d8f", edgecolors="none")
        ax.axhline(0, color="0.4", linewidth=1, linestyle="--")
        ax.set_xlabel(feature)
        ax.set_ylabel(f"SHAP value for {feature}")
        ax.set_title(f"SHAP Dependence: {feature}")
        save_jpg(fig, FIGURE_DIR / f"phase1_shap_dependence_{feature}_v1.jpg")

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
    interaction_df.to_csv(TABLE_DIR / "phase1_shap_interaction_ranking_v1.csv", index=False, encoding="utf-8-sig")

    target_pairs = [
        ("soil_oc_pct", "chain_length_cf2"),
        ("soil_pH", "functional_group_sulfonate"),
    ]
    target_rows = []
    for left, right in target_pairs:
        mask = (
            ((interaction_df["feature_left"] == left) & (interaction_df["feature_right"] == right))
            | ((interaction_df["feature_left"] == right) & (interaction_df["feature_right"] == left))
        )
        row = interaction_df.loc[mask].iloc[0].to_dict()
        target_rows.append(row)
    target_interaction_df = pd.DataFrame(target_rows)
    target_interaction_df.to_csv(TABLE_DIR / "phase1_target_interactions_v1.csv", index=False, encoding="utf-8-sig")

    return {
        "best_model": best_model_name,
        "device": device,
        "top_features": importance_df.head(10).to_dict(orient="records"),
        "target_interactions": target_rows,
    }


def save_tables_to_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    all_fold_tables = []
    all_pred_tables = []
    comparison_rows = []

    for spec in MODEL_SPECS:
        for scheme_name, group_col in CV_SCHEMES.items():
            fold_df, pred_df, summary = evaluate_cv_scheme(df, spec, scheme_name, group_col)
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
    xgb_lopo_boot = bootstrap_prediction_metrics(xgb_lopo_pred, n_bootstrap=BOOTSTRAP_N)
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

    fold_metrics_df.to_csv(TABLE_DIR / "phase1_all_fold_metrics_v1.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(TABLE_DIR / "phase1_all_predictions_v1.csv", index=False, encoding="utf-8-sig")
    comparison_df.to_csv(TABLE_DIR / "phase1_model_comparison_v1.csv", index=False, encoding="utf-8-sig")
    xgb_lopo_fold.to_csv(TABLE_DIR / "phase1_xgboost_leave_one_pfas_fold_metrics_v1.csv", index=False, encoding="utf-8-sig")
    xgb_lopo_boot.to_csv(TABLE_DIR / "phase1_xgboost_leave_one_pfas_bootstrap_v1.csv", index=False, encoding="utf-8-sig")
    xgb_lopo_si_summary.to_csv(TABLE_DIR / "phase1_xgboost_leave_one_pfas_si_summary_v1.csv", index=False, encoding="utf-8-sig")

    model_metric_long = comparison_df.melt(
        id_vars=["model", "cv_scheme", "fold_count", "devices_used"],
        value_vars=["mean_rmse", "sd_rmse", "mean_mae", "sd_mae", "mean_r2", "sd_r2", "global_rmse", "global_mae", "global_r2"],
        var_name="metric_name",
        value_name="metric_value",
    )
    model_metric_long.to_csv(TABLE_DIR / "phase1_model_metric_long_v1.csv", index=False, encoding="utf-8-sig")

    best_model_name = comparison_df.loc[comparison_df["cv_scheme"] == "leave_one_pfas_out", "model"].iloc[0]
    tree_candidates = comparison_df[
        (comparison_df["cv_scheme"] == "leave_one_pfas_out")
        & (comparison_df["model"].isin(["xgboost", "random_forest"]))
    ].copy()
    best_tree_model_name = tree_candidates.iloc[0]["model"]
    shap_summary = run_shap_analysis(df, best_tree_model_name)

    save_tables_to_workbook(
        {
            "all_fold_metrics": fold_metrics_df,
            "all_predictions": predictions_df,
            "model_comparison": comparison_df,
            "model_metric_long": model_metric_long,
            "xgb_lopo_fold": xgb_lopo_fold,
            "xgb_lopo_bootstrap": xgb_lopo_boot,
            "xgb_lopo_si_summary": xgb_lopo_si_summary,
            "shap_importance": pd.read_csv(TABLE_DIR / "phase1_shap_feature_importance_v1.csv"),
            "interaction_rank": pd.read_csv(TABLE_DIR / "phase1_shap_interaction_ranking_v1.csv"),
            "target_interactions": pd.read_csv(TABLE_DIR / "phase1_target_interactions_v1.csv"),
        },
        TABLE_DIR / "phase1_review_grade_tables_v1.xlsx",
    )

    summary = {
        "input_path": str(INPUT_PATH),
        "dataset_rows": int(len(df)),
        "models": [spec.name for spec in MODEL_SPECS],
        "cv_schemes": list(CV_SCHEMES.keys()),
        "best_model_leave_one_pfas_out": best_model_name,
        "best_tree_model_leave_one_pfas_out": best_tree_model_name,
        "xgboost_leave_one_pfas_out_si_summary": xgb_lopo_si_summary.to_dict(orient="records"),
        "shap_summary": shap_summary,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

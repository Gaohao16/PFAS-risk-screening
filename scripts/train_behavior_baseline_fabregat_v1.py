from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR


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


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    base = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    base[NUMERIC_FEATURES] = base[NUMERIC_FEATURES].fillna(0.0)
    return pd.get_dummies(base, columns=CATEGORICAL_FEATURES, dummy_na=False, dtype=float)


def fit_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, str]:
    import xgboost as xgb

    X_train = build_feature_frame(train_df)
    y_train = train_df[TARGET].astype(float)
    X_test = build_feature_frame(test_df)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0.0)

    params = {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "reg:squarederror",
        "random_state": 42,
        "tree_method": "hist",
        "device": "cuda",
    }
    model = xgb.XGBRegressor(**params)
    device = "cuda"
    try:
        model.fit(X_train, y_train)
    except xgb.core.XGBoostError:
        params["device"] = "cpu"
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train)
        device = "cpu"
    return model.predict(X_test), device


def evaluate_group_cv(df: pd.DataFrame, group_col: str) -> dict[str, object]:
    fold_rows: list[dict[str, object]] = []
    devices: set[str] = set()
    pred_frames: list[pd.DataFrame] = []
    for group_value in sorted(df[group_col].unique()):
        train_df = df[df[group_col] != group_value].copy()
        test_df = df[df[group_col] == group_value].copy()
        pred, device = fit_predict(train_df, test_df)
        devices.add(device)
        fold_rows.append(
            {
                "holdout": group_value,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "rmse": rmse(test_df[TARGET].to_numpy(), pred),
                "mae": mae(test_df[TARGET].to_numpy(), pred),
                "r2": r2(test_df[TARGET].to_numpy(), pred),
            }
        )
        frame = test_df[["pfas_name", "soil_id", TARGET]].copy()
        frame["pred_logKd"] = pred
        frame["holdout_type"] = group_col
        frame["holdout_value"] = group_value
        pred_frames.append(frame)

    all_pred = pd.concat(pred_frames, ignore_index=True)
    metrics = {
        "fold_count": int(len(fold_rows)),
        "mean_rmse": float(np.mean([row["rmse"] for row in fold_rows])),
        "mean_mae": float(np.mean([row["mae"] for row in fold_rows])),
        "mean_r2": float(np.mean([row["r2"] for row in fold_rows])),
        "global_rmse": rmse(all_pred[TARGET].to_numpy(), all_pred["pred_logKd"].to_numpy()),
        "global_mae": mae(all_pred[TARGET].to_numpy(), all_pred["pred_logKd"].to_numpy()),
        "global_r2": r2(all_pred[TARGET].to_numpy(), all_pred["pred_logKd"].to_numpy()),
        "devices_used": sorted(devices),
        "folds": fold_rows,
    }
    return metrics, all_pred


def main() -> None:
    df = pd.read_csv(MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1.csv")
    result_dir = MODEL_RESULTS_DIR / "behavior_baseline_fabregat_v1"
    result_dir.mkdir(parents=True, exist_ok=True)

    by_pfas, pred_pfas = evaluate_group_cv(df, "pfas_name")
    by_soil, pred_soil = evaluate_group_cv(df, "soil_id")

    metrics = {
        "dataset_rows": int(len(df)),
        "pfas_count": int(df["pfas_name"].nunique()),
        "soil_count": int(df["soil_id"].nunique()),
        "features_numeric": NUMERIC_FEATURES,
        "features_categorical": CATEGORICAL_FEATURES,
        "leave_one_pfas_out": by_pfas,
        "leave_one_soil_out": by_soil,
    }

    (result_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pred_pfas.to_csv(result_dir / "predictions_leave_one_pfas_out.csv", index=False, encoding="utf-8-sig")
    pred_soil.to_csv(result_dir / "predictions_leave_one_soil_out.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

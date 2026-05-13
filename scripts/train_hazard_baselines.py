from __future__ import annotations

import json

import numpy as np
import pandas as pd

from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR


NUMERIC_FEATURES = [
    "averageMass",
    "atom_F_smiles",
    "atom_O_smiles",
    "atom_S_smiles",
    "atom_N_smiles",
    "branch_parentheses",
    "double_bond_count",
    "ring_digit_count",
    "carbon_formula_fallback",
    "fluorine_formula_fallback",
    "oxygen_formula_fallback",
    "sulfur_formula_fallback",
    "smiles_length",
]
CATEGORICAL_FEATURES = ["family_label"]
TARGET = "hazard_proxy_primary"
GROUP_COL = "family_label"


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


def load_table() -> pd.DataFrame:
    df = pd.read_csv(MODEL_DATA_DIR / "pfas_hazard_model_ready_v1.csv")
    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    base = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    base[NUMERIC_FEATURES] = base[NUMERIC_FEATURES].fillna(0.0)
    return pd.get_dummies(base, columns=CATEGORICAL_FEATURES, dummy_na=False, dtype=float)


def train_xgboost(df: pd.DataFrame) -> dict:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("xgboost is not installed in the active environment.") from exc

    families = sorted(df[GROUP_COL].fillna("unknown").unique())
    holdout_family = families[-1]
    train_df = df[df[GROUP_COL] != holdout_family].copy()
    test_df = df[df[GROUP_COL] == holdout_family].copy()
    if len(test_df) < 10:
        shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        split_idx = int(len(shuffled) * 0.8)
        train_df = shuffled.iloc[:split_idx].copy()
        test_df = shuffled.iloc[split_idx:].copy()
        holdout_family = "random_20pct_fallback"

    X_train = build_feature_frame(train_df)
    y_train = train_df[TARGET].astype(float)
    X_test = build_feature_frame(test_df)
    X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0.0)
    y_test = test_df[TARGET].astype(float)

    params = {
        "n_estimators": 400,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "objective": "reg:squarederror",
        "random_state": 42,
        "tree_method": "hist",
        "device": "cuda",
    }
    model = xgb.XGBRegressor(**params)
    try:
        model.fit(X_train, y_train)
    except xgb.core.XGBoostError:
        params["device"] = "cpu"
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train)
    pred = model.predict(X_test)

    result_dir = MODEL_RESULTS_DIR / "hazard_baseline_v1"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": X_train.columns, "importance": model.feature_importances_}).sort_values(
        "importance", ascending=False
    ).to_csv(result_dir / "xgb_feature_importance.csv", index=False, encoding="utf-8-sig")

    return {
        "model": "XGBRegressor_structure_only",
        "holdout_family": holdout_family,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "rmse": rmse(y_test.to_numpy(), pred),
        "mae": mae(y_test.to_numpy(), pred),
        "r2": r2(y_test.to_numpy(), pred),
        "device": params.get("device", "cpu"),
        "feature_count": int(X_train.shape[1]),
    }


def main() -> None:
    metrics = train_xgboost(load_table())
    result_dir = MODEL_RESULTS_DIR / "hazard_baseline_v1"
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

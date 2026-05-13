from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from project_paths import MODEL_DATA_DIR, PROCESSED_DIR


PHYSCHEM_INPUT = PROCESSED_DIR / "pfas_comptox_physchem_summary_wide_v1.csv"
SORPTION_INPUT = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv"

OUTPUT_CSV = PROCESSED_DIR / "pfas_exposure_potential_score_v2.csv"
OUTPUT_XLSX = PROCESSED_DIR / "pfas_exposure_potential_score_v2.xlsx"
SUMMARY_JSON = PROCESSED_DIR / "pfas_exposure_potential_score_v2_summary.json"

RAW_COMPONENTS = {
    "log_kow": "log_kow_value",
    "water_solubility": "water_solubility_value",
    "vapor_pressure": "vapor_pressure_value",
    "henrys_law_constant": "henrys_law_constant_value",
}

QUALITY_COLUMNS = {
    "log_kow": "log_kow_quality_tier",
    "water_solubility": "water_solubility_quality_tier",
    "vapor_pressure": "vapor_pressure_quality_tier",
    "henrys_law_constant": "henrys_law_constant_quality_tier",
}


def min_max_scale(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    min_val = valid.min()
    max_val = valid.max()
    if np.isclose(min_val, max_val):
        return pd.Series(0.5, index=series.index, dtype=float)
    return (series - min_val) / (max_val - min_val)


def log_transform_positive(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    numeric = numeric.where(numeric > 0)
    return np.log10(numeric)


def compute_partial_sorption_proxy(sorption_df: pd.DataFrame) -> pd.DataFrame:
    df = sorption_df.copy()
    df["pfas_name_norm"] = df["pfas_name"].astype(str).str.upper().str.strip()
    endpoint_norm = df["endpoint_name"].astype(str).str.lower().str.strip()

    log_like = df.loc[endpoint_norm.isin(["logkd", "log k_d", "logkoc", "log k_oc"])].copy()
    log_like["sorption_log10_value"] = pd.to_numeric(log_like["value_single"], errors="coerce").fillna(
        pd.to_numeric(log_like["value_midpoint"], errors="coerce")
    )

    linear_like = df.loc[endpoint_norm.isin(["kd", "k_d", "koc", "k_oc"])].copy()
    linear_like["linear_value"] = pd.to_numeric(linear_like["value_single"], errors="coerce").fillna(
        pd.to_numeric(linear_like["value_midpoint"], errors="coerce")
    )
    linear_like["sorption_log10_value"] = linear_like["linear_value"].where(linear_like["linear_value"] > 0).map(np.log10)

    merged = pd.concat([log_like, linear_like], ignore_index=True, sort=False)
    merged["sorption_log10_value"] = pd.to_numeric(merged["sorption_log10_value"], errors="coerce")
    merged = merged.dropna(subset=["sorption_log10_value"])

    return (
        merged.groupby("pfas_name_norm")
        .agg(
            sorption_log10_proxy=("sorption_log10_value", "median"),
            sorption_record_count=("sorption_log10_value", "count"),
            sorption_source_study_count=("pmid", "nunique"),
        )
        .reset_index()
    )


def quality_flag(row: pd.Series, score_cols: list[str], quality_cols: list[str]) -> str:
    coverage = int(row[score_cols].notna().sum())
    qualities = [row[col] for col in quality_cols if pd.notna(row[col])]
    if coverage == 4 and qualities and all(q in {"A", "B"} for q in qualities):
        return "high_confidence"
    if coverage >= 2:
        return "medium_confidence"
    if coverage == 1:
        return "low_confidence"
    return "no_score"


def average_available(values: list[float]) -> float:
    vals = [v for v in values if pd.notna(v)]
    if not vals:
        return np.nan
    return float(np.mean(vals))


def main() -> None:
    physchem_df = pd.read_csv(PHYSCHEM_INPUT)
    sorption_df = pd.read_csv(SORPTION_INPUT)
    sorption_proxy_df = compute_partial_sorption_proxy(sorption_df)

    df = physchem_df.copy()
    df["name_norm"] = df["common_abbreviation"].fillna(df["preferredName"]).astype(str).str.upper().str.strip()
    df = df.merge(sorption_proxy_df, left_on="name_norm", right_on="pfas_name_norm", how="left")

    transformed_cols: dict[str, str] = {}
    score_cols: dict[str, str] = {}
    for alias, raw_col in RAW_COMPONENTS.items():
        transformed = f"{alias}_transformed"
        score = f"{alias}_score"
        if alias == "log_kow":
            df[transformed] = pd.to_numeric(df[raw_col], errors="coerce")
        else:
            df[transformed] = log_transform_positive(df[raw_col])
        df[score] = min_max_scale(df[transformed])
        transformed_cols[alias] = transformed
        score_cols[alias] = score

    df["sorption_log10_proxy_transformed"] = pd.to_numeric(df["sorption_log10_proxy"], errors="coerce")
    df["sorption_partial_score"] = min_max_scale(df["sorption_log10_proxy_transformed"])

    physchem_score_list = [score_cols[key] for key in RAW_COMPONENTS]
    quality_list = [QUALITY_COLUMNS[key] for key in RAW_COMPONENTS]
    df["physchem_component_count"] = df[physchem_score_list].notna().sum(axis=1)
    df["any_tier_c_flag"] = df[quality_list].eq("C").any(axis=1)
    df["quality_flag"] = df.apply(lambda row: quality_flag(row, physchem_score_list, quality_list), axis=1)

    df["exposure_potential_score"] = df[physchem_score_list].mean(axis=1, skipna=True)

    pca_matrix = df[physchem_score_list].copy()
    pca_matrix = pca_matrix.fillna(pca_matrix.median())
    pca = PCA(n_components=1, random_state=42)
    pca.fit(pca_matrix)
    raw_weights = np.abs(pca.components_[0])
    pca_weights = raw_weights / raw_weights.sum()
    df["exposure_potential_score_pca_weight"] = (
        df[physchem_score_list].fillna(0.0).to_numpy() @ pca_weights
    )

    def score_no_c(row: pd.Series) -> float:
        values = []
        for alias, score_col in score_cols.items():
            tier = row[QUALITY_COLUMNS[alias]]
            if tier == "C":
                continue
            values.append(row[score_col])
        return average_available(values)

    df["exposure_potential_score_no_tier_c"] = df.apply(score_no_c, axis=1)
    df["exposure_potential_score_with_sorption_partial"] = df.apply(
        lambda row: average_available([row["exposure_potential_score"], row["sorption_partial_score"]]),
        axis=1,
    )

    output_columns = [
        "dtxsid",
        "preferredName",
        "casrn",
        "common_abbreviation",
        "structural_class",
        "log_kow_value",
        "water_solubility_value",
        "vapor_pressure_value",
        "henrys_law_constant_value",
        "log_kow_quality_tier",
        "water_solubility_quality_tier",
        "vapor_pressure_quality_tier",
        "henrys_law_constant_quality_tier",
        "log_kow_score",
        "water_solubility_score",
        "vapor_pressure_score",
        "henrys_law_constant_score",
        "physchem_component_count",
        "any_tier_c_flag",
        "quality_flag",
        "exposure_potential_score",
        "exposure_potential_score_pca_weight",
        "exposure_potential_score_no_tier_c",
        "sorption_log10_proxy",
        "sorption_record_count",
        "sorption_source_study_count",
        "sorption_partial_score",
        "exposure_potential_score_with_sorption_partial",
    ]
    out = df[output_columns].copy().sort_values("dtxsid").reset_index(drop=True)

    out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        out.to_excel(writer, sheet_name="ExposureScoreV2", index=False)

    summary = {
        "row_count": int(len(out)),
        "with_primary_score": int(out["exposure_potential_score"].notna().sum()),
        "with_pca_score": int(out["exposure_potential_score_pca_weight"].notna().sum()),
        "with_no_tier_c_score": int(out["exposure_potential_score_no_tier_c"].notna().sum()),
        "with_partial_sorption_score": int(out["exposure_potential_score_with_sorption_partial"].notna().sum()),
        "quality_flag_counts": out["quality_flag"].value_counts(dropna=False).to_dict(),
        "tier_c_rows": int(out["any_tier_c_flag"].sum()),
        "pca_weights": {alias: float(weight) for alias, weight in zip(RAW_COMPONENTS, pca_weights)},
        "note": "Primary score is an equal-weight mean of min-max scaled physicochemical endpoints with directions aligned so higher values indicate higher exposure potential. Sorption is retained as a partial auxiliary layer for mapped compounds only.",
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

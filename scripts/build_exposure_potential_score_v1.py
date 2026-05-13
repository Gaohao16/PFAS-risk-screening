from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from project_paths import MODEL_DATA_DIR, PROCESSED_DIR


DESCRIPTOR_INPUT = PROCESSED_DIR / "pfas_descriptor_master_v2.csv"
PHYSCHEM_INPUT = PROCESSED_DIR / "pfas_comptox_physchem_summary_wide_v1.csv"
SORPTION_INPUT = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv"

OUTPUT_CSV = PROCESSED_DIR / "pfas_exposure_potential_score_v1.csv"
OUTPUT_XLSX = PROCESSED_DIR / "pfas_exposure_potential_score_v1.xlsx"
SUMMARY_JSON = PROCESSED_DIR / "pfas_exposure_potential_score_v1_summary.json"

COMPONENT_COLUMNS = {
    "log_kow_value": {"direction": "high", "alias": "log_kow"},
    "water_solubility_value": {"direction": "low", "alias": "water_solubility"},
    "vapor_pressure_value": {"direction": "high", "alias": "vapor_pressure"},
    "henrys_law_constant_value": {"direction": "high", "alias": "henrys_law_constant"},
    "sorption_log10_proxy": {"direction": "high", "alias": "sorption"},
}

EXPERT_WEIGHTS = {
    "log_kow": 0.2,
    "water_solubility": 0.25,
    "vapor_pressure": 0.1,
    "henrys_law_constant": 0.1,
    "sorption": 0.35,
}


def percentile_score(series: pd.Series, direction: str) -> pd.Series:
    score = series.rank(pct=True, method="average")
    if direction == "low":
        score = 1 - score
    return score


def compute_partial_sorption_proxy(sorption_df: pd.DataFrame) -> pd.DataFrame:
    df = sorption_df.copy()
    df["pfas_name_norm"] = df["pfas_name"].astype(str).str.upper().str.strip()
    endpoint_norm = df["endpoint_name"].astype(str).str.lower().str.strip()

    log_like = df.loc[endpoint_norm.isin(["logkd", "log k_d", "logkoc", "log k_oc"])].copy()
    log_like["sorption_log10_value"] = pd.to_numeric(log_like["value_single"], errors="coerce").fillna(
        pd.to_numeric(log_like["value_midpoint"], errors="coerce")
    )

    linear_like = df.loc[endpoint_norm.isin(["kd", "k_d", "koc", "k_oc"])].copy()
    linear_like["raw_linear_value"] = pd.to_numeric(linear_like["value_single"], errors="coerce").fillna(
        pd.to_numeric(linear_like["value_midpoint"], errors="coerce")
    )
    linear_like["sorption_log10_value"] = linear_like["raw_linear_value"].where(linear_like["raw_linear_value"] > 0).map(np.log10)

    merged = pd.concat([log_like, linear_like], ignore_index=True, sort=False)
    merged["sorption_log10_value"] = pd.to_numeric(merged["sorption_log10_value"], errors="coerce")
    merged = merged.dropna(subset=["sorption_log10_value"])

    summary = (
        merged.groupby("pfas_name_norm")
        .agg(
            sorption_log10_proxy=("sorption_log10_value", "median"),
            sorption_record_count=("sorption_log10_value", "count"),
            sorption_source_study_count=("pmid", "nunique"),
        )
        .reset_index()
    )
    return summary


def weighted_mean_from_available(row: pd.Series, score_cols: dict[str, str], weight_map: dict[str, float], quality_filter: dict[str, str] | None = None) -> float:
    weighted_values = []
    weighted_weights = []
    for alias, score_col in score_cols.items():
        value = row.get(score_col)
        if pd.isna(value):
            continue
        if quality_filter is not None:
            quality_col = quality_filter.get(alias)
            if quality_col and row.get(quality_col) == "C":
                continue
        weighted_values.append(float(value) * weight_map[alias])
        weighted_weights.append(weight_map[alias])
    if not weighted_weights:
        return np.nan
    return float(sum(weighted_values) / sum(weighted_weights))


def main() -> None:
    descriptor_df = pd.read_csv(DESCRIPTOR_INPUT)
    physchem_df = pd.read_csv(PHYSCHEM_INPUT)
    sorption_df = pd.read_csv(SORPTION_INPUT)

    sorption_proxy_df = compute_partial_sorption_proxy(sorption_df)
    descriptor_df["name_norm"] = descriptor_df["common_abbreviation"].fillna(descriptor_df["preferredName"]).astype(str).str.upper().str.strip()

    merged = descriptor_df.merge(
        physchem_df,
        on=["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"],
        how="left",
    )
    merged = merged.merge(sorption_proxy_df, left_on="name_norm", right_on="pfas_name_norm", how="left")

    component_score_cols: dict[str, str] = {}
    for column, config in COMPONENT_COLUMNS.items():
        alias = config["alias"]
        score_col = f"{alias}_score"
        merged[score_col] = percentile_score(pd.to_numeric(merged[column], errors="coerce"), config["direction"])
        component_score_cols[alias] = score_col

    quality_cols = {
        "log_kow": "log_kow_quality_tier",
        "water_solubility": "water_solubility_quality_tier",
        "vapor_pressure": "vapor_pressure_quality_tier",
        "henrys_law_constant": "henrys_law_constant_quality_tier",
        "sorption": "",
    }

    score_matrix = merged[[component_score_cols[alias] for alias in ["log_kow", "water_solubility", "vapor_pressure", "henrys_law_constant"]]].copy()
    score_matrix = score_matrix.fillna(score_matrix.median())
    pca = PCA(n_components=1, random_state=42)
    pca.fit(score_matrix)
    pca_weights_raw = np.abs(pca.components_[0])
    pca_aliases = ["log_kow", "water_solubility", "vapor_pressure", "henrys_law_constant"]
    pca_weights = {alias: float(weight / pca_weights_raw.sum()) for alias, weight in zip(pca_aliases, pca_weights_raw)}
    pca_weights["sorption"] = 0.0

    equal_weights = {alias: 1.0 for alias in component_score_cols}

    merged["exposure_component_count"] = merged[[*component_score_cols.values()]].notna().sum(axis=1)
    merged["low_quality_opera_flag"] = (
        merged[["water_solubility_quality_tier", "vapor_pressure_quality_tier", "log_kow_quality_tier", "henrys_law_constant_quality_tier"]]
        .eq("C")
        .any(axis=1)
    )
    merged["sorption_component_available"] = merged["sorption_score"].notna()
    merged["sorption_component_status"] = np.where(
        merged["sorption_component_available"],
        "observed_partial_proxy",
        "missing_global_sorption_model",
    )

    merged["exposure_score_equal_weight"] = merged.apply(
        lambda row: weighted_mean_from_available(row, component_score_cols, equal_weights),
        axis=1,
    )
    merged["exposure_score_expert_weight"] = merged.apply(
        lambda row: weighted_mean_from_available(row, component_score_cols, EXPERT_WEIGHTS),
        axis=1,
    )
    merged["exposure_score_pca_weight"] = merged.apply(
        lambda row: weighted_mean_from_available(row, component_score_cols, pca_weights),
        axis=1,
    )
    merged["exposure_score_equal_weight_noC"] = merged.apply(
        lambda row: weighted_mean_from_available(row, component_score_cols, equal_weights, quality_cols),
        axis=1,
    )
    merged["exposure_score_expert_weight_noC"] = merged.apply(
        lambda row: weighted_mean_from_available(row, component_score_cols, EXPERT_WEIGHTS, quality_cols),
        axis=1,
    )
    merged["exposure_score_pca_weight_noC"] = merged.apply(
        lambda row: weighted_mean_from_available(row, component_score_cols, pca_weights, quality_cols),
        axis=1,
    )

    output_columns = [
        "dtxsid",
        "preferredName",
        "casrn",
        "common_abbreviation",
        "structural_class",
        "cluster_id",
        "cluster_label",
        "log_kow_value",
        "log_kow_quality_tier",
        "water_solubility_value",
        "water_solubility_quality_tier",
        "vapor_pressure_value",
        "vapor_pressure_quality_tier",
        "henrys_law_constant_value",
        "henrys_law_constant_quality_tier",
        "sorption_log10_proxy",
        "sorption_record_count",
        "sorption_source_study_count",
        "sorption_component_status",
        "log_kow_score",
        "water_solubility_score",
        "vapor_pressure_score",
        "henrys_law_constant_score",
        "sorption_score",
        "exposure_component_count",
        "low_quality_opera_flag",
        "exposure_score_equal_weight",
        "exposure_score_expert_weight",
        "exposure_score_pca_weight",
        "exposure_score_equal_weight_noC",
        "exposure_score_expert_weight_noC",
        "exposure_score_pca_weight_noC",
    ]
    output_df = merged[output_columns].copy().sort_values("dtxsid").reset_index(drop=True)

    output_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        output_df.to_excel(writer, sheet_name="ExposurePotential", index=False)
        pd.DataFrame(
            [
                {"scheme": "equal", **equal_weights},
                {"scheme": "expert", **EXPERT_WEIGHTS},
                {"scheme": "pca", **pca_weights},
            ]
        ).to_excel(writer, sheet_name="WeightSchemes", index=False)

    summary = {
        "row_count": int(len(output_df)),
        "with_any_exposure_score": int(output_df["exposure_score_equal_weight"].notna().sum()),
        "with_partial_sorption_proxy": int(output_df["sorption_log10_proxy"].notna().sum()),
        "low_quality_opera_flag_count": int(output_df["low_quality_opera_flag"].sum()),
        "quality_tier_counts": {
            "log_kow": output_df["log_kow_quality_tier"].fillna("missing").value_counts().to_dict(),
            "water_solubility": output_df["water_solubility_quality_tier"].fillna("missing").value_counts().to_dict(),
            "vapor_pressure": output_df["vapor_pressure_quality_tier"].fillna("missing").value_counts().to_dict(),
            "henrys_law_constant": output_df["henrys_law_constant_quality_tier"].fillna("missing").value_counts().to_dict(),
        },
        "pca_weights": pca_weights,
        "note": "This score intentionally treats OPERA-derived physicochemical values as external inputs rather than retrained targets. Sorption is currently a partial observed proxy until a global sorption model is attached.",
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from project_paths import MODEL_DATA_DIR, PROCESSED_DIR


INPUT_CSV = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v2.csv"
OUTPUT_CSV = PROCESSED_DIR / "pfas_toxicity_potential_score_v1.csv"
OUTPUT_XLSX = PROCESSED_DIR / "pfas_toxicity_potential_score_v1.xlsx"
SUMMARY_JSON = PROCESSED_DIR / "pfas_toxicity_potential_score_v1_summary.json"

PATHWAY_ORDER = ["liver", "endocrine", "immune", "neuro"]


def min_max_scale(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    min_val = valid.min()
    max_val = valid.max()
    if np.isclose(min_val, max_val):
        return pd.Series(0.5, index=series.index, dtype=float)
    return (series - min_val) / (max_val - min_val)


def main() -> None:
    df = pd.read_csv(INPUT_CSV)
    df["common_abbreviation"] = df["common_abbreviation"].fillna("")
    df["preferredName"] = df["preferredName"].fillna("")
    df["casrn"] = df["casrn"].fillna("")
    df["structural_class"] = df["structural_class"].fillna("other")
    df["family_hint"] = df["family_hint"].fillna("unassigned")
    pivot = (
        df.pivot_table(
            index=["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class", "family_hint"],
            columns="pathway_group",
            values="pathway_activity_score",
            aggfunc="max",
        )
        .reset_index()
    )
    pivot.columns.name = None

    for pathway in PATHWAY_ORDER:
        if pathway not in pivot.columns:
            pivot[pathway] = np.nan
        pivot[f"{pathway}_score"] = min_max_scale(pd.to_numeric(pivot[pathway], errors="coerce"))

    score_cols = [f"{pathway}_score" for pathway in PATHWAY_ORDER]
    pivot["pathway_coverage"] = pivot[score_cols].notna().sum(axis=1)
    pivot["toxicity_potential_score"] = pivot[score_cols].mean(axis=1, skipna=True)
    pivot["toxicity_confidence_flag"] = np.select(
        [
            pivot["pathway_coverage"] == 4,
            pivot["pathway_coverage"] >= 2,
            pivot["pathway_coverage"] == 1,
        ],
        [
            "high_confidence",
            "medium_confidence",
            "low_confidence",
        ],
        default="no_score",
    )

    output_columns = [
        "dtxsid",
        "preferredName",
        "casrn",
        "common_abbreviation",
        "structural_class",
        "family_hint",
        "liver",
        "endocrine",
        "immune",
        "neuro",
        "liver_score",
        "endocrine_score",
        "immune_score",
        "neuro_score",
        "pathway_coverage",
        "toxicity_confidence_flag",
        "toxicity_potential_score",
    ]
    out = pivot[output_columns].copy().sort_values("dtxsid").reset_index(drop=True)

    out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        out.to_excel(writer, sheet_name="ToxicityScoreV1", index=False)

    summary = {
        "row_count": int(len(out)),
        "with_score": int(out["toxicity_potential_score"].notna().sum()),
        "coverage_distribution": out["pathway_coverage"].value_counts(dropna=False).sort_index().to_dict(),
        "confidence_distribution": out["toxicity_confidence_flag"].value_counts(dropna=False).to_dict(),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import json

import pandas as pd

from project_paths import MODEL_DATA_DIR


def assign_scope(matrix_class: str) -> str:
    if matrix_class in {"soil", "aquifer_sediment", "sediment"}:
        return "core"
    if matrix_class in {"soil_fraction", "sand"}:
        return "expanded"
    if matrix_class in {"soil_organic_matter", "soil_multi"}:
        return "exploratory"
    return "exclude"


def assign_matrix_group(matrix_class: str) -> str:
    mapping = {
        "soil": "soil",
        "aquifer_sediment": "aquifer_sediment",
        "sediment": "sediment",
        "soil_fraction": "soil_fraction",
        "sand": "sand",
        "soil_organic_matter": "soil_organic_matter",
        "soil_multi": "soil_multi",
    }
    return mapping.get(matrix_class, "other")


def main() -> None:
    in_path = MODEL_DATA_DIR / "pfas_behavior_seed_tidy_v3.csv"
    df = pd.read_csv(in_path)

    strict_df = df[
        (df["endpoint_name"] == "Kd")
        & (df["value_kind"] == "single")
        & (df["is_single_compound"] == True)
    ].copy()
    strict_df["model_scope"] = strict_df["matrix_class"].map(assign_scope)
    strict_df["matrix_group"] = strict_df["matrix_class"].map(assign_matrix_group)

    exploratory_df = df[
        (df["is_single_compound"] == True)
        & (df["endpoint_name"].isin(["Kd", "Koc", "logKd", "logKoc"]))
        & (
            df["matrix_class"].isin(
                ["soil", "aquifer_sediment", "sediment", "soil_fraction", "sand", "soil_organic_matter", "soil_multi"]
            )
        )
    ].copy()
    exploratory_df["model_scope"] = exploratory_df["matrix_class"].map(assign_scope)
    exploratory_df["matrix_group"] = exploratory_df["matrix_class"].map(assign_matrix_group)

    strict_csv = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv"
    strict_xlsx = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.xlsx"
    exploratory_csv = MODEL_DATA_DIR / "pfas_behavior_model_candidates_exploratory_v2.csv"
    exploratory_xlsx = MODEL_DATA_DIR / "pfas_behavior_model_candidates_exploratory_v2.xlsx"

    strict_df.to_csv(strict_csv, index=False, encoding="utf-8-sig")
    exploratory_df.to_csv(exploratory_csv, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(strict_xlsx, engine="openpyxl") as writer:
        strict_df.to_excel(writer, sheet_name="BehaviorCandidatesStrict", index=False)
    with pd.ExcelWriter(exploratory_xlsx, engine="openpyxl") as writer:
        exploratory_df.to_excel(writer, sheet_name="BehaviorCandidatesExplor", index=False)

    summary = {
        "strict": {
            "row_count": int(len(strict_df)),
            "paper_count": int(strict_df["pmid"].nunique()),
            "scope_counts": strict_df["model_scope"].value_counts().to_dict(),
            "matrix_group_counts": strict_df["matrix_group"].value_counts().to_dict(),
            "pfas_count": int(strict_df["pfas_name"].nunique()),
        },
        "exploratory": {
            "row_count": int(len(exploratory_df)),
            "paper_count": int(exploratory_df["pmid"].nunique()),
            "endpoint_counts": exploratory_df["endpoint_name"].value_counts().to_dict(),
            "value_kind_counts": exploratory_df["value_kind"].value_counts().to_dict(),
            "pfas_count": int(exploratory_df["pfas_name"].nunique()),
        },
    }
    (MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

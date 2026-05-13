from __future__ import annotations

import json

import pandas as pd

from project_paths import MODEL_DATA_DIR


def main() -> None:
    in_path = MODEL_DATA_DIR / "pfas_behavior_seed_tidy_v1.csv"
    df = pd.read_csv(in_path)

    kd_df = df[
        (df["endpoint_name"] == "Kd")
        & (df["value_kind"] == "single")
        & (df["is_single_compound"] == True)
    ].copy()

    kd_df["model_scope"] = "exclude"
    kd_df.loc[kd_df["matrix_class"].isin(["soil", "aquifer_sediment", "sediment"]), "model_scope"] = "core"
    kd_df.loc[kd_df["matrix_class"].isin(["soil_fraction", "sand"]), "model_scope"] = "expanded"

    kd_df["matrix_group"] = "other"
    kd_df.loc[kd_df["matrix_class"] == "soil", "matrix_group"] = "soil"
    kd_df.loc[kd_df["matrix_class"] == "aquifer_sediment", "matrix_group"] = "aquifer_sediment"
    kd_df.loc[kd_df["matrix_class"] == "sediment", "matrix_group"] = "sediment"
    kd_df.loc[kd_df["matrix_class"] == "soil_fraction", "matrix_group"] = "soil_fraction"
    kd_df.loc[kd_df["matrix_class"] == "sand", "matrix_group"] = "sand"

    out_csv = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v1.csv"
    out_xlsx = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v1.xlsx"
    kd_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        kd_df.to_excel(writer, sheet_name="BehaviorCandidates", index=False)

    summary = {
        "row_count": int(len(kd_df)),
        "paper_count": int(kd_df["pmid"].nunique()),
        "scope_counts": kd_df["model_scope"].value_counts().to_dict(),
        "matrix_group_counts": kd_df["matrix_group"].value_counts().to_dict(),
        "pfas_count": int(kd_df["pfas_name"].nunique()),
    }
    (MODEL_DATA_DIR / "pfas_behavior_model_candidates_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

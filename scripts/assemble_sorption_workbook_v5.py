from __future__ import annotations

import json

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font

from project_paths import MODEL_DATA_DIR, RAW_TABLES_DIR


def style_workbook(path) -> None:
    wb = load_workbook(path)
    body_font = Font(name="Arial", size=10)
    header_font = Font(name="Arial", size=10, bold=True)
    for ws in wb.worksheets:
        if ws.max_row >= 1:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = header_font
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
    wb.save(path)


def main() -> None:
    sheets = {
        "EnvCorePool": pd.read_csv(RAW_TABLES_DIR / "pfas_env_sorption_core_pool_v1.csv"),
        "FetchMeta": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_fetch_metadata_v1.csv"),
        "CandidateSnippets": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_candidate_snippets_v1.csv"),
        "NumericCandidates": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_v1.csv"),
        "HighConfNumeric": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_high_conf_v1.csv"),
        "ExtractTemplate": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_extract_template_v1.csv"),
        "SeedBehaviorRawV4": pd.read_csv(RAW_TABLES_DIR / "pfas_behavior_seed_manual_v4.csv"),
        "SeedBehaviorTidyV3": pd.read_csv(MODEL_DATA_DIR / "pfas_behavior_seed_tidy_v3.csv"),
        "CandidatesStrictV3": pd.read_csv(MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv"),
        "CandidatesExplorV2": pd.read_csv(MODEL_DATA_DIR / "pfas_behavior_model_candidates_exploratory_v2.csv"),
        "FabregatSoilsV1": pd.read_csv(MODEL_DATA_DIR / "fabregat_2021_soil_properties_v1.csv"),
        "FabregatExpV1": pd.read_csv(MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1.csv"),
    }

    out_path = RAW_TABLES_DIR / "pfas_sorption_evidence_book_v5.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    style_workbook(out_path)

    summary = {name: int(len(df)) for name, df in sheets.items()}
    summary["workbook_path"] = str(out_path)
    (RAW_TABLES_DIR / "pfas_sorption_evidence_book_v5_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

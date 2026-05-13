from __future__ import annotations

import json

import pandas as pd

from project_paths import RAW_TABLES_DIR


def main() -> None:
    sheets = {
        "EnvCorePool": pd.read_csv(RAW_TABLES_DIR / "pfas_env_sorption_core_pool_v1.csv"),
        "FetchMeta": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_fetch_metadata_v1.csv"),
        "CandidateSnippets": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_candidate_snippets_v1.csv"),
        "NumericCandidates": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_v1.csv"),
        "HighConfNumeric": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_high_conf_v1.csv"),
        "ExtractTemplate": pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_extract_template_v1.csv"),
    }

    out_path = RAW_TABLES_DIR / "pfas_sorption_evidence_book_v2.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    summary = {name: int(len(df)) for name, df in sheets.items()}
    summary["workbook_path"] = str(out_path)
    (RAW_TABLES_DIR / "pfas_sorption_evidence_book_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

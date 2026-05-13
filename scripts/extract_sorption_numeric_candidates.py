from __future__ import annotations

import json
import re

import pandas as pd

from project_paths import RAW_TABLES_DIR


PATTERNS = [
    (
        "logKd_or_Kd",
        re.compile(r"(?:log\s*kd|kd|distribution coefficient)[^.;:]{0,40}?(-?\d+(?:\.\d+)?)", re.IGNORECASE),
        "",
    ),
    (
        "logKoc_or_Koc",
        re.compile(r"(?:log\s*koc|koc|partition coefficient)[^.;:]{0,40}?(-?\d+(?:\.\d+)?)", re.IGNORECASE),
        "",
    ),
    (
        "pH",
        re.compile(r"\bph\b[^.;:]{0,20}?(\d+(?:\.\d+)?)", re.IGNORECASE),
        "",
    ),
    (
        "TOC_percent",
        re.compile(r"(?:toc|total organic carbon|organic carbon)[^.;:]{0,20}?(\d+(?:\.\d+)?)\s*%", re.IGNORECASE),
        "%",
    ),
    (
        "salinity",
        re.compile(r"salinity[^.;:]{0,20}?(\d+(?:\.\d+)?)", re.IGNORECASE),
        "",
    ),
]


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def main() -> None:
    snippets = pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_candidate_snippets_v1.csv")
    rows: list[dict] = []

    for _, row in snippets.iterrows():
        text = normalize_text(row["snippet_text"])
        for endpoint_hint, pattern, unit in PATTERNS:
            for match in pattern.finditer(text):
                rows.append(
                    {
                        "pmid": row["pmid"],
                        "doi": row["doi"],
                        "title": row["title"],
                        "fetch_source": row["fetch_source"],
                        "snippet_id": row["snippet_id"],
                        "endpoint_hint": endpoint_hint,
                        "candidate_value": match.group(1),
                        "candidate_unit": unit,
                        "snippet_score": row["snippet_score"],
                        "snippet_text": text,
                    }
                )

    numeric_df = pd.DataFrame(rows)
    if not numeric_df.empty:
        numeric_df["candidate_value_num"] = pd.to_numeric(numeric_df["candidate_value"], errors="coerce")
        numeric_df = numeric_df.sort_values(
            ["endpoint_hint", "snippet_score", "pmid"],
            ascending=[True, False, True],
        ).reset_index(drop=True)

    numeric_df.to_csv(
        RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "numeric_candidate_rows": int(len(numeric_df)),
        "papers_with_numeric_candidates": int(numeric_df["pmid"].nunique()) if not numeric_df.empty else 0,
        "papers_with_logKd_like": int(numeric_df.loc[numeric_df["endpoint_hint"] == "logKd_or_Kd", "pmid"].nunique())
        if not numeric_df.empty
        else 0,
        "papers_with_logKoc_like": int(numeric_df.loc[numeric_df["endpoint_hint"] == "logKoc_or_Koc", "pmid"].nunique())
        if not numeric_df.empty
        else 0,
    }
    (RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

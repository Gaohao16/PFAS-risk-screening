from __future__ import annotations

import json
import re

import pandas as pd

from project_paths import RAW_TABLES_DIR


HIGH_CONF_PATTERNS = [
    (
        "Kd_single",
        re.compile(
            r"(?:\blog\s*kd\b|\bkd\b(?:\s+values?)?)\s*(?:=|of|was|were|is|are|:)?\s*(-?\d+(?:\.\d+)?)\s*(?:l/?kg|ml/?g|cm3/g|l kg-1|l/kg)?",
            re.IGNORECASE,
        ),
    ),
    (
        "Kd_range",
        re.compile(
            r"(?:\bkd\b(?:\s+values?)?(?:\s+\w+){0,4}?\s+(?:ranged\s+from|from|between))\s*(-?\d+(?:\.\d+)?)\s*(?:to|and|-|–)\s*(-?\d+(?:\.\d+)?)\s*(?:l/?kg|ml/?g|cm3/g|l kg-1|l/kg)?",
            re.IGNORECASE,
        ),
    ),
    (
        "logKd_range",
        re.compile(
            r"(?:\blog\s*kd\b(?:\s+values?)?(?:\s+\w+){0,4}?\s+(?:ranged\s+from|from|between|of))\s*(-?\d+(?:\.\d+)?)\s*(?:to|and|-|–)\s*(-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "logKd_single",
        re.compile(
            r"(?:\blog\s*kd\b)\s*(?:=|of|was|were|is|are|:)?\s*(-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "logKoc_single",
        re.compile(
            r"(?:\blog\s*koc\b)\s*(?:=|of|was|were|is|are|:)?\s*(-?\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    ),
]

NEGATIVE_CONTEXT = (
    "dataset",
    "data set",
    "entries",
    "entry",
    "studies",
    "study",
    "figure",
    "table",
    "experiment",
    "outliers",
    "points",
    "n =",
    "r2",
    "mae",
    "rmse",
)


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def is_negative_context(text: str) -> bool:
    lower = text.lower()
    return any(term in lower for term in NEGATIVE_CONTEXT)


def main() -> None:
    snippets = pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_candidate_snippets_v1.csv")
    rows: list[dict] = []

    for _, row in snippets.iterrows():
        text = normalize_text(row["snippet_text"])
        if is_negative_context(text):
            continue
        for endpoint_type, pattern in HIGH_CONF_PATTERNS:
            for match in pattern.finditer(text):
                values = [g for g in match.groups() if g is not None]
                if not values:
                    continue
                rows.append(
                    {
                        "pmid": row["pmid"],
                        "doi": row["doi"],
                        "title": row["title"],
                        "fetch_source": row["fetch_source"],
                        "snippet_id": row["snippet_id"],
                        "endpoint_type": endpoint_type,
                        "value_1": values[0],
                        "value_2": values[1] if len(values) > 1 else "",
                        "snippet_score": row["snippet_score"],
                        "snippet_text": text,
                    }
                )

    refined = pd.DataFrame(rows)
    if not refined.empty:
        refined["value_1_num"] = pd.to_numeric(refined["value_1"], errors="coerce")
        refined["value_2_num"] = pd.to_numeric(refined["value_2"], errors="coerce")
        refined = refined.sort_values(
            ["endpoint_type", "snippet_score", "pmid"],
            ascending=[True, False, True],
        ).reset_index(drop=True)

    refined.to_csv(
        RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_high_conf_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "high_conf_rows": int(len(refined)),
        "papers_with_high_conf": int(refined["pmid"].nunique()) if not refined.empty else 0,
        "papers_with_kd_like": int(
            refined.loc[refined["endpoint_type"].str.contains("Kd", na=False), "pmid"].nunique()
        )
        if not refined.empty
        else 0,
        "papers_with_koc_like": int(
            refined.loc[refined["endpoint_type"].str.contains("Koc", na=False), "pmid"].nunique()
        )
        if not refined.empty
        else 0,
    }
    (RAW_TABLES_DIR / "pfas_sorption_numeric_candidates_high_conf_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

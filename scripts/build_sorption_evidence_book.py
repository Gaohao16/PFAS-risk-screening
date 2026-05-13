from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
import trafilatura

from project_paths import RAW_LIT_DIR, RAW_TABLES_DIR


HEADERS = {"User-Agent": "Codex PFAS EST project/1.0"}
PMC_IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
PFAS_TERMS = (
    "pfas",
    "perfluoro",
    "polyfluoro",
    "pfos",
    "pfoa",
    "genx",
    "pfhx",
    "pfna",
    "fts",
)
TARGET_TERMS = (
    "sorption",
    "adsorption",
    "desorption",
    "transport",
    "retention",
    "mobility",
    "distribution coefficient",
    "partition coefficient",
    "koc",
    "kd",
    "log kd",
    "logkoc",
    "column",
    "batch",
    "soil",
    "sediment",
    "sludge",
    "organic carbon",
    "salinity",
    "ph",
)
NUMERIC_PATTERN = re.compile(
    r"\b(?:\d+(?:\.\d+)?(?:e[+-]?\d+)?|log\s*k[doc]|koc|kd|r2|mae|rmse|%|mg/kg|ng/g|ug/l|g/kg)\b",
    re.IGNORECASE,
)


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
    return cleaned[:120].strip("_") or "paper"


def find_pmcid(pmid: str) -> str:
    try:
        response = requests.get(
            PMC_IDCONV,
            params={"ids": pmid, "format": "json"},
            headers=HEADERS,
            timeout=30,
        )
        response.raise_for_status()
        records = response.json().get("records", [])
        if records:
            return records[0].get("pmcid", "") or ""
    except Exception:
        return ""
    return ""


def resolve_doi_url(doi: str) -> str:
    if not doi:
        return ""
    try:
        response = requests.get(
            f"https://doi.org/{doi}",
            headers={**HEADERS, "Accept": "text/html"},
            timeout=45,
            allow_redirects=True,
        )
        if response.ok:
            return response.url
    except Exception:
        return ""
    return ""


def fetch_text_from_url(url: str) -> str:
    if not url:
        return ""
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return ""
        return trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        ) or ""
    except Exception:
        return ""


def split_passages(text: str) -> list[str]:
    rough = re.split(r"\n{2,}|(?<=[.!?])\s+(?=[A-Z])", text)
    cleaned = [normalize_text(x) for x in rough]
    return [x for x in cleaned if len(x) >= 40]


def score_passage(text: str) -> tuple[int, int, int]:
    lower = text.lower()
    target_hits = sum(1 for term in TARGET_TERMS if term in lower)
    pfas_hits = sum(1 for term in PFAS_TERMS if term in lower)
    numeric_hits = len(NUMERIC_PATTERN.findall(lower))
    return target_hits, pfas_hits, numeric_hits


def select_candidate_snippets(text: str, limit: int = 12) -> list[dict]:
    rows: list[dict] = []
    for passage in split_passages(text):
        target_hits, pfas_hits, numeric_hits = score_passage(passage)
        score = target_hits * 3 + pfas_hits * 2 + numeric_hits * 2
        if target_hits == 0:
            continue
        rows.append(
            {
                "snippet_text": passage,
                "target_hits": target_hits,
                "pfas_hits": pfas_hits,
                "numeric_hits": numeric_hits,
                "snippet_score": score,
                "has_numeric": numeric_hits > 0,
            }
        )
    rows.sort(key=lambda x: (x["snippet_score"], x["numeric_hits"], len(x["snippet_text"])), reverse=True)
    return rows[:limit]


def infer_fetch_priority(row: pd.Series) -> list[tuple[str, str]]:
    urls: list[tuple[str, str]] = []
    pmcid = find_pmcid(str(row["pmid"]))
    if pmcid:
        urls.append(("pmc_html", f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"))
    doi_url = resolve_doi_url(normalize_text(row.get("doi")))
    if doi_url:
        urls.append(("doi_landing", doi_url))
    return urls


def main() -> None:
    source_df = pd.read_csv(RAW_TABLES_DIR / "pfas_env_sorption_core_pool_v1.csv")
    fetch_dir = RAW_LIT_DIR / "sorption_fetch_v1"
    fetch_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows: list[dict] = []
    snippet_rows: list[dict] = []

    for idx, row in source_df.iterrows():
        pmid = str(row["pmid"])
        doi = normalize_text(row.get("doi"))
        title = normalize_text(row.get("title"))
        abstract = normalize_text(row.get("abstract"))
        slug = safe_slug(f"{pmid}_{title[:60]}")

        best_text = abstract
        best_source = "abstract_only"
        best_url = ""
        pmcid = ""

        for source_type, url in infer_fetch_priority(row):
            if source_type == "pmc_html":
                pmcid = url.rstrip("/").split("/")[-1]
            text = fetch_text_from_url(url)
            if len(text) > len(best_text) + 200:
                best_text = text
                best_source = source_type
                best_url = url
            time.sleep(0.25)

        text_path = fetch_dir / f"{slug}.txt"
        text_path.write_text(best_text, encoding="utf-8")

        snippets = select_candidate_snippets(best_text or abstract)
        for snip_id, snippet in enumerate(snippets, start=1):
            snippet_rows.append(
                {
                    "pmid": pmid,
                    "doi": doi,
                    "pmcid": pmcid,
                    "title": title,
                    "fetch_source": best_source,
                    "fetch_url": best_url,
                    "snippet_id": snip_id,
                    **snippet,
                }
            )

        metadata_rows.append(
            {
                "pmid": pmid,
                "doi": doi,
                "pmcid": pmcid,
                "title": title,
                "journal": normalize_text(row.get("journal")),
                "year": row.get("year"),
                "fetch_source": best_source,
                "fetch_url": best_url,
                "text_length": len(best_text),
                "snippet_count": len(snippets),
                "text_file": str(text_path),
            }
        )

        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(source_df)}")

    metadata_df = pd.DataFrame(metadata_rows)
    snippets_df = pd.DataFrame(snippet_rows)
    template_df = pd.read_csv(RAW_TABLES_DIR / "pfas_sorption_extract_template_v1.csv")

    metadata_df.to_csv(
        RAW_TABLES_DIR / "pfas_sorption_fetch_metadata_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    snippets_df.to_csv(
        RAW_TABLES_DIR / "pfas_sorption_candidate_snippets_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    workbook_path = RAW_TABLES_DIR / "pfas_sorption_evidence_book_v1.xlsx"
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        source_df.to_excel(writer, sheet_name="EnvCorePool", index=False)
        metadata_df.to_excel(writer, sheet_name="FetchMeta", index=False)
        snippets_df.to_excel(writer, sheet_name="CandidateSnippets", index=False)
        template_df.to_excel(writer, sheet_name="ExtractTemplate", index=False)

    summary = {
        "env_core_pool_rows": int(len(source_df)),
        "fetched_with_extended_text": int(metadata_df["fetch_source"].ne("abstract_only").sum()),
        "abstract_only_rows": int(metadata_df["fetch_source"].eq("abstract_only").sum()),
        "rows_with_candidate_snippets": int(metadata_df["snippet_count"].gt(0).sum()),
        "candidate_snippet_rows": int(len(snippets_df)),
        "workbook_path": str(workbook_path),
    }
    (RAW_TABLES_DIR / "pfas_sorption_evidence_book_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from project_paths import RAW_LIT_DIR


ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
QUERIES = {
    "pfas_behavior": (
        '("PFAS"[Title/Abstract] OR "perfluoroalkyl"[Title/Abstract] OR '
        '"polyfluoroalkyl"[Title/Abstract] OR "per- and polyfluoroalkyl"[Title/Abstract]) AND '
        '("sorption"[Title/Abstract] OR "adsorption"[Title/Abstract] OR "partition*"[Title/Abstract] OR '
        '"mobility"[Title/Abstract] OR "transport"[Title/Abstract] OR "soil"[Title/Abstract] OR '
        '"sediment"[Title/Abstract] OR "sludge"[Title/Abstract] OR "plant uptake"[Title/Abstract] OR '
        '"bioaccumulation"[Title/Abstract] OR "Koc"[Title/Abstract] OR "Kd"[Title/Abstract])'
    ),
    "pfas_hazard": (
        '("PFAS"[Title/Abstract] OR "perfluoroalkyl"[Title/Abstract] OR '
        '"polyfluoroalkyl"[Title/Abstract] OR "per- and polyfluoroalkyl"[Title/Abstract]) AND '
        '("toxicity"[Title/Abstract] OR "bioactivity"[Title/Abstract] OR "toxicology"[Title/Abstract] OR '
        '"ToxCast"[Title/Abstract] OR "hazard"[Title/Abstract] OR "in vitro"[Title/Abstract] OR '
        '"endocrine"[Title/Abstract])'
    ),
}


def normalize(text: str | None) -> str:
    return " ".join((text or "").split())


def search_pmids(query: str, retmax: int = 500) -> list[str]:
    response = requests.get(
        ESEARCH,
        params={"db": "pubmed", "term": query, "retmode": "json", "retmax": retmax, "sort": "relevance"},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["esearchresult"]["idlist"]


def fetch_records(pmids: list[str]) -> list[dict]:
    if not pmids:
        return []
    records: list[dict] = []
    for start in range(0, len(pmids), 100):
        batch = pmids[start : start + 100]
        response = requests.get(
            EFETCH,
            params={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
            timeout=120,
        )
        response.raise_for_status()
        root = ET.fromstring(response.text)
        for article in root.findall(".//PubmedArticle"):
            pmid = normalize(article.findtext(".//PMID"))
            title_node = article.find(".//ArticleTitle")
            title = normalize("".join(title_node.itertext())) if title_node is not None else ""
            abstract = " ".join(
                normalize("".join(node.itertext())) for node in article.findall(".//Abstract/AbstractText")
            ).strip()
            journal = normalize(article.findtext(".//Journal/Title"))
            year = normalize(article.findtext(".//PubDate/Year"))
            doi = ""
            for node in article.findall(".//ArticleId"):
                if node.attrib.get("IdType") == "doi":
                    doi = normalize(node.text)
                    break
            records.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "journal": journal,
                    "year": year,
                    "doi": doi,
                    "abstract": abstract,
                    "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                }
            )
        time.sleep(0.34)
    return records


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summary: dict[str, int] = {}
    for name, query in QUERIES.items():
        pmids = search_pmids(query, retmax=400)
        records = fetch_records(pmids)
        save_csv(RAW_LIT_DIR / f"{name}_pubmed_candidates.csv", records)
        (RAW_LIT_DIR / f"{name}_query.txt").write_text(query, encoding="utf-8")
        summary[name] = len(records)
        time.sleep(0.34)

    (RAW_LIT_DIR / "pubmed_query_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

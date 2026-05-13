from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

from project_paths import MODEL_RESULTS_DIR, PROCESSED_DIR, PROJECT_DIR


OVERLOOKED_INPUT = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "tables" / "figure4_overlooked_high_risk_v1.csv"
ROBUST_INPUT = MODEL_RESULTS_DIR / "natsustain_figure4_v1" / "tables" / "figure4_robust_high_risk_presence_v1.csv"
MASTER_INPUT = PROCESSED_DIR / "pfas_master_policy_index_v1.csv"
EXPOSURE_INPUT = PROCESSED_DIR / "pfas_exposure_potential_score_v2.csv"
TOXICITY_INPUT = PROCESSED_DIR / "pfas_toxicity_potential_score_v1.csv"

OUTPUT_XLSX = PROCESSED_DIR / "pfas_overlooked_high_risk_evidence_cards_v1.xlsx"
OUTPUT_CSV = PROCESSED_DIR / "pfas_overlooked_high_risk_evidence_cards_v1.csv"
PUBMED_CSV = PROCESSED_DIR / "pfas_overlooked_high_risk_pubmed_hits_v1.csv"
SUMMARY_JSON = PROCESSED_DIR / "pfas_overlooked_high_risk_evidence_cards_v1_summary.json"
SHORTLIST_MD = PROJECT_DIR / "overlooked_high_risk_case_study_shortlist_2026-03-30.md"

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"


def pubmed_search(session: requests.Session, name: str, casrn: str) -> tuple[dict, list[dict]]:
    exact_term = f"\"{name}\"[Title/Abstract]"
    cas_term = f"\"{casrn}\"[All Fields]" if casrn else ""
    base_term = exact_term if not cas_term else f"({exact_term} OR {cas_term})"
    risk_term = (
        f"{base_term} AND "
        "(tox*[Title/Abstract] OR risk*[Title/Abstract] OR exposure[Title/Abstract] OR "
        "environment*[Title/Abstract] OR bioaccumulation[Title/Abstract] OR endocrine[Title/Abstract] OR "
        "immune[Title/Abstract] OR neuro*[Title/Abstract] OR liver[Title/Abstract])"
    )

    def run_search(term: str, retmax: int = 5) -> dict:
        try:
            resp = session.get(
                ESEARCH_URL,
                params={"db": "pubmed", "retmode": "json", "term": term, "retmax": retmax},
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json().get("esearchresult", {})
        except requests.RequestException:
            return {
                "count": 0,
                "ids": [],
                "query": term,
                "query_error": True,
            }
        return {
            "count": int(payload.get("count", 0)),
            "ids": payload.get("idlist", []),
            "query": term,
            "query_error": False,
        }

    general = run_search(base_term)
    if general["count"] == 0 and casrn:
        general = run_search(f"\"{casrn}\"[All Fields]")
    if general["count"] == 0:
        general = run_search(f"\"{name}\"")
    time.sleep(0.34)

    risk = run_search(risk_term)
    if risk["count"] == 0 and casrn:
        risk = run_search(
            f"\"{casrn}\"[All Fields] AND "
            "(tox* OR risk* OR exposure OR environmental OR bioaccumulation OR endocrine OR immune OR neuro* OR liver)"
        )
    selected = risk if risk["count"] > 0 else general

    articles: list[dict] = []
    if selected["ids"]:
        resp = session.get(
            ESUMMARY_URL,
            params={"db": "pubmed", "retmode": "json", "id": ",".join(selected["ids"][:3])},
            timeout=30,
        )
        try:
            resp.raise_for_status()
            result = resp.json()["result"]
            for pmid in selected["ids"][:3]:
                article = result.get(str(pmid), {})
                articles.append(
                    {
                        "pmid": str(pmid),
                        "title": article.get("title", ""),
                        "pubdate": article.get("pubdate", ""),
                        "source": article.get("source", ""),
                        "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    }
                )
            time.sleep(0.34)
        except requests.RequestException:
            articles = []

    meta = {
        "pubmed_general_count": general["count"],
        "pubmed_risk_count": risk["count"],
        "selected_query_type": "risk" if risk["count"] > 0 else "general",
        "selected_query": selected["query"],
        "query_error": bool(general.get("query_error", False) or risk.get("query_error", False)),
    }
    return meta, articles


def pick_exposure_driver(row: pd.Series) -> str:
    component_map = {
        "log_kow_score": "logKow",
        "water_solubility_score": "water_solubility",
        "vapor_pressure_score": "vapor_pressure",
        "henrys_law_constant_score": "henrys_law_constant",
    }
    values = {label: pd.to_numeric(row[col], errors="coerce") for col, label in component_map.items()}
    values = {k: v for k, v in values.items() if pd.notna(v)}
    if not values:
        return "none"
    return max(values, key=values.get)


def pick_toxicity_driver(row: pd.Series) -> str:
    component_map = {
        "liver_score": "liver",
        "endocrine_score": "endocrine",
        "immune_score": "immune",
        "neuro_score": "neuro",
    }
    values = {label: pd.to_numeric(row[col], errors="coerce") for col, label in component_map.items()}
    values = {k: v for k, v in values.items() if pd.notna(v)}
    if not values:
        return "none"
    return max(values, key=values.get)


def main() -> None:
    overlooked_df = pd.read_csv(OVERLOOKED_INPUT)
    robust_df = pd.read_csv(ROBUST_INPUT)
    master_df = pd.read_csv(MASTER_INPUT)
    exposure_df = pd.read_csv(EXPOSURE_INPUT)
    toxicity_df = pd.read_csv(TOXICITY_INPUT)

    merged = (
        overlooked_df.merge(
            robust_df[
                [
                    "dtxsid",
                    "base_median",
                    "no_tier_c_median",
                    "pca_weight_median",
                    "base_q75",
                    "median_scheme_hit_count",
                    "strict_threshold_survivor",
                    "stability_flag",
                ]
            ],
            on="dtxsid",
            how="left",
        )
        .merge(
            master_df[
                [
                    "dtxsid",
                    "chain_length_carbon_count",
                    "has_ether_motif",
                    "has_alcohol_motif",
                    "has_carboxylate_motif",
                    "has_sulfonate_motif",
                    "list_membership",
                    "family_tags",
                ]
            ],
            on="dtxsid",
            how="left",
        )
        .merge(
            exposure_df[
                [
                    "dtxsid",
                    "log_kow_score",
                    "water_solubility_score",
                    "vapor_pressure_score",
                    "henrys_law_constant_score",
                    "log_kow_quality_tier",
                    "water_solubility_quality_tier",
                    "vapor_pressure_quality_tier",
                    "henrys_law_constant_quality_tier",
                ]
            ],
            on="dtxsid",
            how="left",
        )
        .merge(
            toxicity_df[
                [
                    "dtxsid",
                    "liver_score",
                    "endocrine_score",
                    "immune_score",
                    "neuro_score",
                    "pathway_coverage",
                ]
            ],
            on="dtxsid",
            how="left",
        )
    )

    session = requests.Session()
    session.headers.update({"User-Agent": "PFAS-Codex-Research/1.0"})

    pubmed_rows = []
    evidence_rows = []
    for _, row in merged.iterrows():
        meta, articles = pubmed_search(session, row["preferredName"], str(row["casrn"]))
        pubmed_rows.extend(
            [
                {
                    "dtxsid": row["dtxsid"],
                    "preferredName": row["preferredName"],
                    "casrn": row["casrn"],
                    "query_type": meta["selected_query_type"],
                    "pubmed_general_count": meta["pubmed_general_count"],
                    "pubmed_risk_count": meta["pubmed_risk_count"],
                    **article,
                }
                for article in articles
            ]
        )
        evidence_rows.append(
            {
                **row.to_dict(),
                **meta,
                "primary_exposure_driver": pick_exposure_driver(row),
                "primary_toxicity_driver": pick_toxicity_driver(row),
                "top_article_title_1": articles[0]["title"] if len(articles) > 0 else "",
                "top_article_title_2": articles[1]["title"] if len(articles) > 1 else "",
                "top_article_title_3": articles[2]["title"] if len(articles) > 2 else "",
                "top_article_pmid_1": articles[0]["pmid"] if len(articles) > 0 else "",
                "top_article_pmid_2": articles[1]["pmid"] if len(articles) > 1 else "",
                "top_article_pmid_3": articles[2]["pmid"] if len(articles) > 2 else "",
                "literature_signal_class": (
                    "risk_specific_support"
                    if meta["pubmed_risk_count"] > 0
                    else ("name_in_literature_only" if meta["pubmed_general_count"] > 0 else "blind_spot_candidate")
                ),
                "substitute_like_flag": any(
                    token in str(row["preferredName"]).lower()
                    for token in ["acrylate", "fluorotelomer", "ethyl", "diol"]
                ),
            }
        )

    evidence_df = pd.DataFrame(evidence_rows)
    pubmed_df = pd.DataFrame(pubmed_rows)

    evidence_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    pubmed_df.to_csv(PUBMED_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        evidence_df.to_excel(writer, sheet_name="EvidenceCards", index=False)
        pubmed_df.to_excel(writer, sheet_name="PubMedHits", index=False)

    shortlist = []
    supported = evidence_df.loc[evidence_df["literature_signal_class"].eq("risk_specific_support")].sort_values(
        ["pubmed_risk_count", "combined_risk_score"], ascending=[False, False]
    ).head(3)
    name_only = evidence_df.loc[evidence_df["literature_signal_class"].eq("name_in_literature_only")].sort_values(
        ["pubmed_general_count", "combined_risk_score"], ascending=[False, False]
    ).head(3)
    blind = evidence_df.loc[evidence_df["pubmed_risk_count"].eq(0)].sort_values("combined_risk_score", ascending=False).head(2)
    substitute = evidence_df.loc[evidence_df["substitute_like_flag"]].sort_values("combined_risk_score", ascending=False).head(2)
    for label, df in [
        ("Risk-supported high-risk", supported),
        ("Name-in-literature only", name_only),
        ("Blind-spot candidates", blind),
        ("Substitute-like candidates", substitute),
    ]:
        shortlist.append(f"## {label}")
        for _, row in df.drop_duplicates(subset=["dtxsid"]).iterrows():
            shortlist.append(
                f"- `{row['preferredName']}` | DTXSID `{row['dtxsid']}` | CAS `{row['casrn']}` | "
                f"cluster `{row['cluster_label']}` | exposure driver `{row['primary_exposure_driver']}` | "
                f"toxicity driver `{row['primary_toxicity_driver']}` | risk PubMed count `{row['pubmed_risk_count']}` | "
                f"stability `{row.get('stability_flag', '')}`"
            )
    SHORTLIST_MD.write_text("\n".join(["# Overlooked High-Risk Case Study Shortlist", ""] + shortlist), encoding="utf-8")

    summary = {
        "evidence_card_count": int(len(evidence_df)),
        "risk_specific_support_count": int((evidence_df["literature_signal_class"] == "risk_specific_support").sum()),
        "name_in_literature_only_count": int((evidence_df["literature_signal_class"] == "name_in_literature_only").sum()),
        "blind_spot_candidate_count": int((evidence_df["literature_signal_class"] == "blind_spot_candidate").sum()),
        "substitute_like_count": int(evidence_df["substitute_like_flag"].sum()),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

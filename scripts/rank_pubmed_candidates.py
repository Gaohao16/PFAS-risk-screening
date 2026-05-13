from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd

from project_paths import PROJECT_DIR, RAW_LIT_DIR, RAW_TABLES_DIR


@dataclass(frozen=True)
class QueryConfig:
    name: str
    focus_terms: tuple[str, ...]
    endpoint_terms: tuple[str, ...]
    quantitative_terms: tuple[str, ...]
    negative_terms: tuple[str, ...]


CONFIGS = {
    "behavior": QueryConfig(
        name="behavior",
        focus_terms=(
            "sorption",
            "adsorption",
            "desorption",
            "partition",
            "mobility",
            "transport",
            "soil",
            "sediment",
            "sludge",
            "plant uptake",
            "root",
            "rhizosphere",
            "bioaccumulation",
            "bioconcentration",
            "isotherm",
        ),
        endpoint_terms=("kd", "koc", "log kd", "logkoc", "distribution coefficient", "uptake factor"),
        quantitative_terms=("concentration", "measured", "batch", "experiment", "dataset", "coefficient"),
        negative_terms=("review", "perspective", "commentary", "overview"),
    ),
    "hazard": QueryConfig(
        name="hazard",
        focus_terms=(
            "toxicity",
            "bioactivity",
            "hazard",
            "toxcast",
            "cytotoxicity",
            "receptor",
            "endocrine",
            "transcriptomic",
            "metabolomic",
            "omics",
            "assay",
            "potency",
            "benchmark dose",
        ),
        endpoint_terms=("ec50", "ac50", "lc50", "lowest effect", "dose response", "in vitro", "bioassay"),
        quantitative_terms=("concentration", "screening", "panel", "measured", "response", "fold change"),
        negative_terms=("review", "perspective", "commentary", "overview"),
    ),
}


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def count_term_hits(text: str, terms: tuple[str, ...]) -> int:
    return sum(1 for term in terms if term in text)


def contains_numeric_signal(text: str) -> bool:
    return bool(re.search(r"\b(log ?k[docw]?|[ael]c50|r2|rmse|mae|ng/g|mg/kg|ug/l)\b", text))


def classify_priority(score: float) -> str:
    if score >= 10:
        return "A_high_extract_now"
    if score >= 7:
        return "B_screen_first"
    if score >= 4:
        return "C_background_only"
    return "D_low_priority"


def score_frame(df: pd.DataFrame, config: QueryConfig) -> pd.DataFrame:
    out = df.copy()
    for column in ["title", "abstract", "journal", "year", "doi"]:
        if column not in out.columns:
            out[column] = ""
    out["title"] = out["title"].map(normalize_text)
    out["abstract"] = out["abstract"].map(normalize_text)
    out["journal"] = out["journal"].map(normalize_text)
    out["year"] = pd.to_numeric(out["year"], errors="coerce")

    text = (out["title"] + " " + out["abstract"]).str.lower()
    out["title_text"] = out["title"].str.lower()
    out["focus_term_hits"] = text.map(lambda x: count_term_hits(x, config.focus_terms))
    out["endpoint_term_hits"] = text.map(lambda x: count_term_hits(x, config.endpoint_terms))
    out["quant_term_hits"] = text.map(lambda x: count_term_hits(x, config.quantitative_terms))
    out["negative_term_hits"] = text.map(lambda x: count_term_hits(x, config.negative_terms))
    out["numeric_signal"] = text.map(contains_numeric_signal)
    out["is_review_like"] = (
        out["negative_term_hits"].gt(0)
        | out["journal"].str.contains("review", case=False, na=False)
        | out["title_text"].str.contains(r"\breview\b|\bperspective\b|\boverview\b", regex=True, na=False)
    )
    out["recent_bonus"] = out["year"].fillna(0).ge(2021).astype(int)
    out["relevance_score"] = (
        out["focus_term_hits"] * 2
        + out["endpoint_term_hits"] * 3
        + out["quant_term_hits"] * 1.5
        + out["numeric_signal"].astype(int) * 2
        + out["recent_bonus"]
        - out["is_review_like"].astype(int) * 5
    )
    out["priority_bucket"] = out["relevance_score"].map(classify_priority)
    out["screen_note"] = ""
    out.loc[out["is_review_like"], "screen_note"] = "Likely review or overview; keep for citation but not numeric extraction."
    out.loc[out["numeric_signal"] & ~out["is_review_like"], "screen_note"] = (
        "Likely contains extractable quantitative endpoint information."
    )

    sort_cols = ["relevance_score", "numeric_signal", "endpoint_term_hits", "focus_term_hits", "year"]
    return out.sort_values(sort_cols, ascending=[False, False, False, False, False]).reset_index(drop=True)


def build_priority_pool(behavior: pd.DataFrame, hazard: pd.DataFrame) -> pd.DataFrame:
    common_cols = [
        "pmid",
        "title",
        "journal",
        "year",
        "doi",
        "pubmed_url",
        "relevance_score",
        "priority_bucket",
        "numeric_signal",
        "is_review_like",
        "screen_note",
    ]
    left = behavior[common_cols].copy()
    left["stream"] = "behavior"
    right = hazard[common_cols].copy()
    right["stream"] = "hazard"
    merged = pd.concat([left, right], ignore_index=True)
    merged = merged.sort_values(["pmid", "relevance_score"], ascending=[True, False])
    merged = merged.drop_duplicates(subset=["pmid"], keep="first").reset_index(drop=True)
    return merged.sort_values(["priority_bucket", "relevance_score"], ascending=[True, False]).reset_index(drop=True)


def main() -> None:
    behavior = pd.read_csv(RAW_LIT_DIR / "pfas_behavior_pubmed_candidates.csv")
    hazard = pd.read_csv(RAW_LIT_DIR / "pfas_hazard_pubmed_candidates.csv")

    behavior_ranked = score_frame(behavior, CONFIGS["behavior"])
    hazard_ranked = score_frame(hazard, CONFIGS["hazard"])
    priority_pool = build_priority_pool(behavior_ranked, hazard_ranked)

    behavior_ranked.to_csv(RAW_TABLES_DIR / "pfas_behavior_literature_ranked_v1.csv", index=False, encoding="utf-8-sig")
    hazard_ranked.to_csv(RAW_TABLES_DIR / "pfas_hazard_literature_ranked_v1.csv", index=False, encoding="utf-8-sig")
    priority_pool.to_csv(RAW_TABLES_DIR / "pfas_literature_priority_pool_v1.csv", index=False, encoding="utf-8-sig")

    summary = {
        "behavior_total": int(len(behavior_ranked)),
        "hazard_total": int(len(hazard_ranked)),
        "priority_pool_total": int(len(priority_pool)),
        "behavior_extract_now": int((behavior_ranked["priority_bucket"] == "A_high_extract_now").sum()),
        "hazard_extract_now": int((hazard_ranked["priority_bucket"] == "A_high_extract_now").sum()),
        "priority_pool_extract_now": int((priority_pool["priority_bucket"] == "A_high_extract_now").sum()),
        "priority_pool_screen_first": int((priority_pool["priority_bucket"] == "B_screen_first").sum()),
    }
    (RAW_TABLES_DIR / "pfas_literature_priority_pool_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = [
        "# PFAS literature screening status",
        "",
        "## Summary",
        f"- Behavior candidates: {summary['behavior_total']}",
        f"- Hazard candidates: {summary['hazard_total']}",
        f"- Deduplicated priority pool: {summary['priority_pool_total']}",
        f"- Extract-now behavior papers: {summary['behavior_extract_now']}",
        f"- Extract-now hazard papers: {summary['hazard_extract_now']}",
        f"- Extract-now combined pool: {summary['priority_pool_extract_now']}",
        f"- Screen-first combined pool: {summary['priority_pool_screen_first']}",
        "",
        "## Next action",
        "- Start numeric extraction from A_high_extract_now first, then B_screen_first.",
        "- Keep review-like papers for Introduction and Discussion only.",
        "",
    ]
    (PROJECT_DIR / "literature_screening_status.md").write_text("\n".join(report), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

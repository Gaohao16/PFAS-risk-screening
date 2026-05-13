from __future__ import annotations

import json

import pandas as pd

from project_paths import PROJECT_DIR, RAW_TABLES_DIR


STRONG_TERMS = (
    "sorption",
    "adsorption",
    "desorption",
    "partition coefficient",
    "distribution coefficient",
    "log kd",
    "logkoc",
    "koc",
    "kd",
    "batch",
    "column",
    "isotherm",
    "mobility",
    "transport",
)
MATRIX_TERMS = (
    "soil",
    "sediment",
    "sludge",
    "biochar",
    "compost",
    "porewater",
    "clay",
    "organic carbon",
    "toc",
    "salinity",
)
ENVIRONMENTAL_MATRIX_TERMS = (
    "soil",
    "sediment",
    "sludge",
    "aquifer",
    "estuarine",
    "marine",
    "porewater",
    "soil washing",
    "water-saturated soil",
)
ENGINEERED_SORBENT_TERMS = (
    "activated carbon",
    "biochar",
    "hydrochar",
    "sorbent",
    "adsorbent",
    "iron oxide",
    "silica",
    "resin",
)
EXCLUDE_TERMS = (
    "occurrence",
    "distribution",
    "spatiotemporal",
    "risk assessment",
    "human exposure",
    "drinking water",
    "shellfish",
    "review",
    "overview",
    "current state of knowledge",
)

EXTRACTION_COLUMNS = [
    "endpoint_name",
    "endpoint_value",
    "endpoint_unit",
    "endpoint_log_base",
    "matrix_name",
    "matrix_class",
    "pfas_name",
    "pfas_class",
    "study_method",
    "soil_type",
    "ph",
    "toc_percent",
    "organic_matter_percent",
    "clay_percent",
    "sand_percent",
    "silt_percent",
    "temperature_c",
    "ionic_strength_mM",
    "salinity_psu",
    "initial_concentration",
    "equilibrium_concentration",
    "notes",
    "extraction_status",
]


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def hit_count(text: str, terms: tuple[str, ...]) -> int:
    return sum(1 for term in terms if term in text)


def classify_bucket(row: pd.Series) -> str:
    if row["sorption_core_score"] >= 12:
        return "A_extract_numeric_now"
    if row["sorption_core_score"] >= 8:
        return "B_extract_after_A"
    if row["sorption_core_score"] >= 5:
        return "C_supporting_only"
    return "D_background_only"


def classify_domain(row: pd.Series) -> str:
    if row["engineered_hits"] > row["environmental_hits"] and row["engineered_hits"] > 0:
        return "engineered_materials"
    if row["environmental_hits"] > 0:
        return "environmental_matrices"
    return "mixed_or_other"


def infer_matrix_class(text: str) -> str:
    if "soil" in text:
        return "soil"
    if "sediment" in text:
        return "sediment"
    if "sludge" in text or "biosolid" in text:
        return "sludge_or_biosolids"
    if "aquifer" in text:
        return "aquifer_material"
    return "other_or_mixed"


def infer_study_method(text: str) -> str:
    if "column" in text:
        return "column"
    if "batch" in text:
        return "batch"
    if "isotherm" in text:
        return "isotherm"
    if "model" in text or "simulating" in text or "modelling" in text:
        return "model_or_hybrid"
    return "unspecified"


def infer_endpoint_name(text: str) -> str:
    if "koc" in text or "kd" in text or "distribution coefficient" in text or "partition coefficient" in text:
        return "logKd_or_logKoc"
    if "desorption" in text:
        return "sorption_desorption"
    if "transport" in text or "mobility" in text or "retention" in text:
        return "transport_retention"
    return "sorption_capacity_or_related"


def main() -> None:
    df = pd.read_csv(RAW_TABLES_DIR / "pfas_behavior_literature_ranked_v1.csv")
    df["title"] = df["title"].map(normalize_text)
    df["abstract"] = df["abstract"].map(normalize_text)
    df["journal"] = df["journal"].map(normalize_text)
    text = (df["title"] + " " + df["abstract"]).str.lower()
    title_text = df["title"].str.lower()

    df["strong_hits"] = text.map(lambda x: hit_count(x, STRONG_TERMS))
    df["matrix_hits"] = text.map(lambda x: hit_count(x, MATRIX_TERMS))
    df["environmental_hits"] = text.map(lambda x: hit_count(x, ENVIRONMENTAL_MATRIX_TERMS))
    df["engineered_hits"] = text.map(lambda x: hit_count(x, ENGINEERED_SORBENT_TERMS))
    df["exclude_hits"] = text.map(lambda x: hit_count(x, EXCLUDE_TERMS))
    df["title_has_sorption"] = title_text.str.contains(
        r"\bsorption\b|\badsorption\b|\bdesorption\b|\bpartition\b|\btransport\b|\bmobility\b",
        regex=True,
        na=False,
    )
    df["title_has_quant_endpoint"] = title_text.str.contains(
        r"\blog ?k[doc]|\bkoc\b|\bkd\b|\bcolumn\b|\bbatch\b|\bisotherm\b",
        regex=True,
        na=False,
    )
    df["sorption_core_score"] = (
        df["strong_hits"] * 3
        + df["matrix_hits"] * 2
        + df["numeric_signal"].fillna(False).astype(int) * 2
        + df["title_has_sorption"].astype(int) * 3
        + df["title_has_quant_endpoint"].astype(int) * 2
        - df["exclude_hits"] * 2
        - df["is_review_like"].fillna(False).astype(int) * 6
    )
    df["sorption_priority_bucket"] = df.apply(classify_bucket, axis=1)
    df["study_domain"] = df.apply(classify_domain, axis=1)
    df["core_extract_flag"] = df["sorption_priority_bucket"].isin(["A_extract_numeric_now", "B_extract_after_A"])

    core_pool = df.loc[df["core_extract_flag"]].copy()
    core_pool = core_pool.sort_values(
        ["sorption_priority_bucket", "sorption_core_score", "relevance_score", "year"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)

    out_cols = [
        "pmid",
        "title",
        "journal",
        "year",
        "doi",
        "pubmed_url",
        "relevance_score",
        "priority_bucket",
        "strong_hits",
        "matrix_hits",
        "environmental_hits",
        "engineered_hits",
        "exclude_hits",
        "numeric_signal",
        "sorption_core_score",
        "sorption_priority_bucket",
        "study_domain",
        "screen_note",
        "abstract",
    ]
    core_pool[out_cols].to_csv(
        RAW_TABLES_DIR / "pfas_sorption_core_pool_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    template = core_pool[out_cols].copy()
    for col in EXTRACTION_COLUMNS:
        template[col] = ""
    template_text = (template["title"].fillna("") + " " + template["abstract"].fillna("")).str.lower()
    template["endpoint_name"] = template_text.map(infer_endpoint_name)
    template["matrix_class"] = template_text.map(infer_matrix_class)
    template["study_method"] = template_text.map(infer_study_method)
    template["notes"] = "auto_prefilled_from_title_abstract"
    template["extraction_status"] = "todo"
    template.to_csv(
        RAW_TABLES_DIR / "pfas_sorption_extract_template_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    env_core_pool = core_pool.loc[core_pool["study_domain"] == "environmental_matrices"].copy()
    env_core_pool[out_cols].to_csv(
        RAW_TABLES_DIR / "pfas_env_sorption_core_pool_v1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "behavior_ranked_total": int(len(df)),
        "sorption_core_total": int(len(core_pool)),
        "env_sorption_core_total": int(len(env_core_pool)),
        "bucket_A_total": int((core_pool["sorption_priority_bucket"] == "A_extract_numeric_now").sum()),
        "bucket_B_total": int((core_pool["sorption_priority_bucket"] == "B_extract_after_A").sum()),
    }
    (RAW_TABLES_DIR / "pfas_sorption_core_pool_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    top10 = core_pool.head(10)[["pmid", "year", "title", "journal", "sorption_priority_bucket"]]
    lines = [
        "# PFAS sorption core pool v1",
        "",
        "## Summary",
        f"- Behavior ranked total: {summary['behavior_ranked_total']}",
        f"- Sorption core pool total: {summary['sorption_core_total']}",
        f"- Bucket A: {summary['bucket_A_total']}",
        f"- Bucket B: {summary['bucket_B_total']}",
        "",
        "## Top 10 to extract first",
        "",
    ]
    for _, row in top10.iterrows():
        lines.append(
            f"- PMID {row['pmid']} | {int(row['year']) if pd.notna(row['year']) else 'NA'} | {row['title']} | {row['journal']} | {row['sorption_priority_bucket']}"
        )
    (PROJECT_DIR / "sorption_core_pool_status_v1.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

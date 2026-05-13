from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from project_paths import MODEL_DATA_DIR, PROCESSED_DIR, RAW_OFFICIAL_DIR


API_KEY = "546aa80b-f05c-4126-a303-18dd66eabb9d"
API_URL = "https://comptox.epa.gov/dashboard-api/ccdapp1/bioactivity-summary/search/by-dtxsid?id={dtxsid}"

DESCRIPTOR_INPUT = PROCESSED_DIR / "pfas_descriptor_master_v1.csv"
MASTER_INPUT = PROCESSED_DIR / "pfas_master_inventory_v1.csv"
RAW_JSONL = RAW_OFFICIAL_DIR / "toxcast_bioactivity_summary_raw_v1.jsonl"
ASSAY_LONG_CSV = MODEL_DATA_DIR / "pfas_toxcast_assay_pathway_long_v1.csv"
ASSAY_LONG_XLSX = MODEL_DATA_DIR / "pfas_toxcast_assay_pathway_long_v1.xlsx"
PATHWAY_SUMMARY_CSV = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v2.csv"
PATHWAY_SUMMARY_XLSX = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v2.xlsx"
PATHWAY_WIDE_CSV = PROCESSED_DIR / "pfas_toxcast_pathway_scores_wide_v1.csv"
PATHWAY_WIDE_XLSX = PROCESSED_DIR / "pfas_toxcast_pathway_scores_wide_v1.xlsx"
SUMMARY_JSON = PROCESSED_DIR / "pfas_toxcast_pathway_summary_v1.json"

PATHWAY_RULES = {
    "liver": {
        "gene_symbols": {
            "PPARA",
            "PPARD",
            "PPARG",
            "FASN",
            "FAS",
            "FMO3",
            "ACOX1",
            "CYP1A1",
            "CYP3A4",
            "CYP2E1",
            "SREBF1",
            "HNF4A",
            "FABP1",
            "CD36",
            "ACACA",
            "SCD",
            "CPT1A",
            "HMGCR",
        },
        "keywords": [
            "heparg",
            "hepat",
            "liver",
            "steatosis",
            "lipid",
            "fatty acid",
            "ppar",
            "oxidative stress",
            "cyp",
            "cholestasis",
        ],
    },
    "endocrine": {
        "gene_symbols": {
            "ESR1",
            "ESR2",
            "AR",
            "PGR",
            "NR3C1",
            "THRA",
            "THRB",
            "TSHR",
            "CYP19A1",
            "RXRA",
            "RARA",
            "RARB",
        },
        "keywords": [
            "estrogen",
            "androgen",
            "thyroid",
            "hormone",
            "endocr",
            "steroid",
            "retinoid",
            "pregnane",
        ],
    },
    "immune": {
        "gene_symbols": {
            "IL1B",
            "IL6",
            "TNF",
            "FAS",
            "IFNG",
            "NFKB1",
            "RELA",
            "TLR4",
            "CXCL8",
            "ICAM1",
            "CCL2",
            "CD40",
            "TNFRSF1A",
            "TNFRSF10B",
        },
        "keywords": [
            "immune",
            "cytokine",
            "inflamm",
            "nfkb",
            "interferon",
            "tnf",
            "leukocyte",
            "macrophage",
            "t-cell",
            "b-cell",
            "chemokine",
        ],
    },
    "neuro": {
        "gene_symbols": {
            "ACHE",
            "DRD2",
            "GRIN1",
            "GABRA1",
            "HTR2A",
            "SLC6A4",
            "BDNF",
            "GFAP",
            "MBP",
            "SNAP25",
            "NEFL",
            "SYN1",
            "CAMK2A",
            "GAD1",
        },
        "keywords": [
            "neuro",
            "neur",
            "synap",
            "neurite",
            "astrocyte",
            "oligodend",
            "dopamine",
            "gaba",
            "glutamate",
            "cholin",
            "brain",
        ],
    },
}


def fetch_one(dtxsid: str) -> tuple[list[dict[str, object]], dict[str, object], dict[str, object]]:
    session = requests.Session()
    attempts = 0
    while attempts < 3:
        attempts += 1
        try:
            response = session.get(
                API_URL.format(dtxsid=dtxsid),
                headers={"x-api-key": API_KEY, "accept": "application/json"},
                timeout=90,
            )
            response.raise_for_status()
            payload = response.json()
            records = (payload.get("_embedded") or {}).get("Bioactivity") or []
            return records, {"dtxsid": dtxsid, "record_count": len(records)}, {"dtxsid": dtxsid, "status": "ok", "attempts": attempts, "record_count": len(records)}
        except Exception as exc:  # noqa: BLE001
            if attempts >= 3:
                return [], {"dtxsid": dtxsid, "error": str(exc)}, {"dtxsid": dtxsid, "status": "error", "attempts": attempts, "error": str(exc)}
            time.sleep(1.5 * attempts)
    return [], {"dtxsid": dtxsid, "error": "unreachable"}, {"dtxsid": dtxsid, "status": "error", "attempts": attempts, "error": "unreachable"}


def extract_gene_symbols(record: dict[str, object]) -> set[str]:
    symbols: set[str] = set()
    for gene in record.get("geneInfo") or []:
        for key in ["official_symbol", "gene_symbol"]:
            value = str(gene.get(key) or "").strip().upper()
            if value:
                symbols.add(value)
    return symbols


def build_text_blob(record: dict[str, object]) -> str:
    parts = [
        record.get("assayComponentName"),
        record.get("assayComponentDesc"),
        record.get("assayComponentEndpNm"),
        record.get("assayComponentEndpDesc"),
        record.get("assayName"),
        record.get("assayDesc"),
        record.get("intendedTargetFamily"),
        record.get("intendedTargetFamSub"),
        record.get("biologicalProcessTarget"),
        record.get("tissue"),
        record.get("cellShortName"),
        record.get("assayFunctionType"),
    ]
    return " | ".join(str(part or "") for part in parts).lower()


def map_record_to_pathways(record: dict[str, object]) -> list[tuple[str, list[str]]]:
    gene_symbols = extract_gene_symbols(record)
    text_blob = build_text_blob(record)
    mapped: list[tuple[str, list[str]]] = []
    for pathway_group, rules in PATHWAY_RULES.items():
        reasons: list[str] = []
        matched_symbols = sorted(gene_symbols.intersection(rules["gene_symbols"]))
        if matched_symbols:
            reasons.append("gene:" + ",".join(matched_symbols[:6]))
        matched_keywords = [keyword for keyword in rules["keywords"] if keyword in text_blob]
        if matched_keywords:
            reasons.append("keyword:" + ",".join(matched_keywords[:4]))
        if reasons:
            mapped.append((pathway_group, reasons))
    return mapped


def normalize_record(record: dict[str, object], pathway_group: str, reasons: list[str]) -> dict[str, object]:
    gene_symbols = sorted(extract_gene_symbols(record))
    hit_call = int(record.get("hitCall") or 0)
    hit_cont = record.get("hitcallContinuous")
    if hit_cont is None or pd.isna(hit_cont):
        hit_cont = float(hit_call)
    return {
        "dtxsid": record.get("dtxsid"),
        "pathway_group": pathway_group,
        "pathway_reason": "; ".join(reasons),
        "assay_source_name": record.get("assaySourceName"),
        "assay_name": record.get("assayName"),
        "assay_component_name": record.get("assayComponentName"),
        "assay_component_endpoint_name": record.get("assayComponentEndpNm"),
        "assay_function_type": record.get("assayFunctionType"),
        "gene_symbols": "; ".join(gene_symbols),
        "intended_target_family": record.get("intendedTargetFamily"),
        "intended_target_family_sub": record.get("intendedTargetFamSub"),
        "intended_target_type": record.get("intendedTargetType"),
        "biological_process_target": record.get("biologicalProcessTarget"),
        "organism": record.get("organism"),
        "tissue": record.get("tissue"),
        "cell_short_name": record.get("cellShortName"),
        "cell_format": record.get("cellFormat"),
        "sample_id": record.get("sampleId"),
        "normalized_data_type_code": record.get("normalizedDataTypCd"),
        "hit_call": hit_call,
        "hitcall_continuous": float(hit_cont),
        "ac50": record.get("ac50"),
        "logac50": record.get("logac50"),
        "top": record.get("top"),
        "scaled_top": record.get("scaledTop"),
        "bmad": record.get("bmad"),
        "cutoff": record.get("cutoff"),
        "max_med_conc": record.get("maxMedConc"),
        "max_med_val": record.get("maxMedVal"),
        "cytotox_burst": record.get("cytotoxBurst"),
        "aop": record.get("aop"),
        "flag": "; ".join(record.get("flag") or []),
        "source_type": "CompTox ToxCast/Tox21 bioactivity summary",
        "measurement_type": "high_throughput_screening_summary",
        "quality_tier": "B",
        "is_experimental": True,
        "is_estimated": False,
    }


def summarize_pathways(long_df: pd.DataFrame, descriptor_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if long_df.empty:
        empty = descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]].copy()
        return empty.iloc[0:0], empty.copy()

    pathway_rows = []
    for (dtxsid, pathway_group), group in long_df.groupby(["dtxsid", "pathway_group"], dropna=False):
        hit_mask = group["hit_call"].eq(1)
        pathway_rows.append(
            {
                "dtxsid": dtxsid,
                "pathway_group": pathway_group,
                "assay_record_count": int(len(group)),
                "hit_record_count": int(hit_mask.sum()),
                "hit_fraction": float(hit_mask.mean()),
                "max_hitcall_continuous": float(group["hitcall_continuous"].max()),
                "median_hitcall_continuous": float(group["hitcall_continuous"].median()),
                "min_logac50_hit": float(group.loc[hit_mask, "logac50"].min()) if hit_mask.any() else pd.NA,
                "unique_gene_symbol_count": int(
                    len(
                        {
                            symbol
                            for values in group["gene_symbols"].fillna("")
                            for symbol in str(values).split("; ")
                            if symbol
                        }
                    )
                ),
                "dominant_assay_sources": "; ".join(
                    group["assay_source_name"].fillna("").replace("", pd.NA).dropna().value_counts().head(3).index.tolist()
                ),
                "pathway_activity_score": float(hit_mask.mean()),
                "source_type": "CompTox ToxCast/Tox21 bioactivity summary",
                "measurement_type": "pathway_level_screening_summary",
                "quality_tier": "B",
                "is_experimental": True,
                "is_estimated": False,
            }
        )

    summary_df = pd.DataFrame(pathway_rows)
    summary_df = summary_df.merge(
        descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class", "family_hint"]],
        on="dtxsid",
        how="left",
    )
    summary_df["endpoint_domain"] = "toxicity"
    summary_df["endpoint_name"] = summary_df["pathway_group"] + "_pathway_activity"
    summary_df["endpoint_value"] = summary_df["pathway_activity_score"]
    summary_df["endpoint_unit"] = "hit_fraction"
    summary_df["data_available_flag"] = summary_df["assay_record_count"].gt(0)

    wide_df = descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]].copy()
    for pathway_group in PATHWAY_RULES:
        sub = summary_df.loc[summary_df["pathway_group"].eq(pathway_group)].copy()
        if sub.empty:
            continue
        sub = sub[
            [
                "dtxsid",
                "pathway_activity_score",
                "assay_record_count",
                "hit_record_count",
                "max_hitcall_continuous",
                "min_logac50_hit",
            ]
        ].rename(
            columns={
                "pathway_activity_score": f"{pathway_group}_pathway_activity_score",
                "assay_record_count": f"{pathway_group}_assay_record_count",
                "hit_record_count": f"{pathway_group}_hit_record_count",
                "max_hitcall_continuous": f"{pathway_group}_max_hitcall_continuous",
                "min_logac50_hit": f"{pathway_group}_min_logac50_hit",
            }
        )
        wide_df = wide_df.merge(sub, on="dtxsid", how="left")
    return summary_df, wide_df


def main() -> None:
    RAW_OFFICIAL_DIR.mkdir(parents=True, exist_ok=True)
    descriptor_df = pd.read_csv(DESCRIPTOR_INPUT)
    master_df = pd.read_csv(MASTER_INPUT)
    query_df = master_df.loc[(master_df["totalAssays"].fillna(0) > 0) | master_df["has_toxcast_signal"].fillna(False), ["dtxsid"]].drop_duplicates()

    raw_payloads: list[dict[str, object]] = []
    fetch_log: list[dict[str, object]] = []
    long_rows: list[dict[str, object]] = []

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_one, row["dtxsid"]) for _, row in query_df.iterrows()]
        for future in as_completed(futures):
            records, raw_payload, log_row = future.result()
            raw_payloads.append(raw_payload)
            fetch_log.append(log_row)
            for record in records:
                mapped = map_record_to_pathways(record)
                for pathway_group, reasons in mapped:
                    long_rows.append(normalize_record(record, pathway_group, reasons))

    fetch_log_df = pd.DataFrame(fetch_log).sort_values("dtxsid").reset_index(drop=True)
    long_df = pd.DataFrame(long_rows)
    if not long_df.empty:
        long_df = long_df.merge(
            descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class", "family_hint"]],
            on="dtxsid",
            how="left",
        )
        long_df = long_df.sort_values(["pathway_group", "dtxsid", "hit_call", "hitcall_continuous"], ascending=[True, True, False, False])

    summary_df, wide_df = summarize_pathways(long_df, descriptor_df)

    with RAW_JSONL.open("w", encoding="utf-8") as handle:
        for payload in sorted(raw_payloads, key=lambda x: str(x.get("dtxsid", ""))):
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    long_df.to_csv(ASSAY_LONG_CSV, index=False, encoding="utf-8-sig")
    summary_df.to_csv(PATHWAY_SUMMARY_CSV, index=False, encoding="utf-8-sig")
    wide_df.to_csv(PATHWAY_WIDE_CSV, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(ASSAY_LONG_XLSX) as writer:
        long_df.to_excel(writer, sheet_name="AssayPathwayLong", index=False)
        fetch_log_df.to_excel(writer, sheet_name="FetchLog", index=False)

    with pd.ExcelWriter(PATHWAY_SUMMARY_XLSX) as writer:
        summary_df.to_excel(writer, sheet_name="PathwayModelMatrix", index=False)
        fetch_log_df.to_excel(writer, sheet_name="FetchLog", index=False)

    with pd.ExcelWriter(PATHWAY_WIDE_XLSX) as writer:
        wide_df.to_excel(writer, sheet_name="PathwayScoreWide", index=False)

    summary = {
        "query_dtxsid_count": int(len(query_df)),
        "fetch_success": int(fetch_log_df["status"].eq("ok").sum()) if not fetch_log_df.empty else 0,
        "fetch_error": int(fetch_log_df["status"].eq("error").sum()) if not fetch_log_df.empty else 0,
        "mapped_assay_rows": int(len(long_df)),
        "mapped_unique_dtxsid": int(long_df["dtxsid"].nunique()) if not long_df.empty else 0,
        "pathway_summary_rows": int(len(summary_df)),
        "pathway_counts": summary_df["pathway_group"].value_counts().to_dict() if not summary_df.empty else {},
        "pathway_chemical_counts": summary_df.groupby("pathway_group")["dtxsid"].nunique().to_dict() if not summary_df.empty else {},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

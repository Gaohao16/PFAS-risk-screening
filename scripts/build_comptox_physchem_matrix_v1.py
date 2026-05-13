from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from project_paths import MODEL_DATA_DIR, PROCESSED_DIR, RAW_OFFICIAL_DIR


API_KEY = "546aa80b-f05c-4126-a303-18dd66eabb9d"
API_URL = "https://comptox.epa.gov/dashboard-api/ccdapp2/chemical-property/search/by-dtxsid?id={dtxsid}"

DESCRIPTOR_INPUT = PROCESSED_DIR / "pfas_descriptor_master_v1.csv"
RAW_JSONL = RAW_OFFICIAL_DIR / "comptox_physchem_raw_v1.jsonl"
LONG_CSV = PROCESSED_DIR / "pfas_comptox_physchem_long_v1.csv"
LONG_XLSX = PROCESSED_DIR / "pfas_comptox_physchem_long_v1.xlsx"
SUMMARY_LONG_CSV = PROCESSED_DIR / "pfas_comptox_physchem_summary_long_v1.csv"
SUMMARY_WIDE_CSV = PROCESSED_DIR / "pfas_comptox_physchem_summary_wide_v1.csv"
SUMMARY_XLSX = PROCESSED_DIR / "pfas_comptox_physchem_summary_v1.xlsx"
MODEL_MATRIX_CSV = MODEL_DATA_DIR / "pfas_physchem_model_matrix_v1.csv"
MODEL_MATRIX_XLSX = MODEL_DATA_DIR / "pfas_physchem_model_matrix_v1.xlsx"
SUMMARY_JSON = PROCESSED_DIR / "pfas_comptox_physchem_summary_v1.json"

TARGET_PROPERTIES = {
    "Water Solubility": "water_solubility",
    "Vapor Pressure": "vapor_pressure",
    "LogKow: Octanol-Water": "log_kow",
    "Henry's Law": "henrys_law_constant",
}

PREDICTION_SOURCE_RANK = {
    "OPERA 2.6": 1,
    "OPERA 2.5": 1,
    "OPERA 2.7": 1,
    "TEST": 2,
    "Percepta2023.1.2": 3,
}


def choose_preferred_record(group: pd.DataFrame) -> pd.Series:
    experimental = group.loc[group["is_experimental"]].copy()
    if not experimental.empty:
        experimental["abs_value"] = experimental["value"].abs()
        experimental = experimental.sort_values(
            ["quality_rank", "abs_value", "source", "model_name"],
            ascending=[True, True, True, True],
        )
        return experimental.iloc[0]

    predicted = group.loc[group["is_predicted"]].copy()
    predicted["prediction_source_rank"] = predicted["source"].map(PREDICTION_SOURCE_RANK).fillna(99)
    predicted["global_applicability_rank"] = predicted["global_applicability"].fillna(9)
    predicted["abs_value"] = predicted["value"].abs()
    predicted = predicted.sort_values(
        ["prediction_source_rank", "global_applicability_rank", "abs_value", "model_name"],
        ascending=[True, True, True, True],
    )
    return predicted.iloc[0]


def quality_tier_for_row(data_kind: str, global_applicability: object) -> tuple[str, int]:
    if data_kind == "experimental":
        return "A", 1
    if pd.notna(global_applicability) and float(global_applicability) == 1.0:
        return "B", 2
    if pd.notna(global_applicability) and float(global_applicability) == 0.0:
        return "C", 3
    return "C", 4


def fetch_property_payload(dtxsid: str, session: requests.Session) -> dict[str, object]:
    response = session.get(
        API_URL.format(dtxsid=dtxsid),
        headers={"x-api-key": API_KEY, "accept": "application/json"},
        timeout=90,
    )
    response.raise_for_status()
    return response.json()


def extract_rows(payload: dict[str, object]) -> tuple[list[dict[str, object]], dict[str, object]]:
    dtxsid = payload.get("dtxsid")
    dtxcid = payload.get("dtxcid")
    data = payload.get("data") or []
    raw_subset = []
    rows: list[dict[str, object]] = []

    for property_block in data:
        property_name = property_block.get("name")
        if property_name not in TARGET_PROPERTIES:
            continue
        property_key = TARGET_PROPERTIES[property_name]
        property_unit = property_block.get("unit")
        raw_subset.append(
            {
                "name": property_name,
                "unit": property_unit,
                "predicted": property_block.get("predicted"),
                "experimental": property_block.get("experimental"),
            }
        )
        for data_kind in ["experimental", "predicted"]:
            block = property_block.get(data_kind)
            if not block or not block.get("rawData"):
                continue
            for raw_record in block["rawData"]:
                quality_tier, quality_rank = quality_tier_for_row(data_kind, raw_record.get("globalApplicability"))
                rows.append(
                    {
                        "dtxsid": dtxsid,
                        "dtxcid": dtxcid,
                        "property_name": property_name,
                        "property_key": property_key,
                        "value": raw_record.get("value"),
                        "min_value": raw_record.get("minValue"),
                        "max_value": raw_record.get("maxValue"),
                        "unit": property_unit,
                        "data_kind": data_kind,
                        "is_experimental": data_kind == "experimental",
                        "is_predicted": data_kind == "predicted",
                        "source": raw_record.get("source"),
                        "model_name": raw_record.get("modelName"),
                        "model_id": raw_record.get("modelId"),
                        "description": raw_record.get("description"),
                        "global_applicability": raw_record.get("globalApplicability"),
                        "has_opera": raw_record.get("hasOpera"),
                        "has_qmrf_pdf": raw_record.get("hasQmrfPdf"),
                        "details_value": (raw_record.get("details") or {}).get("value"),
                        "details_link": (raw_record.get("details") or {}).get("link"),
                        "qmrf_value": (raw_record.get("qmrf") or {}).get("value"),
                        "qmrf_link": (raw_record.get("qmrf") or {}).get("link"),
                        "source_type": "CompTox Dashboard API",
                        "measurement_type": "experimental" if data_kind == "experimental" else "predicted",
                        "quality_tier": quality_tier,
                        "quality_rank": quality_rank,
                    }
                )

    raw_payload = {
        "dtxsid": dtxsid,
        "dtxcid": dtxcid,
        "property_subset": raw_subset,
    }
    return rows, raw_payload


def fetch_one(record: dict[str, object]) -> tuple[list[dict[str, object]], dict[str, object], dict[str, object]]:
    dtxsid = record["dtxsid"]
    session = requests.Session()
    attempts = 0
    while attempts < 3:
        attempts += 1
        try:
            payload = fetch_property_payload(dtxsid, session)
            rows, raw_payload = extract_rows(payload)
            return rows, raw_payload, {"dtxsid": dtxsid, "status": "ok", "attempts": attempts, "row_count": len(rows)}
        except Exception as exc:  # noqa: BLE001
            if attempts >= 3:
                return [], {"dtxsid": dtxsid, "error": str(exc)}, {"dtxsid": dtxsid, "status": "error", "attempts": attempts, "error": str(exc)}
            time.sleep(1.5 * attempts)
    return [], {"dtxsid": dtxsid, "error": "unreachable"}, {"dtxsid": dtxsid, "status": "error", "attempts": attempts, "error": "unreachable"}


def summarize_physchem(long_df: pd.DataFrame, descriptor_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if long_df.empty:
        empty = descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]].copy()
        return empty.iloc[0:0], empty.copy()

    summary_records = []
    for (dtxsid, property_key), group in long_df.groupby(["dtxsid", "property_key"], dropna=False):
        preferred = choose_preferred_record(group)
        summary_records.append(
            {
                "dtxsid": dtxsid,
                "property_key": property_key,
                "property_name": preferred["property_name"],
                "preferred_value": preferred["value"],
                "preferred_unit": preferred["unit"],
                "preferred_data_kind": preferred["data_kind"],
                "preferred_source": preferred["source"],
                "preferred_model_name": preferred["model_name"],
                "preferred_model_id": preferred["model_id"],
                "preferred_global_applicability": preferred["global_applicability"],
                "preferred_quality_tier": preferred["quality_tier"],
                "has_experimental": bool(group["is_experimental"].any()),
                "has_predicted": bool(group["is_predicted"].any()),
                "experimental_record_count": int(group["is_experimental"].sum()),
                "predicted_record_count": int(group["is_predicted"].sum()),
                "all_sources": "; ".join(sorted({str(x) for x in group["source"].dropna().tolist()})),
            }
        )
    summary_long_df = pd.DataFrame(summary_records)
    summary_long_df = summary_long_df.merge(
        descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]],
        on="dtxsid",
        how="left",
    )

    wide_df = descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]].copy()
    for property_key in TARGET_PROPERTIES.values():
        prop_df = summary_long_df.loc[summary_long_df["property_key"].eq(property_key)].copy()
        if prop_df.empty:
            continue
        rename_map = {
            "preferred_value": f"{property_key}_value",
            "preferred_unit": f"{property_key}_unit",
            "preferred_data_kind": f"{property_key}_data_kind",
            "preferred_source": f"{property_key}_source",
            "preferred_model_name": f"{property_key}_model_name",
            "preferred_global_applicability": f"{property_key}_global_applicability",
            "preferred_quality_tier": f"{property_key}_quality_tier",
            "has_experimental": f"{property_key}_has_experimental",
            "has_predicted": f"{property_key}_has_predicted",
        }
        prop_df = prop_df[["dtxsid", *rename_map.keys()]].rename(columns=rename_map)
        wide_df = wide_df.merge(prop_df, on="dtxsid", how="left")
    return summary_long_df, wide_df


def build_model_matrix(summary_long_df: pd.DataFrame, descriptor_df: pd.DataFrame) -> pd.DataFrame:
    model_df = summary_long_df.merge(
        descriptor_df[
            [
                "dtxsid",
                "family_hint",
                "structural_class",
                "mol_logp",
                "tpsa",
                "chain_length_carbon_count",
                "fluorine_count_atom",
                "oxygen_count_atom",
                "sulfur_count_atom",
                "nitrogen_count_atom",
                "phosphorus_count_atom",
                "f_to_c_ratio",
                "has_carboxylate_motif",
                "has_sulfonate_motif",
                "has_ether_motif",
            ]
        ],
        on=["dtxsid", "structural_class"],
        how="left",
    )
    model_df["endpoint_domain"] = "environmental_exposure"
    model_df["endpoint_group"] = "physicochemical_property"
    model_df["endpoint_name"] = model_df["property_key"]
    model_df["endpoint_value"] = model_df["preferred_value"]
    model_df["endpoint_unit"] = model_df["preferred_unit"]
    model_df["source_type"] = "CompTox Dashboard API"
    model_df["measurement_type"] = model_df["preferred_data_kind"]
    model_df["quality_tier"] = model_df["preferred_quality_tier"]
    model_df["is_experimental"] = model_df["has_experimental"] & model_df["preferred_data_kind"].eq("experimental")
    model_df["is_estimated"] = model_df["preferred_data_kind"].eq("predicted")
    model_df["data_available_flag"] = model_df["endpoint_value"].notna()
    return model_df


def main() -> None:
    RAW_OFFICIAL_DIR.mkdir(parents=True, exist_ok=True)
    descriptor_df = pd.read_csv(DESCRIPTOR_INPUT)
    fetch_records = descriptor_df[["dtxsid", "preferredName", "casrn"]].drop_duplicates().to_dict("records")

    all_rows: list[dict[str, object]] = []
    raw_payloads: list[dict[str, object]] = []
    fetch_log: list[dict[str, object]] = []

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch_one, record) for record in fetch_records]
        for future in as_completed(futures):
            rows, raw_payload, log_row = future.result()
            all_rows.extend(rows)
            raw_payloads.append(raw_payload)
            fetch_log.append(log_row)

    fetch_log_df = pd.DataFrame(fetch_log).sort_values("dtxsid").reset_index(drop=True)
    long_df = pd.DataFrame(all_rows)
    if not long_df.empty:
        long_df = long_df.merge(
            descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]],
            on="dtxsid",
            how="left",
        )
        long_df = long_df.sort_values(["property_key", "dtxsid", "is_experimental", "value"], ascending=[True, True, False, True])

    summary_long_df, summary_wide_df = summarize_physchem(long_df, descriptor_df)
    model_matrix_df = build_model_matrix(summary_long_df, descriptor_df)

    with RAW_JSONL.open("w", encoding="utf-8") as handle:
        for payload in sorted(raw_payloads, key=lambda x: str(x.get("dtxsid", ""))):
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    long_df.to_csv(LONG_CSV, index=False, encoding="utf-8-sig")
    summary_long_df.to_csv(SUMMARY_LONG_CSV, index=False, encoding="utf-8-sig")
    summary_wide_df.to_csv(SUMMARY_WIDE_CSV, index=False, encoding="utf-8-sig")
    model_matrix_df.to_csv(MODEL_MATRIX_CSV, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(LONG_XLSX) as writer:
        long_df.to_excel(writer, sheet_name="CompToxPhyschemLong", index=False)
        fetch_log_df.to_excel(writer, sheet_name="FetchLog", index=False)

    with pd.ExcelWriter(SUMMARY_XLSX) as writer:
        summary_long_df.to_excel(writer, sheet_name="SummaryLong", index=False)
        summary_wide_df.to_excel(writer, sheet_name="SummaryWide", index=False)
        fetch_log_df.to_excel(writer, sheet_name="FetchLog", index=False)

    with pd.ExcelWriter(MODEL_MATRIX_XLSX) as writer:
        model_matrix_df.to_excel(writer, sheet_name="PhyschemModelMatrix", index=False)

    summary = {
        "descriptor_rows": int(len(descriptor_df)),
        "fetch_success": int(fetch_log_df["status"].eq("ok").sum()) if not fetch_log_df.empty else 0,
        "fetch_error": int(fetch_log_df["status"].eq("error").sum()) if not fetch_log_df.empty else 0,
        "long_rows": int(len(long_df)),
        "unique_dtxsid_with_target_properties": int(long_df["dtxsid"].nunique()) if not long_df.empty else 0,
        "property_key_counts": long_df["property_key"].value_counts().to_dict() if not long_df.empty else {},
        "summary_long_rows": int(len(summary_long_df)),
        "summary_wide_rows": int(len(summary_wide_df)),
        "experimental_summary_counts": summary_long_df.groupby("property_key")["has_experimental"].sum().astype(int).to_dict() if not summary_long_df.empty else {},
        "predicted_summary_counts": summary_long_df.groupby("property_key")["has_predicted"].sum().astype(int).to_dict() if not summary_long_df.empty else {},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

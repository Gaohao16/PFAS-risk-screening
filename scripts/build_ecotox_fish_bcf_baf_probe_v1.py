from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from bs4 import BeautifulSoup

from project_paths import MODEL_DATA_DIR, PROCESSED_DIR, RAW_OFFICIAL_DIR


DESCRIPTOR_INPUT = PROCESSED_DIR / "pfas_descriptor_master_v1.csv"
PROBE_CSV = PROCESSED_DIR / "pfas_ecotox_fish_bcf_baf_probe_v1.csv"
PROBE_XLSX = PROCESSED_DIR / "pfas_ecotox_fish_bcf_baf_probe_v1.xlsx"
MODEL_MATRIX_CSV = MODEL_DATA_DIR / "pfas_bcf_baf_model_matrix_v1.csv"
MODEL_MATRIX_XLSX = MODEL_DATA_DIR / "pfas_bcf_baf_model_matrix_v1.xlsx"
RAW_HTML_DIR = RAW_OFFICIAL_DIR / "ecotox_probe_html_v1"
SUMMARY_JSON = PROCESSED_DIR / "pfas_ecotox_fish_bcf_baf_probe_v1_summary.json"
SEARCH_URL = "https://cfpub.epa.gov/ecotox/search.cfm"
QUERY_URL = "https://cfpub.epa.gov/ecotox/data/search_handler.cfm?sub=aquire&type="


def build_base_form(session: requests.Session) -> dict[str, str]:
    session.trust_env = False
    html = session.get(SEARCH_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=90).text
    soup = BeautifulSoup(html, "html.parser")
    form_data: dict[str, str] = {}
    for inp in soup.select("input[name], textarea[name], select[name]"):
        name = inp.get("name")
        if not name:
            continue
        tag = inp.name.lower()
        input_type = (inp.get("type") or "").lower()
        if tag == "textarea":
            form_data[name] = inp.text or inp.get("value", "")
        elif tag == "select":
            selected = inp.select_one("option[selected]") or inp.select_one("option")
            form_data[name] = selected.get("value", "") if selected else ""
        elif input_type in {"checkbox", "radio"}:
            if inp.has_attr("checked"):
                form_data[name] = inp.get("value", "on")
        else:
            form_data[name] = inp.get("value", "")

    for key in list(form_data):
        if key.startswith("cbTaxGroup"):
            form_data.pop(key, None)
        if key.startswith("cbResultsGroup") or key == "cbResultsIRxxGroup":
            form_data.pop(key, None)
    form_data["cbTaxGroupFish"] = "4"
    form_data["cbResultsGroup17a"] = "BCF"
    form_data["cbResultsGroup17c"] = "BAF"
    return form_data


def probe_one(record: dict[str, object]) -> dict[str, object]:
    dtxsid = record["dtxsid"]
    casrn = str(record.get("casrn") or "").strip()
    if not casrn:
        return {
            "dtxsid": dtxsid,
            "preferredName": record.get("preferredName"),
            "casrn": record.get("casrn"),
            "common_abbreviation": record.get("common_abbreviation"),
            "structural_class": record.get("structural_class"),
            "query_status": "missing_casrn",
            "records_total": 0,
            "records_filtered": 0,
            "distinct_refnums": "",
            "query_error": 1,
            "raw_extract_status": "not_available",
        }

    attempts = 0
    while attempts < 3:
        attempts += 1
        session = requests.Session()
        session.trust_env = False
        try:
            form_data = build_base_form(session)
            form_data["txAdvancedChemicalEntries"] = casrn
            form_data["RBCHEMSEARCHTYPE"] = "EXACT"
            response = session.post(
                QUERY_URL,
                data=form_data,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=120,
            )
            response.raise_for_status()
            payload = response.json()
            records_total = int(payload.get("recordsTotal") or 0)
            query_error = int(payload.get("queryError") or 0)
            if records_total > 0:
                RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)
                (RAW_HTML_DIR / f"{dtxsid}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return {
                "dtxsid": dtxsid,
                "preferredName": record.get("preferredName"),
                "casrn": casrn,
                "common_abbreviation": record.get("common_abbreviation"),
                "structural_class": record.get("structural_class"),
                "query_status": "ok" if query_error == 0 else "query_error",
                "records_total": records_total,
                "records_filtered": int(payload.get("recordsFiltered") or 0),
                "distinct_refnums": payload.get("distinctRefNums"),
                "query_error": query_error,
                "raw_extract_status": "count_only_no_row_payload" if records_total > 0 else "no_hits",
            }
        except Exception as exc:  # noqa: BLE001
            if attempts >= 3:
                return {
                    "dtxsid": dtxsid,
                    "preferredName": record.get("preferredName"),
                    "casrn": casrn,
                    "common_abbreviation": record.get("common_abbreviation"),
                    "structural_class": record.get("structural_class"),
                    "query_status": f"error: {exc}",
                    "records_total": 0,
                    "records_filtered": 0,
                    "distinct_refnums": "",
                    "query_error": 1,
                    "raw_extract_status": "not_available",
                }
            time.sleep(1.5 * attempts)
    return {
        "dtxsid": dtxsid,
        "preferredName": record.get("preferredName"),
        "casrn": casrn,
        "common_abbreviation": record.get("common_abbreviation"),
        "structural_class": record.get("structural_class"),
        "query_status": "unreachable",
        "records_total": 0,
        "records_filtered": 0,
        "distinct_refnums": "",
        "query_error": 1,
        "raw_extract_status": "not_available",
    }


def main() -> None:
    descriptor_df = pd.read_csv(DESCRIPTOR_INPUT)
    probe_records = descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "structural_class"]].drop_duplicates().to_dict("records")

    probe_rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(probe_one, record) for record in probe_records]
        for future in as_completed(futures):
            probe_rows.append(future.result())

    probe_df = pd.DataFrame(probe_rows).sort_values(["records_total", "dtxsid"], ascending=[False, True]).reset_index(drop=True)
    model_df = probe_df.loc[probe_df["records_total"].gt(0)].copy()
    if not model_df.empty:
        model_df["endpoint_domain"] = "environmental_exposure"
        model_df["endpoint_group"] = "bioaccumulation"
        model_df["endpoint_name"] = "fish_bcf_baf_ecotox_probe_hitcount"
        model_df["endpoint_value"] = model_df["records_total"]
        model_df["endpoint_unit"] = "record_count"
        model_df["source_type"] = "ECOTOX search handler probe"
        model_df["measurement_type"] = "search_result_count"
        model_df["quality_tier"] = "C"
        model_df["is_experimental"] = False
        model_df["is_estimated"] = True
        model_df["data_available_flag"] = True

    probe_df.to_csv(PROBE_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(PROBE_XLSX) as writer:
        probe_df.to_excel(writer, sheet_name="ProbeResults", index=False)
        probe_df.loc[probe_df["records_total"].gt(0)].to_excel(writer, sheet_name="ProbeHits", index=False)

    model_df.to_csv(MODEL_MATRIX_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(MODEL_MATRIX_XLSX) as writer:
        model_df.to_excel(writer, sheet_name="BCFBAFProbeMatrix", index=False)

    summary = {
        "descriptor_rows": int(len(descriptor_df)),
        "query_ok": int(probe_df["query_status"].eq("ok").sum()),
        "query_error": int(probe_df["query_error"].fillna(0).gt(0).sum()),
        "positive_hit_chemicals": int(probe_df["records_total"].gt(0).sum()),
        "max_records_total": int(probe_df["records_total"].max()) if not probe_df.empty else 0,
        "hit_abbreviations": probe_df.loc[probe_df["records_total"].gt(0), "common_abbreviation"].fillna("").tolist(),
        "note": "Current ECOTOX probe reaches result counts reliably, but row-level export for PFAS BCF/BAF still needs deeper endpoint-specific extraction if positive hits exist.",
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

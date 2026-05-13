from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from project_paths import RAW_OFFICIAL_DIR


EPA_API_KEY = "546aa80b-f05c-4126-a303-18dd66eabb9d"
HEADERS = {"x-api-key": EPA_API_KEY, "User-Agent": "Codex PFAS EST project/1.0"}
CTX_API = "https://comptox.epa.gov/ctx-api"
SELECTED_LISTS = ["EPAPFASINV", "EPAPFAS75S1", "EPAPFAS75S2", "EPAPFASINSOL"]


def chunks(items: list[str], chunk_size: int) -> Iterable[list[str]]:
    for idx in range(0, len(items), chunk_size):
        yield items[idx : idx + chunk_size]


def get_json(url: str) -> object:
    response = requests.get(url, headers=HEADERS, timeout=120)
    response.raise_for_status()
    return response.json()


def post_json(url: str, payload: object) -> object:
    response = requests.post(url, headers=HEADERS, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def fetch_all_chemical_lists() -> list[dict]:
    return get_json(f"{CTX_API}/chemical/list/all")


def fetch_list_details(list_name: str) -> dict:
    return get_json(
        f"{CTX_API}/chemical/list/search/by-name/{list_name}?projection=chemicallistwithdtxsids"
    )


def fetch_chemical_details(dtxsids: list[str]) -> list[dict]:
    return post_json(
        f"{CTX_API}/chemical/detail/search/by-dtxsid/?projection=ccdchemicaldetails",
        dtxsids,
    )


def safe_write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def derive_family_tags(row: pd.Series) -> str:
    text = " ".join(
        str(row.get(col, "") or "")
        for col in ["preferredName", "iupacName", "molFormula", "smiles"]
    ).lower()
    tags: list[str] = []
    if "sulfon" in text:
        tags.append("sulfonate")
    if "carbox" in text:
        tags.append("carboxylate")
    if "ether" in text:
        tags.append("ether")
    if "telomer" in text:
        tags.append("fluorotelomer")
    if "phosph" in text:
        tags.append("phosphonate_or_phosphate")
    return "; ".join(tags)


def main() -> None:
    chemical_lists = fetch_all_chemical_lists()
    safe_write_json(RAW_OFFICIAL_DIR / "epa_all_chemical_lists.json", chemical_lists)

    chem_lists_df = pd.DataFrame(chemical_lists)
    chem_lists_df.to_csv(RAW_OFFICIAL_DIR / "epa_all_chemical_lists.csv", index=False, encoding="utf-8-sig")

    pfas_catalog = chem_lists_df[
        chem_lists_df["listName"].str.contains("PFAS", case=False, na=False)
        | chem_lists_df["label"].str.contains("PFAS", case=False, na=False)
    ].copy()
    pfas_catalog.to_csv(
        RAW_OFFICIAL_DIR / "epa_pfas_related_chemical_lists.csv",
        index=False,
        encoding="utf-8-sig",
    )

    list_meta_records: list[dict] = []
    detail_frames: list[pd.DataFrame] = []

    for list_name in SELECTED_LISTS:
        list_details = fetch_list_details(list_name)
        safe_write_json(RAW_OFFICIAL_DIR / f"{list_name}_list_details.json", list_details)
        dtxsids = sorted(set(filter(None, list_details.get("dtxsids", "").split(","))))
        list_meta_records.append(
            {
                "listName": list_details.get("listName"),
                "label": list_details.get("label"),
                "type": list_details.get("type"),
                "chemicalCount_reported": list_details.get("chemicalCount"),
                "dtxsid_count_downloaded": len(dtxsids),
                "updatedAt": list_details.get("updatedAt"),
            }
        )

        chunk_outputs: list[dict] = []
        for chunk_id, batch in enumerate(chunks(dtxsids, 200), start=1):
            batch_details = fetch_chemical_details(batch)
            safe_write_json(RAW_OFFICIAL_DIR / f"{list_name}_details_chunk_{chunk_id:03d}.json", batch_details)
            chunk_outputs.extend(batch_details)
            time.sleep(0.2)

        details_df = pd.DataFrame(chunk_outputs)
        details_df["source_list"] = list_name
        details_df["family_tags"] = details_df.apply(derive_family_tags, axis=1)
        details_df["bioactivity_hit_ratio"] = details_df["activeAssays"] / details_df["totalAssays"]
        details_df["has_toxcast_signal"] = details_df["activeAssays"].fillna(0).gt(0)
        detail_frames.append(details_df)

    list_meta_df = pd.DataFrame(list_meta_records)
    list_meta_df.to_csv(
        RAW_OFFICIAL_DIR / "epa_selected_pfas_lists_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    combined_df = pd.concat(detail_frames, ignore_index=True)
    combined_df.to_csv(
        RAW_OFFICIAL_DIR / "epa_selected_pfas_list_details_long.csv",
        index=False,
        encoding="utf-8-sig",
    )

    dedup = (
        combined_df.sort_values(["dtxsid", "source_list"])
        .groupby("dtxsid", as_index=False)
        .agg(
            {
                "preferredName": "first",
                "casrn": "first",
                "dtxcid": "first",
                "pubchemCid": "first",
                "smiles": "first",
                "qsarReadySmiles": "first",
                "msReadySmiles": "first",
                "molFormula": "first",
                "monoisotopicMass": "first",
                "averageMass": "first",
                "activeAssays": "max",
                "totalAssays": "max",
                "percentAssays": "max",
                "bioactivity_hit_ratio": "max",
                "has_toxcast_signal": "max",
                "sourcesCount": "max",
                "pubmedCount": "max",
                "qcLevel": "min",
                "qcLevelDesc": "first",
                "family_tags": lambda x: "; ".join(sorted({item for item in x if item})),
                "source_list": lambda x: "; ".join(sorted(set(x))),
            }
        )
        .rename(columns={"source_list": "list_membership"})
    )
    dedup["is_priority_75"] = dedup["list_membership"].str.contains("EPAPFAS75S", na=False)
    dedup["is_insoluble_flag"] = dedup["list_membership"].str.contains("EPAPFASINSOL", na=False)

    dedup.to_csv(RAW_OFFICIAL_DIR / "epa_selected_pfas_master_inventory.csv", index=False, encoding="utf-8-sig")

    download_summary = {
        "selected_lists": SELECTED_LISTS,
        "total_rows_long": int(len(combined_df)),
        "unique_dtxsid_count": int(dedup["dtxsid"].nunique()),
        "priority_75_count": int(dedup["is_priority_75"].sum()),
        "insoluble_flag_count": int(dedup["is_insoluble_flag"].sum()),
        "bioactivity_signal_count": int(dedup["has_toxcast_signal"].sum()) if "has_toxcast_signal" in dedup.columns else None,
    }
    safe_write_json(RAW_OFFICIAL_DIR / "download_summary.json", download_summary)
    print(json.dumps(download_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

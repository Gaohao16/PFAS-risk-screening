from __future__ import annotations

import io
import json
import math

import pandas as pd

from build_behavior_seed_manual_v2 import DATA_TSV, repair_shifted_rows
from build_behavior_seed_manual_v3 import BASE_COLUMNS, abstract_extension_rows
from project_paths import RAW_TABLES_DIR


def direct_kd_rows_from_thesis_table() -> list[dict[str, object]]:
    pmid = 34418616
    doi = "10.1016/j.scitotenv.2021.149343"
    title = "Modelling the sorption behaviour of perfluoroalkyl carboxylates and perfluoroalkane sulfonates in soils."
    journal = "Science of the Total Environment"
    year = 2021

    initial_conc = {
        "ALM": {"PFBA": 30, "PFBS": 30, "PFHxA": 35, "PFHxS": 50, "PFOA": 50, "PFNA": 60, "PFOS": 170, "PFDoA": 330},
        "DELTA2": {"PFBA": 30, "PFBS": 30, "PFHxA": 35, "PFHxS": 50, "PFOA": 50, "PFNA": 170, "PFOS": 170, "PFDoA": 500},
        "OVI01": {"PFBA": 30, "PFBS": 30, "PFHxA": 35, "PFHxS": 50, "PFOA": 50, "PFNA": 170, "PFOS": 170, "PFDoA": 500},
        "UIAR": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
        "BRA": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
        "DUBLIN": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
        "KOM": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
    }
    kd_values = {
        "ALM": {"PFBA": 0.55, "PFBS": 0.60, "PFHxA": 2.9, "PFHxS": 2.4, "PFOA": 2.6, "PFNA": 11.0, "PFOS": 32.0, "PFDoA": 422.0},
        "DELTA2": {"PFBA": 0.89, "PFBS": 1.6, "PFHxA": 2.5, "PFHxS": 4.1, "PFOA": 3.9, "PFNA": 35.0, "PFOS": 76.0, "PFDoA": 623.0},
        "OVI01": {"PFBA": 0.33, "PFBS": 1.4, "PFHxA": 1.2, "PFHxS": 5.4, "PFOA": 7.1, "PFNA": 39.0, "PFOS": 110.0, "PFDoA": 738.0},
        "UIAR": {"PFBA": 0.91, "PFBS": 1.5, "PFHxA": 2.6, "PFHxS": 18.0, "PFOA": 26.0, "PFNA": 96.0, "PFOS": 144.0, "PFDoA": 1380.0},
        "BRA": {"PFBA": 1.2, "PFBS": 3.0, "PFHxA": 5.4, "PFHxS": 17.0, "PFOA": 27.0, "PFNA": 117.0, "PFOS": 171.0, "PFDoA": 2030.0},
        "DUBLIN": {"PFBA": 1.7, "PFBS": 6.8, "PFHxA": 5.1, "PFHxS": 21.0, "PFOA": 38.0, "PFNA": 122.0, "PFOS": 295.0, "PFDoA": 1840.0},
        "KOM": {"PFBA": 1.2, "PFBS": 3.0, "PFHxA": 6.5, "PFHxS": 18.0, "PFOA": 37.0, "PFNA": 128.0, "PFOS": 207.0, "PFDoA": 3080.0},
    }

    rows: list[dict[str, object]] = []
    for soil_name, per_pfas in kd_values.items():
        for pfas_name, kd in per_pfas.items():
            rows.append(
                {
                    "pmid": pmid,
                    "doi": doi,
                    "paper_title": title,
                    "journal": journal,
                    "year": year,
                    "pfas_name": pfas_name,
                    "matrix_name": f"{soil_name} soil",
                    "matrix_class": "soil",
                    "endpoint_name": "Kd",
                    "value_min": pd.NA,
                    "value_max": pd.NA,
                    "value_single": kd,
                    "log_value_min": pd.NA,
                    "log_value_max": pd.NA,
                    "log_value_single": round(math.log10(kd), 4),
                    "unit": "L kg-1",
                    "condition_note": (
                        "direct Kd value from open-access thesis Table 3.7; "
                        f"same experiment family as PMID 34418616; initial concentration {initial_conc[soil_name][pfas_name]} ng mL-1 from Table 3.2"
                    ),
                    "source_locator": "Open-access thesis Table 3.7 (+ Table 3.2 for spike concentration)",
                    "extraction_basis": "manual_from_related_thesis_table",
                    "source_text": f"{soil_name} {pfas_name} Kd {kd}",
                }
            )
    return rows


def main() -> None:
    base_df = pd.read_csv(io.StringIO(DATA_TSV), sep="\t")
    base_df = repair_shifted_rows(base_df)
    extra_rows = pd.DataFrame(abstract_extension_rows() + direct_kd_rows_from_thesis_table())
    extra_rows = extra_rows[BASE_COLUMNS]
    df = pd.concat([base_df[BASE_COLUMNS], extra_rows], ignore_index=True)

    out_csv = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v4.csv"
    out_xlsx = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v4.xlsx"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="SeedBehaviorRaw", index=False)

    summary = {
        "row_count": int(len(df)),
        "paper_count": int(df["pmid"].nunique()),
        "endpoint_counts": df["endpoint_name"].value_counts().to_dict(),
        "matrix_counts": df["matrix_class"].value_counts().to_dict(),
        "journal_counts": df["journal"].value_counts().to_dict(),
        "direct_thesis_rows_added": 56,
        "abstract_rows_added": 3,
    }
    (RAW_TABLES_DIR / "pfas_behavior_seed_manual_v4_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

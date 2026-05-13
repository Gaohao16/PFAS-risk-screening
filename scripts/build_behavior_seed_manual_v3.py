from __future__ import annotations

import io
import json
import math

import pandas as pd

from build_behavior_seed_manual_v2 import DATA_TSV, repair_shifted_rows
from project_paths import RAW_TABLES_DIR


BASE_COLUMNS = [
    "pmid",
    "doi",
    "paper_title",
    "journal",
    "year",
    "pfas_name",
    "matrix_name",
    "matrix_class",
    "endpoint_name",
    "value_min",
    "value_max",
    "value_single",
    "log_value_min",
    "log_value_max",
    "log_value_single",
    "unit",
    "condition_note",
    "source_locator",
    "extraction_basis",
    "source_text",
]


def abstract_extension_rows() -> list[dict[str, object]]:
    common = {
        "pmid": 31141749,
        "doi": "10.1016/j.scitotenv.2019.05.149",
        "paper_title": "Column chromatography approach to determine mobility of fluorotelomer sulfonates and polyfluoroalkyl betaines.",
        "journal": "Science of the Total Environment",
        "year": 2019,
        "matrix_name": "model_soil_organic_matter",
        "matrix_class": "soil_organic_matter",
        "endpoint_name": "logKoc",
        "value_single": pd.NA,
        "log_value_min": pd.NA,
        "log_value_max": pd.NA,
        "log_value_single": pd.NA,
        "unit": "dimensionless_log",
        "condition_note": "sorption edge over defined pH range in model soil organic matter",
        "source_locator": "Abstract",
        "extraction_basis": "manual_from_abstract",
    }
    return [
        {
            **common,
            "pfas_name": "PFOAB",
            "value_min": 1.90,
            "value_max": 3.81,
            "source_text": "PFOAB sorption edge logKoc 1.90-3.81",
        },
        {
            **common,
            "pfas_name": "PFOSB",
            "value_min": 2.03,
            "value_max": 2.65,
            "source_text": "PFOSB sorption edge logKoc 2.03-2.65",
        },
        {
            **common,
            "pfas_name": "6:2 FTAB",
            "value_min": pd.NA,
            "value_max": 3.04,
            "source_text": "6:2 FTAB sorption edge logKoc < 3.04",
        },
    ]


def derived_kd_rows_from_fabregat_2021() -> list[dict[str, object]]:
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
    sorption_pct = {
        "ALM": {"PFBA": 5.2, "PFBS": 5.7, "PFHxA": 23, "PFHxS": 19, "PFOA": 21, "PFNA": 52, "PFOS": 76, "PFDoA": 98},
        "DELTA2": {"PFBA": 8.2, "PFBS": 14, "PFHxA": 20, "PFHxS": 29, "PFOA": 28, "PFNA": 78, "PFOS": 88, "PFDoA": 98},
        "OVI01": {"PFBA": 3.2, "PFBS": 12, "PFHxA": 11, "PFHxS": 35, "PFOA": 42, "PFNA": 80, "PFOS": 92, "PFDoA": 99},
        "UIAR": {"PFBA": 8.3, "PFBS": 13, "PFHxA": 21, "PFHxS": 64, "PFOA": 72, "PFNA": 91, "PFOS": 94, "PFDoA": ">99"},
        "BRA": {"PFBA": 11, "PFBS": 23, "PFHxA": 35, "PFHxS": 63, "PFOA": 73, "PFNA": 92, "PFOS": 95, "PFDoA": ">99"},
        "DUBLIN": {"PFBA": 15, "PFBS": 41, "PFHxA": 34, "PFHxS": 68, "PFOA": 79, "PFNA": 92, "PFOS": 97, "PFDoA": ">99"},
        "KOM": {"PFBA": 11, "PFBS": 23, "PFHxA": 39, "PFHxS": 64, "PFOA": 79, "PFNA": 93, "PFOS": 95, "PFDoA": ">99"},
    }

    rows: list[dict[str, object]] = []
    for soil_name, per_pfas in sorption_pct.items():
        for pfas_name, pct_value in per_pfas.items():
            exact = not isinstance(pct_value, str)
            pct_num = float(str(pct_value).replace(">", ""))
            kd = round(10.0 * pct_num / (100.0 - pct_num), 2)

            row = {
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
                "value_single": pd.NA,
                "log_value_min": pd.NA,
                "log_value_max": pd.NA,
                "log_value_single": pd.NA,
                "unit": "L kg-1",
                "condition_note": (
                    f"derived from Table S4 sorption percentage {pct_value}% with V/m = 30 mL / 3 g; "
                    f"initial concentration {initial_conc[soil_name][pfas_name]} ng mL-1 from Table S2"
                ),
                "source_locator": "Open-access PDF Table S4 + Eq. 1-3",
                "extraction_basis": "derived_from_fulltext_table",
                "source_text": "",
            }
            if exact:
                row["value_single"] = kd
                row["log_value_single"] = round(math.log10(kd), 4)
                row["source_text"] = f"Derived Kd {kd} from sorption percentage {pct_num}%"
            else:
                row["value_min"] = kd
                row["log_value_min"] = round(math.log10(kd), 4)
                row["source_text"] = f"Derived Kd > {kd} from sorption percentage >{pct_num}%"

            rows.append(row)
    return rows


def main() -> None:
    base_df = pd.read_csv(io.StringIO(DATA_TSV), sep="\t")
    base_df = repair_shifted_rows(base_df)

    extra_rows = pd.DataFrame(abstract_extension_rows() + derived_kd_rows_from_fabregat_2021())
    extra_rows = extra_rows[BASE_COLUMNS]

    df = pd.concat([base_df[BASE_COLUMNS], extra_rows], ignore_index=True)

    out_csv = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v3.csv"
    out_xlsx = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v3.xlsx"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="SeedBehaviorRaw", index=False)

    summary = {
        "row_count": int(len(df)),
        "paper_count": int(df["pmid"].nunique()),
        "endpoint_counts": df["endpoint_name"].value_counts().to_dict(),
        "matrix_counts": df["matrix_class"].value_counts().to_dict(),
        "journal_counts": df["journal"].value_counts().to_dict(),
        "derived_rows_added": 56,
        "abstract_rows_added": 3,
    }
    (RAW_TABLES_DIR / "pfas_behavior_seed_manual_v3_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

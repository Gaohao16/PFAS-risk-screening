from __future__ import annotations

import json

import pandas as pd

from project_paths import MODEL_DATA_DIR, RAW_TABLES_DIR


def linear_unit(endpoint_name: str) -> str:
    if endpoint_name == "Kd":
        return "L kg-1"
    if endpoint_name == "Koc":
        return "L kg-1_oc"
    return "unknown"


def log_unit() -> str:
    return "dimensionless_log10"


def value_kind(row: pd.Series, cols: tuple[str, str, str]) -> str:
    min_col, max_col, single_col = cols
    if pd.notna(row[single_col]):
        return "single"
    if pd.notna(row[min_col]) and pd.notna(row[max_col]):
        return "range"
    if pd.notna(row[min_col]):
        return "lower_bound"
    if pd.notna(row[max_col]):
        return "upper_bound"
    return "unknown"


def midpoint(row: pd.Series, cols: tuple[str, str, str]) -> float | None:
    min_col, max_col, single_col = cols
    if pd.notna(row[single_col]):
        return float(row[single_col])
    if pd.notna(row[min_col]) and pd.notna(row[max_col]):
        return float(row[min_col] + row[max_col]) / 2.0
    return None


def main() -> None:
    in_path = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v3.csv"
    df = pd.read_csv(in_path)

    for col in [
        "value_min",
        "value_max",
        "value_single",
        "log_value_min",
        "log_value_max",
        "log_value_single",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    tidy_rows: list[dict[str, object]] = []
    counter = 1

    for _, row in df.iterrows():
        base = {
            "pmid": row["pmid"],
            "doi": row["doi"],
            "paper_title": row["paper_title"],
            "journal": row["journal"],
            "year": row["year"],
            "pfas_name": row["pfas_name"],
            "matrix_name": row["matrix_name"],
            "matrix_class": row["matrix_class"],
            "condition_note": row["condition_note"],
            "source_locator": row["source_locator"],
            "extraction_basis": row["extraction_basis"],
            "source_text": row["source_text"],
            "is_single_compound": not str(row["pfas_name"]).startswith("mixed_"),
        }
        endpoint_name = row["endpoint_name"]

        if endpoint_name in {"Kd", "Koc"} and (
            pd.notna(row["value_min"]) or pd.notna(row["value_max"]) or pd.notna(row["value_single"])
        ):
            tidy_rows.append(
                {
                    **base,
                    "record_id": f"behavior_seed_tidy_{counter:04d}",
                    "endpoint_name": endpoint_name,
                    "value_kind": value_kind(row, ("value_min", "value_max", "value_single")),
                    "value_min": row["value_min"],
                    "value_max": row["value_max"],
                    "value_single": row["value_single"],
                    "value_midpoint": midpoint(row, ("value_min", "value_max", "value_single")),
                    "unit_canonical": linear_unit(endpoint_name),
                    "source_unit": row["unit"],
                }
            )
            counter += 1

        if endpoint_name in {"logKd", "logKoc"} and (
            pd.notna(row["value_min"]) or pd.notna(row["value_max"]) or pd.notna(row["value_single"])
        ):
            tidy_rows.append(
                {
                    **base,
                    "record_id": f"behavior_seed_tidy_{counter:04d}",
                    "endpoint_name": endpoint_name,
                    "value_kind": value_kind(row, ("value_min", "value_max", "value_single")),
                    "value_min": row["value_min"],
                    "value_max": row["value_max"],
                    "value_single": row["value_single"],
                    "value_midpoint": midpoint(row, ("value_min", "value_max", "value_single")),
                    "unit_canonical": log_unit(),
                    "source_unit": row["unit"],
                }
            )
            counter += 1

        if endpoint_name in {"Kd", "Koc"} and (
            pd.notna(row["log_value_min"]) or pd.notna(row["log_value_max"]) or pd.notna(row["log_value_single"])
        ):
            tidy_rows.append(
                {
                    **base,
                    "record_id": f"behavior_seed_tidy_{counter:04d}",
                    "endpoint_name": f"log{endpoint_name}",
                    "value_kind": value_kind(row, ("log_value_min", "log_value_max", "log_value_single")),
                    "value_min": row["log_value_min"],
                    "value_max": row["log_value_max"],
                    "value_single": row["log_value_single"],
                    "value_midpoint": midpoint(row, ("log_value_min", "log_value_max", "log_value_single")),
                    "unit_canonical": log_unit(),
                    "source_unit": row["unit"],
                }
            )
            counter += 1

    tidy_df = pd.DataFrame(tidy_rows)
    out_csv = MODEL_DATA_DIR / "pfas_behavior_seed_tidy_v2.csv"
    out_xlsx = RAW_TABLES_DIR / "pfas_behavior_seed_tidy_v2.xlsx"
    tidy_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        tidy_df.to_excel(writer, sheet_name="SeedBehaviorTidy", index=False)

    summary = {
        "row_count": int(len(tidy_df)),
        "paper_count": int(tidy_df["pmid"].nunique()),
        "endpoint_counts": tidy_df["endpoint_name"].value_counts().to_dict(),
        "matrix_counts": tidy_df["matrix_class"].value_counts().to_dict(),
        "value_kind_counts": tidy_df["value_kind"].value_counts().to_dict(),
        "single_compound_rows": int(tidy_df["is_single_compound"].sum()),
    }
    (MODEL_DATA_DIR / "pfas_behavior_seed_tidy_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

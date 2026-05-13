from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from project_paths import MODEL_DATA_DIR, RAW_TABLES_DIR


DEFAULT_INPUT = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v4.csv"
TEMPLATE_OUTPUT = RAW_TABLES_DIR / "pfas_behavior_ingestion_template_v1.csv"
TIDY_OUTPUT = MODEL_DATA_DIR / "pfas_behavior_ingested_tidy_v1.csv"
STRICT_OUTPUT = MODEL_DATA_DIR / "pfas_behavior_ingested_strict_append_v1.csv"
EXPLORATORY_OUTPUT = MODEL_DATA_DIR / "pfas_behavior_ingested_exploratory_append_v1.csv"
WORKBOOK_OUTPUT = MODEL_DATA_DIR / "pfas_behavior_ingestion_outputs_v1.xlsx"
SUMMARY_OUTPUT = MODEL_DATA_DIR / "pfas_behavior_ingestion_outputs_v1_summary.json"

INPUT_COLUMNS = [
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

OUTPUT_COLUMNS = [
    "pmid",
    "doi",
    "paper_title",
    "journal",
    "year",
    "pfas_name",
    "matrix_name",
    "matrix_class",
    "condition_note",
    "source_locator",
    "extraction_basis",
    "source_text",
    "is_single_compound",
    "record_id",
    "endpoint_name",
    "value_kind",
    "value_min",
    "value_max",
    "value_single",
    "value_midpoint",
    "unit_canonical",
    "source_unit",
    "model_scope",
    "matrix_group",
    "quality_score",
    "quality_tier",
    "append_target",
]

LINEAR_UNIT_MAP = {
    "l kg-1": "L kg-1",
    "l/kg": "L kg-1",
    "lkg-1": "L kg-1",
    "mllg-1": "L kg-1",
    "ml g-1": "L kg-1",
    "ml/g": "L kg-1",
    "mlg-1": "L kg-1",
}

LOG_UNIT_MAP = {
    "loglkg-1": "log10(L kg-1)",
    "log(l kg-1)": "log10(L kg-1)",
    "log10(l kg-1)": "log10(L kg-1)",
    "logmlg-1": "log10(L kg-1)",
    "log(ml g-1)": "log10(L kg-1)",
    "log10(ml g-1)": "log10(L kg-1)",
}

LOG_KOC_UNIT_MAP = {
    "loglkoc": "log10(L kg-1 OC-normalized)",
    "log10(koc)": "log10(L kg-1 OC-normalized)",
    "logkoc": "log10(L kg-1 OC-normalized)",
}


def normalize_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def normalize_key(value: object) -> str:
    return (
        normalize_text(value)
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
        .replace("/", "")
        .replace("(", "")
        .replace(")", "")
    )


def canonicalize_endpoint(value: object) -> str:
    key = normalize_key(value)
    mapping = {
        "kd": "Kd",
        "distributioncoefficient": "Kd",
        "soilwaterdistributioncoefficient": "Kd",
        "logkd": "logKd",
        "log10kd": "logKd",
        "koc": "Koc",
        "logkoc": "logKoc",
        "log10koc": "logKoc",
    }
    return mapping.get(key, normalize_text(value))


def canonicalize_unit(endpoint_name: str, unit: object) -> str:
    key = normalize_key(unit)
    if endpoint_name == "Kd":
        return LINEAR_UNIT_MAP.get(key, normalize_text(unit) or "L kg-1")
    if endpoint_name == "Koc":
        if key in LINEAR_UNIT_MAP:
            return "L kg-1 OC-normalized"
        return normalize_text(unit) or "L kg-1 OC-normalized"
    if endpoint_name == "logKd":
        return LOG_UNIT_MAP.get(key, normalize_text(unit) or "log10(L kg-1)")
    if endpoint_name == "logKoc":
        if key in LOG_KOC_UNIT_MAP:
            return LOG_KOC_UNIT_MAP[key]
        return normalize_text(unit) or "log10(L kg-1 OC-normalized)"
    return normalize_text(unit)


def infer_matrix_group(matrix_name: object, matrix_class: object) -> str:
    combined = " ".join([normalize_text(matrix_name).lower(), normalize_text(matrix_class).lower()]).strip()
    if "fraction" in combined:
        return "soil_fraction"
    if "sediment" in combined:
        return "sediment"
    if "sand" in combined:
        return "sand"
    if "sludge" in combined or "biosolid" in combined:
        return "biosolids"
    if "soil" in combined:
        return "soil"
    return normalize_text(matrix_class) or "unclassified"


def infer_single_compound(pfas_name: object) -> bool:
    name = normalize_text(pfas_name)
    if not name:
        return False
    separators = [";", ",", "+", " and "]
    return not any(sep in name for sep in separators)


def to_float(value: object) -> float | None:
    if value is None or normalize_text(value) == "":
        return None
    return float(value)


def choose_value_kind(row: pd.Series) -> str:
    if pd.notna(row["value_single"]):
        return "single"
    if pd.notna(row["value_min"]) and pd.notna(row["value_max"]):
        return "range"
    return "missing"


def assign_scope_and_quality(row: pd.Series) -> tuple[str, int, str, str]:
    score = 0
    if row["is_single_compound"]:
        score += 2
    if row["value_kind"] == "single":
        score += 2
    elif row["value_kind"] == "range":
        score += 1
    if row["endpoint_name"] == "Kd":
        score += 2
    elif row["endpoint_name"] in {"Koc", "logKd", "logKoc"}:
        score += 1
    if row["matrix_group"] in {"soil", "sediment", "sand"}:
        score += 2
    elif row["matrix_group"] == "soil_fraction":
        score += 1
    if row["source_locator"] not in {"Abstract", ""}:
        score += 1

    if score >= 8:
        tier = "A"
    elif score >= 6:
        tier = "B"
    else:
        tier = "C"

    if (
        row["is_single_compound"]
        and row["endpoint_name"] == "Kd"
        and row["value_kind"] == "single"
        and row["matrix_group"] in {"soil", "sediment", "sand"}
    ):
        append_target = "strict"
        model_scope = "core"
    else:
        append_target = "exploratory"
        model_scope = "expanded" if row["matrix_group"] == "soil_fraction" else "core"
    return model_scope, score, tier, append_target


def build_template(path: Path) -> None:
    pd.DataFrame(columns=INPUT_COLUMNS).to_csv(path, index=False, encoding="utf-8-sig")


def standardize_input(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in INPUT_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA

    for column in ["value_min", "value_max", "value_single", "log_value_min", "log_value_max", "log_value_single"]:
        out[column] = pd.to_numeric(out[column], errors="coerce")

    out["endpoint_name"] = out["endpoint_name"].apply(canonicalize_endpoint)
    out["is_single_compound"] = out["pfas_name"].apply(infer_single_compound)

    out.loc[out["endpoint_name"].eq("logKd") & out["value_single"].isna(), "value_single"] = out["log_value_single"]
    out.loc[out["endpoint_name"].eq("logKd") & out["value_min"].isna(), "value_min"] = out["log_value_min"]
    out.loc[out["endpoint_name"].eq("logKd") & out["value_max"].isna(), "value_max"] = out["log_value_max"]
    out.loc[out["endpoint_name"].eq("logKoc") & out["value_single"].isna(), "value_single"] = out["log_value_single"]
    out.loc[out["endpoint_name"].eq("logKoc") & out["value_min"].isna(), "value_min"] = out["log_value_min"]
    out.loc[out["endpoint_name"].eq("logKoc") & out["value_max"].isna(), "value_max"] = out["log_value_max"]

    out["value_kind"] = out.apply(choose_value_kind, axis=1)
    out["value_midpoint"] = out["value_single"]
    midpoint_mask = out["value_midpoint"].isna() & out["value_min"].notna() & out["value_max"].notna()
    out.loc[midpoint_mask, "value_midpoint"] = (out.loc[midpoint_mask, "value_min"] + out.loc[midpoint_mask, "value_max"]) / 2.0

    out["source_unit"] = out["unit"].apply(normalize_text)
    out["unit_canonical"] = out.apply(lambda row: canonicalize_unit(row["endpoint_name"], row["unit"]), axis=1)
    out["matrix_group"] = out.apply(lambda row: infer_matrix_group(row["matrix_name"], row["matrix_class"]), axis=1)
    out["record_id"] = [f"behavior_ingest_v1_{i:04d}" for i in range(1, len(out) + 1)]

    scope_rows = out.apply(assign_scope_and_quality, axis=1, result_type="expand")
    scope_rows.columns = ["model_scope", "quality_score", "quality_tier", "append_target"]
    out = pd.concat([out, scope_rows], axis=1)

    out["year"] = pd.to_numeric(out["year"], errors="coerce").astype("Int64")
    return out[OUTPUT_COLUMNS].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--template-out", type=Path, default=TEMPLATE_OUTPUT)
    args = parser.parse_args()

    build_template(args.template_out)

    if not args.input.exists():
        raise FileNotFoundError(f"Missing input file: {args.input}")

    raw_df = pd.read_csv(args.input)
    tidy_df = standardize_input(raw_df)
    strict_df = tidy_df[tidy_df["append_target"].eq("strict")].copy()
    exploratory_df = tidy_df.copy()

    tidy_df.to_csv(TIDY_OUTPUT, index=False, encoding="utf-8-sig")
    strict_df.to_csv(STRICT_OUTPUT, index=False, encoding="utf-8-sig")
    exploratory_df.to_csv(EXPLORATORY_OUTPUT, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(WORKBOOK_OUTPUT) as writer:
        tidy_df.to_excel(writer, sheet_name="Tidy", index=False)
        strict_df.to_excel(writer, sheet_name="StrictAppend", index=False)
        exploratory_df.to_excel(writer, sheet_name="ExploratoryAppend", index=False)
        tidy_df[["record_id", "pfas_name", "endpoint_name", "matrix_group", "quality_score", "quality_tier", "append_target"]].to_excel(
            writer,
            sheet_name="QA",
            index=False,
        )

    summary = {
        "input_path": str(args.input),
        "template_path": str(args.template_out),
        "input_rows": int(len(raw_df)),
        "tidy_rows": int(len(tidy_df)),
        "strict_append_rows": int(len(strict_df)),
        "exploratory_append_rows": int(len(exploratory_df)),
        "quality_tier_counts": tidy_df["quality_tier"].value_counts(dropna=False).to_dict(),
        "append_target_counts": tidy_df["append_target"].value_counts(dropna=False).to_dict(),
        "endpoint_counts": tidy_df["endpoint_name"].value_counts(dropna=False).to_dict(),
        "matrix_group_counts": tidy_df["matrix_group"].value_counts(dropna=False).to_dict(),
    }
    SUMMARY_OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

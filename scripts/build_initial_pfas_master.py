from __future__ import annotations

import json

import pandas as pd

from project_paths import PROCESSED_DIR, RAW_OFFICIAL_DIR


def add_simple_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    formula = out["molFormula"].fillna("")
    smiles = out["smiles"].fillna("")
    out["formula_has_S"] = formula.str.contains("S")
    out["formula_has_O"] = formula.str.contains("O")
    out["formula_has_N"] = formula.str.contains("N")
    out["formula_has_H"] = formula.str.contains("H")
    out["smiles_length"] = smiles.str.len()
    out["fluorine_count_formula"] = formula.str.extract(r"F(\d+)")[0].fillna("0").astype(int)
    out["carbon_count_formula"] = formula.str.extract(r"C(\d+)")[0].fillna("0").astype(int)
    out["family_hint"] = out["family_tags"].replace("", pd.NA).fillna("unassigned")
    out["hazard_proxy_primary"] = out["percentAssays"].fillna(out["bioactivity_hit_ratio"] * 100)
    out["hazard_proxy_primary"] = out["hazard_proxy_primary"].round(4)
    return out


def main() -> None:
    master_path = RAW_OFFICIAL_DIR / "epa_selected_pfas_master_inventory.csv"
    if not master_path.exists():
        raise FileNotFoundError(f"Missing source file: {master_path}")

    df = pd.read_csv(master_path)
    df = add_simple_descriptors(df)
    df = df.sort_values(
        ["is_priority_75", "hazard_proxy_primary", "activeAssays", "sourcesCount"],
        ascending=[False, False, False, False],
    )

    df.to_csv(PROCESSED_DIR / "pfas_master_inventory_v1.csv", index=False, encoding="utf-8-sig")

    summary = {
        "row_count": int(len(df)),
        "priority_75_count": int(df["is_priority_75"].fillna(False).sum()),
        "with_smiles_count": int(df["smiles"].notna().sum()),
        "with_hazard_proxy_count": int(df["hazard_proxy_primary"].notna().sum()),
        "top_family_hints": df["family_hint"].value_counts(dropna=False).head(10).to_dict(),
    }
    (PROCESSED_DIR / "pfas_master_inventory_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

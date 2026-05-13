from __future__ import annotations

import json
import math

import pandas as pd

from project_paths import ANALYSIS_PLAN_DIR, MODEL_DATA_DIR, PROCESSED_DIR


FAMILY_RULES = {
    "sulfonate": ("sulfon", "sulfonate", "sulfonamide"),
    "carboxylate": ("carbox", "carboxylate", "oic acid"),
    "ether": ("ether", "oxa", "genx"),
    "fluorotelomer": ("telomer", "ft", "fluorotelomer"),
    "phosphate": ("phosph", "phosphate", "phosphonate"),
    "alcohol": ("alcohol", "ol"),
}


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def derive_family_label(row: pd.Series) -> str:
    text = " ".join(
        [
            normalize_text(row.get("preferredName")),
            normalize_text(row.get("family_tags")),
            normalize_text(row.get("smiles")),
        ]
    ).lower()
    for label, terms in FAMILY_RULES.items():
        if any(term in text for term in terms):
            return label
    return "other_pfas"


def build_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    smiles = out["smiles"].fillna("")
    formula = out["molFormula"].fillna("")
    out["atom_F_smiles"] = smiles.str.count("F")
    out["atom_O_smiles"] = smiles.str.count("O")
    out["atom_S_smiles"] = smiles.str.count("S")
    out["atom_N_smiles"] = smiles.str.count("N")
    out["branch_parentheses"] = smiles.str.count(r"\(")
    out["double_bond_count"] = smiles.str.count("=")
    out["ring_digit_count"] = smiles.str.count(r"\d")
    out["carbon_formula_fallback"] = formula.str.extract(r"C(\d+)")[0].fillna("0").astype(int)
    out["fluorine_formula_fallback"] = formula.str.extract(r"F(\d+)")[0].fillna("0").astype(int)
    out["oxygen_formula_fallback"] = formula.str.extract(r"O(\d+)")[0].fillna("0").astype(int)
    out["sulfur_formula_fallback"] = formula.str.extract(r"S(\d+)")[0].fillna("0").astype(int)
    out["family_label"] = out.apply(derive_family_label, axis=1)
    out["priority_or_signal"] = (
        out["is_priority_75"].fillna(False).astype(int)
        + out["has_toxcast_signal"].fillna(False).astype(int)
        + out["is_insoluble_flag"].fillna(False).astype(int)
    )
    return out


def assign_hazard_bins(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    valid = out["hazard_proxy_primary"].dropna()
    if valid.empty:
        out["hazard_bin"] = pd.NA
        out["hazard_high_flag"] = pd.NA
        return out

    q75 = float(valid.quantile(0.75))
    q50 = float(valid.quantile(0.50))
    out["hazard_bin"] = pd.cut(
        out["hazard_proxy_primary"],
        bins=[-math.inf, q50, q75, math.inf],
        labels=["low", "medium", "high"],
    )
    out["hazard_high_flag"] = out["hazard_proxy_primary"].ge(q75)
    out["hazard_q50_threshold"] = q50
    out["hazard_q75_threshold"] = q75
    return out


def build_endpoint_registry() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "endpoint_id": "hazard_proxy_primary",
                "endpoint_group": "hazard",
                "endpoint_type": "regression",
                "status": "available_now",
                "source": "EPA CompTox bioactivity summary",
                "notes": "Primary modeling endpoint for the first build.",
            },
            {
                "endpoint_id": "hazard_high_flag",
                "endpoint_group": "hazard",
                "endpoint_type": "classification",
                "status": "available_now",
                "source": "Derived from hazard_proxy_primary top quartile",
                "notes": "Useful for screening-style high-risk flagging.",
            },
            {
                "endpoint_id": "soil_sorption_logKd_or_logKoc",
                "endpoint_group": "environmental_behavior",
                "endpoint_type": "regression",
                "status": "needs_literature_extraction",
                "source": "Numeric extraction from sorption literature",
                "notes": "Primary ES&T environmental behavior endpoint.",
            },
            {
                "endpoint_id": "plant_uptake_or_bioaccumulation",
                "endpoint_group": "environmental_behavior",
                "endpoint_type": "regression_or_classification",
                "status": "needs_literature_extraction",
                "source": "Numeric extraction from uptake or accumulation papers",
                "notes": "Optional strengthening endpoint if extraction yield is high.",
            },
        ]
    )


def main() -> None:
    master = pd.read_csv(PROCESSED_DIR / "pfas_master_inventory_v1.csv")
    master = build_numeric_features(master)
    master = assign_hazard_bins(master)
    master["has_structure_for_modeling"] = master["smiles"].fillna("").ne("")
    master["model_ready_flag"] = master["has_structure_for_modeling"] & master["hazard_proxy_primary"].notna()
    master["screening_library_flag"] = master["has_structure_for_modeling"]

    hazard_model = master.loc[master["model_ready_flag"]].copy()
    screening_library = master.loc[master["screening_library_flag"]].copy()

    keep_cols = [
        "dtxsid",
        "preferredName",
        "casrn",
        "smiles",
        "molFormula",
        "averageMass",
        "activeAssays",
        "totalAssays",
        "percentAssays",
        "bioactivity_hit_ratio",
        "has_toxcast_signal",
        "sourcesCount",
        "pubmedCount",
        "family_tags",
        "family_label",
        "list_membership",
        "is_priority_75",
        "is_insoluble_flag",
        "hazard_proxy_primary",
        "hazard_bin",
        "hazard_high_flag",
        "atom_F_smiles",
        "atom_O_smiles",
        "atom_S_smiles",
        "atom_N_smiles",
        "branch_parentheses",
        "double_bond_count",
        "ring_digit_count",
        "carbon_formula_fallback",
        "fluorine_formula_fallback",
        "oxygen_formula_fallback",
        "sulfur_formula_fallback",
        "smiles_length",
        "priority_or_signal",
    ]
    hazard_model = hazard_model[keep_cols].sort_values(
        ["hazard_proxy_primary", "is_priority_75", "sourcesCount"],
        ascending=[False, False, False],
    )
    screening_library = screening_library[keep_cols].sort_values(
        ["is_priority_75", "hazard_proxy_primary", "sourcesCount"],
        ascending=[False, False, False],
    )

    hazard_model.to_csv(MODEL_DATA_DIR / "pfas_hazard_model_ready_v1.csv", index=False, encoding="utf-8-sig")
    screening_library.to_csv(MODEL_DATA_DIR / "pfas_screening_library_v1.csv", index=False, encoding="utf-8-sig")

    endpoint_registry = build_endpoint_registry()
    endpoint_registry.to_csv(MODEL_DATA_DIR / "pfas_endpoint_registry_v1.csv", index=False, encoding="utf-8-sig")

    registry_md = "\n".join(
        [
            "# PFAS endpoint registry v1",
            "",
            "## Available now",
            "- `hazard_proxy_primary`: EPA CompTox bioactivity summary proxy.",
            "- `hazard_high_flag`: top-quartile screening flag derived from the proxy.",
            "",
            "## Needs literature extraction",
            "- `soil_sorption_logKd_or_logKoc`: main ES&T-style environmental behavior endpoint.",
            "- `plant_uptake_or_bioaccumulation`: optional strengthening endpoint.",
            "",
            "## Strategy",
            "- Build and benchmark hazard models first.",
            "- Use ranked literature pool to fill numeric sorption and uptake tables next.",
            "- Combine hazard and behavior endpoints for Pareto ranking after extraction.",
            "",
        ]
    )
    (ANALYSIS_PLAN_DIR / "endpoint_registry_v1.md").write_text(registry_md, encoding="utf-8")

    summary = {
        "master_rows": int(len(master)),
        "hazard_model_rows": int(len(hazard_model)),
        "screening_library_rows": int(len(screening_library)),
        "priority_75_in_hazard_model": int(hazard_model["is_priority_75"].fillna(False).sum()),
        "family_counts_top10": hazard_model["family_label"].value_counts().head(10).to_dict(),
        "hazard_q50_threshold": float(master["hazard_q50_threshold"].dropna().iloc[0]),
        "hazard_q75_threshold": float(master["hazard_q75_threshold"].dropna().iloc[0]),
    }
    (MODEL_DATA_DIR / "pfas_hazard_model_ready_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

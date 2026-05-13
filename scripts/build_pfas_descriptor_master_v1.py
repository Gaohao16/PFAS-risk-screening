from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from project_paths import PROCESSED_DIR


INPUT_PATH = PROCESSED_DIR / "pfas_master_inventory_v1.csv"
OUTPUT_CSV = PROCESSED_DIR / "pfas_descriptor_master_v1.csv"
OUTPUT_XLSX = PROCESSED_DIR / "pfas_descriptor_master_v1.xlsx"
SUMMARY_PATH = PROCESSED_DIR / "pfas_descriptor_master_v1_summary.json"

CARBON_STEM = {
    1: "M",
    2: "E",
    3: "Pr",
    4: "B",
    5: "Pe",
    6: "Hx",
    7: "Hp",
    8: "O",
    9: "N",
    10: "D",
    11: "Un",
    12: "Do",
}

CARBOXY_SMARTS = Chem.MolFromSmarts("[CX3](=O)[OX1H0-,OX2H1]")
SULFONATE_SMARTS = Chem.MolFromSmarts("[SX4](=O)(=O)[O-,OH]")
SULFONAMIDE_SMARTS = Chem.MolFromSmarts("[SX4](=O)(=O)[NX3;H0,H1,H2]")
PHOSPHATE_SMARTS = Chem.MolFromSmarts("[PX4](=O)(O)(O)")
ETHER_SMARTS = Chem.MolFromSmarts("[OD2]([#6])[#6]")
ALCOHOL_SMARTS = Chem.MolFromSmarts("[OX2H][#6]")
FLUOROTELOMER_ALCOHOL_SMARTS = [
    Chem.MolFromSmarts("[OX2H][CH2][CH2][CX4](F)F"),
    Chem.MolFromSmarts("[OX2H][CH2][CH2][CH2][CX4](F)F"),
]
FLUOROTELOMER_SULFONATE_SMARTS = [
    Chem.MolFromSmarts("[CH2][CH2][SX4](=O)(=O)[O-,OH]"),
    Chem.MolFromSmarts("[CH2][CH2][CH2][SX4](=O)(=O)[O-,OH]"),
]

EXACT_PERFLUORO_CARBOXYLIC_ACID_RE = re.compile(r"^Perfluoro[a-z]+anoic acid$", re.IGNORECASE)
EXACT_PERFLUORO_SULFONIC_ACID_RE = re.compile(r"^Perfluoro[a-z]+sulfonic acid$", re.IGNORECASE)
EXACT_FLUOROTELOMER_ALCOHOL_RE = re.compile(r"^(?:(\d+):(\d+) Fluorotelomer alcohol|Fluorotelomer alcohol (\d+):(\d+))$", re.IGNORECASE)
EXACT_FLUOROTELOMER_SULFONIC_RE = re.compile(r"^(\d+):(\d+) Fluorotelomer sulfonic acid$", re.IGNORECASE)
EXACT_FLUOROTELOMER_CARBOXYLIC_RE = re.compile(r"^(\d+):(\d+) Fluorotelomer carboxylic acid$", re.IGNORECASE)

RDLogger.DisableLog("rdApp.*")


def count_atom(mol: Chem.Mol, atomic_num: int) -> int:
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == atomic_num)


def choose_smiles(row: pd.Series) -> tuple[str, str]:
    fallback_value = ""
    fallback_source = "missing"
    for column in ["smiles", "qsarReadySmiles", "msReadySmiles"]:
        raw_value = row.get(column, "")
        if pd.isna(raw_value):
            continue
        value = str(raw_value).strip()
        if value and value.lower() != "nan":
            if not fallback_value:
                fallback_value = value
                fallback_source = column
            if Chem.MolFromSmiles(value) is not None:
                return value, column
    return fallback_value, fallback_source


def matches_any(mol: Chem.Mol, patterns: list[Chem.Mol]) -> bool:
    return any(pattern is not None and mol.HasSubstructMatch(pattern) for pattern in patterns)


def infer_common_abbreviation(row: pd.Series) -> tuple[str, str]:
    carbon_count = row.get("carbon_count_atom")
    preferred_name = str(row.get("preferredName", "") or "")
    if pd.isna(carbon_count):
        return "", "missing_carbon_count"
    stem = CARBON_STEM.get(int(carbon_count))
    if not stem:
        return "", "unsupported_chain_length"

    if EXACT_PERFLUORO_SULFONIC_ACID_RE.fullmatch(preferred_name):
        return f"PF{stem}S", "exact_perfluoro_sulfonic_acid_name"
    if EXACT_PERFLUORO_CARBOXYLIC_ACID_RE.fullmatch(preferred_name):
        return f"PF{stem}A", "exact_perfluoro_carboxylic_acid_name"

    ft_alcohol_match = EXACT_FLUOROTELOMER_ALCOHOL_RE.fullmatch(preferred_name)
    if ft_alcohol_match:
        x = ft_alcohol_match.group(1) or ft_alcohol_match.group(3)
        y = ft_alcohol_match.group(2) or ft_alcohol_match.group(4)
        return f"{x}:{y} FTOH", "exact_fluorotelomer_alcohol_name"

    ft_sulfonic_match = EXACT_FLUOROTELOMER_SULFONIC_RE.fullmatch(preferred_name)
    if ft_sulfonic_match:
        return f"{ft_sulfonic_match.group(1)}:{ft_sulfonic_match.group(2)} FTSA", "exact_fluorotelomer_sulfonic_acid_name"

    ft_carboxylic_match = EXACT_FLUOROTELOMER_CARBOXYLIC_RE.fullmatch(preferred_name)
    if ft_carboxylic_match:
        return f"{ft_carboxylic_match.group(1)}:{ft_carboxylic_match.group(2)} FTCA", "exact_fluorotelomer_carboxylic_acid_name"

    return "", "no_exact_match"


def infer_structural_class(
    mol: Chem.Mol | None,
    preferred_name: str,
    family_hint: object,
    descriptor_flags: dict[str, object],
) -> tuple[str, str]:
    if mol is None:
        return "other", "invalid_smiles"

    family_hint_text = str(family_hint or "").lower()
    name_lower = preferred_name.lower()
    has_carboxylate = bool(descriptor_flags.get("has_carboxylate_motif", False))
    has_sulfonate = bool(descriptor_flags.get("has_sulfonate_motif", False))
    has_sulfonamide = bool(descriptor_flags.get("has_sulfonamide_motif", False))
    has_ether = bool(descriptor_flags.get("has_ether_motif", False))
    has_alcohol = bool(descriptor_flags.get("has_alcohol_motif", False))
    has_phosphate = bool(descriptor_flags.get("has_phosphate_motif", False))
    has_ft_alcohol = bool(descriptor_flags.get("has_fluorotelomer_alcohol_motif", False))
    has_ft_sulfonate = bool(descriptor_flags.get("has_fluorotelomer_sulfonate_motif", False))

    if has_ether and has_carboxylate:
        return "ether_carboxylate", "smarts:ether+carboxylate"
    if has_ether and has_sulfonate:
        return "ether_sulfonate", "smarts:ether+sulfonate"
    if has_ft_sulfonate or ("fluorotelomer" in family_hint_text and has_sulfonate):
        return "fluorotelomer_sulfonate", "smarts_or_family_hint:fluorotelomer_sulfonate"
    if has_ft_alcohol or ("fluorotelomer" in family_hint_text and has_alcohol):
        return "fluorotelomer_alcohol", "smarts_or_family_hint:fluorotelomer_alcohol"
    if has_sulfonamide or "sulfonamide" in name_lower:
        return "sulfonamide", "smarts_or_name:sulfonamide"
    if has_phosphate or "phosphate" in name_lower or "phosphonic acid" in name_lower or "phosphonate" in name_lower:
        return "phosphate", "smarts_or_name:phosphate"
    if has_sulfonate:
        return "sulfonate", "smarts:sulfonate"
    if has_carboxylate:
        return "carboxylate", "smarts:carboxylate"
    return "other", "fallback:other"


def describe_smiles(smiles: str) -> dict[str, object]:
    if not smiles:
        return {"valid_smiles_for_rdkit": False}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid_smiles_for_rdkit": False}

    carbon_count = count_atom(mol, 6)
    fluorine_count = count_atom(mol, 9)
    oxygen_count = count_atom(mol, 8)
    sulfur_count = count_atom(mol, 16)
    nitrogen_count = count_atom(mol, 7)
    phosphorus_count = count_atom(mol, 15)

    return {
        "rdkit_mol": mol,
        "valid_smiles_for_rdkit": True,
        "mol_wt_rdkit": Descriptors.MolWt(mol),
        "exact_mw_rdkit": Descriptors.ExactMolWt(mol),
        "mol_logp": Crippen.MolLogP(mol),
        "tpsa": rdMolDescriptors.CalcTPSA(mol),
        "hbond_donor_count": Lipinski.NumHDonors(mol),
        "hbond_acceptor_count": Lipinski.NumHAcceptors(mol),
        "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "ring_count": rdMolDescriptors.CalcNumRings(mol),
        "heavy_atom_count": Lipinski.HeavyAtomCount(mol),
        "heteroatom_count": Lipinski.NumHeteroatoms(mol),
        "fraction_csp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "formal_charge": Chem.GetFormalCharge(mol),
        "carbon_count_atom": carbon_count,
        "fluorine_count_atom": fluorine_count,
        "oxygen_count_atom": oxygen_count,
        "sulfur_count_atom": sulfur_count,
        "nitrogen_count_atom": nitrogen_count,
        "phosphorus_count_atom": phosphorus_count,
        "f_to_c_ratio": float(fluorine_count / carbon_count) if carbon_count else pd.NA,
        "chain_length_carbon_count": carbon_count,
        "has_carboxylate_motif": mol.HasSubstructMatch(CARBOXY_SMARTS),
        "has_sulfonate_motif": mol.HasSubstructMatch(SULFONATE_SMARTS),
        "has_sulfonamide_motif": mol.HasSubstructMatch(SULFONAMIDE_SMARTS),
        "has_phosphate_motif": mol.HasSubstructMatch(PHOSPHATE_SMARTS) or phosphorus_count > 0,
        "has_ether_motif": mol.HasSubstructMatch(ETHER_SMARTS),
        "has_alcohol_motif": mol.HasSubstructMatch(ALCOHOL_SMARTS),
        "has_fluorotelomer_alcohol_motif": matches_any(mol, FLUOROTELOMER_ALCOHOL_SMARTS),
        "has_fluorotelomer_sulfonate_motif": matches_any(mol, FLUOROTELOMER_SULFONATE_SMARTS),
    }


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing source file: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)
    smiles_choices = df.apply(choose_smiles, axis=1, result_type="expand")
    smiles_choices.columns = ["descriptor_smiles", "descriptor_smiles_source"]
    df = pd.concat([df, smiles_choices], axis=1)

    desc_df = pd.DataFrame([describe_smiles(smiles) for smiles in df["descriptor_smiles"].fillna("")])
    df = pd.concat([df, desc_df], axis=1)
    abbreviation_info = df.apply(infer_common_abbreviation, axis=1, result_type="expand")
    abbreviation_info.columns = ["common_abbreviation", "common_abbreviation_source"]
    df = pd.concat([df, abbreviation_info], axis=1)

    structural_class_info = df.apply(
        lambda row: infer_structural_class(
            row.get("rdkit_mol"),
            str(row.get("preferredName", "") or ""),
            row.get("family_hint", ""),
            row.to_dict(),
        ),
        axis=1,
        result_type="expand",
    )
    structural_class_info.columns = ["structural_class", "structural_class_source"]
    df = pd.concat([df, structural_class_info], axis=1)
    df = df.drop(columns=["rdkit_mol"], errors="ignore")

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        df.to_excel(writer, sheet_name="DescriptorMaster", index=False)
        df[
            [
                "preferredName",
                "casrn",
                "common_abbreviation",
                "common_abbreviation_source",
                "family_hint",
                "structural_class",
                "structural_class_source",
                "descriptor_smiles_source",
                "valid_smiles_for_rdkit",
                "mol_logp",
                "tpsa",
                "hbond_donor_count",
                "hbond_acceptor_count",
                "chain_length_carbon_count",
                "fluorine_count_atom",
                "f_to_c_ratio",
                "has_carboxylate_motif",
                "has_sulfonate_motif",
                "has_sulfonamide_motif",
                "has_phosphate_motif",
                "has_fluorotelomer_alcohol_motif",
                "has_fluorotelomer_sulfonate_motif",
            ]
        ].to_excel(writer, sheet_name="CoreDescriptors", index=False)

    summary = {
        "row_count": int(len(df)),
        "valid_smiles_for_rdkit": int(df["valid_smiles_for_rdkit"].fillna(False).sum()),
        "with_common_abbreviation": int(df["common_abbreviation"].astype(str).str.len().gt(0).sum()),
        "common_abbreviation_source_counts": df["common_abbreviation_source"].value_counts(dropna=False).to_dict(),
        "structural_class_counts": df["structural_class"].value_counts(dropna=False).to_dict(),
        "top_abbreviations": df["common_abbreviation"].replace("", pd.NA).dropna().value_counts().head(20).to_dict(),
        "descriptor_columns": [
            "mol_logp",
            "tpsa",
            "hbond_donor_count",
            "hbond_acceptor_count",
            "rotatable_bonds",
            "ring_count",
            "heavy_atom_count",
            "heteroatom_count",
            "fraction_csp3",
            "formal_charge",
            "chain_length_carbon_count",
            "fluorine_count_atom",
            "oxygen_count_atom",
            "sulfur_count_atom",
            "nitrogen_count_atom",
            "phosphorus_count_atom",
            "f_to_c_ratio",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

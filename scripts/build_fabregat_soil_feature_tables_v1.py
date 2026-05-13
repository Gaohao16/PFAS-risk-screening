from __future__ import annotations

import json
import math

import pandas as pd

from project_paths import MODEL_DATA_DIR


SOIL_PROPS = {
    "ALM soil": {"soil_id": "ALM", "soil_pH": 5.5, "soil_oc_pct": 1.6, "soil_clay_pct": 11.0, "soil_silt_pct": 35.0, "soil_fe_mg_kg": 1010.0, "soil_al_mg_kg": 400.0, "soil_mn_mg_kg": 200.0, "soil_caco3_pct": 2.0, "soil_doc_mg_l": 15.0, "soil_ssa_m2_g": 2.0},
    "DELTA2 soil": {"soil_id": "DELTA2", "soil_pH": 8.0, "soil_oc_pct": 7.7, "soil_clay_pct": 34.0, "soil_silt_pct": 52.0, "soil_fe_mg_kg": 2970.0, "soil_al_mg_kg": 230.0, "soil_mn_mg_kg": 330.0, "soil_caco3_pct": 51.0, "soil_doc_mg_l": 39.0, "soil_ssa_m2_g": 6.5},
    "OVI01 soil": {"soil_id": "OVI01", "soil_pH": 5.2, "soil_oc_pct": 9.4, "soil_clay_pct": 19.0, "soil_silt_pct": 40.0, "soil_fe_mg_kg": 4520.0, "soil_al_mg_kg": 380.0, "soil_mn_mg_kg": 390.0, "soil_caco3_pct": 3.0, "soil_doc_mg_l": 250.0, "soil_ssa_m2_g": 1.8},
    "UIAR soil": {"soil_id": "UIAR", "soil_pH": 5.8, "soil_oc_pct": 27.0, "soil_clay_pct": 3.0, "soil_silt_pct": 51.0, "soil_fe_mg_kg": 6500.0, "soil_al_mg_kg": 1730.0, "soil_mn_mg_kg": 560.0, "soil_caco3_pct": 0.2, "soil_doc_mg_l": 180.0, "soil_ssa_m2_g": 0.5},
    "BRA soil": {"soil_id": "BRA", "soil_pH": 5.7, "soil_oc_pct": 32.0, "soil_clay_pct": 2.0, "soil_silt_pct": 63.0, "soil_fe_mg_kg": 12400.0, "soil_al_mg_kg": 1030.0, "soil_mn_mg_kg": 600.0, "soil_caco3_pct": 2.0, "soil_doc_mg_l": 175.0, "soil_ssa_m2_g": 0.6},
    "DUBLIN soil": {"soil_id": "DUBLIN", "soil_pH": 5.7, "soil_oc_pct": 39.0, "soil_clay_pct": 1.3, "soil_silt_pct": 78.0, "soil_fe_mg_kg": 10600.0, "soil_al_mg_kg": 170.0, "soil_mn_mg_kg": 1440.0, "soil_caco3_pct": 1.6, "soil_doc_mg_l": 290.0, "soil_ssa_m2_g": 0.6},
    "KOM soil": {"soil_id": "KOM", "soil_pH": 5.7, "soil_oc_pct": 41.0, "soil_clay_pct": 1.1, "soil_silt_pct": 79.0, "soil_fe_mg_kg": 19700.0, "soil_al_mg_kg": 480.0, "soil_mn_mg_kg": 390.0, "soil_caco3_pct": 0.5, "soil_doc_mg_l": 190.0, "soil_ssa_m2_g": 0.8},
}

CHAIN_FEATURES = {
    "PFBA": {"chain_length_cf2": 3, "functional_group": "carboxylate"},
    "PFBS": {"chain_length_cf2": 4, "functional_group": "sulfonate"},
    "PFHxA": {"chain_length_cf2": 5, "functional_group": "carboxylate"},
    "PFHxS": {"chain_length_cf2": 6, "functional_group": "sulfonate"},
    "PFOA": {"chain_length_cf2": 7, "functional_group": "carboxylate"},
    "PFNA": {"chain_length_cf2": 8, "functional_group": "carboxylate"},
    "PFOS": {"chain_length_cf2": 8, "functional_group": "sulfonate"},
    "PFDoA": {"chain_length_cf2": 11, "functional_group": "carboxylate"},
}

INITIAL_CONC = {
    "ALM": {"PFBA": 30, "PFBS": 30, "PFHxA": 35, "PFHxS": 50, "PFOA": 50, "PFNA": 60, "PFOS": 170, "PFDoA": 330},
    "DELTA2": {"PFBA": 30, "PFBS": 30, "PFHxA": 35, "PFHxS": 50, "PFOA": 50, "PFNA": 170, "PFOS": 170, "PFDoA": 500},
    "OVI01": {"PFBA": 30, "PFBS": 30, "PFHxA": 35, "PFHxS": 50, "PFOA": 50, "PFNA": 170, "PFOS": 170, "PFDoA": 500},
    "UIAR": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
    "BRA": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
    "DUBLIN": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
    "KOM": {"PFBA": 30, "PFBS": 50, "PFHxA": 50, "PFHxS": 140, "PFOA": 150, "PFNA": 570, "PFOS": 670, "PFDoA": 1000},
}


def main() -> None:
    soil_df = pd.DataFrame([{"matrix_name": k, **v, "soil_silt_clay_pct": v["soil_clay_pct"] + v["soil_silt_pct"]} for k, v in SOIL_PROPS.items()])
    soil_path = MODEL_DATA_DIR / "fabregat_2021_soil_properties_v1.csv"
    soil_df.to_csv(soil_path, index=False, encoding="utf-8-sig")

    behavior = pd.read_csv(MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv")
    behavior = behavior[behavior["pmid"] == 34418616].copy()
    behavior = behavior.merge(soil_df, on="matrix_name", how="left")
    behavior["soil_id"] = behavior["matrix_name"].str.replace(" soil", "", regex=False)
    behavior["initial_concentration_ng_ml"] = behavior.apply(
        lambda row: INITIAL_CONC[row["soil_id"]][row["pfas_name"]],
        axis=1,
    )
    behavior["chain_length_cf2"] = behavior["pfas_name"].map(lambda x: CHAIN_FEATURES[x]["chain_length_cf2"])
    behavior["functional_group"] = behavior["pfas_name"].map(lambda x: CHAIN_FEATURES[x]["functional_group"])
    behavior["logKd"] = behavior["value_single"].map(lambda x: round(math.log10(x), 4))

    out_cols = [
        "pmid",
        "doi",
        "paper_title",
        "journal",
        "year",
        "pfas_name",
        "functional_group",
        "chain_length_cf2",
        "matrix_name",
        "soil_id",
        "value_single",
        "logKd",
        "initial_concentration_ng_ml",
        "soil_pH",
        "soil_oc_pct",
        "soil_clay_pct",
        "soil_silt_pct",
        "soil_silt_clay_pct",
        "soil_fe_mg_kg",
        "soil_al_mg_kg",
        "soil_mn_mg_kg",
        "soil_caco3_pct",
        "soil_doc_mg_l",
        "soil_ssa_m2_g",
        "condition_note",
        "source_locator",
    ]
    behavior = behavior[out_cols].rename(columns={"value_single": "Kd"})
    exp_path = MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1.csv"
    behavior.to_csv(exp_path, index=False, encoding="utf-8-sig")

    summary = {
        "soil_rows": int(len(soil_df)),
        "experiment_rows": int(len(behavior)),
        "pfas_count": int(behavior["pfas_name"].nunique()),
        "soil_count": int(behavior["soil_id"].nunique()),
    }
    (MODEL_DATA_DIR / "fabregat_2021_experiment_table_v1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

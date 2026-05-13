from __future__ import annotations

import io
import json

import pandas as pd

from project_paths import RAW_TABLES_DIR


DATA_TSV = """pmid	doi	paper_title	journal	year	pfas_name	matrix_name	matrix_class	endpoint_name	value_min	value_max	value_single	log_value_min	log_value_max	log_value_single	unit	condition_note	source_locator	extraction_basis	source_text
25531590	10.1016/j.scitotenv.2014.12.017	Sorption behaviour of perfluoroalkyl substances in soils.	Science of the Total Environment	2015	PFOS	soil	soil	Kd	19.0	295.0				mL g-1	range reported in abstract	Abstract	manual_from_abstract	PFOS Kd 19-295
25531590	10.1016/j.scitotenv.2014.12.017	Sorption behaviour of perfluoroalkyl substances in soils.	Science of the Total Environment	2015	PFOA	soil	soil	Kd	2.2	38.0				mL g-1	range reported in abstract	Abstract	manual_from_abstract	PFOA Kd 2.2-38
25531590	10.1016/j.scitotenv.2014.12.017	Sorption behaviour of perfluoroalkyl substances in soils.	Science of the Total Environment	2015	PFBS	soil	soil	Kd	0.4	6.8				mL g-1	range reported in abstract	Abstract	manual_from_abstract	PFBS Kd 0.4-6.8
36894086	10.1016/j.scitotenv.2023.162668	Influence of grain size, organic carbon and organic matter residue content on the sorption of per- and polyfluoroalkyl substances in aqueous film forming foam contaminated soils - Implications for remediation using soil washing.	Science of the Total Environment	2023	mixed_19_PFAS	bulk soil	soil	Kd	0.2	138.0		-0.8	2.14		L kg-1	non-spiked in situ bulk soil values	Abstract	manual_from_abstract	bulk soil Kd 0.2-138; logKd -0.8-2.14
36894086	10.1016/j.scitotenv.2023.162668	Influence of grain size, organic carbon and organic matter residue content on the sorption of per- and polyfluoroalkyl substances in aqueous film forming foam contaminated soils - Implications for remediation using soil washing.	Science of the Total Environment	2023	PFOS	silt_and_clay_<0.063mm	soil_fraction	Kd			17.1			1.23	L kg-1	soil fraction specific value	Abstract	manual_from_abstract	PFOS silt/clay Kd 17.1 logKd 1.23
36894086	10.1016/j.scitotenv.2023.162668	Influence of grain size, organic carbon and organic matter residue content on the sorption of per- and polyfluoroalkyl substances in aqueous film forming foam contaminated soils - Implications for remediation using soil washing.	Science of the Total Environment	2023	PFOS	gravel_4_to_8mm	soil_fraction	Kd			0.6			-0.25	L kg-1	soil fraction specific value	Abstract	manual_from_abstract	PFOS gravel Kd 0.6 logKd -0.25
36894086	10.1016/j.scitotenv.2023.162668	Influence of grain size, organic carbon and organic matter residue content on the sorption of per- and polyfluoroalkyl substances in aqueous film forming foam contaminated soils - Implications for remediation using soil washing.	Science of the Total Environment	2023	PFOS	SOMR_fraction	soil_fraction	Kd			116.6			2.07	L kg-1	highest PFOS value in SOMR fraction	Abstract	manual_from_abstract	PFOS SOMR Kd 116.6 logKd 2.07
36894086	10.1016/j.scitotenv.2023.162668	Influence of grain size, organic carbon and organic matter residue content on the sorption of per- and polyfluoroalkyl substances in aqueous film forming foam contaminated soils - Implications for remediation using soil washing.	Science of the Total Environment	2023	PFOS	gravel_fraction	soil_fraction	Koc			6.9			0.84	L kg-1_oc	fraction-specific Koc	Abstract	manual_from_abstract	PFOS gravel Koc 6.9 logKoc 0.84
36894086	10.1016/j.scitotenv.2023.162668	Influence of grain size, organic carbon and organic matter residue content on the sorption of per- and polyfluoroalkyl substances in aqueous film forming foam contaminated soils - Implications for remediation using soil washing.	Science of the Total Environment	2023	PFOS	silt_and_clay_fraction	soil_fraction	Koc			1906.0			3.28	L kg-1_oc	fraction-specific Koc	Abstract	manual_from_abstract	PFOS silt/clay Koc 1906 logKoc 3.28
33951857	10.1016/j.jhazmat.2021.125177	Legacy and emerging per- and polyfluoroalkyl substances (PFASs) in Dagang Oilfield: Multimedia distribution and contributions of unknown precursors.	Journal of Hazardous Materials	2021	mixed_PFOA_PFOS_OBS_6:2_FTAB	surface_water_to_sediment	sediment	logKd	1.3	2.2				dimensionless_log	field log Kd reported in abstract	Abstract	manual_from_abstract	field logKd 1.3-2.2
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	AFP44	aquifer_sediment	Kd			0.23			cm3 g-1	column experiment; PFOS input 10 mg/L	Table 3	manual_from_fulltext_table	AFP44 Kd 0.23
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	AFP44	aquifer_sediment	Koc						2.6	L kg-1_oc	column experiment; PFOS input 10 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	AFP44 logKoc 2.6
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Borden	aquifer_sediment	Kd			0.18			cm3 g-1	column experiment; PFOS input 10 mg/L	Table 3	manual_from_fulltext_table	Borden Kd 0.18
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Borden	aquifer_sediment	Koc						2.8	L kg-1_oc	column experiment; PFOS input 10 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	Borden logKoc 2.8
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Borden_replicate_a	aquifer_sediment	Kd			0.14			cm3 g-1	column experiment replicate; PFOS input 10 mg/L	Table 3	manual_from_fulltext_table	Bordena Kd 0.14
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Borden_replicate_a	aquifer_sediment	Koc						2.7	L kg-1_oc	column experiment replicate; PFOS input 10 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	Bordena logKoc 2.7
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Borden	aquifer_sediment	Kd			0.89			cm3 g-1	column experiment; PFOS input 0.1 mg/L	Table 3	manual_from_fulltext_table	Borden low-conc Kd 0.89
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Borden	aquifer_sediment	Koc						3.5	L kg-1_oc	column experiment; PFOS input 0.1 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	Borden low-conc logKoc 3.5
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford	aquifer_sediment	Kd			0.64			cm3 g-1	column experiment; PFOS input 10 mg/L	Table 3	manual_from_fulltext_table	Hanford Kd 0.64
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford	aquifer_sediment	Koc						3.0	L kg-1_oc	column experiment; PFOS input 10 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	Hanford logKoc 3.0
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford_replicate_a	aquifer_sediment	Kd			0.64			cm3 g-1	column experiment replicate; PFOS input 10 mg/L	Table 3	manual_from_fulltext_table	Hanforda Kd 0.64
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford_replicate_a	aquifer_sediment	Koc						3.0	L kg-1_oc	column experiment replicate; PFOS input 10 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	Hanforda logKoc 3.0
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford	aquifer_sediment	Kd			0.99			cm3 g-1	column experiment; PFOS input 0.04 mg/L	Table 3	manual_from_fulltext_table	Hanford low-conc Kd 0.99
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford	aquifer_sediment	Koc						3.2	L kg-1_oc	column experiment; PFOS input 0.04 mg/L; source reported log Koc	Table 3	manual_from_fulltext_table	Hanford low-conc logKoc 3.2
33740555	10.1016/j.scitotenv.2021.146444	Transport of PFOS in aquifer sediment: Transport behavior and a distributed-sorption model.	Science of the Total Environment	2021	PFOS	Hanford_treated	aquifer_sediment	Kd			0.12			cm3 g-1	column experiment; organic carbon removed; PFOS input 10 mg/L	Table 3	manual_from_fulltext_table	Hanford treated Kd 0.12
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Borden aquifer sediment	aquifer_sediment	Kd			0.4			cm3 g-1	co-transport; PFOS 0.1 mg/L; Cr(VI) 30 mg/L	Table 1	manual_from_fulltext_table	Borden co-transport Kd 0.4
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Borden aquifer sediment	aquifer_sediment	Kd			0.9			cm3 g-1	PFOS only; PFOS 0.1 mg/L	Table 1	manual_from_fulltext_table	Borden PFOS-only Kd 0.9
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Borden aquifer sediment_replicate	aquifer_sediment	Kd			0.7			cm3 g-1	co-transport alternate run; PFOS 0.1 mg/L; Cr(VI) 30 mg/L	Table 1	manual_from_fulltext_table	Borden co-transport Kd 0.7
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Vinton soil	soil	Kd			1.5			cm3 g-1	PFOS only; PFOS 0.1 mg/L	Table 1	manual_from_fulltext_table	Vinton PFOS-only Kd 1.5
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Vinton soil	soil	Kd			0.8			cm3 g-1	co-transport; PFOS 0.1 mg/L; Cr(VI) 0.3 mg/L	Table 1	manual_from_fulltext_table	Vinton low-Cr Kd 0.8
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Eustis soil	soil	Kd			1.4			cm3 g-1	co-transport; PFOS 0.1 mg/L; Cr(VI) 30 mg/L	Table 1	manual_from_fulltext_table	Eustis co-transport Kd 1.4
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Eustis soil	soil	Kd			1.9			cm3 g-1	PFOS only; PFOS 0.1 mg/L	Table 1	manual_from_fulltext_table	Eustis PFOS-only Kd 1.9
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Eustis soil	soil	Kd			0.25			cm3 g-1	co-transport; PFOS 30 mg/L; Cr(VI) 30 mg/L	Table 1	manual_from_fulltext_table	Eustis high-PFOS co-transport Kd 0.25
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOS	Eustis soil	soil	Kd			0.4			cm3 g-1	PFOS only; PFOS 30 mg/L	Table 1	manual_from_fulltext_table	Eustis high-PFOS Kd 0.4
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOA	Eustis soil	soil	Kd			0.1			cm3 g-1	co-transport; PFOA 30 mg/L; Cr(VI) 30 mg/L	Table 1	manual_from_fulltext_table	Eustis PFOA co-transport Kd 0.1
34392202	10.1016/j.chemosphere.2021.131834	The Co-Transport of PFAS and Cr(VI) in porous media.	Chemosphere	2022	PFOA	Eustis soil	soil	Kd			0.1			cm3 g-1	PFOA only; PFOA 30 mg/L	Table 1	manual_from_fulltext_table	Eustis PFOA-only Kd 0.1
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand	sand	Kd			0.27			L kg-1	no bacteria inoculation	Table 2	manual_from_fulltext_table	sand Kd 0.27
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_pseudomonas	sand	Kd			0.32			L kg-1	Pseudomonas aeruginosa; inoculation 1 day	Table 2	manual_from_fulltext_table	Pseudomonas 1d Kd 0.32
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_pseudomonas_replicate	sand	Kd			0.34			L kg-1	Pseudomonas aeruginosa; inoculation 1 day; replicate	Table 2	manual_from_fulltext_table	Pseudomonas 1d replicate Kd 0.34
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_pseudomonas	sand	Kd			0.59			L kg-1	Pseudomonas aeruginosa; inoculation 3 days	Table 2	manual_from_fulltext_table	Pseudomonas 3d Kd 0.59
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_pseudomonas_replicate	sand	Kd			0.57			L kg-1	Pseudomonas aeruginosa; inoculation 3 days; replicate	Table 2	manual_from_fulltext_table	Pseudomonas 3d replicate Kd 0.57
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_bacillus	sand	Kd			0.33			L kg-1	Bacillus subtilis; inoculation 1 day	Table 2	manual_from_fulltext_table	Bacillus 1d Kd 0.33
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_bacillus_replicate	sand	Kd			0.33			L kg-1	Bacillus subtilis; inoculation 1 day; replicate	Table 2	manual_from_fulltext_table	Bacillus 1d replicate Kd 0.33
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_bacillus	sand	Kd			0.59			L kg-1	Bacillus subtilis; inoculation 3 days	Table 2	manual_from_fulltext_table	Bacillus 3d Kd 0.59
37499541	10.1016/j.watres.2023.120350	Potential impact of bacteria on the transport of PFAS in porous media.	Water Research	2023	PFOS	quartz_sand_bacillus_replicate	sand	Kd			0.62			L kg-1	Bacillus subtilis; inoculation 3 days; replicate	Table 2	manual_from_fulltext_table	Bacillus 3d replicate Kd 0.62
41417668	10.1021/acs.est.5c08377	Sorption of Anionic and Zwitterionic Per- and Polyfluoroalkyl Substances Present in Legacy Aqueous Film-Forming Foams.	Environmental Science & Technology	2026	PFPeS	Korsemeyer soil	soil	Koc			28.4			L kg-1_oc	C5 PFAS example in Korsemeyer soil (foc 1.8%)	Full text example near Table S6	manual_from_fulltext_example	Korsemeyer PFPeS Koc 28.4
41417668	10.1021/acs.est.5c08377	Sorption of Anionic and Zwitterionic Per- and Polyfluoroalkyl Substances Present in Legacy Aqueous Film-Forming Foams.	Environmental Science & Technology	2026	SPrAmPr-FPeSAPrS	Korsemeyer soil	soil	Koc			59.7			L kg-1_oc	C5 PFAS example in Korsemeyer soil (foc 1.8%)	Full text example near Table S6	manual_from_fulltext_example	Korsemeyer SPrAmPr-FPeSAPrS Koc 59.7
41417668	10.1021/acs.est.5c08377	Sorption of Anionic and Zwitterionic Per- and Polyfluoroalkyl Substances Present in Legacy Aqueous Film-Forming Foams.	Environmental Science & Technology	2026	SPrAmPr-FPeSA	Korsemeyer soil	soil	Koc			218.0			L kg-1_oc	C5 PFAS example in Korsemeyer soil (foc 1.8%)	Full text example near Table S6	manual_from_fulltext_example	Korsemeyer SPrAmPr-FPeSA Koc 218
41417668	10.1021/acs.est.5c08377	Sorption of Anionic and Zwitterionic Per- and Polyfluoroalkyl Substances Present in Legacy Aqueous Film-Forming Foams.	Environmental Science & Technology	2026	diOHPrAm-MeOHPr-FPeSAPrS	Korsemeyer soil	soil	Koc			333.0			L kg-1_oc	C5 PFAS example in Korsemeyer soil (foc 1.8%)	Full text example near Table S6	manual_from_fulltext_example	Korsemeyer diOHPrAm-MeOHPr-FPeSAPrS Koc 333
41417668	10.1021/acs.est.5c08377	Sorption of Anionic and Zwitterionic Per- and Polyfluoroalkyl Substances Present in Legacy Aqueous Film-Forming Foams.	Environmental Science & Technology	2026	diOHPrAm-MeOHPr-FPeSA	Korsemeyer soil	soil	Koc			3500.0			L kg-1_oc	C5 PFAS example in Korsemeyer soil (foc 1.8%)	Full text example near Table S6	manual_from_fulltext_example	Korsemeyer diOHPrAm-MeOHPr-FPeSA Koc 3500
41417668	10.1021/acs.est.5c08377	Sorption of Anionic and Zwitterionic Per- and Polyfluoroalkyl Substances Present in Legacy Aqueous Film-Forming Foams.	Environmental Science & Technology	2026	diOHPrAm-MeOHPr-FPrSA	23_soils_range	soil_multi	logKd	-1.60	2.11				dimensionless_log	range across 23 soils	Full text example near Table S6	manual_from_fulltext_example	diOHPrAm-MeOHPr-FPrSA logKd -1.60 to 2.11
"""


def repair_shifted_rows(df: pd.DataFrame) -> pd.DataFrame:
    valid_bases = {
        "manual_from_abstract",
        "manual_from_fulltext_table",
        "manual_from_fulltext_example",
    }
    mask = df["source_text"].isna() & df["extraction_basis"].notna() & ~df["extraction_basis"].isin(valid_bases)
    if mask.any():
        df.loc[mask, "source_text"] = df.loc[mask, "extraction_basis"]
        df.loc[mask, "extraction_basis"] = df.loc[mask, "source_locator"]
        df.loc[mask, "source_locator"] = df.loc[mask, "condition_note"]
        df.loc[mask, "condition_note"] = df.loc[mask, "unit"]
        df.loc[mask, "unit"] = df.loc[mask, "log_value_single"]
        df.loc[mask, "log_value_single"] = pd.NA
    return df


def main() -> None:
    df = pd.read_csv(io.StringIO(DATA_TSV), sep="\t")
    df = repair_shifted_rows(df)
    out_csv = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v2.csv"
    out_xlsx = RAW_TABLES_DIR / "pfas_behavior_seed_manual_v2.xlsx"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="SeedBehaviorRaw", index=False)

    summary = {
        "row_count": int(len(df)),
        "paper_count": int(df["pmid"].nunique()),
        "endpoint_counts": df["endpoint_name"].value_counts().to_dict(),
        "matrix_counts": df["matrix_class"].value_counts().to_dict(),
        "journal_counts": df["journal"].value_counts().to_dict(),
    }
    (RAW_TABLES_DIR / "pfas_behavior_seed_manual_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

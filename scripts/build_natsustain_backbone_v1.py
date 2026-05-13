from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from natsustain_plot_style import CLUSTER_COLORS, COVERAGE_COLORS, DOUBLE_COL_TALL, apply_natsustain_style, style_axis
from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR, PROCESSED_DIR, PROJECT_DIR


DESCRIPTOR_INPUT = PROCESSED_DIR / "pfas_descriptor_master_v2.csv"
BEHAVIOR_STRICT_INPUT = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv"
BEHAVIOR_EXPLORATORY_INPUT = MODEL_DATA_DIR / "pfas_behavior_model_candidates_exploratory_v2.csv"
HAZARD_INPUT = MODEL_DATA_DIR / "pfas_hazard_model_ready_v1.csv"
SCREENING_INPUT = MODEL_DATA_DIR / "pfas_screening_library_v1.csv"
PHYSCHEM_INPUT = MODEL_DATA_DIR / "pfas_physchem_model_matrix_v1.csv"
TOXICITY_PATHWAY_INPUT = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v2.csv"
BCF_BAF_INPUT = MODEL_DATA_DIR / "pfas_bcf_baf_model_matrix_v1.csv"

MASTER_POLICY_INDEX_CSV = PROCESSED_DIR / "pfas_master_policy_index_v1.csv"
MASTER_POLICY_INDEX_XLSX = PROCESSED_DIR / "pfas_master_policy_index_v1.xlsx"
MASTER_POLICY_INDEX_SUMMARY = PROCESSED_DIR / "pfas_master_policy_index_v1_summary.json"

COVERAGE_MATRIX_CSV = PROCESSED_DIR / "pfas_data_coverage_matrix_v1.csv"
COVERAGE_MATRIX_XLSX = PROCESSED_DIR / "pfas_data_coverage_matrix_v1.xlsx"
COVERAGE_MATRIX_SUMMARY = PROCESSED_DIR / "pfas_data_coverage_matrix_v1_summary.json"

EXPOSURE_MATRIX_CSV = MODEL_DATA_DIR / "pfas_exposure_model_matrix_v1.csv"
EXPOSURE_MATRIX_XLSX = MODEL_DATA_DIR / "pfas_exposure_model_matrix_v1.xlsx"
TOXICITY_MATRIX_CSV = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v1.csv"
TOXICITY_MATRIX_XLSX = MODEL_DATA_DIR / "pfas_toxicity_model_matrix_v1.xlsx"

RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure1_v1"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
SUMMARY_JSON = RESULT_DIR / "summary.json"

NUMERIC_FEATURES = [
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
    "f_to_c_ratio",
    "has_carboxylate_motif",
    "has_sulfonate_motif",
    "has_ether_motif",
    "has_alcohol_motif",
]

MANUAL_ALIAS = {
    "PFBA": "PFBA",
    "PFBS": "PFBS",
    "PFHXA": "PFHxA",
    "PFHXS": "PFHxS",
    "PFOA": "PFOA",
    "PFNA": "PFNA",
    "PFOS": "PFOS",
    "PFDOA": "PFDoA",
    "PFPES": "PFPeS",
}

EXPOSURE_COLUMNS = [
    "dtxsid",
    "preferredName",
    "casrn",
    "common_abbreviation",
    "family_hint",
    "structural_class",
    "endpoint_domain",
    "endpoint_group",
    "endpoint_name",
    "endpoint_value",
    "endpoint_unit",
    "source_scope",
    "source_type",
    "measurement_type",
    "quality_tier",
    "is_experimental",
    "is_estimated",
    "data_available_flag",
]

LEGACY_REGULATED = {
    "PFOS",
    "PFOA",
    "PFHxS",
    "PFNA",
    "PFDA",
    "PFDoA",
}

SHORT_CHAIN_OR_REPLACEMENT = {
    "PFBS",
    "PFBA",
    "PFHxA",
    "PFPeA",
    "PFPrA",
    "PFPeS",
}

CANONICAL_SPOTLIGHT_NAMES = {
    "PFOS": "Perfluorooctanesulfonic acid",
    "PFOA": "Perfluorooctanoic acid",
    "PFHxS": "Perfluorohexanesulfonic acid",
    "PFNA": "Perfluorononanoic acid",
    "PFDA": "Perfluorodecanoic acid",
    "PFDoA": "Perfluorododecanoic acid",
    "PFBS": "Perfluorobutanesulfonic acid",
    "PFBA": "Perfluorobutanoic acid",
    "PFHxA": "Perfluorohexanoic acid",
    "PFPeA": "Perfluoropentanoic acid",
    "PFPrA": "Perfluoropropanoic acid",
}

MISSING_SPOTLIGHTS = [
    {"label": "GenX", "category": "replacement_not_in_master"},
    {"label": "ADONA", "category": "replacement_not_in_master"},
    {"label": "F-53B", "category": "replacement_not_in_master"},
]

PANEL_A_PALETTE = COVERAGE_COLORS

PANEL_B_PALETTE = {
    "legacy_regulated": "#b22222",
    "short_chain_or_replacement": "#1b7f79",
}

SPOTLIGHT_LABEL_OFFSETS = {
    "PFOS": (12, 10),
    "PFHxS": (-24, 11),
    "PFBS": (-24, -13),
    "PFOA": (10, -12),
    "PFNA": (10, 10),
    "PFDA": (11, 13),
    "PFDoA": (12, -11),
    "PFHxA": (10, 11),
    "PFBA": (-22, -10),
    "PFPeA": (-20, 10),
    "PFPrA": (-18, -10),
}

COVERAGE_CLASS_ORDER = [
    "high-confidence both",
    "both exposure and toxicity",
    "exposure only",
    "toxicity only",
    "no data",
]


@dataclass(frozen=True)
class SpotlightRecord:
    label: str
    category: str


def normalize_key(value: object) -> str:
    return (
        str(value or "")
        .strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
        .replace(":", "")
        .replace(",", "")
        .replace("(", "")
        .replace(")", "")
    )


def build_name_lookup(descriptor_df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    preferred_map = {normalize_key(name): idx for idx, name in descriptor_df["preferredName"].fillna("").items()}
    abbr_map = {
        normalize_key(name): idx
        for idx, name in descriptor_df["common_abbreviation"].fillna("").items()
        if str(name).strip()
    }
    return preferred_map, abbr_map


def resolve_compound_to_master(
    descriptor_df: pd.DataFrame,
    compound_name: str,
    preferred_map: dict[str, int],
    abbr_map: dict[str, int],
) -> tuple[object, str]:
    normalized = normalize_key(compound_name)
    manual_key = normalize_key(MANUAL_ALIAS.get(str(compound_name).upper(), compound_name))
    if normalized in abbr_map:
        return descriptor_df.loc[abbr_map[normalized], "dtxsid"], "common_abbreviation"
    if normalized in preferred_map:
        return descriptor_df.loc[preferred_map[normalized], "dtxsid"], "preferred_name"
    if manual_key in abbr_map:
        return descriptor_df.loc[abbr_map[manual_key], "dtxsid"], "manual_alias_abbreviation"
    if manual_key in preferred_map:
        return descriptor_df.loc[preferred_map[manual_key], "dtxsid"], "manual_alias_preferred_name"
    return pd.NA, "unmatched"


def to_bool_int(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(int)


def map_behavior_records(
    behavior_df: pd.DataFrame,
    descriptor_df: pd.DataFrame,
    source_scope: str,
) -> pd.DataFrame:
    preferred_map, abbr_map = build_name_lookup(descriptor_df)
    out = behavior_df.copy()
    mapped = out["pfas_name"].apply(lambda x: resolve_compound_to_master(descriptor_df, x, preferred_map, abbr_map))
    out[["dtxsid", "name_match_type"]] = pd.DataFrame(mapped.tolist(), index=out.index)
    out = out.merge(
        descriptor_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "family_hint", "structural_class"]],
        on="dtxsid",
        how="left",
    )
    out["endpoint_domain"] = "environmental_exposure"
    out["source_scope"] = source_scope
    out["source_type"] = "literature_manual_extraction"
    out["measurement_type"] = "experimental"
    out["is_experimental"] = True
    out["is_estimated"] = False
    out["quality_tier"] = np.where(source_scope == "strict", "A", "B")
    out["endpoint_value"] = out["value_single"].fillna(out["value_midpoint"])
    out["endpoint_unit"] = out["unit_canonical"].fillna(out["source_unit"]) if "unit_canonical" in out.columns else out["unit_canonical"]
    return out


def normalize_behavior_exposure(behavior_df: pd.DataFrame, descriptor_df: pd.DataFrame, source_scope: str) -> pd.DataFrame:
    mapped = map_behavior_records(behavior_df, descriptor_df, source_scope)
    mapped["endpoint_group"] = "sorption"
    mapped["source_record_id"] = mapped["record_id"]
    mapped["data_available_flag"] = mapped["dtxsid"].notna()
    mapped["endpoint_unit"] = mapped["unit_canonical"].fillna(mapped["source_unit"])
    return mapped[
        [
            *EXPOSURE_COLUMNS,
            "value_kind",
            "unit_canonical",
            "source_unit",
            "matrix_name",
            "matrix_class",
            "condition_note",
            "source_record_id",
            "pmid",
            "doi",
            "paper_title",
            "name_match_type",
        ]
    ].copy()


def normalize_physchem_exposure(physchem_df: pd.DataFrame) -> pd.DataFrame:
    out = physchem_df.copy()
    out["source_scope"] = np.where(out["preferred_data_kind"].eq("experimental"), "official_experimental", "official_predicted")
    out["data_available_flag"] = out["endpoint_value"].notna()
    for column in EXPOSURE_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    extra_columns = [column for column in out.columns if column not in EXPOSURE_COLUMNS]
    return out[EXPOSURE_COLUMNS + extra_columns].copy()


def normalize_bcf_baf_exposure(bcf_baf_df: pd.DataFrame) -> pd.DataFrame:
    out = bcf_baf_df.copy()
    if out.empty:
        return out
    out["family_hint"] = pd.NA
    out["source_scope"] = "ecotox_probe"
    out["data_available_flag"] = out["endpoint_value"].notna()
    for column in EXPOSURE_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA
    extra_columns = [column for column in out.columns if column not in EXPOSURE_COLUMNS]
    return out[EXPOSURE_COLUMNS + extra_columns].copy()


def build_exposure_matrix(
    descriptor_df: pd.DataFrame,
    strict_df: pd.DataFrame,
    exploratory_df: pd.DataFrame,
    physchem_df: pd.DataFrame,
    bcf_baf_df: pd.DataFrame,
) -> pd.DataFrame:
    blocks = [
        normalize_behavior_exposure(strict_df, descriptor_df, "strict"),
        normalize_behavior_exposure(exploratory_df, descriptor_df, "exploratory"),
        normalize_physchem_exposure(physchem_df),
    ]
    if not bcf_baf_df.empty:
        blocks.append(normalize_bcf_baf_exposure(bcf_baf_df))
    out = pd.concat(blocks, ignore_index=True, sort=False)
    return out


def build_toxicity_matrix(pathway_df: pd.DataFrame) -> pd.DataFrame:
    return pathway_df.copy()


def pick_spotlight_row(df: pd.DataFrame, abbreviation: str) -> pd.Series | None:
    candidates = df.loc[df["common_abbreviation"].eq(abbreviation)].copy()
    if candidates.empty:
        return None
    canonical_name = CANONICAL_SPOTLIGHT_NAMES.get(abbreviation)
    if canonical_name:
        exact_name_hits = candidates.loc[candidates["preferredName"].eq(canonical_name)].copy()
        if not exact_name_hits.empty:
            candidates = exact_name_hits
    preferred_name_lower = candidates["preferredName"].fillna("").str.lower()
    exact_like = ~preferred_name_lower.str.contains("2h-|3h-|4h-|5h-|6h-|7h-|8h-|9h-|chloro|tetrachloro")
    candidates["exact_like"] = exact_like.astype(int)
    candidates["qc_rank"] = pd.to_numeric(candidates["qcLevel"], errors="coerce").fillna(99)
    candidates = candidates.sort_values(
        ["exact_like", "is_priority_75", "valid_smiles_for_rdkit", "qc_rank", "activeAssays"],
        ascending=[False, False, False, True, False],
    )
    return candidates.iloc[0]


def add_policy_labels(master_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out = master_df.copy()
    out["regulatory_status"] = np.where(out["is_priority_75"].fillna(False), "epa_priority_75", "epa_inventory_only")
    out["spotlight_category"] = "not_spotlight"
    out.loc[out["common_abbreviation"].isin(LEGACY_REGULATED), "spotlight_category"] = "legacy_regulated"
    out.loc[out["common_abbreviation"].isin(SHORT_CHAIN_OR_REPLACEMENT), "spotlight_category"] = "short_chain_or_replacement"
    out["is_spotlight"] = out["spotlight_category"].ne("not_spotlight")

    spotlight_rows = []
    for label in sorted(LEGACY_REGULATED | SHORT_CHAIN_OR_REPLACEMENT):
        row = pick_spotlight_row(out, label)
        if row is None:
            continue
        spotlight_rows.append(
            {
                "label": label,
                "category": row["spotlight_category"],
                "dtxsid": row["dtxsid"],
                "preferredName": row["preferredName"],
                "casrn": row["casrn"],
                "common_abbreviation": row["common_abbreviation"],
            }
        )

    spotlight_df = pd.DataFrame(spotlight_rows).sort_values(["category", "label"]).reset_index(drop=True)
    missing_df = pd.DataFrame(MISSING_SPOTLIGHTS)
    return out, spotlight_df, missing_df


def build_coverage_matrix(
    master_df: pd.DataFrame,
    exposure_df: pd.DataFrame,
    toxicity_df: pd.DataFrame,
    screening_df: pd.DataFrame,
) -> pd.DataFrame:
    exposure_nonnull = exposure_df.loc[exposure_df["dtxsid"].notna()].copy()
    sorption_summary = (
        exposure_nonnull.loc[exposure_nonnull["endpoint_group"].eq("sorption")]
        .groupby("dtxsid")
        .agg(
            sorption_record_count=("endpoint_value", "count"),
            sorption_strict_count=("source_scope", lambda s: int((s == "strict").sum())),
            sorption_unique_studies=("pmid", "nunique"),
        )
        .reset_index()
    )
    physchem_summary = (
        exposure_nonnull.loc[exposure_nonnull["endpoint_group"].eq("physicochemical_property")]
        .pivot_table(
            index="dtxsid",
            columns="endpoint_name",
            values="endpoint_value",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    if not physchem_summary.empty:
        physchem_summary = physchem_summary.rename(
            columns={
                "water_solubility": "water_solubility_record_count",
                "vapor_pressure": "vapor_pressure_record_count",
                "log_kow": "log_kow_record_count",
                "henrys_law_constant": "henrys_law_record_count",
            }
        )
    physchem_experimental_summary = (
        exposure_nonnull.loc[
            exposure_nonnull["endpoint_group"].eq("physicochemical_property") & exposure_nonnull["is_experimental"].fillna(False)
        ]
        .pivot_table(
            index="dtxsid",
            columns="endpoint_name",
            values="endpoint_value",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    if not physchem_experimental_summary.empty:
        physchem_experimental_summary = physchem_experimental_summary.rename(
            columns={
                "water_solubility": "water_solubility_experimental_count",
                "vapor_pressure": "vapor_pressure_experimental_count",
                "log_kow": "log_kow_experimental_count",
                "henrys_law_constant": "henrys_law_experimental_count",
            }
        )
    bcf_baf_summary = (
        exposure_nonnull.loc[exposure_nonnull["endpoint_group"].eq("bioaccumulation")]
        .groupby("dtxsid")
        .agg(bcf_baf_record_count=("endpoint_value", "count"))
        .reset_index()
    )

    toxicity_summary = (
        toxicity_df.groupby("dtxsid")
        .agg(
            toxicity_summary_rows=("endpoint_value", "count"),
            toxicity_proxy_max=("endpoint_value", "max"),
            toxicity_pathway_count=("pathway_group", "nunique"),
        )
        .reset_index()
    )

    screening_flags = screening_df[["dtxsid", "has_toxcast_signal", "totalAssays", "activeAssays", "hazard_proxy_primary"]].copy()

    out = master_df.merge(sorption_summary, on="dtxsid", how="left")
    out = out.merge(physchem_summary, on="dtxsid", how="left")
    out = out.merge(physchem_experimental_summary, on="dtxsid", how="left")
    out = out.merge(bcf_baf_summary, on="dtxsid", how="left")
    out = out.merge(toxicity_summary, on="dtxsid", how="left")
    out = out.merge(screening_flags, on="dtxsid", how="left", suffixes=("", "_screen"))

    for column in [
        "water_solubility_record_count",
        "vapor_pressure_record_count",
        "log_kow_record_count",
        "henrys_law_record_count",
        "water_solubility_experimental_count",
        "vapor_pressure_experimental_count",
        "log_kow_experimental_count",
        "henrys_law_experimental_count",
        "bcf_baf_record_count",
    ]:
        if column not in out.columns:
            out[column] = 0

    out["has_sorption_data"] = out["sorption_record_count"].fillna(0).gt(0)
    out["has_sorption_strict_data"] = out["sorption_strict_count"].fillna(0).gt(0)
    out["has_bcf_baf_data"] = out["bcf_baf_record_count"].fillna(0).gt(0)
    out["has_solubility_data"] = out["water_solubility_record_count"].fillna(0).gt(0)
    out["has_vapor_pressure_data"] = out["vapor_pressure_record_count"].fillna(0).gt(0)
    out["has_log_kow_data"] = out["log_kow_record_count"].fillna(0).gt(0)
    out["has_henrys_law_data"] = out["henrys_law_record_count"].fillna(0).gt(0)
    out["has_experimental_solubility_data"] = out["water_solubility_experimental_count"].fillna(0).gt(0)
    out["has_experimental_vapor_pressure_data"] = out["vapor_pressure_experimental_count"].fillna(0).gt(0)
    out["has_experimental_log_kow_data"] = out["log_kow_experimental_count"].fillna(0).gt(0)
    out["has_experimental_henrys_law_data"] = out["henrys_law_experimental_count"].fillna(0).gt(0)
    out["has_toxicity_data"] = out["totalAssays"].fillna(0).gt(0) | out["toxicity_summary_rows"].fillna(0).gt(0)
    out["has_high_conf_toxicity_data"] = out["toxicity_pathway_count"].fillna(0).gt(0)
    out["has_experimental_exposure_data"] = (
        out["has_sorption_data"]
        | out["has_bcf_baf_data"]
        | out["has_experimental_solubility_data"]
        | out["has_experimental_vapor_pressure_data"]
        | out["has_experimental_log_kow_data"]
        | out["has_experimental_henrys_law_data"]
    )
    out["has_high_conf_exposure_data"] = (
        out["has_sorption_strict_data"]
        | out["has_experimental_solubility_data"]
        | out["has_experimental_vapor_pressure_data"]
        | out["has_bcf_baf_data"]
    )

    out["exposure_data_any_all_sources"] = (
        out["has_sorption_data"]
        | out["has_bcf_baf_data"]
        | out["has_solubility_data"]
        | out["has_vapor_pressure_data"]
    )
    out["experimental_exposure_data_any"] = out["has_experimental_exposure_data"]
    out["toxicity_data_any"] = out["has_toxicity_data"]

    out["coverage_class_all_sources"] = "no data"
    out.loc[out["exposure_data_any_all_sources"] & ~out["toxicity_data_any"], "coverage_class_all_sources"] = "exposure only"
    out.loc[~out["exposure_data_any_all_sources"] & out["toxicity_data_any"], "coverage_class_all_sources"] = "toxicity only"
    out.loc[out["exposure_data_any_all_sources"] & out["toxicity_data_any"], "coverage_class_all_sources"] = "both exposure and toxicity"
    out.loc[out["has_high_conf_exposure_data"] & out["has_high_conf_toxicity_data"], "coverage_class_all_sources"] = "high-confidence both"

    out["coverage_class"] = "no data"
    out.loc[out["experimental_exposure_data_any"] & ~out["toxicity_data_any"], "coverage_class"] = "exposure only"
    out.loc[~out["experimental_exposure_data_any"] & out["toxicity_data_any"], "coverage_class"] = "toxicity only"
    out.loc[out["experimental_exposure_data_any"] & out["toxicity_data_any"], "coverage_class"] = "both exposure and toxicity"
    out.loc[out["has_high_conf_exposure_data"] & out["has_high_conf_toxicity_data"], "coverage_class"] = "high-confidence both"

    out["data_coverage_rank"] = out["coverage_class"].map(
        {
            "no data": 0,
            "exposure only": 1,
            "toxicity only": 1,
            "both exposure and toxicity": 2,
            "high-confidence both": 3,
        }
    )
    return out


def compute_pca_table(coverage_df: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    model_df = coverage_df.loc[coverage_df["valid_smiles_for_rdkit"].fillna(False)].copy().reset_index(drop=True)
    for feature in NUMERIC_FEATURES:
        if model_df[feature].dtype == bool:
            model_df[feature] = model_df[feature].astype(int)
    x = model_df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    x_scaled = StandardScaler().fit_transform(x)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_scaled)
    model_df["pca1"] = coords[:, 0]
    model_df["pca2"] = coords[:, 1]
    return model_df, pca.explained_variance_ratio_.round(6).tolist()


def annotate_points(ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str, label_col: str) -> None:
    for _, row in df.iterrows():
        dx, dy = SPOTLIGHT_LABEL_OFFSETS.get(row[label_col], (8, 8))
        ax.annotate(
            row[label_col],
            xy=(row[x_col], row[y_col]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            ha="left" if dx >= 0 else "right",
            va="bottom" if dy >= 0 else "top",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.2},
            arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.5, "shrinkA": 0, "shrinkB": 2},
        )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.03, label, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left", va="bottom")


def build_figure1(
    pca_df: pd.DataFrame,
    spotlight_df: pd.DataFrame,
    missing_spotlights_df: pd.DataFrame,
    pca_var: list[float],
) -> pd.DataFrame:
    apply_natsustain_style()
    fig, axes = plt.subplots(1, 3, figsize=DOUBLE_COL_TALL, constrained_layout=True)

    ax = axes[0]
    add_panel_label(ax, "a")
    for coverage_class, color in PANEL_A_PALETTE.items():
        subset = pca_df.loc[pca_df["coverage_class"].eq(coverage_class)]
        if subset.empty:
            continue
        ax.scatter(subset["pca1"], subset["pca2"], s=16, alpha=0.85, color=color, edgecolors="none", label=coverage_class)
    spotlight_plot = pca_df.merge(spotlight_df[["dtxsid", "label", "category"]], on="dtxsid", how="inner")
    ax.scatter(
        spotlight_plot["pca1"],
        spotlight_plot["pca2"],
        s=52,
        facecolors="none",
        edgecolors="black",
        linewidths=0.7,
        zorder=4,
    )
    annotate_points(ax, spotlight_plot, "pca1", "pca2", "label")
    ax.set_xlabel(f"PC1 ({pca_var[0] * 100:.0f}% variance)")
    ax.set_ylabel(f"PC2 ({pca_var[1] * 100:.0f}% variance)")
    style_axis(ax)
    ax.legend(title="Data coverage", loc="best")
    if not missing_spotlights_df.empty:
        missing_text = "Not in EPA 474 set:\n" + "\n".join(missing_spotlights_df["label"].tolist())
        ax.text(0.98, 0.02, missing_text, transform=ax.transAxes, ha="right", va="bottom", fontsize=6, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"})

    ax = axes[1]
    add_panel_label(ax, "b")
    for cluster_id, subset in pca_df.groupby("cluster_id"):
        color = CLUSTER_COLORS.get(int(cluster_id), "#999999")
        ax.scatter(subset["pca1"], subset["pca2"], s=16, alpha=0.85, color=color, edgecolors="none", label=f"C{int(cluster_id)}")
    ax.scatter(
        spotlight_plot["pca1"],
        spotlight_plot["pca2"],
        s=46,
        facecolors="none",
        edgecolors="black",
        linewidths=0.6,
        zorder=4,
    )
    ax.set_xlabel(f"PC1 ({pca_var[0] * 100:.0f}% variance)")
    ax.set_ylabel(f"PC2 ({pca_var[1] * 100:.0f}% variance)")
    style_axis(ax)
    ax.legend(title="Cluster", ncol=2, loc="best")

    ax = axes[2]
    add_panel_label(ax, "c")
    counts = (
        pca_df["coverage_class"]
        .value_counts()
        .reindex(COVERAGE_CLASS_ORDER)
        .fillna(0)
        .astype(int)
    )
    y_pos = np.arange(len(counts))
    ax.barh(y_pos, counts.values, color=[PANEL_A_PALETTE[idx] for idx in counts.index], edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(counts.index)
    ax.invert_yaxis()
    ax.set_xlabel("Number of PFAS")
    for idx, value in enumerate(counts.values):
        pct = value / counts.sum() * 100 if counts.sum() else 0
        ax.text(value + max(counts.values) * 0.015, idx, f"{int(value)} ({pct:.1f}%)", ha="left", va="center", fontsize=7)
    style_axis(ax)

    fig.savefig(FIGURE_DIR / "figure1_chemical_space_data_deserts_v1.jpg", dpi=300, format="jpeg")
    plt.close(fig)
    return counts.rename_axis("coverage_class").reset_index(name="pfas_count")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    descriptor_df = pd.read_csv(DESCRIPTOR_INPUT)
    behavior_strict_df = pd.read_csv(BEHAVIOR_STRICT_INPUT)
    behavior_exploratory_df = pd.read_csv(BEHAVIOR_EXPLORATORY_INPUT)
    screening_df = pd.read_csv(SCREENING_INPUT)
    physchem_df = pd.read_csv(PHYSCHEM_INPUT)
    toxicity_pathway_df = pd.read_csv(TOXICITY_PATHWAY_INPUT)
    bcf_baf_df = pd.read_csv(BCF_BAF_INPUT) if BCF_BAF_INPUT.exists() else pd.DataFrame()

    master_policy_df, spotlight_df, missing_spotlights_df = add_policy_labels(descriptor_df)
    exposure_matrix_df = build_exposure_matrix(descriptor_df, behavior_strict_df, behavior_exploratory_df, physchem_df, bcf_baf_df)
    toxicity_matrix_df = build_toxicity_matrix(toxicity_pathway_df)
    coverage_df = build_coverage_matrix(master_policy_df, exposure_matrix_df, toxicity_matrix_df, screening_df)
    pca_df, pca_var = compute_pca_table(coverage_df)
    coverage_counts_df = build_figure1(pca_df, spotlight_df, missing_spotlights_df, pca_var)

    master_policy_df.to_csv(MASTER_POLICY_INDEX_CSV, index=False, encoding="utf-8-sig")
    coverage_df.to_csv(COVERAGE_MATRIX_CSV, index=False, encoding="utf-8-sig")
    exposure_matrix_df.to_csv(EXPOSURE_MATRIX_CSV, index=False, encoding="utf-8-sig")
    toxicity_matrix_df.to_csv(TOXICITY_MATRIX_CSV, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(MASTER_POLICY_INDEX_XLSX) as writer:
        master_policy_df.to_excel(writer, sheet_name="MasterPolicyIndex", index=False)
        spotlight_df.to_excel(writer, sheet_name="SpotlightsMatched", index=False)
        missing_spotlights_df.to_excel(writer, sheet_name="SpotlightsMissing", index=False)

    with pd.ExcelWriter(COVERAGE_MATRIX_XLSX) as writer:
        coverage_df.to_excel(writer, sheet_name="CoverageMatrix", index=False)
        pca_df[
            [
                "dtxsid",
                "preferredName",
                "common_abbreviation",
                "casrn",
                "coverage_class",
                "coverage_class_all_sources",
                "spotlight_category",
                "cluster_id",
                "cluster_label",
                "pca1",
                "pca2",
            ]
        ].to_excel(writer, sheet_name="PCAPlotTable", index=False)
        coverage_counts_df.to_excel(writer, sheet_name="CoverageCounts", index=False)

    with pd.ExcelWriter(EXPOSURE_MATRIX_XLSX) as writer:
        exposure_matrix_df.to_excel(writer, sheet_name="ExposureModelMatrix", index=False)

    with pd.ExcelWriter(TOXICITY_MATRIX_XLSX) as writer:
        toxicity_matrix_df.to_excel(writer, sheet_name="ToxicityModelMatrix", index=False)

    spotlight_plot_table = pca_df.merge(spotlight_df[["dtxsid", "label", "category"]], on="dtxsid", how="inner")
    spotlight_plot_table.to_csv(TABLE_DIR / "figure1_spotlight_plot_table_v1.csv", index=False, encoding="utf-8-sig")
    pca_df.to_csv(TABLE_DIR / "figure1_pca_plot_table_v1.csv", index=False, encoding="utf-8-sig")
    coverage_counts_df.to_csv(TABLE_DIR / "figure1_coverage_counts_v1.csv", index=False, encoding="utf-8-sig")
    spotlight_df.to_csv(TABLE_DIR / "figure1_spotlights_matched_v1.csv", index=False, encoding="utf-8-sig")
    missing_spotlights_df.to_csv(TABLE_DIR / "figure1_spotlights_missing_v1.csv", index=False, encoding="utf-8-sig")

    summary = {
        "master_policy_rows": int(len(master_policy_df)),
        "coverage_rows": int(len(coverage_df)),
        "exposure_matrix_rows": int(len(exposure_matrix_df)),
        "toxicity_matrix_rows": int(len(toxicity_matrix_df)),
        "exposure_unique_dtxsid": int(exposure_matrix_df["dtxsid"].dropna().nunique()),
        "sorption_mapped_unique_dtxsid": int(
            exposure_matrix_df.loc[exposure_matrix_df["endpoint_group"].eq("sorption"), "dtxsid"].dropna().nunique()
        ),
        "physchem_mapped_unique_dtxsid": int(
            exposure_matrix_df.loc[exposure_matrix_df["endpoint_group"].eq("physicochemical_property"), "dtxsid"].dropna().nunique()
        ),
        "coverage_class_counts": dict(zip(coverage_counts_df["coverage_class"], coverage_counts_df["pfas_count"])),
        "coverage_class_all_source_counts": coverage_df["coverage_class_all_sources"].value_counts().to_dict(),
        "spotlights_matched": int(len(spotlight_df)),
        "spotlights_missing": missing_spotlights_df["label"].tolist(),
        "pca_explained_variance_ratio": pca_var,
        "project_weekly_quota_reminder_state": "not triggered yet",
    }
    MASTER_POLICY_INDEX_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    COVERAGE_MATRIX_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

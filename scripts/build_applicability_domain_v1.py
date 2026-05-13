from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from project_paths import MODEL_DATA_DIR, MODEL_RESULTS_DIR, PROCESSED_DIR


DESCRIPTOR_INPUT = PROCESSED_DIR / "pfas_descriptor_master_v1.csv"
STRICT_INPUT = MODEL_DATA_DIR / "pfas_behavior_model_candidates_v3.csv"
EXPLORATORY_INPUT = MODEL_DATA_DIR / "pfas_behavior_model_candidates_exploratory_v2.csv"
RESULT_DIR = MODEL_RESULTS_DIR / "phase2_applicability_domain_v1"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"
SUMMARY_PATH = RESULT_DIR / "summary.json"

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


def map_compounds(descriptor_df: pd.DataFrame, compound_names: list[str], source_label: str) -> pd.DataFrame:
    lookup = []
    preferred_map = {normalize_key(name): idx for idx, name in descriptor_df["preferredName"].fillna("").items()}
    abbr_map = {normalize_key(name): idx for idx, name in descriptor_df["common_abbreviation"].fillna("").items() if str(name).strip()}

    for compound_name in compound_names:
        normalized = normalize_key(compound_name)
        manual_key = normalize_key(MANUAL_ALIAS.get(str(compound_name).upper(), compound_name))
        match_idx = None
        match_type = "unmatched"

        if normalized in abbr_map:
            match_idx = abbr_map[normalized]
            match_type = "common_abbreviation"
        elif normalized in preferred_map:
            match_idx = preferred_map[normalized]
            match_type = "preferred_name"
        elif manual_key in abbr_map:
            match_idx = abbr_map[manual_key]
            match_type = "manual_alias_abbreviation"
        elif manual_key in preferred_map:
            match_idx = preferred_map[manual_key]
            match_type = "manual_alias_preferred_name"

        row = {
            "source_label": source_label,
            "pfas_name": compound_name,
            "normalized_key": normalized,
            "match_type": match_type,
            "matched": match_idx is not None,
            "dtxsid": pd.NA,
            "preferredName": pd.NA,
            "casrn": pd.NA,
            "common_abbreviation": pd.NA,
        }
        if match_idx is not None:
            matched_row = descriptor_df.loc[match_idx]
            row.update(
                {
                    "dtxsid": matched_row["dtxsid"],
                    "preferredName": matched_row["preferredName"],
                    "casrn": matched_row["casrn"],
                    "common_abbreviation": matched_row["common_abbreviation"],
                }
            )
        lookup.append(row)
    return pd.DataFrame(lookup)


def compute_distance_to_strict(x_scaled: np.ndarray, strict_indices: list[int]) -> tuple[np.ndarray, float]:
    if len(strict_indices) < 2:
        return np.full(x_scaled.shape[0], np.nan), np.nan

    strict_matrix = x_scaled[strict_indices]
    all_dist = np.sqrt(((x_scaled[:, None, :] - strict_matrix[None, :, :]) ** 2).sum(axis=2))
    min_dist_to_strict = all_dist.min(axis=1)

    strict_pairwise = np.sqrt(((strict_matrix[:, None, :] - strict_matrix[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(strict_pairwise, np.inf)
    strict_nn = strict_pairwise.min(axis=1)
    threshold = float(np.quantile(strict_nn, 0.95))
    return min_dist_to_strict, threshold


def annotate(ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str) -> None:
    for _, row in df.iterrows():
        label = row["plot_label"]
        ax.text(row[x_col], row[y_col], label, fontsize=8, ha="left", va="bottom")


def plot_groups(ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str, palette: dict[str, str]) -> None:
    for group in ["EPA_background", "exploratory_only", "strict"]:
        subset = df.loc[df["plot_group"].eq(group)]
        if subset.empty:
            continue
        ax.scatter(
            subset[x_col],
            subset[y_col],
            s=55,
            alpha=0.85,
            color=palette[group],
            edgecolors="none",
            label=group,
        )


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    descriptor_df = pd.read_csv(DESCRIPTOR_INPUT)
    strict_df = pd.read_csv(STRICT_INPUT)
    exploratory_df = pd.read_csv(EXPLORATORY_INPUT)

    strict_names = sorted(strict_df["pfas_name"].dropna().unique().tolist())
    exploratory_names = sorted(exploratory_df["pfas_name"].dropna().unique().tolist())
    exploratory_only_names = [name for name in exploratory_names if name not in strict_names]

    strict_lookup = map_compounds(descriptor_df, strict_names, "strict")
    exploratory_lookup = map_compounds(descriptor_df, exploratory_only_names, "exploratory_only")
    lookup_df = pd.concat([strict_lookup, exploratory_lookup], ignore_index=True)

    model_df = descriptor_df[descriptor_df["valid_smiles_for_rdkit"].fillna(False)].copy().reset_index(drop=True)
    for feature in NUMERIC_FEATURES:
        if model_df[feature].dtype == bool:
            model_df[feature] = model_df[feature].astype(int)
    feature_df = model_df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(feature_df)
    pca = PCA(n_components=2, random_state=42)
    x_pca = pca.fit_transform(x_scaled)
    perplexity = min(30, max(5, len(model_df) // 15))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca", learning_rate="auto")
    x_tsne = tsne.fit_transform(x_scaled)

    model_df["pca1"] = x_pca[:, 0]
    model_df["pca2"] = x_pca[:, 1]
    model_df["tsne1"] = x_tsne[:, 0]
    model_df["tsne2"] = x_tsne[:, 1]
    model_df["plot_group"] = "EPA_background"
    model_df["plot_label"] = ""

    strict_ids = strict_lookup.loc[strict_lookup["matched"], "dtxsid"].dropna().tolist()
    exploratory_ids = exploratory_lookup.loc[exploratory_lookup["matched"], "dtxsid"].dropna().tolist()

    model_df.loc[model_df["dtxsid"].isin(exploratory_ids), "plot_group"] = "exploratory_only"
    model_df.loc[model_df["dtxsid"].isin(strict_ids), "plot_group"] = "strict"

    label_map = {
        row["dtxsid"]: row["pfas_name"]
        for _, row in lookup_df.loc[lookup_df["matched"]].iterrows()
    }
    model_df.loc[model_df["dtxsid"].isin(label_map.keys()), "plot_label"] = model_df["dtxsid"].map(label_map)

    strict_positions = np.flatnonzero(model_df["plot_group"].eq("strict").to_numpy()).tolist()
    min_dist_to_strict, threshold = compute_distance_to_strict(x_scaled, strict_positions)
    model_df["min_dist_to_strict"] = min_dist_to_strict
    model_df["strict_nn95_threshold"] = threshold
    model_df["ad_flag_strict_nn95"] = model_df["min_dist_to_strict"] <= threshold if not np.isnan(threshold) else False

    pca_df = model_df[
        [
            "dtxsid",
            "preferredName",
            "common_abbreviation",
            "casrn",
            "plot_group",
            "plot_label",
            "pca1",
            "pca2",
            "min_dist_to_strict",
            "strict_nn95_threshold",
            "ad_flag_strict_nn95",
        ]
    ].copy()
    tsne_df = model_df[
        [
            "dtxsid",
            "preferredName",
            "common_abbreviation",
            "casrn",
            "plot_group",
            "plot_label",
            "tsne1",
            "tsne2",
            "min_dist_to_strict",
            "strict_nn95_threshold",
            "ad_flag_strict_nn95",
        ]
    ].copy()
    missing_df = lookup_df.loc[~lookup_df["matched"]].copy()

    pca_df.to_csv(TABLE_DIR / "phase2_applicability_domain_pca_coordinates_v1.csv", index=False, encoding="utf-8-sig")
    tsne_df.to_csv(TABLE_DIR / "phase2_applicability_domain_tsne_coordinates_v1.csv", index=False, encoding="utf-8-sig")
    lookup_df.to_csv(TABLE_DIR / "phase2_applicability_domain_lookup_v1.csv", index=False, encoding="utf-8-sig")
    missing_df.to_csv(TABLE_DIR / "phase2_applicability_domain_missing_mappings_v1.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(TABLE_DIR / "phase2_applicability_domain_tables_v1.xlsx") as writer:
        lookup_df.to_excel(writer, sheet_name="Lookup", index=False)
        pca_df.to_excel(writer, sheet_name="PCA", index=False)
        tsne_df.to_excel(writer, sheet_name="TSNE", index=False)
        missing_df.to_excel(writer, sheet_name="Missing", index=False)

    palette = {
        "EPA_background": "#b8bec6",
        "exploratory_only": "#f4a259",
        "strict": "#d1495b",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, x_col, y_col, title in [
        (axes[0], "pca1", "pca2", "PCA descriptor space"),
        (axes[1], "tsne1", "tsne2", "t-SNE descriptor space"),
    ]:
        plot_groups(ax, model_df, x_col, y_col, palette)
        annotate(ax, model_df.loc[model_df["plot_group"].eq("strict")], x_col, y_col)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(title="", loc="best")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "phase2_applicability_domain_pca_tsne_v1.jpg", dpi=300, format="jpeg")
    plt.close(fig)

    for x_col, y_col, filename, title in [
        ("pca1", "pca2", "phase2_applicability_domain_pca_v1.jpg", "PCA descriptor space"),
        ("tsne1", "tsne2", "phase2_applicability_domain_tsne_v1.jpg", "t-SNE descriptor space"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 6))
        plot_groups(ax, model_df, x_col, y_col, palette)
        annotate(ax, model_df.loc[model_df["plot_group"].eq("strict")], x_col, y_col)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(title="", loc="best")
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=300, format="jpeg")
        plt.close(fig)

    summary = {
        "descriptor_rows": int(len(descriptor_df)),
        "descriptor_valid_rows": int(len(model_df)),
        "strict_unique_compounds": int(len(strict_names)),
        "exploratory_unique_compounds": int(len(exploratory_names)),
        "strict_matched": int(strict_lookup["matched"].sum()),
        "exploratory_only_matched": int(exploratory_lookup["matched"].sum()),
        "missing_mappings": missing_df["pfas_name"].tolist(),
        "pca_explained_variance_ratio": pca.explained_variance_ratio_.round(6).tolist(),
        "strict_nn95_threshold": threshold,
        "perplexity": perplexity,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

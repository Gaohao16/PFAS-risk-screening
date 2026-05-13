from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from natsustain_plot_style import CLUSTER_COLORS, DOUBLE_COL, apply_natsustain_style, style_axis
from project_paths import MODEL_RESULTS_DIR, PROCESSED_DIR


INPUT_CSV = PROCESSED_DIR / "pfas_descriptor_master_v1.csv"
OUTPUT_CSV = PROCESSED_DIR / "pfas_descriptor_master_v2.csv"
OUTPUT_XLSX = PROCESSED_DIR / "pfas_descriptor_master_v2.xlsx"
SUMMARY_XLSX = PROCESSED_DIR / "pfas_cluster_summary_v1.xlsx"
SUMMARY_JSON = PROCESSED_DIR / "pfas_cluster_summary_v1.json"

RESULT_DIR = MODEL_RESULTS_DIR / "pfas_cluster_classes_v1"
TABLE_DIR = RESULT_DIR / "tables"
FIGURE_DIR = RESULT_DIR / "figures"

CLUSTER_FEATURES = [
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
    "has_carboxylate_motif",
    "has_sulfonate_motif",
    "has_sulfonamide_motif",
    "has_phosphate_motif",
    "has_ether_motif",
    "has_alcohol_motif",
    "has_fluorotelomer_alcohol_motif",
    "has_fluorotelomer_sulfonate_motif",
]


def constrained_merge_small_clusters(
    x_scaled: np.ndarray,
    labels: np.ndarray,
    min_cluster_size: int = 20,
) -> np.ndarray:
    current = labels.astype(int).copy()
    while True:
        counts = pd.Series(current).value_counts().sort_index()
        small = counts[counts < min_cluster_size]
        if small.empty:
            return current
        small_id = int(small.index[0])
        candidate_targets = [int(idx) for idx in counts.index if idx != small_id and counts.loc[idx] >= min_cluster_size]
        if not candidate_targets:
            return current
        small_centroid = x_scaled[current == small_id].mean(axis=0)
        distances = []
        for target_id in candidate_targets:
            target_centroid = x_scaled[current == target_id].mean(axis=0)
            distances.append((float(np.linalg.norm(small_centroid - target_centroid)), target_id))
        merge_target = min(distances)[1]
        current[current == small_id] = merge_target
        unique_ids = sorted(pd.unique(current))
        id_map = {old: new for new, old in enumerate(unique_ids)}
        current = np.array([id_map[idx] for idx in current], dtype=int)


def choose_cluster_count(x_scaled: np.ndarray) -> tuple[int, np.ndarray, dict[int, dict[str, float]]]:
    candidates: dict[int, dict[str, float]] = {}
    best_final_k = -1
    best_labels: np.ndarray | None = None
    best_score = -np.inf
    for initial_k in range(10, 15):
        model = AgglomerativeClustering(n_clusters=initial_k, linkage="ward")
        initial_labels = model.fit_predict(x_scaled)
        merged_labels = constrained_merge_small_clusters(x_scaled, initial_labels, min_cluster_size=20)
        counts = pd.Series(merged_labels).value_counts().sort_index()
        final_k = int(len(counts))
        score = float(silhouette_score(x_scaled, merged_labels))
        candidates[initial_k] = {
            "initial_n_clusters": initial_k,
            "final_n_clusters": final_k,
            "silhouette_score": score,
            "min_cluster_size": int(counts.min()),
            "max_cluster_size": int(counts.max()),
        }
        if 6 <= final_k <= 8 and int(counts.min()) >= 20 and score > best_score:
            best_final_k = final_k
            best_labels = merged_labels
            best_score = score

    if best_labels is None:
        fallback_initial_k = max(candidates, key=lambda k: candidates[k]["silhouette_score"])
        model = AgglomerativeClustering(n_clusters=fallback_initial_k, linkage="ward")
        best_labels = constrained_merge_small_clusters(x_scaled, model.fit_predict(x_scaled), min_cluster_size=20)
        best_final_k = int(pd.Series(best_labels).nunique())
    return best_final_k, best_labels, candidates


def chain_bucket(median_chain_length: float) -> str:
    if median_chain_length <= 5:
        return "short-chain"
    if median_chain_length <= 8:
        return "mid-chain"
    return "long-chain"


def derive_cluster_base_label(summary_row: pd.Series) -> str:
    bucket = chain_bucket(summary_row["median_chain_length"])

    if summary_row["carboxylate_fraction"] >= 0.5:
        if summary_row["ether_fraction"] >= 0.2:
            return f"{bucket} carboxylates with ether motifs"
        return f"{bucket} carboxylates"
    if summary_row["fluorotelomer_alcohol_fraction"] >= 0.12 or summary_row["alcohol_fraction"] >= 0.5:
        return f"{bucket} alcohols & fluorotelomers"
    if (
        bucket == "long-chain"
        and summary_row["median_mol_logp"] >= 4.5
        and summary_row["ether_fraction"] < 0.2
        and summary_row["sulfonate_fraction"] < 0.15
        and summary_row["carboxylate_fraction"] < 0.2
    ):
        return f"{bucket} unsubstituted PFAS"
    if summary_row["sulfonate_fraction"] >= 0.2 and summary_row["sulfonamide_fraction"] >= 0.15:
        return f"{bucket} sulfonates & sulfonamides"

    motif_scores = {
        "ether-containing": summary_row["ether_fraction"],
        "carboxylates": summary_row["carboxylate_fraction"],
        "sulfonates": summary_row["sulfonate_fraction"],
        "sulfonamides": summary_row["sulfonamide_fraction"],
        "phosphates": summary_row["phosphate_fraction"],
        "fluorotelomer-alcohol-rich": summary_row["fluorotelomer_alcohol_fraction"],
        "fluorotelomer-sulfonates": summary_row["fluorotelomer_sulfonate_fraction"],
    }
    motif_label, motif_score = max(motif_scores.items(), key=lambda item: item[1])
    if motif_score < 0.25:
        if summary_row["median_ring_count"] >= 1:
            return f"{bucket} cyclic/mixed PFAS"
        if summary_row["median_nitrogen_count"] >= 1:
            return f"{bucket} nitrogen-containing mixed PFAS"
        return f"{bucket} mixed PFAS"

    if motif_label in {"carboxylates", "sulfonates"}:
        return f"{bucket} {motif_label}"
    if motif_label == "ether-containing":
        return f"{bucket} ether-containing PFAS"
    if motif_label == "fluorotelomer-alcohol-rich":
        return f"{bucket} fluorotelomer alcohol-rich PFAS"
    if motif_label == "fluorotelomer-sulfonates":
        return f"{bucket} fluorotelomer sulfonates"
    return f"{bucket} {motif_label}"


def assign_cluster_labels(summary_df: pd.DataFrame) -> pd.DataFrame:
    out = summary_df.copy()
    out["cluster_label_base"] = out.apply(derive_cluster_base_label, axis=1)
    out["cluster_label_short"] = out["cluster_label_base"]
    duplicate_counts: dict[str, int] = {}
    labels = []
    for _, row in out.sort_values("cluster_id").iterrows():
        base = row["cluster_label_base"]
        duplicate_counts[base] = duplicate_counts.get(base, 0) + 1
        suffix = f" (C{int(row['cluster_id'])})"
        labels.append(base + suffix)
    out["cluster_label"] = labels
    out["label_rationale"] = out.apply(
        lambda row: (
            f"median_chain={row['median_chain_length']:.1f}; "
            f"ether={row['ether_fraction']:.2f}; alcohol={row['alcohol_fraction']:.2f}; "
            f"FTA={row['fluorotelomer_alcohol_fraction']:.2f}; "
            f"carboxylate={row['carboxylate_fraction']:.2f}; sulfonate={row['sulfonate_fraction']:.2f}"
        ),
        axis=1,
    )
    return out


def build_cluster_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("cluster_id")
        .agg(
            cluster_size=("dtxsid", "count"),
            median_chain_length=("chain_length_carbon_count", "median"),
            median_mol_logp=("mol_logp", "median"),
            median_tpsa=("tpsa", "median"),
            median_ring_count=("ring_count", "median"),
            median_nitrogen_count=("nitrogen_count_atom", "median"),
            carboxylate_fraction=("has_carboxylate_motif", "mean"),
            sulfonate_fraction=("has_sulfonate_motif", "mean"),
            sulfonamide_fraction=("has_sulfonamide_motif", "mean"),
            phosphate_fraction=("has_phosphate_motif", "mean"),
            ether_fraction=("has_ether_motif", "mean"),
            alcohol_fraction=("has_alcohol_motif", "mean"),
            fluorotelomer_alcohol_fraction=("has_fluorotelomer_alcohol_motif", "mean"),
            fluorotelomer_sulfonate_fraction=("has_fluorotelomer_sulfonate_motif", "mean"),
            dominant_structural_class=("structural_class", lambda s: s.fillna("other").value_counts().idxmax()),
        )
        .reset_index()
        .sort_values("cluster_id")
    )
    return assign_cluster_labels(summary)


def build_cluster_figure(df: pd.DataFrame, pca_var: list[float]) -> None:
    apply_natsustain_style()
    fig, ax = plt.subplots(figsize=DOUBLE_COL, constrained_layout=True)
    for idx, (cluster_id, subset) in enumerate(df.groupby("cluster_id")):
        ax.scatter(
            subset["pca1"],
            subset["pca2"],
            s=16,
            alpha=0.85,
            color=CLUSTER_COLORS.get(int(cluster_id), plt.cm.tab10(idx)),
            edgecolors="none",
            label=f"C{cluster_id} (n={len(subset)})",
        )
    ax.set_xlabel(f"PC1 ({pca_var[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca_var[1] * 100:.1f}% variance)")
    style_axis(ax)
    ax.legend(loc="best")
    fig.savefig(FIGURE_DIR / "pfas_descriptor_clusters_pca_v1.jpg", dpi=300, format="jpeg")
    plt.close(fig)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    feature_df = df[CLUSTER_FEATURES].copy()
    for column in feature_df.columns:
        if feature_df[column].dtype == bool:
            feature_df[column] = feature_df[column].astype(int)
    feature_df = feature_df.apply(pd.to_numeric, errors="coerce")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imputed = imputer.fit_transform(feature_df)
    x_scaled = scaler.fit_transform(x_imputed)

    best_k, labels, candidates = choose_cluster_count(x_scaled)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(x_scaled)

    out_df = df.copy()
    out_df["cluster_id"] = labels.astype(int)
    out_df["pca1"] = coords[:, 0]
    out_df["pca2"] = coords[:, 1]

    summary_df = build_cluster_summary(out_df)
    out_df = out_df.merge(summary_df[["cluster_id", "cluster_label"]], on="cluster_id", how="left")

    build_cluster_figure(out_df, pca.explained_variance_ratio_.tolist())

    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUTPUT_XLSX) as writer:
        out_df.to_excel(writer, sheet_name="DescriptorMasterV2", index=False)
        out_df[
            [
                "dtxsid",
                "preferredName",
                "casrn",
                "common_abbreviation",
                "structural_class",
                "cluster_id",
                "cluster_label",
                "pca1",
                "pca2",
            ]
        ].to_excel(writer, sheet_name="ClusterAssignments", index=False)

    with pd.ExcelWriter(SUMMARY_XLSX) as writer:
        summary_df.to_excel(writer, sheet_name="ClusterSummary", index=False)
        pd.DataFrame.from_dict(candidates, orient="index").reset_index(names="n_clusters").to_excel(
            writer,
            sheet_name="ClusterCandidates",
            index=False,
        )

    out_df[
        [
            "dtxsid",
            "preferredName",
            "casrn",
            "common_abbreviation",
            "structural_class",
            "cluster_id",
            "cluster_label",
            "pca1",
            "pca2",
        ]
    ].to_csv(TABLE_DIR / "pfas_cluster_assignments_v1.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(TABLE_DIR / "pfas_cluster_summary_v1.csv", index=False, encoding="utf-8-sig")

    cluster_sizes = out_df["cluster_id"].value_counts().sort_index()
    summary = {
        "selected_n_clusters": int(best_k),
        "cluster_sizes": {f"C{int(k)}": int(v) for k, v in cluster_sizes.items()},
        "min_cluster_size": int(cluster_sizes.min()),
        "max_cluster_size": int(cluster_sizes.max()),
        "candidate_metrics": candidates,
        "explained_variance_ratio": pca.explained_variance_ratio_.round(6).tolist(),
        "cluster_labels": summary_df[["cluster_id", "cluster_label"]].to_dict("records"),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

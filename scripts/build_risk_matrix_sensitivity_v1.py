from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from project_paths import MODEL_RESULTS_DIR, PROCESSED_DIR


EXPOSURE_INPUT = PROCESSED_DIR / "pfas_exposure_potential_score_v2.csv"
TOXICITY_INPUT = PROCESSED_DIR / "pfas_toxicity_potential_score_v1.csv"
MASTER_INPUT = PROCESSED_DIR / "pfas_master_policy_index_v1.csv"

RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure4_v1"
TABLE_DIR = RESULT_DIR / "tables"


def classify_quadrant(x: float, y: float, x_cut: float, y_cut: float) -> str:
    if pd.isna(x) or pd.isna(y):
        return "insufficient_data"
    if x >= x_cut and y >= y_cut:
        return "priority_for_regulation"
    if x < x_cut and y < y_cut:
        return "potential_safer_alternative"
    if x >= x_cut and y < y_cut:
        return "priority_for_exposure_assessment"
    return "priority_for_toxicity_testing"


def main() -> None:
    exposure_df = pd.read_csv(EXPOSURE_INPUT)
    toxicity_df = pd.read_csv(TOXICITY_INPUT)
    master_df = pd.read_csv(MASTER_INPUT)

    base = master_df[["dtxsid", "preferredName", "casrn", "common_abbreviation", "regulatory_status", "is_priority_75"]].merge(
        exposure_df[
            [
                "dtxsid",
                "exposure_potential_score",
                "exposure_potential_score_no_tier_c",
                "exposure_potential_score_pca_weight",
            ]
        ],
        on="dtxsid",
        how="left",
    ).merge(
        toxicity_df[["dtxsid", "toxicity_potential_score"]],
        on="dtxsid",
        how="left",
    )

    schemes = {
        "base_median": ("exposure_potential_score", 0.5),
        "no_tier_c_median": ("exposure_potential_score_no_tier_c", 0.5),
        "pca_weight_median": ("exposure_potential_score_pca_weight", 0.5),
        "base_q75": ("exposure_potential_score", 0.75),
    }

    scheme_tables = []
    ranking_summary_rows = []

    base_rank = base[["dtxsid", "exposure_potential_score"]].dropna()

    for scheme_name, (exposure_col, quantile) in schemes.items():
        df = base.copy()
        valid = df.dropna(subset=[exposure_col, "toxicity_potential_score"]).copy()
        x_cut = float(valid[exposure_col].quantile(quantile))
        y_cut = float(valid["toxicity_potential_score"].quantile(quantile))
        df["risk_quadrant"] = df.apply(
            lambda row: classify_quadrant(row[exposure_col], row["toxicity_potential_score"], x_cut, y_cut),
            axis=1,
        )
        df["scheme_name"] = scheme_name
        scheme_tables.append(df)

        overlooked = df.loc[
            df["risk_quadrant"].eq("priority_for_regulation") & ~df["is_priority_75"].fillna(False)
        ].copy()
        lower_risk = df.loc[
            df["risk_quadrant"].eq("potential_safer_alternative")
        ].copy()

        if exposure_col != "exposure_potential_score":
            rank_df = df[["dtxsid", exposure_col]].dropna()
            merged_rank = base_rank.merge(rank_df, on="dtxsid", how="inner")
            corr = float(spearmanr(merged_rank["exposure_potential_score"], merged_rank[exposure_col]).statistic)
        else:
            corr = 1.0

        ranking_summary_rows.append(
            {
                "scheme_name": scheme_name,
                "exposure_column": exposure_col,
                "quantile_cut": quantile,
                "valid_rows": int(valid.shape[0]),
                "x_cut": x_cut,
                "y_cut": y_cut,
                "spearman_vs_base_exposure": corr,
                "overlooked_high_risk_count": int(overlooked.shape[0]),
                "lower_risk_count": int(lower_risk.shape[0]),
            }
        )

    all_schemes = pd.concat(scheme_tables, ignore_index=True)
    summary_df = pd.DataFrame(ranking_summary_rows)

    high_risk_presence = (
        all_schemes.loc[
            all_schemes["risk_quadrant"].eq("priority_for_regulation")
            & ~all_schemes["is_priority_75"].fillna(False),
            ["dtxsid", "preferredName", "casrn", "common_abbreviation", "scheme_name"]
        ]
        .assign(common_abbreviation=lambda x: x["common_abbreviation"].fillna(""))
        .assign(flag=1)
        .pivot_table(
            index=["dtxsid", "preferredName", "casrn", "common_abbreviation"],
            columns="scheme_name",
            values="flag",
            aggfunc="max",
            fill_value=0,
        )
        .reset_index()
    )
    for scheme_name in schemes:
        if scheme_name not in high_risk_presence.columns:
            high_risk_presence[scheme_name] = 0

    median_schemes = ["base_median", "no_tier_c_median", "pca_weight_median"]
    high_risk_presence["median_scheme_hit_count"] = high_risk_presence[median_schemes].sum(axis=1)
    high_risk_presence["all_scheme_hit_count"] = high_risk_presence[list(schemes.keys())].sum(axis=1)
    high_risk_presence["strict_threshold_survivor"] = high_risk_presence["base_q75"].eq(1)
    high_risk_presence["stability_flag"] = np.where(
        high_risk_presence["median_scheme_hit_count"] == len(median_schemes),
        "robust_high_risk",
        np.where(high_risk_presence["median_scheme_hit_count"] >= 2, "conditional_high_risk", "single_scheme_only"),
    )
    high_risk_presence = high_risk_presence.sort_values(
        ["median_scheme_hit_count", "strict_threshold_survivor", "preferredName"],
        ascending=[False, False, True],
    )

    all_schemes.to_csv(TABLE_DIR / "figure4_sensitivity_all_schemes_v1.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(TABLE_DIR / "figure4_sensitivity_summary_v1.csv", index=False, encoding="utf-8-sig")
    high_risk_presence.to_csv(TABLE_DIR / "figure4_robust_high_risk_presence_v1.csv", index=False, encoding="utf-8-sig")

    summary = {
        "schemes": summary_df.to_dict(orient="records"),
        "robust_high_risk_count": int((high_risk_presence["stability_flag"] == "robust_high_risk").sum()),
        "conditional_high_risk_count": int((high_risk_presence["stability_flag"] == "conditional_high_risk").sum()),
        "strict_threshold_survivor_count": int(high_risk_presence["strict_threshold_survivor"].sum()),
    }
    (RESULT_DIR / "sensitivity_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text

from project_paths import MODEL_RESULTS_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figues"
RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure2_final_v2" / "figures"

PREDICTION_TABLE = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "tables" / "phase1_no_conc_all_predictions_v1.csv"
COMP_TABLE = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "tables" / "phase1_no_conc_model_comparison_v1.csv"
MAIN_MODEL = "elastic_net"

COLOR_LOPO = "#2166AC"
COLOR_LOSO = "#B2182B"
COLOR_PFDOA = "#D73027"
COLOR_BAND = "#CCCCCC"
COLOR_TEXT = "#555555"

matplotlib.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 6,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "savefig.dpi": 300,
        "figure.dpi": 300,
    }
)


def ensure_dirs() -> None:
    for path in [FIG_DIR, RESULT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(direction="out", length=2, width=0.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = pd.read_csv(PREDICTION_TABLE)
    comp = pd.read_csv(COMP_TABLE)
    pred = pred[pred["model"] == MAIN_MODEL].copy()
    comp = comp[comp["model"] == MAIN_MODEL].copy()
    return pred, comp


def add_band(ax: plt.Axes, x_range: tuple[float, float]) -> None:
    xx = np.linspace(x_range[0], x_range[1], 200)
    ax.fill_between(xx, xx - 0.3, xx + 0.3, color=COLOR_BAND, alpha=0.15, zorder=0)
    ax.plot(xx, xx - 0.3, color="grey", linewidth=0.4, linestyle="--", zorder=1)
    ax.plot(xx, xx + 0.3, color="grey", linewidth=0.4, linestyle="--", zorder=1)
    ax.plot(xx, xx, color="black", linewidth=0.8, zorder=2)


def save(fig: plt.Figure, stem: str) -> None:
    jpg = RESULT_DIR / f"{stem}.jpg"
    pdf = RESULT_DIR / f"{stem}.pdf"
    fig.savefig(jpg, format="jpeg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(pdf, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    for target in [FIG_DIR / jpg.name, FIG_DIR / pdf.name]:
        target.write_bytes((pdf if target.suffix == ".pdf" else jpg).read_bytes())


def export_lopo(pred: pd.DataFrame, comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.15, 3.15))
    lopo = pred[pred["cv_scheme"] == "leave_one_pfas_out"].copy()
    add_band(ax, (0, 5))

    ax.scatter(
        lopo["logKd"],
        lopo["pred_logKd"],
        marker="^",
        s=28,
        c=COLOR_LOPO,
        edgecolors="white",
        linewidths=0.3,
        alpha=0.9,
        zorder=4,
    )

    pfdoa = lopo[lopo["pfas_name"] == "PFDoA"].copy()
    ax.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        marker="^",
        s=36,
        facecolors="none",
        edgecolors=COLOR_PFDOA,
        linewidths=1.0,
        zorder=5,
    )

    centroids = lopo.groupby("pfas_name", as_index=False)[["logKd", "pred_logKd"]].mean().sort_values("logKd")
    texts = []
    for _, row in centroids.iterrows():
        is_pfdoa = row["pfas_name"] == "PFDoA"
        texts.append(
            ax.text(
                row["logKd"],
                row["pred_logKd"],
                row["pfas_name"],
                fontsize=5,
                color=COLOR_PFDOA if is_pfdoa else COLOR_TEXT,
                fontweight="bold" if is_pfdoa else "normal",
                zorder=6,
            )
        )
    adjust_text(
        texts,
        ax=ax,
        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.3),
        expand_points=(1.15, 1.2),
        expand_text=(1.05, 1.15),
        force_text=0.4,
        force_points=0.3,
    )

    row = comp[comp["cv_scheme"] == "leave_one_pfas_out"].iloc[0]
    ax.text(
        0.05,
        0.95,
        f"LOPO: R²={float(row['global_r2']):.3f}\nRMSE={float(row['global_rmse']):.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=5.5,
        color=COLOR_LOPO,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", alpha=0.85, linewidth=0.3),
    )

    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_xlabel("Observed log Kd")
    ax.set_ylabel("Predicted log Kd")
    ax.set_title("LOPO", loc="left", fontsize=7, fontweight="bold")
    style_axis(ax)
    save(fig, "figure2_panel_a_lopo_only_v1")


def export_loso(pred: pd.DataFrame, comp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.15, 3.15))
    loso = pred[pred["cv_scheme"] == "leave_one_soil_out"].copy()
    add_band(ax, (0, 5))

    ax.scatter(
        loso["logKd"],
        loso["pred_logKd"],
        marker="o",
        s=24,
        c=COLOR_LOSO,
        edgecolors="white",
        linewidths=0.3,
        alpha=0.82,
        zorder=4,
    )

    row = comp[comp["cv_scheme"] == "leave_one_soil_out"].iloc[0]
    ax.text(
        0.05,
        0.95,
        f"LOSO: R²={float(row['global_r2']):.3f}\nRMSE={float(row['global_rmse']):.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=5.5,
        color=COLOR_LOSO,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", alpha=0.85, linewidth=0.3),
    )

    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.set_xlabel("Observed log Kd")
    ax.set_ylabel("Predicted log Kd")
    ax.set_title("LOSO", loc="left", fontsize=7, fontweight="bold")
    style_axis(ax)
    save(fig, "figure2_panel_a_loso_only_v1")


def export_pfdoa(pred: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    lopo = pred[pred["cv_scheme"] == "leave_one_pfas_out"].copy()
    pfdoa = lopo[lopo["pfas_name"] == "PFDoA"].copy()
    add_band(ax, (0, 20))

    ax.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        marker="^",
        s=40,
        c=COLOR_PFDOA,
        edgecolors="white",
        linewidths=0.3,
        zorder=4,
    )
    ax.text(
        pfdoa["logKd"].mean(),
        pfdoa["pred_logKd"].mean(),
        "PFDoA",
        fontsize=6,
        color=COLOR_PFDOA,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xlabel("Observed log Kd")
    ax.set_ylabel("Predicted log Kd")
    ax.set_title("PFDoA extrapolation", loc="left", fontsize=7, fontstyle="italic")
    style_axis(ax)
    save(fig, "figure2_panel_a_pfdoa_extrapolation_only_v1")


def main() -> None:
    ensure_dirs()
    pred, comp = load_data()
    export_lopo(pred, comp)
    export_loso(pred, comp)
    export_pfdoa(pred)
    print("exported split Figure 2a panels")


if __name__ == "__main__":
    main()

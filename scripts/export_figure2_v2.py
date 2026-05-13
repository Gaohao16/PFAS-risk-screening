from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from natsustain_plot_style import apply_natsustain_style, style_axis
from project_paths import MODEL_RESULTS_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figues"
RESULT_DIR = MODEL_RESULTS_DIR / "natsustain_figure2_v1" / "figures"
TABLE_DIR = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "tables"
SHAP_DIR = MODEL_RESULTS_DIR / "phase1_review_grade_no_concentration_v1" / "figures"
PDF_DIR = FIG_DIR / "pdf"

MODEL_NAME = "elastic_net"
MODEL_LABEL = "ElasticNet"
COLOR_MAP = {"carboxylate": "#4477AA", "sulfonate": "#228833"}


def ensure_dirs() -> None:
    for path in [FIG_DIR, RESULT_DIR, PDF_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def save_jpg_pdf(fig: plt.Figure, out: Path) -> None:
    fig.savefig(out, dpi=300, format="jpeg")
    fig.savefig(out.with_suffix(".pdf"), dpi=300, format="pdf")
    plt.close(fig)


def sync_copy(src: Path, *targets: Path) -> None:
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(src.read_bytes())


def image_to_pdf(src: Path, dst: Path) -> None:
    with Image.open(src) as im:
        w, h = im.size
    c = canvas.Canvas(str(dst), pagesize=(w, h))
    c.drawImage(ImageReader(str(src)), 0, 0, width=w, height=h, preserveAspectRatio=True, mask="auto")
    c.showPage()
    c.save()


def export_panel_a(pred: pd.DataFrame, comp: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(3.46, 3.46))
    xlo, xhi = -0.5, 5.0
    xx = np.linspace(xlo, xhi, 200)
    ax.fill_between(xx, xx - 0.3, xx + 0.3, color="#E6E6E6", alpha=0.8, zorder=0)
    ax.plot(xx, xx, linestyle="--", color="black", linewidth=0.8, zorder=1)

    scheme_to_marker = {"leave_one_pfas_out": "^", "leave_one_soil_out": "o"}
    scheme_to_label = {
        "leave_one_pfas_out": f"Leave-one-PFAS-out ({MODEL_LABEL})",
        "leave_one_soil_out": f"Leave-one-soil-out ({MODEL_LABEL})",
    }
    for scheme in ["leave_one_pfas_out", "leave_one_soil_out"]:
        sub = pred[(pred["model"] == MODEL_NAME) & (pred["cv_scheme"] == scheme)].copy()
        colors = sub["functional_group"].map(COLOR_MAP).fillna("#777777")
        ax.scatter(
            sub["logKd"],
            sub["pred_logKd"],
            s=28,
            marker=scheme_to_marker[scheme],
            c=colors,
            alpha=0.76,
            edgecolors="white",
            linewidths=0.3,
            label=scheme_to_label[scheme],
            zorder=3,
        )

    pfdoa = pred[
        (pred["model"] == MODEL_NAME)
        & (pred["cv_scheme"] == "leave_one_pfas_out")
        & (pred["pfas_name"] == "PFDoA")
    ].copy()
    ax.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        s=58,
        marker="^",
        facecolors="none",
        edgecolors="#CC3311",
        linewidths=1.0,
        zorder=5,
    )

    lopo = comp[(comp["model"] == MODEL_NAME) & (comp["cv_scheme"] == "leave_one_pfas_out")].iloc[0]
    loso = comp[(comp["model"] == MODEL_NAME) & (comp["cv_scheme"] == "leave_one_soil_out")].iloc[0]
    note = (
        f"LOPO {MODEL_LABEL}: R²={float(lopo['global_r2']):.3f}, RMSE={float(lopo['global_rmse']):.3f}\n"
        f"LOSO {MODEL_LABEL}: R²={float(loso['global_r2']):.3f}, RMSE={float(loso['global_rmse']):.3f}"
    )
    ax.text(
        0.03,
        0.97,
        note,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=2.0),
    )

    ax.set_xlim(xlo, xhi)
    ax.set_ylim(xlo, xhi)
    ax.set_xlabel("Observed log Kd")
    ax.set_ylabel("Predicted log Kd")
    ax.legend(loc="lower right", fontsize=5.7, handletextpad=0.5)
    style_axis(ax)

    inset = ax.inset_axes([0.60, 0.54, 0.33, 0.28])
    all_vals = pred[["logKd", "pred_logKd"]].to_numpy().ravel()
    lo = float(np.nanmin(all_vals) - 0.15)
    hi = float(np.nanmax(all_vals) + 0.15)
    xx_full = np.linspace(lo, hi, 200)
    inset.fill_between(xx_full, xx_full - 0.3, xx_full + 0.3, color="#EFEFEF", alpha=0.9, zorder=0)
    inset.plot(xx_full, xx_full, linestyle="--", color="black", linewidth=0.7, zorder=1)
    inset.scatter(
        pfdoa["logKd"],
        pfdoa["pred_logKd"],
        s=34,
        marker="^",
        facecolors="none",
        edgecolors="#CC3311",
        linewidths=0.9,
        zorder=3,
    )
    inset.set_xlim(lo, hi)
    inset.set_ylim(lo, hi)
    inset.set_title("PFDoA extrapolation", fontsize=5.8, loc="left")
    inset.tick_params(labelsize=5, width=0.4, length=2)
    inset.spines["top"].set_visible(False)
    inset.spines["right"].set_visible(False)

    out = RESULT_DIR / "figure2_panel_a_observed_predicted_original_v1.jpg"
    save_jpg_pdf(fig, out)
    return out


def export_panel_b(fold: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(3.46, 3.95), sharex=False, gridspec_kw={"hspace": 0.35})
    lopo = fold[(fold["model"] == MODEL_NAME) & (fold["cv_scheme"] == "leave_one_pfas_out")].copy()
    lopo = lopo.sort_values("rmse", ascending=False)
    lopo_colors = ["#CC3311" if x == "PFDoA" else "#4477AA" for x in lopo["holdout_group"]]
    axes[0].bar(lopo["holdout_group"], lopo["rmse"].astype(float), color=lopo_colors, width=0.7)
    axes[0].set_ylabel("RMSE")
    axes[0].set_title(f"Leave-one-PFAS-out ({MODEL_LABEL})", loc="left", fontsize=7)
    axes[0].tick_params(axis="x", labelrotation=45, labelsize=6)
    style_axis(axes[0])

    loso = fold[(fold["model"] == MODEL_NAME) & (fold["cv_scheme"] == "leave_one_soil_out")].copy()
    loso = loso.sort_values("rmse", ascending=False)
    axes[1].bar(loso["holdout_group"], loso["rmse"].astype(float), color="#228833", width=0.7)
    axes[1].set_ylabel("RMSE")
    axes[1].set_title(f"Leave-one-soil-out ({MODEL_LABEL})", loc="left", fontsize=7)
    axes[1].tick_params(axis="x", labelrotation=45, labelsize=6)
    style_axis(axes[1])

    out = RESULT_DIR / "figure2_panel_b_per_fold_rmse_original_v1.jpg"
    save_jpg_pdf(fig, out)
    return out


def sync_outputs(panel_a: Path, panel_b: Path, panel_c: Path) -> None:
    mapping = {
        panel_a: [FIG_DIR / panel_a.name, FIG_DIR / "18.jpg", FIG_DIR / panel_a.with_suffix(".pdf").name],
        panel_b: [FIG_DIR / panel_b.name, FIG_DIR / "19.jpg", FIG_DIR / panel_b.with_suffix(".pdf").name],
        panel_c: [FIG_DIR / panel_c.name, FIG_DIR / "7.jpg", FIG_DIR / panel_c.with_suffix(".pdf").name],
    }
    for src, targets in mapping.items():
        for target in targets:
            if target.suffix.lower() == ".pdf" and src.suffix.lower() != ".pdf":
                sync_copy(src.with_suffix(".pdf"), target)
            else:
                sync_copy(src, target)


def main() -> None:
    ensure_dirs()
    apply_natsustain_style()

    pred = pd.read_csv(TABLE_DIR / "phase1_no_conc_all_predictions_v1.csv")
    comp = pd.read_csv(TABLE_DIR / "phase1_no_conc_model_comparison_v1.csv")
    fold = pd.read_csv(TABLE_DIR / "phase1_no_conc_all_fold_metrics_v1.csv")

    panel_a = export_panel_a(pred, comp)
    panel_b = export_panel_b(fold)

    panel_c = RESULT_DIR / "figure2_panel_c_shap_beeswarm_original_v1.jpg"
    new_panel_c = RESULT_DIR / "figure2_panel_c_shap_beeswarm_v1.jpg"
    new_panel_c_pdf = RESULT_DIR / "figure2_panel_c_shap_beeswarm_v1.pdf"
    if new_panel_c.exists() and new_panel_c_pdf.exists():
        panel_c.write_bytes(new_panel_c.read_bytes())
        panel_c.with_suffix(".pdf").write_bytes(new_panel_c_pdf.read_bytes())
    else:
        panel_c.write_bytes((SHAP_DIR / "phase1_no_conc_shap_beeswarm_v1.jpg").read_bytes())
        image_to_pdf(panel_c, panel_c.with_suffix(".pdf"))

    sync_outputs(panel_a, panel_b, panel_c)
    print(panel_a)
    print(panel_b)
    print(panel_c)


if __name__ == "__main__":
    main()

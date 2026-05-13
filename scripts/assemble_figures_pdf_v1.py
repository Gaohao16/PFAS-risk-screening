from __future__ import annotations

from pathlib import Path

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


PROJECT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_DIR / "figues"
OUT_DIR = FIG_DIR / "pdf"

PANEL_SETS = {
    "Fig1": ["1.jpg", "2.jpg", "3.jpg"],
    "Fig2": ["18.jpg", "19.jpg", "7.jpg"],
    "Fig3": ["figure3_toxicity_pathways_v2.jpg"],
    "Fig4": ["4.jpg", "5.jpg"],
}

WIDTH_RATIOS = {
    "Fig1": [1.0, 1.0, 0.85],
    "Fig2": [1.0, 1.0, 1.2],
    "Fig3": [2.15],
    "Fig4": [1.15, 0.85],
}

LABELS = {
    "Fig1": ["a", "b", "c"],
    "Fig2": ["a", "b", "c"],
    "Fig3": [""],
    "Fig4": ["a", "b"],
}


def load_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def assemble_one(name: str) -> Path:
    files = [FIG_DIR / n for n in PANEL_SETS[name]]
    ratios = WIDTH_RATIOS[name]
    labels = LABELS[name]

    margin = 18
    top_margin = 20
    bottom_margin = 14
    gap = 10
    label_y_pad = 10
    base_height = 380 if len(files) == 3 else 420

    scaled_widths = []
    scaled_heights = []
    for file, ratio in zip(files, ratios):
        w, h = load_size(file)
        target_w = 180 * ratio
        scale = target_w / w
        scaled_widths.append(target_w)
        scaled_heights.append(h * scale)

    max_panel_h = max(scaled_heights)
    page_w = margin * 2 + sum(scaled_widths) + gap * (len(files) - 1)
    page_h = top_margin + label_y_pad + max_panel_h + bottom_margin

    out = OUT_DIR / f"{name}.pdf"
    c = canvas.Canvas(str(out), pagesize=(page_w, page_h))
    c.setTitle(name)
    c.setAuthor("Codex")

    x = margin
    for file, draw_w, draw_h, label in zip(files, scaled_widths, scaled_heights, labels):
        y = bottom_margin + (max_panel_h - draw_h) / 2
        if label:
            c.setFont("Helvetica-Bold", 11)
            c.drawString(x, page_h - top_margin, label)
        c.drawImage(ImageReader(str(file)), x, y, width=draw_w, height=draw_h, preserveAspectRatio=True, mask="auto")
        x += draw_w + gap

    c.showPage()
    c.save()
    return out


def assemble_bundle(outputs: list[Path]) -> Path:
    from pypdf import PdfWriter

    bundle = OUT_DIR / "Fig1-4_bundle_v1.pdf"
    writer = PdfWriter()
    for out in outputs:
        writer.append(str(out))
    with open(bundle, "wb") as f:
        writer.write(f)
    writer.close()
    return bundle


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [assemble_one(name) for name in ["Fig1", "Fig2", "Fig3", "Fig4"]]
    bundle = assemble_bundle(outputs)
    print("Generated PDFs:")
    for out in outputs + [bundle]:
        print(out)


if __name__ == "__main__":
    main()

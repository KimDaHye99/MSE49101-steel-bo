"""Step 4: Build figure-only presentation slides (.pptx + submission .pdf).

Strictly follows MSE49101 Slide 36 rules:
- Every content slide has ONLY ONE finding-sentence title (<= 15 words) + figure(s)
- NO bullet points, NO paragraphs, NO text boxes, NO captions, NO speaker notes
- Uses .agents/skills/general-presentation/scripts/slide_utils.py for PPTX
- Also exports a matching 16:9 submission PDF (slides/MSE49101_Steel_BO.pdf)

Usage (in VS Code terminal with conda env `mi`):
    python scripts/04_make_slides.py
"""

import argparse
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
SLIDE_UTILS_DIR = ROOT / ".agents" / "skills" / "general-presentation" / "scripts"
sys.path.insert(0, str(SLIDE_UTILS_DIR))

import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
import slide_utils as su

# UNIST navy theme & clean typography
NAVY_HEX = "#003A70"
TEAL_HEX = "#1B9E77"

su.THEME["primary"] = RGBColor(0x00, 0x3A, 0x70)
su.THEME["header_bg"] = RGBColor(0x00, 0x3A, 0x70)
su.THEME["secondary"] = RGBColor(0x1B, 0x9E, 0x77)
su.THEME["font_family"] = "Arial"
su.THEME["heading_size"] = Pt(20)
su.THEME["header_height"] = Inches(0.9)
su.THEME["margin_top"] = Inches(0.35)
su.THEME["margin_left"] = Inches(0.55)
su.THEME["margin_right"] = Inches(0.55)

COVER = {
    "title": "Constrained Bayesian Optimization\nfor Strong, Ductile Steels",
    "subtitle": "MSE49101 Materials Informatics · Retrospective Pool-Based Campaign (elongation ≥ 5%)",
    "author": "DaHye Kim · December 13, 2026",
}

CONTENT_SLIDES = [
    {
        "title": "Ultra-high-strength steels cluster near the 5% ductility limit in 303 experimental alloys.",
        "images": ["fig1_dataset_tradeoff.png"],
    },
    {
        "title": "Two Matérn-5/2 GPs predict steel yield strength with R²=0.72 and calibrated uncertainty.",
        "images": ["fig0a_bo_workflow.png", "fig0b_gp_parity.png"],
    },
    {
        "title": "Constrained BO beats random search by 175–216 MPa within 30 queries.",
        "images": ["fig2_best_so_far.png"],
    },
    {
        "title": "Constrained BO cuts brittle queries by 23–31% and raises top-5% hit rate to 95%.",
        "images": ["fig3_infeasible_queries.png", "fig3b_hit_rate_af.png"],
    },
    {
        "title": "Unconstrained EI wastes up to 9 brittle queries while cEI stalls on poor starts.",
        "images": ["fig4_stall_analysis.png"],
    },
    {
        "title": "BO beats random at 5% ductility but fails below random at 15% elongation.",
        "images": ["fig5_threshold_sensitivity.png"],
    },
]


def build_pptx(fig_dir: Path, out_pptx: Path) -> None:
    """Build slides/MSE49101_Steel_BO.pptx using slide_utils with clean cover spacing."""
    from pptx import Presentation

    prs = Presentation()
    prs.slide_width = su.THEME["width"]
    prs.slide_height = su.THEME["height"]

    # Slide 1: Cover slide with generous spacing (no line/text overlap)
    cover_slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = cover_slide.background.fill
    fill.solid()
    fill.fore_color.rgb = su.THEME["primary"]

    w_full = prs.slide_width - su.THEME["margin_left"] - su.THEME["margin_right"]
    su._add_textbox(
        cover_slide,
        left=su.THEME["margin_left"],
        top=Inches(1.65),
        width=w_full,
        height=Inches(1.75),
        text=COVER["title"],
        font_size=Pt(36),
        font_color=su.THEME["text_light"],
        bold=True,
        alignment=PP_ALIGN.CENTER,
        vertical_anchor=MSO_ANCHOR.MIDDLE,
    )
    su._add_line(
        cover_slide,
        left=Inches(3.6),
        top=Inches(3.65),
        width=prs.slide_width - Inches(7.2),
        color=su.THEME["secondary"],
        weight=Pt(2.5),
    )
    su._add_textbox(
        cover_slide,
        left=su.THEME["margin_left"],
        top=Inches(3.95),
        width=w_full,
        height=Inches(0.65),
        text=COVER["subtitle"],
        font_size=Pt(19),
        font_color=RGBColor(0xD0, 0xDF, 0xEE),
        alignment=PP_ALIGN.CENTER,
    )
    su._add_textbox(
        cover_slide,
        left=su.THEME["margin_left"],
        top=Inches(4.85),
        width=w_full,
        height=Inches(0.45),
        text=COVER["author"],
        font_size=Pt(15),
        font_color=RGBColor(0xA6, 0xBD, 0xD4),
        alignment=PP_ALIGN.CENTER,
    )

    # Slides 2-7: Strictly one finding title + figure(s) only
    for spec in CONTENT_SLIDES:
        imgs = [str(fig_dir / name) for name in spec["images"]]
        if len(imgs) == 1:
            su.add_image_slide(
                prs,
                title=spec["title"],
                image_path=imgs[0],
                caption=None,
                notes=None,
            )
        else:
            su.add_two_image_slide(
                prs,
                title=spec["title"],
                image_path_left=imgs[0],
                image_path_right=imgs[1],
                caption_left=None,
                caption_right=None,
            )

    n_slides = len(prs.slides)
    assert n_slides == 1 + len(CONTENT_SLIDES)
    for i, slide in enumerate(prs.slides, 1):
        assert not slide.has_notes_slide, f"Slide {i} must not have speaker notes."

    su.save_presentation(prs, str(out_pptx))


def _place_image_in_box(
    fig: plt.Figure,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> None:
    """Place an image preserving aspect ratio, centered inside a normalized figure box."""
    img = mpimg.imread(str(img_path))
    ih, iw = img.shape[:2]
    fig_w, fig_h = fig.get_size_inches()
    img_aspect = iw / ih
    box_aspect = (box_w * fig_w) / (box_h * fig_h)

    if img_aspect >= box_aspect:
        w = box_w
        h = (w * fig_w / img_aspect) / fig_h
    else:
        h = box_h
        w = (h * fig_h * img_aspect) / fig_w

    left = box_x + (box_w - w) / 2.0
    bottom = box_y + (box_h - h) / 2.0
    ax = fig.add_axes([left, bottom, w, h])
    ax.imshow(img)
    ax.axis("off")


def build_pdf_and_previews(
    fig_dir: Path,
    out_pdf: Path,
    preview_dir: Path | None = None,
) -> None:
    """Export matching 16:9 submission PDF (and optional per-slide PNG previews)."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    with PdfPages(out_pdf) as pdf:
        # Slide 1: Cover
        fig = plt.figure(figsize=(13.333, 7.5))
        fig.patch.set_facecolor(NAVY_HEX)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_facecolor(NAVY_HEX)

        ax.text(
            0.5,
            0.66,
            COVER["title"],
            ha="center",
            va="center",
            color="#FFFFFF",
            fontsize=34,
            fontweight="bold",
            linespacing=1.25,
        )
        ax.plot([0.27, 0.73], [0.51, 0.51], color=TEAL_HEX, linewidth=3.0)
        ax.text(
            0.5,
            0.43,
            COVER["subtitle"],
            ha="center",
            va="center",
            color="#D0DFEE",
            fontsize=18,
        )
        ax.text(
            0.5,
            0.33,
            COVER["author"],
            ha="center",
            va="center",
            color="#A6BDD4",
            fontsize=15,
        )
        pdf.savefig(fig, dpi=200)
        if preview_dir is not None:
            fig.savefig(preview_dir / "slide_01.png", dpi=150)
        plt.close(fig)

        # Slides 2-7: One finding title + pure figure(s)
        for idx, spec in enumerate(CONTENT_SLIDES, start=2):
            fig = plt.figure(figsize=(13.333, 7.5))
            fig.patch.set_facecolor("#FFFFFF")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")

            # Header bar matching PPTX geometry
            margin_x = 0.55 / 13.333
            header_h = 0.90 / 7.5
            header_y = 1.0 - (0.35 / 7.5) - header_h
            header_w = 1.0 - 2.0 * margin_x

            rect = mpatches.Rectangle(
                (margin_x, header_y),
                header_w,
                header_h,
                facecolor=NAVY_HEX,
                edgecolor="none",
            )
            ax.add_patch(rect)

            wrapped = textwrap.fill(spec["title"], width=95)
            ax.text(
                margin_x + 0.022,
                header_y + header_h / 2.0,
                wrapped,
                ha="left",
                va="center",
                color="#FFFFFF",
                fontsize=18.5,
                fontweight="bold",
                linespacing=1.18,
            )

            imgs = [fig_dir / name for name in spec["images"]]
            content_y = 0.045
            content_h = header_y - content_y - 0.025
            if len(imgs) == 1:
                _place_image_in_box(fig, imgs[0], margin_x, content_y, header_w, content_h)
            else:
                gap = 0.028
                half_w = (header_w - gap) / 2.0
                _place_image_in_box(fig, imgs[0], margin_x, content_y, half_w, content_h)
                _place_image_in_box(fig, imgs[1], margin_x + half_w + gap, content_y, half_w, content_h)

            pdf.savefig(fig, dpi=200)
            if preview_dir is not None:
                fig.savefig(preview_dir / f"slide_{idx:02d}.png", dpi=150)
            plt.close(fig)

    print(f"Submission PDF saved: {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-dir", type=str, default=None)
    args = parser.parse_args()

    fig_dir = ROOT / "figures"
    out_pptx = ROOT / "slides" / "MSE49101_Steel_BO.pptx"
    out_pdf = ROOT / "slides" / "MSE49101_Steel_BO.pdf"

    for spec in CONTENT_SLIDES:
        n_words = len(spec["title"].split())
        assert n_words <= 15, f"Title exceeds 15 words ({n_words}): {spec['title']}"
        for fname in spec["images"]:
            p = fig_dir / fname
            assert p.exists(), f"Missing required figure: {p}"

    build_pptx(fig_dir, out_pptx)
    preview_path = Path(args.preview_dir) if args.preview_dir else None
    build_pdf_and_previews(fig_dir, out_pdf, preview_dir=preview_path)
    print(f"Sanity check | slides={1 + len(CONTENT_SLIDES)}, max_title_words={max(len(s['title'].split()) for s in CONTENT_SLIDES)}, speaker_notes=0")


if __name__ == "__main__":
    main()

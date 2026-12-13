"""Step 4: Build 9-slide UNIST / Multi-dimensional Structural Materials Lab deck.

Outputs:
- slides/MSE49101_Steel_BO.pptx (with synchronized ~9-min English recording script in speaker notes)
- slides/MSE49101_Steel_BO.pdf  (submission-ready PDF: ZERO speaker notes, title <= 15 words + figures only)

All visual assets (UNIST logo, MSML Lab logo, horizontal gradient header banner) are loaded
from slides/assets/ inside the repository for 100% fresh-clone reproducibility.

Usage (in VS Code terminal with conda env `mi`):
    python scripts/04_make_slides.py
"""

from pathlib import Path
import textwrap

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "slides" / "assets"

NAVY_HEX = "#0B1F44"
LINK_HEX = "#1F5A99"
NAVY_RGB = RGBColor(0x0B, 0x1F, 0x44)
LINK_RGB = RGBColor(0x1F, 0x5A, 0x99)
WHITE_RGB = RGBColor(0xFF, 0xFF, 0xFF)
DARK_RGB = RGBColor(0x1A, 0x1A, 0x1A)

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.500

COVER = {
    "title": "Constrained Bayesian Optimization\nfor Strong, Ductile Steels",
    "subtitle_1": "MSE49101 Materials Informatics · Retrospective Pool-Based Campaign (elongation ≥ 5%)",
    "subtitle_2": "Department of Materials Science and Engineering, UNIST",
    "author": "Dahye Kim",
    "email": "dahye1557@unist.ac.kr",
    "date": "2026. 12. 13.",
    "notes": (
        "Hello, I am Dahye Kim from Materials Science and Engineering at UNIST. "
        "Today I present a retrospective constrained Bayesian optimization study on experimental structural steels, "
        "testing whether Gaussian-process search finds strong, ductile alloys within a 30-query budget."
    ),
}

CONTENT_SLIDES = [
    {
        "title": "High yield strength trades off against ductility near 5% across 303 experimental steels.",
        "images": ["fig1_dataset_tradeoff.png"],
        "notes": (
            "Designing structural steels requires pushing yield strength upward without losing ductility. "
            "Each experiment is costly — requiring alloy melting, thermomechanical processing, and tensile testing. "
            "Before seeing any results, we ask a testable question: within 30 queries — 10 percent of our pool — "
            "can constrained BO beat random search in mean best feasible yield strength at elongation at least 5 percent "
            "by at least 100 megapascals, while reducing infeasible queries compared to unconstrained EI?\n"
            "Our frozen oracle is Citrine Informatics' steel_strength dataset via matminer. Dropping 9 alloys missing "
            "elongation from 312 raw steels leaves 303 unique candidates: 289 feasible, 14 infeasible below 5 percent, "
            "and a feasible optimum at 2,510 megapascals and 7.7 percent elongation — containing 17.5 weight percent Ni, "
            "11.5 percent Co, and 4.2 percent Mo. All labels remain hidden until queried one alloy at a time."
        ),
    },
    {
        "title": "Five shared random starts balance initial GP fitting with 25 adaptive queries.",
        "images": ["fig_s1_start.png"],
        "notes": (
            "With fewer than 1,500 candidates, the 10 percent budget caps each campaign at 30 total queries, starts included. "
            "We initialize each seed with 5 starting steels chosen by uniform random sampling without replacement — shown as "
            "blue stars for seed 2 among 298 hidden gray candidates.\n"
            "Five starts strike a practical balance: they provide a minimal sample to fit an initial GP kernel in our "
            "13-dimensional composition space while preserving 25 adaptive queries — 83 percent of the budget — for guided search. "
            "Every method shares the exact same 5 starts on each seed for a fair, matched comparison against random search."
        ),
    },
    {
        "title": "Matérn-5/2 GPs on 13 alloy elements reach 5-fold CV R²=0.72 with conservative σ.",
        "images": ["fig0b_gp_parity.png"],
        "notes": (
            "We represent each steel using its 13 measured alloying element weight percents rather than 132 Magpie descriptors, "
            "which overfit on 5 to 30 observations. A StandardScaler is fitted strictly in-loop on queried steels to prevent leakage.\n"
            "We train two independent Gaussian processes — for yield strength and elongation — updated on both feasible and infeasible "
            "queries. Each uses an isotropic Constant times Matérn-5/2 kernel plus a WhiteKernel for experimental noise. "
            "Uncertainty comes from the posterior predictive standard deviation sigma, and hyperparameters are fitted via "
            "marginal log-likelihood maximization with multi-start L-BFGS-B. On 5-fold cross-validation across all 303 steels, "
            "the strength GP reaches R-squared 0.72, RMSE 161 megapascals, and 79 percent one-sigma coverage — conservative "
            "error bars, though prediction error is larger during early small-sample sequential search."
        ),
    },
    {
        "title": "Constrained acquisition multiplies EI by feasibility probability to avoid infeasible steels.",
        "images": ["fig_s3_acquisition.png"],
        "notes": (
            "To maximize yield strength while enforcing elongation at least 5 percent, our acquisition rule uses constrained "
            "Expected Improvement, cEI — multiplying EI above the best feasible steel by the constraint GP's feasibility probability, "
            "P of elongation at least 5 percent. We also benchmark constrained UCB with beta equal to 2, unconstrained EI, and "
            "exploitation-only Greedy Mean.\n"
            "Predictive uncertainty sigma in EI and beta equals 2 in cUCB balance exploration against exploitation, while P of "
            "feasibility steers queries away from below-5-percent-elongation regions. In this real snapshot at query 12 of seed 10, "
            "unconstrained EI selects the orange diamond at 0.59 feasibility probability — truly infeasible at 2 percent elongation — "
            "whereas cEI chooses the blue star at 0.88 probability, feasible at 13 percent, avoiding the violation even though it "
            "does not beat the incumbent 1,798 megapascals on that step."
        ),
    },
    {
        "title": "Each query reveals one hidden label, updates both GPs, and repeats 30 times.",
        "images": ["fig0a_bo_workflow.png"],
        "notes": (
            "This diagram summarizes the closed loop. From 5 shared starts, each step fits the in-loop scaler and both GPs on "
            "queried steels only, scores the remaining pool, and queries one alloy from HiddenLabelOracle. Each query reveals "
            "both properties; infeasible queries still consume budget and update both GPs to refine the boundary through 30 queries. "
            "An automated pytest no-peeking test scrambles unqueried labels and proves identical trajectories.\n"
            "Before showing results, our benchmark runs across 20 fixed seeds, 0 to 19, against uniform random search on the "
            "identical 303-steel pool, 30-query budget, 5 shared starts, and 20 seeds. We report mean plus or minus one standard "
            "deviation for best feasible yield strength, infeasible count, top-5-percent hit rate above 1,949 megapascals, and Acceleration Factor."
        ),
    },
    {
        "title": "Constrained BO beats random search by 175–216 MPa within 30 queries.",
        "images": ["fig2_best_so_far.png"],
        "notes": (
            "On our main convergence plot, the horizontal axis tracks queries 1 to 30 with the dotted line at 5 starts, and "
            "the vertical axis tracks best feasible yield strength in megapascals, with the 2,510-megapascal optimum at top. "
            "Curves show the 20-seed mean and shaded bands show plus or minus one standard deviation for Random and cEI.\n"
            "By query 30, random search reaches 2,153 plus or minus 277 megapascals, while Greedy Mean drops to 2,069 megapascals "
            "by stalling locally without exploration. Uncertainty-aware BO pulls ahead: EI reaches 2,326, cEI reaches 2,328 plus or "
            "minus 237 megapascals — plus 175 over random, paired 95 percent CI plus 35 to plus 316 — and cUCB leads at 2,369 plus "
            "or minus 234 megapascals, beating random by 216 with CI plus 78 to plus 354."
        ),
    },
    {
        "title": "Constrained BO cuts EI's infeasible queries by 23–31% while reaching 95% hit rate.",
        "images": ["fig3_infeasible_queries.png", "fig3b_hit_rate_af.png"],
        "notes": (
            "Panel (a) compares infeasible below-5-percent-elongation queries out of 30 with plus or minus one standard deviation "
            "error bars. Random averages 1.25 infeasible queries, matching the 4.6 percent base rate, whereas unconstrained EI "
            "incurs 5.00 plus or minus 1.86. Crucially, cEI preserves essentially identical strength to EI — plus 2.6 megapascals — "
            "while significantly cutting infeasible queries by 23 percent to 3.85, paired 95 percent CI minus 1.80 to minus 0.55; "
            "cUCB cuts them by 31 percent to 3.45. Again, infeasible queries still inform both GPs.\n"
            "Panel (b) shows top-5-percent feasible hit rate above 1,949 megapascals with Acceleration Factor right-censored at "
            "budget 30 for non-hitting seeds. Random and Greedy Mean succeed in only 65 percent of seeds, whereas EI, cEI, and cUCB "
            "all reach 95 percent with AF of 1.43, 1.26, and 1.17."
        ),
    },
    {
        "title": "BO stalls on poor starts and drops below random at 15% elongation.",
        "images": ["fig4_stall_analysis.png", "fig5_threshold_sensitivity.png"],
        "notes": (
            "Finally, where did our loop stall or fail? In panel (a), median cEI on seed 2 reaches 2,487 megapascals, whereas "
            "worst-case cEI on seed 18 stalls at 1,871 from query 17 to 30: although 11 of its final 13 queries were feasible, "
            "none surpassed 1,871 because its initial 5 points missed the simultaneous high-Ni, high-Co region and small-sample "
            "GP error stalled exploration. Unconstrained EI on seed 10 incurs 9 infeasible queries and plateaus at 2,006.\n"
            "In panel (b), tightening elongation to 15 percent makes half the pool infeasible under strong strength-ductility "
            "anti-correlation; small-sample constraint GP error causes EI at 1,432 and cEI at 1,503 megapascals to drop below random at 1,629.\n"
            "Our key limitation is composition-only data without heat-treatment or processing history, creating irreducible noise "
            "and narrowing our claim strictly to composition-only screening on this 303-steel Citrine pool.\n"
            "Did our expectation hold? In 20-seed mean gain at 5 percent elongation, constrained BO exceeded plus 100 megapascals "
            "(plus 175 to plus 216, paired CI above zero), though wide seed spread (CI lower bounds plus 35 and plus 78) means "
            "plus 100 is not guaranteed every run. In one sentence: within 30 queries on this 303-steel composition-only pool at "
            "5 percent elongation, constrained BO beats random by 175 to 216 megapascals on average, lifts top-5-percent reliability "
            "from 65 to 95 percent, and significantly cuts EI's infeasible queries by 23 to 31 percent, though gains break down at 15 percent. Thank you."
        ),
    },
]


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float,
    color: RGBColor,
    bold: bool = False,
    alignment=PP_ALIGN.CENTER,
    vertical_anchor=MSO_ANCHOR.MIDDLE,
    underline: bool = False,
):
    tx = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tx.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    bodyPr = tf._txBody.find(qn("a:bodyPr"))
    anchor_map = {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}
    bodyPr.set("anchor", anchor_map[vertical_anchor])

    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alignment
        run = p.add_run()
        run.text = line
        run.font.name = "Arial"
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.underline = underline
        run.font.color.rgb = color
    return tx


def _add_hline(slide, y_in: float, thickness_pt: float) -> None:
    """Draw a full-width horizontal navy bar using a thin rectangle for crisp rendering."""
    h_in = thickness_pt / 72.0
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.0),
        Inches(y_in),
        Inches(SLIDE_W_IN),
        Inches(h_in),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = NAVY_RGB
    shape.line.fill.background()


def _add_double_line_pptx(slide, y_top_in: float) -> None:
    """Add UNIST lab template double navy line (thick top + thin bottom)."""
    _add_hline(slide, y_top_in, thickness_pt=3.2)
    _add_hline(slide, y_top_in + 0.068, thickness_pt=1.0)


def _add_picture_fit_pptx(
    slide,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_w: float,
    box_h: float,
    h_align: str = "center",
) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    w = box_w
    h = w / aspect
    if h > box_h:
        h = box_h
        w = h * aspect
    if h_align == "left":
        left = box_left
    elif h_align == "right":
        left = box_left + (box_w - w)
    else:
        left = box_left + (box_w - w) / 2.0
    top = box_top + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), Inches(w), Inches(h))


def _add_footer_pptx(slide, page_num: int, logo_unist: Path, logo_msml: Path) -> None:
    """Add UNIST / MSML Lab footer with double navy line, logos, and Page N."""
    _add_double_line_pptx(slide, y_top_in=6.82)
    _add_picture_fit_pptx(slide, logo_unist, box_left=0.14, box_top=6.93, box_w=3.2, box_h=0.49, h_align="left")
    _add_picture_fit_pptx(slide, logo_msml, box_left=10.0, box_top=6.93, box_w=3.18, box_h=0.49, h_align="right")
    _add_textbox(
        slide,
        left=5.4,
        top=6.97,
        width=2.533,
        height=0.40,
        text=f"Page {page_num}",
        font_size=12.5,
        color=NAVY_RGB,
        bold=True,
        alignment=PP_ALIGN.CENTER,
        vertical_anchor=MSO_ANCHOR.MIDDLE,
    )


def build_pptx(fig_dir: Path, out_pptx: Path) -> None:
    """Generate UNIST / MSML Lab styled PPTX with synchronized English speaker notes."""
    logo_unist = ASSETS_DIR / "logo_unist.png"
    logo_msml = ASSETS_DIR / "logo_msml.png"
    header_grad = ASSETS_DIR / "header_gradient.png"

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W_IN)
    prs.slide_height = Inches(SLIDE_H_IN)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Cover (white background, top & bottom double navy lines, logos) ---
    s1 = prs.slides.add_slide(blank)
    fill = s1.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE_RGB

    _add_double_line_pptx(s1, y_top_in=0.90)
    _add_textbox(
        s1,
        left=0.8,
        top=1.35,
        width=SLIDE_W_IN - 1.6,
        height=1.75,
        text=COVER["title"],
        font_size=36,
        color=NAVY_RGB,
        bold=True,
        alignment=PP_ALIGN.CENTER,
        vertical_anchor=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        s1,
        left=0.8,
        top=3.18,
        width=SLIDE_W_IN - 1.6,
        height=0.52,
        text=COVER["subtitle_1"],
        font_size=18.5,
        color=NAVY_RGB,
        bold=False,
        alignment=PP_ALIGN.CENTER,
    )
    _add_textbox(
        s1,
        left=0.8,
        top=3.72,
        width=SLIDE_W_IN - 1.6,
        height=0.45,
        text=COVER["subtitle_2"],
        font_size=15.5,
        color=DARK_RGB,
        bold=False,
        alignment=PP_ALIGN.CENTER,
    )
    _add_textbox(
        s1,
        left=0.8,
        top=4.78,
        width=SLIDE_W_IN - 1.6,
        height=0.55,
        text=COVER["author"],
        font_size=24,
        color=DARK_RGB,
        bold=False,
        alignment=PP_ALIGN.CENTER,
    )
    _add_textbox(
        s1,
        left=0.8,
        top=5.32,
        width=SLIDE_W_IN - 1.6,
        height=0.40,
        text=COVER["email"],
        font_size=14.5,
        color=LINK_RGB,
        bold=False,
        underline=True,
        alignment=PP_ALIGN.CENTER,
    )
    _add_textbox(
        s1,
        left=0.8,
        top=5.92,
        width=SLIDE_W_IN - 1.6,
        height=0.42,
        text=COVER["date"],
        font_size=15,
        color=DARK_RGB,
        bold=True,
        alignment=PP_ALIGN.CENTER,
    )
    _add_footer_pptx(s1, page_num=1, logo_unist=logo_unist, logo_msml=logo_msml)
    s1.notes_slide.notes_text_frame.text = COVER["notes"]

    # --- Slides 2–9: Gradient header banner + pure figure(s) + UNIST/MSML footer ---
    for idx, spec in enumerate(CONTENT_SLIDES, start=2):
        slide = prs.slides.add_slide(blank)
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = WHITE_RGB

        # Full-width horizontal gradient banner (pale blue -> deep navy -> pale blue)
        slide.shapes.add_picture(
            str(header_grad),
            Inches(0.0),
            Inches(0.14),
            Inches(SLIDE_W_IN),
            Inches(0.84),
        )
        _add_textbox(
            slide,
            left=0.55,
            top=0.14,
            width=SLIDE_W_IN - 1.10,
            height=0.84,
            text=spec["title"],
            font_size=19.5,
            color=WHITE_RGB,
            bold=True,
            alignment=PP_ALIGN.CENTER,
            vertical_anchor=MSO_ANCHOR.MIDDLE,
        )

        # Pure figure area (no bullets, no text boxes, no captions)
        content_top = 1.10
        content_h = 5.58
        margin_x = 0.50
        content_w = SLIDE_W_IN - 2 * margin_x
        imgs = [fig_dir / name for name in spec["images"]]

        if len(imgs) == 1:
            _add_picture_fit_pptx(slide, imgs[0], margin_x, content_top, content_w, content_h)
        else:
            gap = 0.32
            half_w = (content_w - gap) / 2.0
            _add_picture_fit_pptx(slide, imgs[0], margin_x, content_top, half_w, content_h)
            _add_picture_fit_pptx(slide, imgs[1], margin_x + half_w + gap, content_top, half_w, content_h)

        _add_footer_pptx(slide, page_num=idx, logo_unist=logo_unist, logo_msml=logo_msml)
        slide.notes_slide.notes_text_frame.text = spec["notes"]

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"Presentation saved (with English speaker notes): {out_pptx}")


def _place_img_pdf(
    fig: plt.Figure,
    img_path: Path,
    box_left_in: float,
    box_top_in: float,
    box_w_in: float,
    box_h_in: float,
    h_align: str = "center",
    stretch: bool = False,
) -> None:
    """Place an image onto a 13.333 x 7.5 in matplotlib figure using top-down inch coords."""
    img = mpimg.imread(str(img_path))
    if stretch:
        w, h = box_w_in, box_h_in
        left, top = box_left_in, box_top_in
    else:
        ih, iw = img.shape[:2]
        aspect = iw / ih
        w = box_w_in
        h = w / aspect
        if h > box_h_in:
            h = box_h_in
            w = h * aspect
        if h_align == "left":
            left = box_left_in
        elif h_align == "right":
            left = box_left_in + (box_w_in - w)
        else:
            left = box_left_in + (box_w_in - w) / 2.0
        top = box_top_in + (box_h_in - h) / 2.0

    bottom_norm = 1.0 - (top + h) / SLIDE_H_IN
    ax = fig.add_axes([left / SLIDE_W_IN, bottom_norm, w / SLIDE_W_IN, h / SLIDE_H_IN])
    ax.imshow(img, aspect="auto" if stretch else "equal")
    ax.axis("off")


def _draw_double_line_pdf(ax: plt.Axes, y_top_in: float) -> None:
    y1 = 1.0 - y_top_in / SLIDE_H_IN
    y2 = 1.0 - (y_top_in + 0.068) / SLIDE_H_IN
    ax.plot([0.0, 1.0], [y1, y1], color=NAVY_HEX, linewidth=3.4, solid_capstyle="butt")
    ax.plot([0.0, 1.0], [y2, y2], color=NAVY_HEX, linewidth=1.1, solid_capstyle="butt")


def _add_footer_pdf(fig: plt.Figure, ax: plt.Axes, page_num: int, logo_unist: Path, logo_msml: Path) -> None:
    _draw_double_line_pdf(ax, y_top_in=6.82)
    _place_img_pdf(fig, logo_unist, 0.14, 6.93, 3.2, 0.49, h_align="left")
    _place_img_pdf(fig, logo_msml, 10.0, 6.93, 3.18, 0.49, h_align="right")
    y_pg = 1.0 - 7.17 / SLIDE_H_IN
    ax.text(0.5, y_pg, f"Page {page_num}", ha="center", va="center", color=NAVY_HEX, fontsize=12.5, fontweight="bold")


def build_pdf(fig_dir: Path, out_pdf: Path) -> None:
    """Export identical 16:9 UNIST / MSML Lab submission PDF (strictly ZERO speaker notes)."""
    logo_unist = ASSETS_DIR / "logo_unist.png"
    logo_msml = ASSETS_DIR / "logo_msml.png"
    header_grad = ASSETS_DIR / "header_gradient.png"

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

    with PdfPages(out_pdf) as pdf:
        # --- Slide 1: Cover ---
        fig = plt.figure(figsize=(SLIDE_W_IN, SLIDE_H_IN))
        fig.patch.set_facecolor("#FFFFFF")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        _draw_double_line_pdf(ax, y_top_in=0.90)
        ax.text(
            0.5,
            1.0 - 2.22 / SLIDE_H_IN,
            COVER["title"],
            ha="center",
            va="center",
            color=NAVY_HEX,
            fontsize=35,
            fontweight="bold",
            linespacing=1.24,
        )
        ax.text(0.5, 1.0 - 3.44 / SLIDE_H_IN, COVER["subtitle_1"], ha="center", va="center", color=NAVY_HEX, fontsize=18)
        ax.text(0.5, 1.0 - 3.94 / SLIDE_H_IN, COVER["subtitle_2"], ha="center", va="center", color="#1A1A1A", fontsize=15)
        ax.text(0.5, 1.0 - 5.05 / SLIDE_H_IN, COVER["author"], ha="center", va="center", color="#1A1A1A", fontsize=23)
        ax.text(0.5, 1.0 - 5.52 / SLIDE_H_IN, COVER["email"], ha="center", va="center", color=LINK_HEX, fontsize=14)
        # Subtle underline under email
        ax.plot([0.415, 0.585], [1.0 - 5.65 / SLIDE_H_IN] * 2, color=LINK_HEX, linewidth=0.9)
        ax.text(0.5, 1.0 - 6.13 / SLIDE_H_IN, COVER["date"], ha="center", va="center", color="#1A1A1A", fontsize=14.5, fontweight="bold")
        _add_footer_pdf(fig, ax, page_num=1, logo_unist=logo_unist, logo_msml=logo_msml)

        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # --- Slides 2–9 ---
        for idx, spec in enumerate(CONTENT_SLIDES, start=2):
            fig = plt.figure(figsize=(SLIDE_W_IN, SLIDE_H_IN))
            fig.patch.set_facecolor("#FFFFFF")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")

            _place_img_pdf(fig, header_grad, 0.0, 0.14, SLIDE_W_IN, 0.84, stretch=True)
            # Title text on top layer
            ax_top = fig.add_axes([0, 0, 1, 1], facecolor="none")
            ax_top.set_xlim(0, 1)
            ax_top.set_ylim(0, 1)
            ax_top.axis("off")
            wrapped = textwrap.fill(spec["title"], width=94)
            ax_top.text(
                0.5,
                1.0 - 0.56 / SLIDE_H_IN,
                wrapped,
                ha="center",
                va="center",
                color="#FFFFFF",
                fontsize=18.8,
                fontweight="bold",
                linespacing=1.18,
            )

            content_top = 1.10
            content_h = 5.58
            margin_x = 0.50
            content_w = SLIDE_W_IN - 2 * margin_x
            imgs = [fig_dir / name for name in spec["images"]]

            if len(imgs) == 1:
                _place_img_pdf(fig, imgs[0], margin_x, content_top, content_w, content_h)
            else:
                gap = 0.32
                half_w = (content_w - gap) / 2.0
                _place_img_pdf(fig, imgs[0], margin_x, content_top, half_w, content_h)
                _place_img_pdf(fig, imgs[1], margin_x + half_w + gap, content_top, half_w, content_h)

            _add_footer_pdf(fig, ax_top, page_num=idx, logo_unist=logo_unist, logo_msml=logo_msml)
            pdf.savefig(fig, dpi=200)
            plt.close(fig)

    print(f"Submission PDF saved (no speaker notes): {out_pdf}")


def main() -> None:
    fig_dir = ROOT / "figures"
    out_pptx = ROOT / "slides" / "MSE49101_Steel_BO.pptx"
    out_pdf = ROOT / "slides" / "MSE49101_Steel_BO.pdf"

    for asset in ["logo_unist.png", "logo_msml.png", "header_gradient.png"]:
        p = ASSETS_DIR / asset
        assert p.exists(), f"Missing slide asset: {p}"

    for spec in CONTENT_SLIDES:
        n_words = len(spec["title"].split())
        assert n_words <= 15, f"Title exceeds 15 words ({n_words}): {spec['title']}"
        assert "brittle" not in spec["title"].lower(), f"Avoid 'brittle' in title: {spec['title']}"
        for fname in spec["images"]:
            p = fig_dir / fname
            assert p.exists(), f"Missing required figure: {p}"

    build_pptx(fig_dir, out_pptx)
    build_pdf(fig_dir, out_pdf)

    per_slide = [len(s["notes"].split()) for s in [COVER] + CONTENT_SLIDES]
    total_words = sum(per_slide)
    print(
        f"Sanity check | slides={len(per_slide)}, max_title_words={max(len(s['title'].split()) for s in CONTENT_SLIDES)}, "
        f"english_words={total_words} (~{total_words / 130.0:.2f} min @ 130 wpm, ~{total_words / 125.0:.2f} min @ 125 wpm)"
    )
    for i, w in enumerate(per_slide, 1):
        print(f"  Slide {i}: {w:3d} words (~{w / 130.0 * 60:4.0f}s)")


if __name__ == "__main__":
    main()

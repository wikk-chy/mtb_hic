#!/usr/bin/env python3
"""
Apply exact, vector-clean fixes to Manuscript Figure_1.pdf / Fig-1-updated.jpg
and Figure_2.pdf / Fig-2-updated.jpg:
  1. Figure 1 Panel c: replace temporary test title 'original' -> 'WT ori–ter saddle'
  2. Figure 1 Panel m: swap mislabeled GO purple strips 'MF' <-> 'CC'
     ('cell envelope' GO:0030313 = CC; 4 '... activity' terms = MF)
  3. Figure 2 Panel a: replace title 'Protein-DNA Network promote 3D genome'
     -> 'Protein-DNA Network promotes 3D genome'
  4. Figure 2 Panel a: replace embedded network image (xref=7700) with updated
     18-boundary high-zorder rendering where all 18 CID boundaries are unobstructed.
"""
from pathlib import Path
import hashlib
import fitz
from PIL import Image, ImageOps

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
PROJ = ROOT / "Establishment_and_remodeling_of_the_Mycobacterium_tuberculosis"
BK = PROJ / "backups/20261125_audit_fixes"
OUT_QA = ROOT / "analysis/manuscript_fixes_20261125/qa_crops"
OUT_QA.mkdir(parents=True, exist_ok=True)

ARIAL_TTF = "/System/Library/Fonts/Supplemental/Arial.ttf"
ARIAL_ITALIC_TTF = "/System/Library/Fonts/Supplemental/Arial Italic.ttf"
assert Path(ARIAL_TTF).exists(), f"Missing Arial font: {ARIAL_TTF}"
assert Path(ARIAL_ITALIC_TTF).exists(), f"Missing Arial Italic font: {ARIAL_ITALIC_TTF}"


def render_jpg(pdf_path: Path, jpg_path: Path, dpi: int = 400):
    with fitz.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        img.save(jpg_path, quality=98, subsampling=0, dpi=(dpi, dpi), optimize=True)
        return img.size


def patch_figure_1():
    src = BK / "Figure_1.pdf"
    dst_pdf = PROJ / "figures_pdf/Figure_1.pdf"
    dst_jpg = PROJ / "figures/Fig-1-updated.jpg"

    doc = fitz.open(src)
    pg = doc[0]
    arial = fitz.Font(fontfile=ARIAL_TTF)

    # 1) Redact ONLY the text glyphs for 'original', 'MF', 'CC' (fill=False preserves purple boxes & borders!)
    # Exact bboxes measured from Figure_1.pdf:
    #   'original': (379.38, 145.92, 414.84, 160.56), origin=(379.38, 156.98), size=11.00
    #   'strength 1.30 log2': (353.09, 158.51, 441.16, 173.16) -> x_center=397.125
    #   'MF': (331.94, 777.06, 345.25, 791.50), origin=(335.19, 777.06), inside rect (333.6, 770.1, 344.5, 797.9)
    #   'CC': (446.63, 711.23, 459.94, 725.67), origin=(449.88, 711.23), inside rect (447.8, 670.4, 458.7, 767.5)
    for r in [
        fitz.Rect(350.0, 145.0, 444.0, 174.0),   # Both lines of Panel c title (cleanly avoids descender/ascender overlap)
        fitz.Rect(334.0, 774.0, 344.2, 794.0),   # 'MF' strictly inside purple box (333.6..344.5, 770.1..797.9)
        fitz.Rect(448.2, 708.0, 458.3, 728.0),   # 'CC' strictly inside purple box (447.8..458.7, 670.4..767.5)
    ]:
        pg.add_redact_annot(r, fill=False)
    pg.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
    )

    # 2) Insert replacement vector TrueType Arial text
    # Panel c title: Line 1 'WT ori–ter saddle', Line 2 'strength 1.30 log2', both centered at x=397.125
    for txt_line, y_base in [("WT ori\u2013ter saddle", 156.98), ("strength 1.30 log2", 169.58)]:
        w_line = arial.text_length(txt_line, fontsize=11.0)
        pg.insert_text(
            fitz.Point(397.125 - w_line / 2.0, y_base),
            txt_line,
            fontname="ArialTT",
            fontfile=ARIAL_TTF,
            fontsize=11.0,
            color=(0, 0, 0),
        )

    # Panel m left-bottom purple strip (333.6, 770.1, 344.5, 797.9) -> 'CC' rotated 270 deg (top-to-bottom like BP)
    # Note: in PyMuPDF, rotate=270 writes downwards (+y direction, dir=(0.0, 1.0)), matching 'BP' (origin x=335.19)!
    txt_cc = "CC"
    w_cc = arial.text_length(txt_cc, fontsize=10.0)
    y_cc = (770.1 + 797.9) / 2.0 - w_cc / 2.0
    pg.insert_text(
        fitz.Point(335.45, y_cc),
        txt_cc,
        fontname="ArialTT",
        fontfile=ARIAL_TTF,
        fontsize=10.0,
        rotate=270,
        color=(0, 0, 0),
    )

    # Panel m right purple strip (447.8, 670.4, 458.7, 767.5) -> 'MF' rotated 270 deg
    txt_mf = "MF"
    w_mf = arial.text_length(txt_mf, fontsize=10.0)
    y_mf = (670.4 + 767.5) / 2.0 - w_mf / 2.0
    pg.insert_text(
        fitz.Point(449.65, y_mf),
        txt_mf,
        fontname="ArialTT",
        fontfile=ARIAL_TTF,
        fontsize=10.0,
        rotate=270,
        color=(0, 0, 0),
    )

    doc.save(dst_pdf, garbage=3, deflate=True)
    doc.close()

    # Verify & save QA crops
    sz = render_jpg(dst_pdf, dst_jpg, dpi=400)
    with fitz.open(dst_pdf) as dcheck:
        p = dcheck[0]
        p.get_pixmap(clip=fitz.Rect(315, 138, 465, 315), dpi=280).save(OUT_QA / "fig1_panel_c_fixed.png")
        p.get_pixmap(clip=fitz.Rect(225, 652, 468, 820), dpi=280).save(OUT_QA / "fig1_panel_m_fixed.png")
        assert len(p.search_for("original")) == 0, "Still found 'original' in Figure_1.pdf!"
        assert len(p.search_for("WT ori")) == 1, "Missing new Panel c title!"
        t3 = sum(1 for f in p.get_fonts(full=True) if f[1] == "Type3")
        sha = hashlib.sha256(dst_pdf.read_bytes()).hexdigest()
        print(f"Figure_1.pdf patched: size={dst_pdf.stat().st_size/1e6:.2f} MB, JPG={sz}, Type3={t3}, SHA={sha}")


def patch_figure_2():
    src = BK / "Figure_2.pdf"
    dst_pdf = PROJ / "figures_pdf/Figure_2.pdf"
    dst_jpg = PROJ / "figures/Fig-2-updated.jpg"
    new_net_raw = ROOT / "docx_latex_conversion/generated/Fig2a_integrated_network_18_boundaries_notitle.png"
    assert new_net_raw.exists(), f"Missing regenerated Fig 2a image: {new_net_raw}"

    # Fit regenerated network cleanly to the exact 1550x1610 aspect ratio of xref=7700
    # without distortion (white padding so the circular graph fills the exact bbox [22.4, 36.5, 232.4, 254.6])
    im_raw = Image.open(new_net_raw).convert("RGB")
    # Tight-crop whitespace first, then pad cleanly to exact 1550x1610 aspect
    import numpy as np
    arr = np.array(im_raw)
    mask = (arr < 252).any(axis=2)
    ys, xs = np.where(mask)
    im_tight = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    # Match exact visual margins of original xref=7700 (1550x1610, tight ball was 1517x1565 -> ~2% margin)
    target_w, target_h = 1550, 1610
    inner_w, inner_h = int(target_w * 0.97), int(target_h * 0.97)
    im_fit = ImageOps.contain(im_tight, (inner_w, inner_h), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    ox = (target_w - im_fit.width) // 2
    oy = (target_h - im_fit.height) // 2
    canvas.paste(im_fit, (ox, oy))
    fitted_path = OUT_QA / "fig2_panel_a_fitted_18bd.png"
    canvas.save(fitted_path, optimize=True)

    doc = fitz.open(src)
    pg = doc[0]
    arial = fitz.Font(fontfile=ARIAL_TTF)

    # 1) Replace Panel a network bitmap (xref=7700 at bbox=[22.4, 36.5, 232.4, 254.6])
    pg.replace_image(7700, filename=str(fitted_path))

    # 2) Fix grammar in Panel a title (cleanly replace both lines to avoid descender/ascender bleed):
    #    Line 1: 'Protein-DNA Network promotes 3D genome' (baseline y=24.85)
    #    Line 2: 'organization in ' + italic 'Mycobacterium tuberculosis' (baseline y=36.85), centered at x=127.62
    arial_it = fitz.Font(fontfile=ARIAL_ITALIC_TTF)
    c_title = (0x23 / 255.0, 0x1F / 255.0, 0x20 / 255.0)
    pg.add_redact_annot(fitz.Rect(30.0, 14.0, 226.0, 40.5), fill=False)
    pg.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
    )

    txt_a1 = "Protein-DNA Network promotes 3D genome"
    w_a1 = arial.text_length(txt_a1, fontsize=10.0)
    pg.insert_text(
        fitz.Point(127.62 - w_a1 / 2.0, 24.85),
        txt_a1,
        fontname="ArialTT",
        fontfile=ARIAL_TTF,
        fontsize=10.0,
        color=c_title,
    )
    txt_a2_reg = "organization in "
    txt_a2_it = "Mycobacterium tuberculosis"
    w_a2_reg = arial.text_length(txt_a2_reg, fontsize=10.0)
    w_a2_it = arial_it.text_length(txt_a2_it, fontsize=10.0)
    x_a2 = 127.62 - (w_a2_reg + w_a2_it) / 2.0
    pg.insert_text(
        fitz.Point(x_a2, 36.85),
        txt_a2_reg,
        fontname="ArialTT",
        fontfile=ARIAL_TTF,
        fontsize=10.0,
        color=c_title,
    )
    pg.insert_text(
        fitz.Point(x_a2 + w_a2_reg, 36.85),
        txt_a2_it,
        fontname="ArialItalicTT",
        fontfile=ARIAL_ITALIC_TTF,
        fontsize=10.0,
        color=c_title,
    )

    doc.save(dst_pdf, garbage=3, deflate=True)
    doc.close()

    sz = render_jpg(dst_pdf, dst_jpg, dpi=400)
    with fitz.open(dst_pdf) as dcheck:
        p = dcheck[0]
        p.get_pixmap(clip=fitz.Rect(0, 0, 250, 300), dpi=260).save(OUT_QA / "fig2_panel_a_fixed.png")
        txt_norm = p.get_text().replace("\xa0", " ").replace("\xad", "-")
        assert "Network promotes 3D genome" in txt_norm, "Missing 'Network promotes 3D genome'!"
        assert "Network promote 3D" not in txt_norm, "Still found 'Network promote 3D'!"
        t3 = sum(1 for f in p.get_fonts(full=True) if f[1] == "Type3")
        sha = hashlib.sha256(dst_pdf.read_bytes()).hexdigest()
        print(f"Figure_2.pdf patched: size={dst_pdf.stat().st_size/1e6:.2f} MB, JPG={sz}, Type3={t3}, SHA={sha}")


if __name__ == "__main__":
    patch_figure_1()
    patch_figure_2()

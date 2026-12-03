#!/usr/bin/env python3
"""
Vector-clean updates to Manuscript Figure_2.pdf / Fig-2-updated.jpg and
Figure_3.pdf / Fig-3.jpg:
  1. Figure 2 Panel g: fix dashed-line legend 'Identity Median: 57.35%' -> 'Median -log10(E): 57.35'
     (the y-axis is -log10(e-value) and the exact median of -log10(E-value) across all 2,434 hits is 57.35).
  2. Figure 2 Panel l: update label 'NapM_r = 0.6214' -> 'NapM_r = 0.5719' so it matches the exact
     Pearson r of all 61 plotted purple dots and Source_Data_Fig_2.xlsx :: Fig2l_COH_WT_vs_KO.
  3. Figure 3 Panel f: replace outdated pre-revision ori-ter boxplot with the updated per-replicate
     ori-ter O/E comparison (n=4 biological replicates per condition: WT 0.642 ± 0.030,
     WT-Hypoxia 0.825 ± 0.019, WT-Latency 0.852 ± 0.023; Welch's t-test P = 1.3e-4 and P = 4.5e-5),
     100% matching Source_Data_Fig_3.xlsx :: Fig3f_OriTer_Metrics, Methods, and Response Fig. 15C.
"""
import hashlib
from pathlib import Path
import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
PROJ = ROOT / "Establishment_and_remodeling_of_the_Mycobacterium_tuberculosis"
BK = ROOT / "analysis/source_data_supp_20261201/backups/manuscript"
OUT = ROOT / "analysis/source_data_supp_20261201/qa_figs"
OUT.mkdir(parents=True, exist_ok=True)

ARIAL_TTF = "/System/Library/Fonts/Supplemental/Arial.ttf"
assert Path(ARIAL_TTF).exists()


def render_jpg(pdf_path: Path, jpg_path: Path, dpi: int = 400):
    with fitz.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        img.save(jpg_path, quality=98, subsampling=0, dpi=(dpi, dpi), optimize=True)
        return img.size


def build_fig3f_vector_pdf(out_pdf: Path):
    """Build Panel f at exact Figure_3.pdf dimensions (136 x 111 pt = 1.889 x 1.542 in)."""
    df = pd.read_csv(ROOT / "hic_review/review_results/R4_comment4/tables/replicate_metrics.csv")
    wt = df[df.condition == "WT"]["ori_ter_OE"].values
    hyp = df[df.condition == "hypoxia"]["ori_ter_OE"].values
    lat = df[df.condition == "latent"]["ori_ter_OE"].values

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.0,
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.8,
        "axes.linewidth": 0.72,
        "mathtext.default": "regular",
    })

    fig, ax = plt.subplots(figsize=(137.0 / 72.0, 111.0 / 72.0))
    fig.patch.set_alpha(0.0)
    fig.subplots_adjust(left=0.225, right=0.985, bottom=0.145, top=0.955)

    groups = [wt, hyp, lat]
    labels = ["WT-Control", "WT-Hypoxia", "WT-Latency"]
    colors = ["#3B867F", "#D3B36C", "#C57157"]
    xs = np.array([0, 1, 2])
    offsets = np.array([-0.15, -0.05, 0.05, 0.15])

    for i, (vals, col) in enumerate(zip(groups, colors)):
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        ax.bar(i, mu, width=0.58, color=col, alpha=0.84, edgecolor="#222222", lw=0.72, zorder=2)
        ax.errorbar(i, mu, yerr=sd, fmt="none", ecolor="#111111", elinewidth=0.85,
                    capsize=2.6, capthick=0.85, zorder=4)
        ax.scatter(i + offsets, vals, s=9.5, color="#FFFFFF", edgecolor="#111111",
                   linewidths=0.62, zorder=5)

    # Exact Welch's t-test brackets (from stats_tests.csv: 1.28e-4 and 4.53e-5)
    def bracket(x1, x2, y, h, txt):
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="#111111", lw=0.72, zorder=6)
        ax.text((x1 + x2) / 2.0, y + h + 0.008, txt, ha="center", va="bottom",
                fontsize=5.55, color="#111111")

    bracket(0, 1, 0.925, 0.024, r"$P = 1.3 \times 10^{-4}$")
    bracket(0, 2, 1.080, 0.024, r"$P = 4.5 \times 10^{-5}$")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.0, 1.26)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    ax.set_ylabel("ori–ter interaction strength (O/E)", labelpad=2.2)
    ax.tick_params(axis="both", length=2.2, width=0.65, pad=1.8)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_color("#111111")
        ax.spines[sp].set_linewidth(0.72)

    fig.savefig(out_pdf, dpi=300, transparent=True)
    plt.close(fig)
    print(f"Generated vector Panel f: {out_pdf}")


def patch_figure_3():
    panel_pdf = OUT / "Fig3f_new_vector.pdf"
    build_fig3f_vector_pdf(panel_pdf)

    src = BK / "Figure_3.pdf"
    dst_pdf = PROJ / "figures_pdf/Figure_3.pdf"
    dst_jpg = PROJ / "figures/Fig-3.jpg"

    doc = fitz.open(src)
    pg = doc[0]

    # Redact ONLY text inside old Panel f (instant, avoids scanning 100k vector dots in other panels),
    # then cover old Panel f box graphics cleanly with opaque white rects (strictly clear of letter 'f' at 183.1, 317.7..336.3)
    pg.add_redact_annot(fitz.Rect(189.0, 323.0, 316.0, 437.0), fill=(1, 1, 1))
    pg.add_redact_annot(fitz.Rect(178.0, 340.0, 190.0, 437.0), fill=(1, 1, 1))
    pg.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
    )
    sh = pg.new_shape()
    sh.draw_rect(fitz.Rect(189.0, 323.0, 316.0, 437.0))
    sh.draw_rect(fitz.Rect(178.0, 340.0, 190.0, 437.0))
    sh.finish(color=None, fill=(1, 1, 1))
    sh.commit(overlay=True)

    panel_doc = fitz.open(panel_pdf)
    pg.show_pdf_page(fitz.Rect(178.0, 325.0, 315.0, 436.0), panel_doc, 0, overlay=True)
    panel_doc.close()

    doc.save(dst_pdf, garbage=1, deflate=True)
    doc.close()

    sz = render_jpg(dst_pdf, dst_jpg, dpi=400)
    with fitz.open(dst_pdf) as dc:
        p = dc[0]
        p.get_pixmap(clip=fitz.Rect(168, 308, 330, 445), dpi=260).save(OUT / "fig3_panel_f_after.png")
        t3 = sum(1 for f in p.get_fonts(full=True) if f[1] == "Type3")
        sha = hashlib.sha256(dst_pdf.read_bytes()).hexdigest()
        print(f"Figure_3.pdf patched: size={dst_pdf.stat().st_size/1e6:.2f} MB, JPG={sz}, Type3={t3}, SHA={sha}")


def patch_figure_2():
    src = BK / "Figure_2.pdf"
    dst_pdf = PROJ / "figures_pdf/Figure_2.pdf"
    dst_jpg = PROJ / "figures/Fig-2-updated.jpg"

    doc = fitz.open(src)
    pg = doc[0]
    c_g = (0x23 / 255.0, 0x1F / 255.0, 0x20 / 255.0)
    c_l = (0x6D / 255.0, 0x6C / 255.0, 0x86 / 255.0)

    # 1) Panel g: 'Identity Median: 57.35%' -> 'Median -log10(E): 57.35'
    #    exact bbox=(491.34, 322.22, 577.17, 332.87), origin=(491.34, 330.27), size=8.00
    # 2) Panel l: 'NapM_r = 0.6214' -> 'NapM_r = 0.5719'
    #    exact bbox=(441.07, 726.10, 503.10, 736.75), origin=(441.07, 734.15), size=8.00
    pg.add_redact_annot(fitz.Rect(490.5, 321.8, 578.5, 333.5), fill=False)
    pg.add_redact_annot(fitz.Rect(440.5, 725.8, 505.0, 737.2), fill=False)
    pg.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
    )

    pg.insert_text(
        fitz.Point(491.34, 330.27),
        "Median \u2212log10(E): 57.35",
        fontname="ArialTT",
        fontfile=ARIAL_TTF,
        fontsize=8.0,
        color=c_g,
    )
    pg.insert_text(
        fitz.Point(441.07, 734.15),
        "NapM_r = 0.5719",
        fontname="ArialTT",
        fontfile=ARIAL_TTF,
        fontsize=8.0,
        color=c_l,
    )

    doc.save(dst_pdf, garbage=3, deflate=True)
    doc.close()

    sz = render_jpg(dst_pdf, dst_jpg, dpi=400)
    with fitz.open(dst_pdf) as dc:
        p = dc[0]
        p.get_pixmap(clip=fitz.Rect(275, 290, 590, 460), dpi=240).save(OUT / "fig2_panel_g_after.png")
        p.get_pixmap(clip=fitz.Rect(390, 680, 590, 822), dpi=260).save(OUT / "fig2_panel_l_after.png")
        t3 = sum(1 for f in p.get_fonts(full=True) if f[1] == "Type3")
        sha = hashlib.sha256(dst_pdf.read_bytes()).hexdigest()
        print(f"Figure_2.pdf patched: size={dst_pdf.stat().st_size/1e6:.2f} MB, JPG={sz}, Type3={t3}, SHA={sha}")


if __name__ == "__main__":
    patch_figure_2()
    patch_figure_3()

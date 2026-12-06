#!/usr/bin/env python3
"""
Build clean vector replacement for Main Figure 2 Panel e combining Response Fig. 16E
(Top 10 double-anchor proteins across 41 loops) and Response Fig. 16F (NapM circular-shift
null enrichment, simplified to a single crisp P = 0.033 annotation without the crowded text box).

Outputs a preview patched Figure_2_v2_preview.{pdf,png} + zoom crop for visual inspection
before overwriting the manuscript / submission package files.
"""
from pathlib import Path
import sys

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
BASE = ROOT / "hic_review"
R4C6 = BASE / "review_results/R4_comment6"
R1P  = BASE / "review_results/R1_mechanism_reanalysis/06_permutation_tests"
SRC_FIG2 = ROOT / "Establishment_and_remodeling_of_the_Mycobacterium_tuberculosis/figures_pdf/Figure_2.pdf"
OUT = ROOT / "analysis/manuscript_fixes_20261206"
OUT.mkdir(parents=True, exist_ok=True)
E_PDF = OUT / "Fig2e_replacement_vector.pdf"
E_PNG = OUT / "Fig2e_replacement_vector.png"

stage = sys.argv[1] if len(sys.argv) > 1 else "plot"

if stage == "plot":
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    bridging = pd.read_csv(R4C6 / "loop_network_analysis/tables/bridging_proteins.csv")
    null_int = np.load(R1P / "null_loop_bridging_interval_both.npy")
    uni_both = pd.read_csv(R1P / "loop_bridging_unified.csv")
    uni_both = uni_both[uni_both.metric == "both"].set_index("definition")
    p_shift = float(uni_both.loc["interval", "p_empirical"])
    null_mean = float(uni_both.loc["interval", "null_mean"])
    null_sd = float(uni_both.loc["interval", "null_sd"])
    print(f"Verified circular-shift null: obs=17, mean={null_mean:.2f} +/- {null_sd:.2f}, P={p_shift:.4f}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.edgecolor": "#231F20",
        "axes.linewidth": 0.65,
        "xtick.color": "#231F20",
        "ytick.color": "#231F20",
        "text.color": "#231F20",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.bfit": "Arial:italic:bold",
        "savefig.facecolor": "white",
    })

    C_NAPM  = "#C0392B"
    C_SLATE = "#64748B"
    C_NULL  = "#94A3B8"
    C_TEXT  = "#231F20"

    def clean_spines(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", length=2.2, width=0.62)

    W_IN = 250.0 / 72.0
    H_IN = 216.0 / 72.0
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    gs = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.24, 0.96],
        hspace=0.52,
        left=0.285, right=0.965, top=0.935, bottom=0.098,
    )

    ax1 = fig.add_subplot(gs[0])
    top10 = bridging.head(10).iloc[::-1].reset_index(drop=True)
    labels1 = ["NapM (Rv0047c)" if p == "Rv0047c" else p for p in top10.protein]
    cols1 = [C_NAPM if p == "Rv0047c" else C_SLATE for p in top10.protein]
    y1 = np.arange(len(top10))
    ax1.barh(y1, top10.n_loops_bridged, color=cols1, edgecolor="#231F20", lw=0.40, height=0.68)
    for idx, (val, p) in enumerate(zip(top10.n_loops_bridged, top10.protein)):
        ax1.text(
            val + 0.40, idx, f"{int(val)}", va="center", ha="left",
            fontsize=7.1, fontweight="bold" if p == "Rv0047c" else "normal",
            color=C_NAPM if p == "Rv0047c" else C_TEXT,
        )
    ax1.set_yticks(y1, labels1, fontsize=7.0)
    for tlbl in ax1.get_yticklabels():
        if "NapM" in tlbl.get_text():
            tlbl.set_fontweight("bold")
            tlbl.set_color(C_NAPM)
    ax1.set_xlim(0, 20.5)
    ax1.set_xticks([0, 5, 10, 15, 20])
    ax1.set_xlabel("Loops with both anchors bound (of 41)", fontsize=7.4, labelpad=2.0)
    ax1.set_title("Top double-anchor proteins (41 loops)", loc="left", pad=4.5, fontsize=8.2, fontweight="bold", color=C_TEXT)
    clean_spines(ax1)

    ax2 = fig.add_subplot(gs[1])
    p1 = ax1.get_position()
    p2 = ax2.get_position()
    ax2.set_position([0.165, p2.y0, p1.x1 - 0.165, p2.height])

    bins_f = np.arange(0.5, 23.5, 1.0)
    ax2.hist(null_int, bins=bins_f, density=True, color=C_NULL, edgecolor="white", lw=0.45, alpha=0.88,
             label="Circular-shift null (10,000)")
    ymax_f = ax2.get_ylim()[1]
    stem_h = ymax_f * 1.04
    ax2.plot([17, 17], [0, stem_h], color=C_NAPM, lw=1.8, zorder=4, label="Observed NapM (17/41)")
    ax2.scatter([17], [stem_h], color=C_NAPM, s=22, zorder=5)
    ax2.text(17.55, stem_h * 0.96, rf"$\mathbfit{{P}}$ = {p_shift:.3f}", ha="left", va="center",
             fontsize=7.8, fontweight="bold", color=C_NAPM)
    ax2.set_xlim(1.5, 23.0)
    ax2.set_xticks([5, 10, 15, 20])
    ax2.set_ylim(0, ymax_f * 1.66)
    ax2.set_yticks([0.0, 0.1, 0.2])
    ax2.set_xlabel("NapM doubly bound loops (of 41)", fontsize=7.4, labelpad=2.0)
    ax2.set_ylabel("Density", fontsize=7.4, labelpad=2.5)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.00),
               ncol=1, fontsize=6.9, handlelength=1.2, labelspacing=0.18)
    ax2.set_title("NapM double-anchor enrichment", loc="left", pad=4.5, fontsize=8.2, fontweight="bold", color=C_TEXT)
    clean_spines(ax2)

    fig.savefig(E_PDF, transparent=True)
    fig.savefig(E_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved vector Panel e: {E_PDF}")

elif stage == "patch":
    import fitz

    doc = fitz.open(SRC_FIG2)
    pg = doc[0]
    # Redact old Panel e while preserving native panel letter 'e' at (11.39, 590.49, 18.06, 606.46)
    pg.add_redact_annot(fitz.Rect(24.0, 601.0, 258.0, 635.0), fill=(1, 1, 1))
    pg.add_redact_annot(fitz.Rect(0.0, 612.0, 258.0, 822.0), fill=(1, 1, 1))
    pg.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
    )

    with fitz.open(E_PDF) as edoc:
        pg.show_pdf_page(fitz.Rect(6.0, 601.0, 256.0, 817.0), edoc, 0)

    prev_pdf = OUT / "Figure_2_v2_preview.pdf"
    prev_png = OUT / "Figure_2_v2_preview.png"
    zoom_png = OUT / "Figure_2_v2_panel_e_zoom.png"
    doc.save(prev_pdf, garbage=3, deflate=True)
    doc.close()

    with fitz.open(prev_pdf) as dchk:
        p = dchk[0]
        p.get_pixmap(dpi=160, alpha=False).save(prev_png)
        p.get_pixmap(clip=fitz.Rect(0, 565, 275, 824), dpi=280, alpha=False).save(zoom_png)
        t3 = sum(1 for f in p.get_fonts(full=True) if f[1] == "Type3")
        old_hits = len(p.search_for("bridged"))
        print(f"Preview saved: {prev_pdf} | Type3={t3} | legacy 'bridged' hits={old_hits}")

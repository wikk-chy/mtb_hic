#!/usr/bin/env python3
"""
Surgically update Extended Data Fig. 6 Panel e labels in vector PDF (Type3 = 0):
  1) Y-axis label: 'segregation strength / log2((AA+BB)/AB)'
       -> 'ori-ter separation / log2(mu_same / mu_cross)'
  2) Bracket P-values harmonized with exact manuscript text:
       'p = 0.001'     -> 'P = 5.9 x 10^-4'
       'p = 3 x 10^-8' -> 'P = 2.6 x 10^-8'
       'p = 0.048'     -> 'P = 0.048'
       'p = 0.15'      -> 'P = 0.15'
Preserves all other panels and vector geometry 100% untouched.
"""
from pathlib import Path
import sys

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
SRC = ROOT / "NSMB_A53134_Submission_Package/04_Extended_Data_Figures_PDF/Extended_Data_Fig_6.pdf"
OUT = ROOT / "analysis/manuscript_fixes_20261206"
OUT.mkdir(parents=True, exist_ok=True)

stage = sys.argv[1] if len(sys.argv) > 1 else "plot"

if stage == "plot":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "text.color": "#000000",
    })

    # 1) Rotated 2-line y-axis label matching exact box (22 pt wide x 86 pt tall)
    W_Y, H_Y = 22.0 / 72.0, 86.0 / 72.0
    fig = plt.figure(figsize=(W_Y, H_Y), dpi=300)
    fig.text(
        0.50, 0.50,
        "ori–ter separation\n" + r"$\log_2(\mu_{\mathrm{same}}/\mu_{\mathrm{cross}})$",
        rotation=90, ha="center", va="center", fontsize=6.99, linespacing=1.18, color="#000000",
    )
    fig.savefig(OUT / "ed6_ylabel.pdf", transparent=True)
    plt.close(fig)

    # 2) Crisp individual P-value vector labels (exact 6.1 pt Arial for clean bracket clearance)
    p_specs = [
        ("p_hyp", r"$\mathit{P}$ = 5.9 × 10$^{-4}$", 56.0, 12.0, 6.2),
        ("p_lat", r"$\mathit{P}$ = 2.6 × 10$^{-8}$", 56.0, 12.0, 6.2),
        ("p_ko",  r"$\mathit{P}$ = 0.048",           36.0, 12.0, 6.0),
        ("p_kh",  r"$\mathit{P}$ = 0.15",            34.0, 12.0, 6.2),
    ]
    for tag, txt, wpt, hpt, fsz in p_specs:
        fig = plt.figure(figsize=(wpt / 72.0, hpt / 72.0), dpi=300)
        fig.text(0.5, 0.5, txt, ha="center", va="center", fontsize=fsz, color="#000000")
        fig.savefig(OUT / f"ed6_{tag}.pdf", transparent=True)
        plt.close(fig)
    print("Built vector label patches for Extended Data Fig. 6 Panel e.")

elif stage == "patch":
    import fitz

    doc = fitz.open(SRC)
    pg = doc[0]

    # Redact ONLY the target text spans with fill=None so every vector bracket line stays 100% intact!
    redacts = [
        fitz.Rect(379.0, 292.0, 399.0, 359.0),  # old y-axis label
        fitz.Rect(438.5, 299.2, 468.0, 308.4),  # p = 0.001
        fitz.Rect(448.5, 274.8, 488.5, 284.0),  # p = 3 x 10^-8
        fitz.Rect(468.5, 283.1, 498.0, 292.3),  # p = 0.048
        fitz.Rect(530.5, 291.4, 556.0, 300.6),  # p = 0.15
    ]
    for r in redacts:
        pg.add_redact_annot(r, fill=None)
    pg.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
    )

    # Place rotated y-axis label centered at (388.8, 325.3)
    with fitz.open(OUT / "ed6_ylabel.pdf") as d:
        pg.show_pdf_page(fitz.Rect(377.8, 282.3, 399.8, 368.3), d, 0)

    # Place exact P-values centered at exact bracket midpoints with clean clearance above each bracket
    placements = [
        ("ed6_p_hyp.pdf", 453.30, 304.8, 56.0, 12.0),
        ("ed6_p_lat.pdf", 468.28, 279.6, 56.0, 12.0),
        ("ed6_p_ko.pdf",  483.26, 289.9, 36.0, 12.0),
        ("ed6_p_kh.pdf",  543.20, 296.8, 34.0, 12.0),
    ]
    for fname, cx, cy, wpt, hpt in placements:
        with fitz.open(OUT / fname) as d:
            pg.show_pdf_page(fitz.Rect(cx - wpt / 2, cy - hpt / 2, cx + wpt / 2, cy + hpt / 2), d, 0)

    out_pdf = OUT / "Extended_Data_Fig_6_v2_preview.pdf"
    doc.save(out_pdf, garbage=3, deflate=True)
    doc.close()

    with fitz.open(out_pdf) as dc:
        p = dc[0]
        p.get_pixmap(dpi=160, alpha=False).save(OUT / "Extended_Data_Fig_6_v2_preview.png")
        p.get_pixmap(clip=fitz.Rect(370, 245, 595, 420), dpi=300, alpha=False).save(OUT / "Extended_Data_Fig_6_v2_panel_e_zoom.png")
        t3 = sum(1 for f in p.get_fonts(full=True) if f[1] == "Type3")
        txt = p.get_text("text")
        bad = [w for w in ["segregation", "Segregation", "AA+BB", "compartment"] if w in txt]
        print(f"Saved preview: {out_pdf} | Type3={t3} | legacy hits={bad}")

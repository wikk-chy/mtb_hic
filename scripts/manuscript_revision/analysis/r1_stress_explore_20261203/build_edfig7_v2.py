#!/usr/bin/env python3
"""
Build the revised 7-panel (a–g) Extended Data Fig. 7 (v2) synced with Response Fig. 1 (v6)
and Working Model (v3):
  - Establishment_and_remodeling_of_the_Mycobacterium_tuberculosis/figures/Fig6-sup.jpg (400 DPI)
  - Establishment_and_remodeling_of_the_Mycobacterium_tuberculosis/figures_pdf/Extended_Data_Fig_7.pdf (100% vector, Type3=0)
  - NSMB_A53134_Submission_Package/04_Extended_Data_Figures_PDF/Extended_Data_Fig_7.pdf (100% vector, Type3=0)

Layout (exact A4 portrait 8.27 x 11.42 in, matching Extended_Data_Fig_1.pdf):
  Row 1: a (Circos multi-omics overview + Track Key) | b (b1 WT & b2 napM-KO 1-kb insulation mean ± 95% CI)
  Row 2: c (KO vs WT 2-kb O/E split-squares: kstR & citA) | d (3-contrast stacked direction bars: KO vs WT, WT-H vs WT, KO-H vs WT)
  Row 3: e (KO-H vs WT 2-kb O/E split-squares: zmp1 & PE_PGRS10) | f (f1 ΔRNA vs Δins + f2 DEGs vs Non-DEGs)
  Row 4: g (Full-width pure-vector Working Model v3 — symmetrical Hypoxia WT vs napM-KO, unaltered KO Unbound, no right outcome badges)
"""

import base64
import io
import math
import os
import subprocess
import numpy as np
import pandas as pd
import cooler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path
from scipy import stats
from PIL import Image

ROOT = "/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review"
OUT = f"{ROOT}/analysis/r1_stress_explore_20261203/edfig7_build_v2"
os.makedirs(OUT, exist_ok=True)


# ===========================================================================
# PART 1: BUILD COMPACT PURE-VECTOR WORKING MODEL (v2: 1120 x 528 px)
# ===========================================================================
def make_hic_minimap_b64(mode: str, size: int = 160, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    idx = np.arange(size)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    dist = np.abs(ii - jj).astype(float)
    base = 1.0 / ((dist / 6.5 + 1.0) ** 0.72)

    b1, b2 = size / 3.0, 2.0 * size / 3.0
    dom_i = (ii >= b1).astype(int) + (ii >= b2).astype(int)
    dom_j = (jj >= b1).astype(int) + (jj >= b2).astype(int)
    same_dom = (dom_i == dom_j)

    mat = base.copy()
    if mode == "wt":
        mat = np.where(same_dom, mat * 1.48 + 0.14, mat * 0.56)
        b_cross = (np.abs(ii - b1) < 2.2) | (np.abs(jj - b1) < 2.2) | (np.abs(ii - b2) < 2.2) | (np.abs(jj - b2) < 2.2)
        mat = np.where(b_cross & (dist > 3), mat * 0.78, mat)
        mat += 0.45 * np.exp(-(dist ** 2) / (2.0 * 3.0 ** 2))
    elif mode == "ko_weak":
        mat = np.where(same_dom, mat * 1.18 + 0.08, mat * 0.96)
        sq1 = ((ii < b1) & (jj >= b1) & (jj < b2)) | ((jj < b1) & (ii >= b1) & (ii < b2))
        sq2 = ((ii >= b1) & (ii < b2) & (jj >= b2)) | ((jj >= b1) & (jj < b2) & (ii >= b2))
        bleed = np.exp(-((dist - size * 0.17) ** 2) / (2.0 * (size * 0.13) ** 2))
        mat += np.where(sq1 | sq2, 0.34 * bleed, 0.0)
        mat += 0.38 * np.exp(-(dist ** 2) / (2.0 * 3.6 ** 2))

    noise = rng.normal(0.0, 0.038, size=(size, size))
    noise = 0.5 * (noise + noise.T)
    mat = np.clip(mat + noise, 0.0, 1.35)

    v = np.clip(mat / 1.28, 0.0, 1.0)
    stops = np.array([0.00, 0.22, 0.48, 0.75, 1.00])
    if mode == "ko_weak":
        r_s = np.array([255, 254, 249, 224, 158])
        g_s = np.array([252, 232, 166,  78,  26])
        b_s = np.array([248, 214, 134,  48,  22])
    else:
        r_s = np.array([255, 253, 242, 214, 145])
        g_s = np.array([253, 234, 165,  62,  18])
        b_s = np.array([253, 230, 154,  58,  28])

    rgb = np.stack([
        np.interp(v, stops, r_s).astype(np.uint8),
        np.interp(v, stops, g_s).astype(np.uint8),
        np.interp(v, stops, b_s).astype(np.uint8),
    ], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_wave_path(x0, y0, width, amp=4.5, cycles=3.0, steps=80):
    pts = []
    for k in range(steps + 1):
        t = k / steps
        x = x0 + t * width
        y = y0 + amp * math.sin(2.0 * math.pi * cycles * t)
        pts.append(f"{'M' if k == 0 else 'L'}{x:.2f},{y:.2f}")
    return " ".join(pts)


def build_insulation_path(x0, y_base, width, mode="wt", scale=1.0):
    pts = []
    steps = 120
    for k in range(steps + 1):
        t = k / steps
        x = x0 + t * width
        v1 = math.exp(-((t - 1.0 / 3.0) ** 2) / (2.0 * 0.068 ** 2))
        v2 = math.exp(-((t - 2.0 / 3.0) ** 2) / (2.0 * 0.068 ** 2))
        shoulder = -2.0 * math.sin(math.pi * t) * (1.0 - 0.5 * (v1 + v2))
        if mode == "wt":
            dy = 21.0 * (v1 + 0.96 * v2) + shoulder
        elif mode == "ko_weak":
            dy = 5.5 * (v1 + 0.95 * v2) - 3.6 + 0.6 * shoulder
        else:
            dy = 0.0
        pts.append(f"{'M' if k == 0 else 'L'}{x:.2f},{y_base + scale * dy:.2f}")
    return " ".join(pts)


def build_folded_domain_svg(cx, cy, rx=56, ry=27, uid="d1", seed_shift=0.0):
    s = seed_shift
    d_back = (
        f"M {cx - 54:.1f},{cy + 12:.1f} "
        f"C {cx - 48:.1f},{cy - 15 + s:.1f} {cx - 24:.1f},{cy - 25 - s:.1f} {cx - 12:.1f},{cy - 5:.1f} "
        f"C {cx - 1:.1f},{cy + 14:.1f} {cx + 12:.1f},{cy - 23 + s:.1f} {cx + 27:.1f},{cy - 11:.1f} "
        f"C {cx + 42:.1f},{cy + 0:.1f} {cx + 44:.1f},{cy + 12:.1f} {cx + 54:.1f},{cy + 12:.1f}"
    )
    d_front = (
        f"M {cx - 52:.1f},{cy + 12:.1f} "
        f"C {cx - 52:.1f},{cy - 3:.1f} {cx - 36:.1f},{cy - 20 + s:.1f} {cx - 26:.1f},{cy - 1:.1f} "
        f"C {cx - 16:.1f},{cy + 17:.1f} {cx - 40:.1f},{cy + 18:.1f} {cx - 30:.1f},{cy - 1:.1f} "
        f"C {cx - 20:.1f},{cy - 23 - s:.1f} {cx + 4:.1f},{cy - 25 + s:.1f} {cx + 6:.1f},{cy + 2:.1f} "
        f"C {cx + 8:.1f},{cy + 20:.1f} {cx - 13:.1f},{cy + 16:.1f} {cx - 5:.1f},{cy - 3:.1f} "
        f"C {cx + 2:.1f},{cy - 20 + s:.1f} {cx + 26:.1f},{cy - 22 - s:.1f} {cx + 30:.1f},{cy + 2:.1f} "
        f"C {cx + 34:.1f},{cy + 18:.1f} {cx + 15:.1f},{cy + 18:.1f} {cx + 21:.1f},{cy + 3:.1f} "
        f"C {cx + 27:.1f},{cy - 11:.1f} {cx + 44:.1f},{cy - 10 + s:.1f} {cx + 44:.1f},{cy + 5:.1f} "
        f"C {cx + 44:.1f},{cy + 13:.1f} {cx + 48:.1f},{cy + 12:.1f} {cx + 54:.1f},{cy + 12:.1f}"
    )
    return f"""
    <g id="{uid}">
      <ellipse cx="{cx}" cy="{cy + 1}" rx="{rx}" ry="{ry}" fill="url(#domainCloud)" opacity="0.88"/>
      <path d="{d_back}" fill="none" stroke="#7B99CC" stroke-width="8.0" stroke-linecap="round" stroke-linejoin="round" opacity="0.72"/>
      <path d="{d_back}" fill="none" stroke="#C7DAFA" stroke-width="5.0" stroke-linecap="round" stroke-linejoin="round" opacity="0.78"/>
      <path d="{d_front}" fill="none" stroke="#6482B8" stroke-width="9.4" stroke-linecap="round" stroke-linejoin="round" opacity="0.28" transform="translate(0,2.0)"/>
      <path d="{d_front}" fill="none" stroke="#5372AA" stroke-width="8.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="{d_front}" fill="none" stroke="url(#coilGrad)" stroke-width="6.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="{d_front}" fill="none" stroke="#FFFFFF" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" opacity="0.68" transform="translate(-0.5,-0.9)"/>
    </g>
    """


def build_compact_working_model_pdf() -> str:
    """Render revised compact Working Model (1120 x 528 px, symmetrical WT vs KO, KO Unbound = WT Unbound)."""
    W, H = 1120, 528
    hic_wt_b = make_hic_minimap_b64("wt", size=160, seed=42)
    hic_wt_u = make_hic_minimap_b64("wt", size=160, seed=42)
    hic_ko_w = make_hic_minimap_b64("ko_weak", size=160, seed=101)
    hic_ko_u = make_hic_minimap_b64("wt", size=160, seed=42)

    ccx, ccy, cr = 104, 96, 58

    def arc_path(a0_deg, a1_deg, radius=cr):
        a0, a1 = math.radians(a0_deg), math.radians(a1_deg)
        x0, y0 = ccx + radius * math.cos(a0), ccy + radius * math.sin(a0)
        x1, y1 = ccx + radius * math.cos(a1), ccy + radius * math.sin(a1)
        large = 1 if (a1_deg - a0_deg) > 180 else 0
        return f"M {x0:.2f},{y0:.2f} A {radius},{radius} 0 {large},1 {x1:.2f},{y1:.2f}"

    bead_svgs = []
    for ang in [-90, -28, 32, 108, 152, -148]:
        rad = math.radians(ang)
        bx, by = ccx + cr * math.cos(rad), ccy + cr * math.sin(rad)
        bead_svgs.append(
            f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="6.6" fill="url(#napmSphere)" '
            f'stroke="#4C1D95" stroke-width="0.9" filter="url(#softShadow)"/>'
        )

    def pt_on_c(deg, radius=cr + 6):
        r = math.radians(deg)
        return ccx + radius * math.cos(r), ccy + radius * math.sin(r)

    zb1, zb2 = pt_on_c(-40), pt_on_c(-14)
    zu1, zu2 = pt_on_c(6), pt_on_c(28)

    # Symmetrical WT & napM-KO columns (no right-hand outcome badges)
    r1y, r2y = 123, 219
    fib_w = 100
    map_sz = 72
    ins_w = 108
    wt_fib_x, wt_map_x, wt_ins_x = 368, 488, 588
    ko_fib_x, ko_map_x, ko_ins_x = 744, 864, 964

    wave_wt_b = build_wave_path(wt_fib_x, r1y, fib_w, amp=4.5, cycles=3.0)
    wave_ko_b = build_wave_path(ko_fib_x, r1y, fib_w, amp=4.5, cycles=3.0)
    wave_wt_u = build_wave_path(wt_fib_x, r2y, fib_w, amp=4.5, cycles=3.0)
    wave_ko_u = build_wave_path(ko_fib_x, r2y, fib_w, amp=4.5, cycles=3.0)

    ins_wt_b     = build_insulation_path(wt_ins_x, r1y - 10, ins_w, "wt", scale=0.92)
    ins_ko_b_ref = build_insulation_path(ko_ins_x, r1y - 10, ins_w, "wt", scale=0.92)
    ins_ko_b     = build_insulation_path(ko_ins_x, r1y - 10, ins_w, "ko_weak", scale=0.92)

    ins_wt_u     = build_insulation_path(wt_ins_x, r2y - 10, ins_w, "wt", scale=0.92)
    ins_ko_u     = build_insulation_path(ko_ins_x, r2y - 10, ins_w, "wt", scale=0.92)

    dir_ins_wt     = build_insulation_path(52, 421, 148, "wt", scale=0.82)
    dir_ins_ko_ref = build_insulation_path(272, 421, 148, "wt", scale=0.82)
    dir_ins_ko     = build_insulation_path(272, 421, 148, "ko_weak", scale=0.82)

    dom1 = build_folded_domain_svg(602, 434, uid="dom1", seed_shift=-2.0)
    dom2 = build_folded_domain_svg(786, 434, uid="dom2", seed_shift=2.2)
    dom3 = build_folded_domain_svg(970, 434, uid="dom3", seed_shift=-1.5)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W}px; height: {H}px; overflow: hidden; background: #FFFFFF;
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  svg {{ display: block; width: {W}px; height: {H}px; }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <radialGradient id="napmSphere" cx="34%" cy="30%" r="68%">
      <stop offset="0%" stop-color="#D8B4FE"/><stop offset="32%" stop-color="#9333EA"/>
      <stop offset="78%" stop-color="#6B21A8"/><stop offset="100%" stop-color="#4C1D95"/>
    </radialGradient>
    <linearGradient id="hdrPurple" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#6D3BB8"/><stop offset="50%" stop-color="#7C46CB"/><stop offset="100%" stop-color="#6431AE"/>
    </linearGradient>
    <radialGradient id="glowPurple" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#A855F7" stop-opacity="0.34"/><stop offset="100%" stop-color="#A855F7" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowOrange" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FB923C" stop-opacity="0.45"/><stop offset="100%" stop-color="#FB923C" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="bandPurple" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#DDD6FE" stop-opacity="0.08"/><stop offset="50%" stop-color="#C4B5FD" stop-opacity="0.45"/><stop offset="100%" stop-color="#DDD6FE" stop-opacity="0.08"/>
    </linearGradient>
    <linearGradient id="bandOrange" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FED7AA" stop-opacity="0.08"/><stop offset="50%" stop-color="#FDBA74" stop-opacity="0.42"/><stop offset="100%" stop-color="#FED7AA" stop-opacity="0.08"/>
    </linearGradient>
    <linearGradient id="zoomPurple" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#C4B5FD" stop-opacity="0.34"/><stop offset="100%" stop-color="#EDE9FE" stop-opacity="0.05"/>
    </linearGradient>
    <linearGradient id="zoomBlue" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#93C5FD" stop-opacity="0.34"/><stop offset="100%" stop-color="#DBEAFE" stop-opacity="0.05"/>
    </linearGradient>
    <linearGradient id="coilGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F1F6FF"/><stop offset="55%" stop-color="#DCE8FB"/><stop offset="100%" stop-color="#BBD0F5"/>
    </linearGradient>
    <radialGradient id="domainCloud" cx="50%" cy="50%" r="55%">
      <stop offset="0%" stop-color="#DBEAFE" stop-opacity="0.82"/><stop offset="100%" stop-color="#EFF6FF" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="directArrow" gradientUnits="userSpaceOnUse" x1="212" y1="378" x2="256" y2="378">
      <stop offset="0%" stop-color="#7C3AED"/><stop offset="100%" stop-color="#EA580C"/>
    </linearGradient>
    <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.8" stdDeviation="3.0" flood-color="#312E81" flood-opacity="0.06"/>
    </filter>
    <filter id="softShadow" x="-30%" y="-30%" width="160%" height="160%">
      <feDropShadow dx="0" dy="1.2" stdDeviation="1.2" flood-color="#1E1B4B" flood-opacity="0.24"/>
    </filter>
    <marker id="arrowSlate" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrowOrange" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#EA580C"/>
    </marker>
    <clipPath id="clipHic1"><rect x="{wt_map_x}" y="{r1y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6"/></clipPath>
    <clipPath id="clipHic2"><rect x="{ko_map_x}" y="{r1y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6"/></clipPath>
    <clipPath id="clipHic3"><rect x="{wt_map_x}" y="{r2y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6"/></clipPath>
    <clipPath id="clipHic4"><rect x="{ko_map_x}" y="{r2y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6"/></clipPath>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- TOP-LEFT: CIRCULAR CHROMOSOME + 4-ITEM LEGEND -->
  <polygon points="{zb1[0]:.1f},{zb1[1]:.1f} 218,74 218,166 {zb2[0]:.1f},{zb2[1]:.1f}" fill="url(#zoomPurple)"/>
  <polygon points="{zu1[0]:.1f},{zu1[1]:.1f} 218,176 218,266 {zu2[0]:.1f},{zu2[1]:.1f}" fill="url(#zoomBlue)"/>

  <g>
    <circle cx="{ccx}" cy="{ccy}" r="{cr}" fill="none" stroke="#CBD5E1" stroke-width="9.5"/>
    <circle cx="{ccx}" cy="{ccy}" r="{cr}" fill="none" stroke="#F1F5F9" stroke-width="6.0"/>
    <path d="{arc_path(-42, -14)}" fill="none" stroke="#C4B5FD" stroke-width="10.5" stroke-linecap="round" opacity="0.88"/>
    <path d="{arc_path(-104, -76)}" fill="none" stroke="#C4B5FD" stroke-width="10.5" stroke-linecap="round" opacity="0.72"/>
    <path d="{arc_path(94, 166)}" fill="none" stroke="#C4B5FD" stroke-width="10.5" stroke-linecap="round" opacity="0.65"/>
    <path d="{arc_path(4, 28)}" fill="none" stroke="#93C5FD" stroke-width="10.5" stroke-linecap="round" opacity="0.88"/>
    <path d="{arc_path(48, 80)}" fill="none" stroke="#93C5FD" stroke-width="10.5" stroke-linecap="round" opacity="0.65"/>
    <path d="{arc_path(-136, -112)}" fill="none" stroke="#93C5FD" stroke-width="10.5" stroke-linecap="round" opacity="0.65"/>
    <circle cx="{ccx}" cy="{ccy}" r="{cr + 4.0}" fill="none" stroke="#64748B" stroke-width="0.9" opacity="0.7"/>
    <circle cx="{ccx}" cy="{ccy}" r="{cr - 4.0}" fill="none" stroke="#64748B" stroke-width="0.9" opacity="0.7"/>
    <path d="{arc_path(-40, -14, cr + 8.5)}" fill="none" stroke="#7C3AED" stroke-width="1.5" stroke-linecap="round"/>
    <path d="{arc_path(6, 28, cr + 8.5)}" fill="none" stroke="#2563EB" stroke-width="1.5" stroke-linecap="round"/>
    {"".join(bead_svgs)}
    <text x="{ccx}" y="{ccy - 2}" text-anchor="middle" font-size="13" font-style="italic" font-weight="600" fill="#1E293B">M. tuberculosis</text>
    <text x="{ccx}" y="{ccy + 14}" text-anchor="middle" font-size="10.5" fill="#64748B">4.41 Mb</text>
  </g>

  <g transform="translate(38, 177)" font-size="12.5" fill="#334155">
    <circle cx="14" cy="8" r="6.2" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8"/>
    <text x="32" y="12.5" font-weight="600" fill="#1E293B">NapM</text>
    <rect x="4" y="24" width="20" height="11" rx="3.2" fill="#EDE9FE" stroke="#C4B5FD" stroke-width="1"/>
    <text x="32" y="33.5">Bound</text>
    <rect x="4" y="44" width="20" height="11" rx="3.2" fill="#EBF3FF" stroke="#93C5FD" stroke-width="1"/>
    <text x="32" y="53.5">Unbound</text>
    <path d="M 3,71 Q 9,65 14,71 T 25,71" fill="none" stroke="#EA580C" stroke-width="2.3" stroke-linecap="round"/>
    <text x="32" y="74.5">Weakened</text>
  </g>

  <!-- TOP-RIGHT: HYPOXIA 2x2 COMPARISON CARD (Symmetrical, no right outcome boxes) -->
  <g filter="url(#cardShadow)">
    <rect x="218" y="8" width="886" height="258" rx="13" fill="#FFFFFF" stroke="#CFC2E8" stroke-width="1.35"/>
    <path d="M 218,21 A 13,13 0 0,1 231,8 L 1091,8 A 13,13 0 0,1 1104,21 L 1104,40 L 218,40 Z" fill="url(#hdrPurple)"/>
    <text x="661" y="30" text-anchor="middle" font-size="18.5" font-weight="700" fill="#FFFFFF" letter-spacing="0.4">Hypoxia</text>
  </g>

  <rect x="364" y="47" width="342" height="22" rx="11" fill="#E6F0FF"/>
  <text x="535" y="62.5" text-anchor="middle" font-size="14.5" font-weight="700" fill="#1E3A8A">WT</text>

  <rect x="740" y="47" width="342" height="22" rx="11" fill="#FFF0E5"/>
  <text x="911" y="62.5" text-anchor="middle" font-size="14.5" font-weight="700" fill="#9A3412"><tspan font-style="italic">napM</tspan>-KO</text>

  <g font-size="10.2" fill="#64748B" text-anchor="middle" font-weight="500">
    <text x="{wt_fib_x + fib_w/2:.1f}" y="81">Chromatin</text>
    <text x="{wt_map_x + map_sz/2:.1f}" y="81">Hi-C map</text>
    <text x="{wt_ins_x + ins_w/2:.1f}" y="81">Insulation</text>
    <text x="{ko_fib_x + fib_w/2:.1f}" y="81">Chromatin</text>
    <text x="{ko_map_x + map_sz/2:.1f}" y="81">Hi-C map</text>
    <text x="{ko_ins_x + ins_w/2:.1f}" y="81">Insulation</text>
  </g>

  <line x1="723" y1="50" x2="723" y2="256" stroke="#E2E8F0" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="234" y1="171" x2="1088" y2="171" stroke="#E2E8F0" stroke-width="1.2"/>

  <!-- ROW 1: BOUND -->
  <rect x="232" y="94" width="110" height="58" rx="10" fill="#EFE9FA" stroke="#DDD6FE" stroke-width="1"/>
  <circle cx="256" cy="116" r="5.5" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.7"/>
  <text x="268" y="121.5" font-size="15" font-weight="700" fill="#3B1D70">Bound</text>
  <text x="287" y="139.5" text-anchor="middle" font-size="11.0" fill="#5B3A91">(NapM-occupied)</text>

  <ellipse cx="{wt_fib_x + fib_w/2:.1f}" cy="{r1y + 5}" rx="48" ry="11" fill="url(#glowPurple)"/>
  <path d="{wave_wt_b}" fill="none" stroke="#64748B" stroke-width="5.0" stroke-linecap="round"/>
  <path d="{wave_wt_b}" fill="none" stroke="#E2E8F0" stroke-width="2.2" stroke-linecap="round"/>
  <circle cx="{wt_fib_x + 21}" cy="{r1y - 4}" r="6.5" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
  <circle cx="{wt_fib_x + 50}" cy="{r1y - 4}" r="6.5" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
  <circle cx="{wt_fib_x + 79}" cy="{r1y - 4}" r="6.5" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>

  <image href="{hic_wt_b}" x="{wt_map_x}" y="{r1y - map_sz//2}" width="{map_sz}" height="{map_sz}" clip-path="url(#clipHic1)" preserveAspectRatio="none"/>
  <rect x="{wt_map_x}" y="{r1y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6" fill="none" stroke="#E2A8A8" stroke-width="1"/>

  <rect x="{wt_ins_x + ins_w/3 - 9.5:.1f}" y="{r1y - 24}" width="19" height="52" rx="3" fill="url(#bandPurple)"/>
  <rect x="{wt_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r1y - 24}" width="19" height="52" rx="3" fill="url(#bandPurple)"/>
  <line x1="{wt_ins_x}" y1="{r1y - 10}" x2="{wt_ins_x + ins_w}" y2="{r1y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_wt_b}" fill="none" stroke="#7C3AED" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>

  <ellipse cx="{ko_fib_x + fib_w/2:.1f}" cy="{r1y + 4}" rx="48" ry="12" fill="url(#glowOrange)"/>
  <path d="{wave_ko_b}" fill="none" stroke="#9A3412" stroke-width="5.0" stroke-linecap="round" opacity="0.55"/>
  <path d="{wave_ko_b}" fill="none" stroke="#FB923C" stroke-width="2.6" stroke-linecap="round"/>

  <image href="{hic_ko_w}" x="{ko_map_x}" y="{r1y - map_sz//2}" width="{map_sz}" height="{map_sz}" clip-path="url(#clipHic2)" preserveAspectRatio="none"/>
  <rect x="{ko_map_x}" y="{r1y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6" fill="none" stroke="#FDBA74" stroke-width="1.2"/>

  <rect x="{ko_ins_x + ins_w/3 - 9.5:.1f}" y="{r1y - 24}" width="19" height="52" rx="3" fill="url(#bandOrange)"/>
  <rect x="{ko_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r1y - 24}" width="19" height="52" rx="3" fill="url(#bandOrange)"/>
  <line x1="{ko_ins_x}" y1="{r1y - 10}" x2="{ko_ins_x + ins_w}" y2="{r1y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_ko_b_ref}" fill="none" stroke="#A78BFA" stroke-width="1.35" stroke-dasharray="3,2.5" opacity="0.80"/>
  <path d="{ins_ko_b}" fill="none" stroke="#EA580C" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="{ko_ins_x + ins_w/2:.1f}" y="{r1y + 34}" text-anchor="middle" font-size="9.4" fill="#7C3AED" opacity="0.85">dashed: WT ref.</text>

  <!-- ROW 2: UNBOUND (KO matches WT baseline) -->
  <rect x="232" y="190" width="110" height="58" rx="10" fill="#EBF3FF" stroke="#C7DCFD" stroke-width="1"/>
  <text x="287" y="214.5" text-anchor="middle" font-size="15" font-weight="700" fill="#1E3A8A">Unbound</text>
  <text x="287" y="232.5" text-anchor="middle" font-size="11.0" fill="#3B5BA5">(non-occupied)</text>

  <path d="{wave_wt_u}" fill="none" stroke="#64748B" stroke-width="5.0" stroke-linecap="round"/>
  <path d="{wave_wt_u}" fill="none" stroke="#E2E8F0" stroke-width="2.2" stroke-linecap="round"/>

  <image href="{hic_wt_u}" x="{wt_map_x}" y="{r2y - map_sz//2}" width="{map_sz}" height="{map_sz}" clip-path="url(#clipHic3)" preserveAspectRatio="none"/>
  <rect x="{wt_map_x}" y="{r2y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6" fill="none" stroke="#E2A8A8" stroke-width="1"/>

  <rect x="{wt_ins_x + ins_w/3 - 9.5:.1f}" y="{r2y - 24}" width="19" height="52" rx="3" fill="url(#bandPurple)"/>
  <rect x="{wt_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r2y - 24}" width="19" height="52" rx="3" fill="url(#bandPurple)"/>
  <line x1="{wt_ins_x}" y1="{r2y - 10}" x2="{wt_ins_x + ins_w}" y2="{r2y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_wt_u}" fill="none" stroke="#7C3AED" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>

  <path d="{wave_ko_u}" fill="none" stroke="#64748B" stroke-width="5.0" stroke-linecap="round"/>
  <path d="{wave_ko_u}" fill="none" stroke="#E2E8F0" stroke-width="2.2" stroke-linecap="round"/>

  <image href="{hic_ko_u}" x="{ko_map_x}" y="{r2y - map_sz//2}" width="{map_sz}" height="{map_sz}" clip-path="url(#clipHic4)" preserveAspectRatio="none"/>
  <rect x="{ko_map_x}" y="{r2y - map_sz//2}" width="{map_sz}" height="{map_sz}" rx="6" fill="none" stroke="#E2A8A8" stroke-width="1"/>

  <rect x="{ko_ins_x + ins_w/3 - 9.5:.1f}" y="{r2y - 24}" width="19" height="52" rx="3" fill="url(#bandPurple)"/>
  <rect x="{ko_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r2y - 24}" width="19" height="52" rx="3" fill="url(#bandPurple)"/>
  <line x1="{ko_ins_x}" y1="{r2y - 10}" x2="{ko_ins_x + ins_w}" y2="{r2y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_ko_u}" fill="none" stroke="#7C3AED" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- BOTTOM-LEFT: DIRECT (bound loci) -->
  <g filter="url(#cardShadow)">
    <rect x="16" y="278" width="440" height="240" rx="13" fill="#FAF8FE" stroke="#DED4F2" stroke-width="1.3"/>
  </g>
  <text x="36" y="308" font-size="19" font-weight="700" fill="#4C1D95">Direct <tspan font-size="15.5" font-weight="400" fill="#475569">(bound loci)</tspan></text>
  <text x="436" y="306" text-anchor="end" font-size="11.2" font-weight="500" fill="#7C3AED">Normoxia &amp; hypoxia</text>

  <g>
    <text x="126" y="330" text-anchor="middle" font-size="12.2" font-weight="700" fill="#3B1D70">WT (NapM bound)</text>
    <ellipse cx="126" cy="378" rx="74" ry="23" fill="url(#glowPurple)"/>
    <path d="M 46,390 Q 68,390 84,380 C 68,340 110,334 126,377 C 142,334 184,340 168,380 Q 184,390 206,390"
          fill="none" stroke="#64748B" stroke-width="5.0" stroke-linecap="round"/>
    <path d="M 46,390 Q 68,390 84,380 C 68,340 110,334 126,377 C 142,334 184,340 168,380 Q 184,390 206,390"
          fill="none" stroke="#E2E8F0" stroke-width="2.2" stroke-linecap="round"/>
    <circle cx="84" cy="380" r="6.8" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
    <circle cx="126" cy="378" r="7.2" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
    <circle cx="168" cy="380" r="6.8" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
    <line x1="52" y1="421" x2="200" y2="421" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
    <path d="{dir_ins_wt}" fill="none" stroke="#7C3AED" stroke-width="2.2" stroke-linecap="round"/>
    <text x="126" y="458" text-anchor="middle" font-size="10.8" fill="#5B3A91">Stabilized barrier &amp; bound loop</text>
  </g>

  <g>
    <text x="236" y="366" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9A3412"><tspan font-style="italic">napM</tspan>-KO</text>
    <line x1="212" y1="378" x2="253" y2="378" stroke="url(#directArrow)" stroke-width="3.2" stroke-linecap="round" marker-end="url(#arrowOrange)"/>
  </g>

  <g>
    <text x="346" y="330" text-anchor="middle" font-size="12.2" font-weight="700" fill="#9A3412"><tspan font-style="italic">napM</tspan>-KO (NapM lost)</text>
    <ellipse cx="346" cy="379" rx="72" ry="21" fill="url(#glowOrange)"/>
    <path d="M 294,381 Q 346,348 398,381" fill="none" stroke="#EA580C" stroke-width="1.6" stroke-dasharray="4,3" opacity="0.85"/>
    <path d="M 310,384 Q 346,361 382,384" fill="none" stroke="#EA580C" stroke-width="1.4" stroke-dasharray="4,3" opacity="0.72"/>
    <path d="M 268,390 C 296,378 318,388 346,383 C 374,378 396,388 424,390"
          fill="none" stroke="#9A3412" stroke-width="5.0" stroke-linecap="round" opacity="0.55"/>
    <path d="M 268,390 C 296,378 318,388 346,383 C 374,378 396,388 424,390"
          fill="none" stroke="#FB923C" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="272" y1="421" x2="420" y2="421" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
    <path d="{dir_ins_ko_ref}" fill="none" stroke="#A78BFA" stroke-width="1.3" stroke-dasharray="3,2.5" opacity="0.78"/>
    <path d="{dir_ins_ko}" fill="none" stroke="#EA580C" stroke-width="2.4" stroke-linecap="round"/>
    <text x="346" y="458" text-anchor="middle" font-size="10.8" fill="#B43B08">Weakened local barrier &amp; loop loss</text>
  </g>

  <rect x="40" y="472" width="392" height="34" rx="10" fill="#EFE9FA" stroke="#DDD6FE" stroke-width="1"/>
  <text x="236" y="494" text-anchor="middle" font-size="13.8" font-weight="600" fill="#2E1065">Local stabilization of insulation and bound loops</text>

  <!-- BOTTOM-RIGHT: INDIRECT (genome-wide) -->
  <g filter="url(#cardShadow)">
    <rect x="476" y="278" width="628" height="240" rx="13" fill="#FAFBFD" stroke="#D5E0F5" stroke-width="1.3"/>
  </g>
  <text x="498" y="308" font-size="19" font-weight="700" fill="#4C1D95">Indirect <tspan font-size="15.5" font-weight="400" fill="#475569">(genome-wide)</tspan></text>
  <text x="1084" y="306" text-anchor="end" font-size="11.2" font-weight="500" fill="#2563EB">Candidate pathways</text>

  <g transform="translate(558, 320)">
    <path d="M 18,20 C 6,15 6,2 20,0 C 31,-2 42,4 40,15 C 38,24 28,26 18,20 Z" fill="#DDD6FE" stroke="#6D28D9" stroke-width="1.3"/>
    <path d="M 36,15 C 40,4 55,2 61,11 C 67,20 59,31 46,29 C 36,28 32,22 36,15 Z" fill="#BFDBFE" stroke="#1D4ED8" stroke-width="1.3"/>
    <text x="35" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">Protein</text>
    <text x="35" y="58" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">interactions</text>
  </g>

  <g transform="translate(677, 311)">
    <rect x="0" y="0" width="218" height="19" rx="6.5" fill="#EDF4F0" stroke="#D4E5DC" stroke-width="0.9"/>
    <text x="109" y="13.2" text-anchor="middle" font-size="11.2" font-weight="600" fill="#1E293B">14 interaction partners</text>
    <rect x="0" y="22.5" width="218" height="19" rx="6.5" fill="#EDF4F0" stroke="#D4E5DC" stroke-width="0.9"/>
    <text x="109" y="35.7" text-anchor="middle" font-size="11.2" font-weight="600" fill="#1E293B">49 altered transcription factors</text>
    <rect x="0" y="45" width="218" height="30" rx="6.5" fill="#EDF4F0" stroke="#D4E5DC" stroke-width="0.9"/>
    <text x="109" y="57.2" text-anchor="middle" font-size="10.8" font-weight="600" fill="#1E293B">Altered downstream genes</text>
    <text x="109" y="69.8" text-anchor="middle" font-size="10.0" font-weight="500" fill="#334155">such as <tspan font-style="italic">lsr2</tspan>, <tspan font-style="italic">parA</tspan>, <tspan font-style="italic">parB</tspan>, <tspan font-style="italic">topA</tspan></text>
    <path d="M -7,3 Q -13,3 -13,12 L -13,32 Q -13,37.5 -19,37.5 Q -13,37.5 -13,43 L -13,63 Q -13,72 -7,72" fill="none" stroke="#94A3B8" stroke-width="1.2"/>
    <path d="M 225,3 Q 231,3 231,12 L 231,32 Q 231,37.5 237,37.5 Q 231,37.5 231,43 L 231,63 Q 231,72 225,72" fill="none" stroke="#94A3B8" stroke-width="1.2"/>
  </g>

  <g transform="translate(944, 320)">
    <path d="M 0,16 Q 22,24 46,11 T 88,15" fill="none" stroke="#2563EB" stroke-width="2.3" stroke-linecap="round"/>
    <path d="M 0,23 Q 22,31 46,18 T 88,22" fill="none" stroke="#60A5FA" stroke-width="1.7" stroke-linecap="round"/>
    <line x1="14" y1="19" x2="14" y2="26" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="28" y1="18" x2="28" y2="25" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="42" y1="12" x2="42" y2="19" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="56" y1="9" x2="56" y2="16" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="70" y1="10" x2="70" y2="17" stroke="#93C5FD" stroke-width="1.2"/>
    <path d="M 36,11 L 36,2 L 56,2" fill="none" stroke="#1D4ED8" stroke-width="1.8" stroke-linecap="round" marker-end="url(#arrowSlate)"/>
    <text x="44" y="44" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">Downstream</text>
    <text x="44" y="58" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1E293B">regulation</text>
  </g>

  <path d="M 624,383 Q 656,393 686,398" fill="none" stroke="#64748B" stroke-width="1.5" stroke-dasharray="3.5,3" marker-end="url(#arrowSlate)"/>
  <path d="M 948,383 Q 916,393 886,398" fill="none" stroke="#64748B" stroke-width="1.5" stroke-dasharray="3.5,3" marker-end="url(#arrowSlate)"/>

  <text x="786" y="400" text-anchor="middle" font-size="13.8" font-weight="700" fill="#3B1D70">Unbound-region remodeling</text>
  <path d="M 544,413 Q 544,407 558,407 L 770,407 Q 786,407 786,403 Q 786,407 802,407 L 1014,407 Q 1028,407 1028,413" fill="none" stroke="#94A3B8" stroke-width="1.2"/>

  <path d="M 520,446 Q 535,446 548,446" fill="none" stroke="#5372AA" stroke-width="4.2" stroke-linecap="round"/>
  <path d="M 656,446 Q 694,452 732,446" fill="none" stroke="#5372AA" stroke-width="4.2" stroke-linecap="round"/>
  <path d="M 840,446 Q 878,452 916,446" fill="none" stroke="#5372AA" stroke-width="4.2" stroke-linecap="round"/>
  <path d="M 1024,446 Q 1041,446 1054,446" fill="none" stroke="#5372AA" stroke-width="4.2" stroke-linecap="round"/>

  <line x1="694" y1="418" x2="694" y2="462" stroke="#2563EB" stroke-width="1.4" stroke-dasharray="3,2.5" opacity="0.62"/>
  <line x1="878" y1="418" x2="878" y2="462" stroke="#2563EB" stroke-width="1.4" stroke-dasharray="3,2.5" opacity="0.62"/>

  {dom1}
  {dom2}
  {dom3}

  <rect x="518" y="472" width="536" height="34" rx="10" fill="#EBF1FC" stroke="#C7DCFD" stroke-width="1"/>
  <text x="786" y="494" text-anchor="middle" font-size="13.8" font-weight="600" fill="#1E3A8A">Candidate pathways for remodeling in unbound regions</text>
</svg>
</body>
</html>
"""
    import tempfile, shutil
    html_path = f"{OUT}/working_model_compact_v2.html"
    wm_pdf = f"{OUT}/working_model_compact_v2.pdf"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    tmp_prof = tempfile.mkdtemp(prefix="chrome_ed7wm_")
    try:
        subprocess.run([
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={tmp_prof}",
            "--print-to-pdf-no-header", f"--print-to-pdf={wm_pdf}", f"file://{html_path}"
        ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        shutil.rmtree(tmp_prof, ignore_errors=True)
    return wm_pdf


# ===========================================================================
# PART 2: LOAD REAL DATA FOR PANELS a–f
# ===========================================================================
pk = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/01_chip_curated/NapM_binding_curated.tsv", sep="\t")
b5 = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/03_structure_metrics/bin_level_v2.csv")
wt_loops = pd.read_csv(f"{ROOT}/hic_review/review_data/loops/wt-loops.bedpe", sep="\t", header=None)
tr1k = pd.read_csv(f"{ROOT}/analysis/r1_stress_explore_20261203/all5_conditions_1kb_insulation.csv")
genes = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/04_rna_integration/gene_level_rna_v2.csv")

nb1 = 4412
GENOME_BP = 4411532.0
x5_bp = b5["bin"].values * 5000.0 + 2500.0
bm1 = tr1k["napm_bound"].values.astype(bool)

b_bins5_ov = set()
for _, r in pk.iterrows():
    for b in range(int(r["start"]) // 5000, int(r["end"]) // 5000 + 1):
        b_bins5_ov.add(b)


def compute_oe(M, max_d=40):
    n = M.shape[0]
    OE = np.full_like(M, np.nan)
    for d in range(1, max_d):
        vals = np.array([M[i, (i + d) % n] for i in range(n)])
        e = np.nanmean(vals)
        if not np.isfinite(e) or e <= 0:
            continue
        for i in range(n):
            j = (i + d) % n
            OE[i, j] = OE[j, i] = M[i, j] / e
    return OE


def ice_balance(M_raw, n_iter=60):
    M = M_raw.astype(float).copy()
    np.fill_diagonal(M, 0.0)
    rs = M.sum(axis=1)
    med = np.median(rs[rs > 0])
    good = rs > 0.15 * med
    M[~good, :] = 0.0; M[:, ~good] = 0.0
    w = np.ones(M.shape[0])
    for _ in range(n_iter):
        r = (M * w[:, None] * w[None, :]).sum(axis=1)
        m = r > 0
        t = np.median(r[m])
        w[m] /= np.sqrt(r[m] / t)
        w[~m] = 0.0
    B = M * w[:, None] * w[None, :]
    B[~good, :] = np.nan; B[:, ~good] = np.nan
    return B


def load_2kb_uniform_ice(fn):
    c = cooler.Cooler(f"{ROOT}/hic_review/review_data/cool_file/{fn}::/resolutions/1000")
    M1 = c.matrix(balance=False, sparse=False)[:].astype(float)
    n2 = M1.shape[0] // 2
    M2 = ice_balance(M1[:2*n2, :2*n2].reshape(n2, 2, n2, 2).sum(axis=(1, 3)))
    sc2 = np.array([np.nanmean(M2[np.ix_([(i - k) % n2 for k in range(5)],
                                         [(i + 1 + k) % n2 for k in range(5)])]) for i in range(n2)])
    gm2 = np.nanmean(sc2)
    return M2 / gm2, np.log2(sc2 / gm2), compute_oe(M2, max_d=36)


def load_5kb_bal_norm(fn):
    c = cooler.Cooler(f"{ROOT}/hic_review/review_data/cool_file/{fn}::/resolutions/5000")
    M = c.matrix(balance=True, sparse=False)[:].astype(float)
    n = M.shape[0]; w = 5
    sc = np.array([np.nanmean(M[np.ix_([(i - k) % n for k in range(w)],
                                       [(i + 1 + k) % n for k in range(w)])]) for i in range(n)])
    gm = np.nanmean(sc)
    return M / gm, np.log2(sc / gm), compute_oe(M, max_d=36)


M2_WT,  ins2_WT,  OE2_WT  = load_2kb_uniform_ice("wt_5k.cool")
M2_KO,  ins2_KO,  OE2_KO  = load_2kb_uniform_ice("napm_ko_5k.cool")
M2_KOH, ins2_KOH, OE2_KOH = load_2kb_uniform_ice("napmhypoxia_5k.mcool")


def get_1kb_stats(c1, c0, tau=0.25):
    d = (tr1k[f"ins10_{c1}"] - tr1k[f"ins10_{c0}"]).values
    v = np.isfinite(d); vb, vu = v & bm1, v & (~bm1)
    nb_v, nu_v = int(vb.sum()), int(vu.sum())
    wb, sb = int(((d > tau) & vb).sum()), int(((d < -tau) & vb).sum())
    wu, su = int(((d > tau) & vu).sum()), int(((d < -tau) & vu).sum())
    cb, cu = wb + sb, wu + su
    or_dir, p_dir = stats.fisher_exact([[wb, sb], [wu, su]])
    return dict(
        nb=nb_v, nu=nu_v, wb=wb, sb=sb, cb=cb, wu=wu, su=su, cu=cu,
        pw_b=100*wb/cb, ps_b=100*sb/cb, pw_u=100*wu/cu, ps_u=100*su/cu,
        or_dir=or_dir, p_dir=p_dir,
    )


st_ko  = get_1kb_stats("KO", "WT", 0.25)
st_wh  = get_1kb_stats("WT_hyp", "WT", 0.25)
st_kwt = get_1kb_stats("KO_hyp", "WT", 0.25)

wt1_b = tr1k.loc[bm1, "ins10_WT"].dropna().values
wt1_u = tr1k.loc[~bm1, "ins10_WT"].dropna().values
ko1_b = tr1k.loc[bm1, "ins10_KO"].dropna().values
ko1_u = tr1k.loc[~bm1, "ins10_KO"].dropna().values


def mean_ci95(arr):
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    ci = float(stats.t.ppf(0.975, df=len(arr) - 1) * se)
    return m, ci


genes["bin1k"] = np.clip((genes["tss"].values // 1000).astype(int), 0, nb1 - 1)
gmap = genes.set_index("gene_id")["bin1k"].to_dict()
deg_stats = []
rna_ins_1kb = {}
for lbl, dfn, c1, c0 in [
    ("KO",   "KOvsWT_supo_DEG_limma.csv",           "KO",     "WT"),
    ("WT-H", "hypoxiaWTvsWT_supo_DEG_limma.csv",    "WT_hyp", "WT"),
    ("Lat",  "LatentvsWT_supo_DEG_limma.csv",       "WT_lat", "WT"),
    ("KO-H", "hypoxia_KOvsWT_supo_DEG_limma.csv",   "KO_hyp", "WT_hyp"),
]:
    ddf = pd.read_csv(f"{ROOT}/hic_review/review_data/rnaseq/{dfn}")
    ddf["bin1k"] = ddf["Unnamed: 0"].map(gmap)
    ddf = ddf.dropna(subset=["bin1k"])
    ddf["bin1k"] = ddf["bin1k"].astype(int)
    deg_bins = set(ddf.loc[ddf["regulate"].isin(["Up", "Down"]), "bin1k"])
    has_deg = np.array([i in deg_bins for i in range(nb1)])
    d = (tr1k[f"ins10_{c1}"] - tr1k[f"ins10_{c0}"]).values
    v = np.isfinite(d); chg = np.abs(d) > 0.25
    cd = int((chg & v & has_deg).sum()); nd = int((v & has_deg).sum())
    cn = int((chg & v & (~has_deg)).sum()); nn = int((v & (~has_deg)).sum())
    _, fp = stats.fisher_exact([[cd, nd - cd], [cn, nn - cn]])
    deg_stats.append(dict(lbl=lbl, r_deg=100*cd/nd, r_non=100*cn/nn, pct_nondeg_of_chg=100*cn/(cd+cn), fp=fp))
    bm_rna = ddf.groupby("bin1k")["avg_log2FC"].mean()
    idx_1k = bm_rna.index.values
    x_abs = np.abs(bm_rna.values)
    y_abs = np.abs(d[idx_1k])
    v_1k = np.isfinite(x_abs) & np.isfinite(y_abs)
    rho_1k, p_1k = stats.spearmanr(x_abs[v_1k], y_abs[v_1k])
    rna_ins_1kb[lbl] = dict(x=x_abs[v_1k], y=y_abs[v_1k], b=bm1[idx_1k[v_1k]], rho=rho_1k, p=p_1k)

x_rna1 = rna_ins_1kb["KO"]["x"]
y_ins1 = rna_ins_1kb["KO"]["y"]
b_rna1 = rna_ins_1kb["KO"]["b"]
rho1, p_rho1 = rna_ins_1kb["KO"]["rho"], rna_ins_1kb["KO"]["p"]


# ===========================================================================
# PART 3: MATPLOTLIB RENDERER (EXACT 8.27 x 11.42 in, STRICT ARIAL, 7 PANELS a–g)
# ===========================================================================
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.62,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#1E293B",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

C_BOUND   = "#3E4C80"
C_UNBND   = "#CDD5DF"
C_DEG     = "#C46A52"
C_NONDEG  = "#8EA0B5"
C_SIG     = "#B5382E"
C_WEAK    = "#C45B4D"
C_STR     = "#5A87AD"

C_WT      = "#35699E"; C_WT_L  = "#B4CEE6"; C_WT_D  = "#1F4469"
C_KO      = "#BF4C4A"; C_KO_L  = "#EAB6B5"; C_KO_D  = "#852B29"
C_HYP     = "#B87B22"; C_HYP_L = "#EEDCB8"; C_HYP_D = "#7D5012"
C_KOH     = "#227A71"; C_KOH_L = "#B3DDD8"; C_KOH_D = "#154F49"
C_LAT     = "#7A6298"; C_LAT_L = "#D6C9E4"; C_LAT_D = "#4C3966"

juice_editorial = LinearSegmentedColormap.from_list(
    "juice_editorial", ["#FFFFFF", "#FBF2E9", "#F2C49B", "#DF7B48", "#B83A27", "#6B141A"], N=256
)
juice_editorial.set_bad((0.0, 0.0, 0.0, 0.0))

div_diff = LinearSegmentedColormap.from_list(
    "div_diff", ["#1F5B94", "#7BB0D8", "#F8FAFC", "#E5875E", "#A62020"], N=256
)
div_diff.set_bad((0.0, 0.0, 0.0, 0.0))


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis == "y":
        ax.yaxis.grid(True, color="#EDF1F7", lw=0.55, ls="-", zorder=0)
    elif grid_axis == "x":
        ax.xaxis.grid(True, color="#EDF1F7", lw=0.55, ls="-", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2.2, width=0.60, labelsize=7.2)


def draw_multicircle(ax_circ, ax_key):
    ax_circ.set_aspect("equal", adjustable="box")
    ax_circ.axis("off")
    gap_half = 9.5
    start_deg = 90.0 - gap_half
    sweep_deg = 360.0 - 2.0 * gap_half

    def bp_to_rad(bp):
        return np.deg2rad(start_deg - (bp / GENOME_BP) * sweep_deg)

    R_IDEO_OUT, R_IDEO_IN, R_LOOP = 1.075, 1.045, 0.340
    rings = [
        ("1", "ChIP",   "NapM ChIP (634)",   0.930, 1.015, C_BOUND, None,    C_BOUND, None),
        ("2", "WT",     "WT insulation",     0.818, 0.906, C_WT,    C_WT_L,  C_WT_D,  b5["ins_WT"].values),
        ("3", "KO",     "KO insulation",     0.706, 0.794, C_KO,    C_KO_L,  C_KO_D,  b5["ins_KO"].values),
        ("4", "WT-Hyp", "WT-Hyp insulation", 0.594, 0.682, C_HYP,   C_HYP_L, C_HYP_D, b5["ins_hypoxia"].values),
        ("5", "KO-Hyp", "KO-Hyp insulation", 0.482, 0.570, C_KOH,   C_KOH_L, C_KOH_D, b5["ins_KO_hypoxia"].values),
        ("6", "WT-Lat", "WT-Lat insulation", 0.370, 0.458, C_LAT,   C_LAT_L, C_LAT_D, b5["ins_latent"].values),
    ]
    t_arc = np.linspace(np.deg2rad(start_deg), np.deg2rad(start_deg - sweep_deg), 560)
    ax_circ.fill(
        np.concatenate([R_IDEO_OUT * np.cos(t_arc), R_IDEO_IN * np.cos(t_arc[::-1])]),
        np.concatenate([R_IDEO_OUT * np.sin(t_arc), R_IDEO_IN * np.sin(t_arc[::-1])]),
        color="#DCE3EE", edgecolor="#64748B", lw=0.55, zorder=2
    )
    for mb in [0, 1, 2, 3, 4]:
        th = bp_to_rad(mb * 1e6)
        ax_circ.plot([R_IDEO_OUT * np.cos(th), (R_IDEO_OUT + 0.042) * np.cos(th)],
                     [R_IDEO_OUT * np.sin(th), (R_IDEO_OUT + 0.042) * np.sin(th)], color="#334155", lw=0.82)
        r_txt = R_IDEO_OUT + (0.095 if mb == 0 else (0.180 if mb == 1 else 0.152))
        lbl = "0 (oriC)" if mb == 0 else f"{mb} Mb"
        ha = "left" if mb == 0 else "center"
        ax_circ.text(r_txt * np.cos(th) + (0.04 if mb == 0 else 0.0),
                     r_txt * np.sin(th) + (0.05 if mb == 0 else 0.0),
                     lbl, ha=ha, va="center", fontsize=7.2,
                     fontweight="bold" if mb == 0 else "normal",
                     color="#0F172A" if mb == 0 else "#475569")
    th_ter = bp_to_rad(2.206e6)
    ax_circ.plot([R_IDEO_OUT * np.cos(th_ter), (R_IDEO_OUT + 0.048) * np.cos(th_ter)],
                 [R_IDEO_OUT * np.sin(th_ter), (R_IDEO_OUT + 0.048) * np.sin(th_ter)], color="#991B1B", lw=0.95)
    ax_circ.text((R_IDEO_OUT + 0.125) * np.cos(th_ter), (R_IDEO_OUT + 0.125) * np.sin(th_ter),
                 "ter", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B")

    th_g = bp_to_rad(x5_bp)
    for num, _, _, r0, r1, col, fill_c, dark_c, vals in rings:
        rm = 0.5 * (r0 + r1)
        ax_circ.fill(
            np.concatenate([r1 * np.cos(t_arc), r0 * np.cos(t_arc[::-1])]),
            np.concatenate([r1 * np.sin(t_arc), r0 * np.sin(t_arc[::-1])]),
            color="#F8FAFC", edgecolor="#E2E8F0", lw=0.30, zorder=1
        )
        if vals is None:
            for _, row in pk.iterrows():
                tp = bp_to_rad(row["center"])
                h_pk = 0.25 + 0.72 * min(float(row["score"]), 1.0)
                ax_circ.plot([r0 * np.cos(tp), (r0 + (r1 - r0) * h_pk) * np.cos(tp)],
                             [r0 * np.sin(tp), (r0 + (r1 - r0) * h_pk) * np.sin(tp)],
                             color=col, lw=0.42, alpha=0.88, zorder=3)
        else:
            ax_circ.plot(rm * np.cos(t_arc), rm * np.sin(t_arc), color="#CBD5E1", lw=0.25, ls=":", zorder=2)
            v = np.clip(np.where(np.isfinite(vals), vals, 0.0), -1.35, 1.35) / 1.35
            rr = rm + v * (0.44 * (r1 - r0))
            ax_circ.fill(np.concatenate([rr * np.cos(th_g), rm * np.cos(th_g[::-1])]),
                         np.concatenate([rr * np.sin(th_g), rm * np.sin(th_g[::-1])]),
                         color=fill_c, alpha=0.52, lw=0, zorder=2)
            ax_circ.plot(rr * np.cos(th_g), rr * np.sin(th_g), color=dark_c, lw=0.46, zorder=3)
        ax_circ.text(0.0, rm, num, ha="center", va="center", fontsize=6.8, fontweight="bold",
                     color=dark_c, zorder=6)

    ax_circ.plot(R_LOOP * np.cos(t_arc), R_LOOP * np.sin(t_arc), color="#CBD5E1", lw=0.45, zorder=2)
    for _, r in wt_loops.iterrows():
        b1, b2 = int(r[1]) // 5000, int(r[4]) // 5000
        both = (b1 in b_bins5_ov) and (b2 in b_bins5_ov)
        t1, t2 = bp_to_rad(0.5 * (r[1] + r[2])), bp_to_rad(0.5 * (r[4] + r[5]))
        x1, y1 = R_LOOP * np.cos(t1), R_LOOP * np.sin(t1)
        x2, y2 = R_LOOP * np.cos(t2), R_LOOP * np.sin(t2)
        p = Path([(x1, y1), (0.0, 0.0), (x2, y2)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        ax_circ.add_patch(PathPatch(p, facecolor="none",
                                    edgecolor=C_BOUND if both else "#94A3B8",
                                    lw=0.90 if both else 0.45,
                                    alpha=0.88 if both else 0.50,
                                    zorder=5 if both else 3))
    ax_circ.set_xlim(-1.26, 1.26); ax_circ.set_ylim(-1.24, 1.26)

    ax_key.axis("off"); ax_key.set_xlim(0, 1); ax_key.set_ylim(0, 1)
    ax_key.text(0.0, 0.96, r"$\mathbf{\mathit{M.\ tuberculosis}}$ (4.41 Mb)", fontsize=7.3, fontweight="bold", color="#0F172A", va="top")
    ax_key.text(0.0, 0.86, "Rings (outer → inner):", fontsize=7.0, color="#475569", va="top")
    ys = np.linspace(0.75, 0.33, 6)
    for yk, (num, _, desc, _, _, col, _, _, _) in zip(ys, rings):
        ax_key.scatter([0.075], [yk], s=68, color=col, edgecolor="none", zorder=3)
        ax_key.text(0.075, yk, num, ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=4)
        ax_key.text(0.18, yk, desc, ha="left", va="center", fontsize=7.1, color="#1E293B")
    ax_key.text(0.0, 0.21, "Center: WT loops (n=41)", fontsize=7.0, color="#475569", va="top")
    ax_key.plot([0.02, 0.14], [0.10, 0.10], color=C_BOUND, lw=1.5)
    ax_key.text(0.18, 0.10, "Bound (17)", ha="left", va="center", fontsize=7.1, color="#1E293B")
    ax_key.plot([0.02, 0.14], [0.01, 0.01], color="#94A3B8", lw=1.1)
    ax_key.text(0.18, 0.01, "Unbound (24)", ha="left", va="center", fontsize=7.1, color="#475569")


def draw_mean_ci_panel(ax, arr_b, arr_u, title, c_bound_panel, ylim, yticks, p_txt, sig=False, show_ylabel=False, show_zero=False):
    mb, cib = mean_ci95(arr_b)
    mu, ciu = mean_ci95(arr_u)
    c_unb_pt = "#94A3B8"
    c_unb_tx = "#64748B"
    if show_zero:
        ax.axhline(0.0, color="#CBD5E1", lw=0.75, ls="--", zorder=1)
    ax.plot([0, 1], [mb, mu], color="#E2E8F0", lw=1.2, ls="-", zorder=2)
    ax.plot([0, 0], [mb - cib, mb + cib], color=c_bound_panel, lw=2.2, solid_capstyle="round", alpha=0.85, zorder=3)
    ax.plot([1, 1], [mu - ciu, mu + ciu], color=c_unb_pt, lw=2.2, solid_capstyle="round", alpha=0.90, zorder=3)
    cap_w = 0.095
    ax.plot([-cap_w, cap_w], [mb - cib, mb - cib], color=c_bound_panel, lw=1.3, alpha=0.85, zorder=3)
    ax.plot([-cap_w, cap_w], [mb + cib, mb + cib], color=c_bound_panel, lw=1.3, alpha=0.85, zorder=3)
    ax.plot([1 - cap_w, 1 + cap_w], [mu - ciu, mu - ciu], color=c_unb_pt, lw=1.3, alpha=0.90, zorder=3)
    ax.plot([1 - cap_w, 1 + cap_w], [mu + ciu, mu + ciu], color=c_unb_pt, lw=1.3, alpha=0.90, zorder=3)
    ax.scatter([0], [mb], s=52, color=c_bound_panel, edgecolor="white", linewidth=1.1, zorder=5)
    ax.scatter([1], [mu], s=52, color=c_unb_pt, edgecolor="white", linewidth=1.1, zorder=5)
    ax.text(0, mb - cib - 0.008, f"{mb:+.3f}".replace("-", "−"), ha="center", va="top",
            fontsize=7.3, fontweight="bold", color=c_bound_panel)
    ax.text(1, mu - ciu - 0.008, f"{mu:+.3f}".replace("-", "−"), ha="center", va="top",
            fontsize=7.3, color=c_unb_tx)
    y_brk = max(mb + cib, mu + ciu) + 0.017
    ax.plot([0, 0, 1, 1], [y_brk - 0.006, y_brk, y_brk, y_brk - 0.006], color="#94A3B8", lw=0.75)
    ax.text(0.5, y_brk + 0.005, p_txt, ha="center", va="bottom", fontsize=7.4,
            fontweight="bold" if sig else "normal", color=C_SIG if sig else "#64748B")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Bound", "Unbound"], fontsize=7.4)
    ax.set_xlim(-0.46, 1.46); ax.set_ylim(*ylim); ax.set_yticks(yticks)
    ax.set_title(title, fontsize=8.0, fontweight="bold", loc="left", pad=4, color=c_bound_panel)
    if show_ylabel:
        ax.set_ylabel("1-kb insulation\n(mean ± 95% CI)", fontsize=7.4, labelpad=2.5)
    style_ax(ax)


def draw_split_locus(fig, spec, sp, show_ylabel=False, show_callouts=False, show_cbar=False):
    res_kb = sp["res_kb"]
    half_bins = 15
    wb_kb = 10.0 if res_kb == 2.0 else 25.0
    hl_half = 3.0 if res_kb == 2.0 else 7.5
    idx = sp["idx"]
    bd_kb = (idx + 1) * res_kb
    s, e = idx - half_bins + 1, idx + half_bins + 1
    x0, x1 = s * res_kb, e * res_kb
    n_sub = e - s
    x_curve = (np.arange(s, e) + 1) * res_kb

    gs_c = spec.subgridspec(4, 1, height_ratios=[2.06, 0.28, 0.66, 0.42], hspace=0.09)
    ax_sq = fig.add_subplot(gs_c[0])
    ax_in = fig.add_subplot(gs_c[2], sharex=ax_sq)
    ax_ch = fig.add_subplot(gs_c[3], sharex=ax_sq)

    M1_sub = sp["M1"][s:e, s:e]
    L1 = np.log2(np.where(np.isfinite(M1_sub) & (M1_sub > 0), M1_sub, np.nan))
    O1_sub = sp["OE1"][s:e, s:e]; O2_sub = sp["OE2"][s:e, s:e]
    valid_oe = np.isfinite(O1_sub) & np.isfinite(O2_sub) & (O1_sub > 0) & (O2_sub > 0)
    D_oe = np.where(valid_oe, np.log2(np.where(valid_oe, O2_sub / np.where(valid_oe, O1_sub, 1.0), 1.0)), np.nan)
    up = np.triu(L1, k=1); up[np.tril_indices(n_sub)] = np.nan
    lo = np.tril(D_oe, k=-1); lo[np.triu_indices(n_sub)] = np.nan

    vmin_hi, vmax_hi = sp["vlim_hi"]; vdiff = sp["vdiff"]
    ax_sq.set_facecolor("#F8FAFC")
    im_hi = ax_sq.imshow(up, cmap=juice_editorial, vmin=vmin_hi, vmax=vmax_hi, origin="upper",
                         extent=[x0, x1, x1, x0], interpolation="nearest", aspect="equal")
    im_df = ax_sq.imshow(lo, cmap=div_diff, vmin=-vdiff, vmax=vdiff, origin="upper",
                         extent=[x0, x1, x1, x0], interpolation="nearest", aspect="equal")
    ax_sq.set_aspect("equal", adjustable="box")
    ax_sq.plot([x0, x1], [x0, x1], color="#1E293B", lw=0.70, ls="--")

    c1_box = sp["c1_box"]
    ax_sq.add_patch(Rectangle((bd_kb, bd_kb - wb_kb), wb_kb, wb_kb, fill=False, ec=c1_box, lw=1.35, ls="--", zorder=5))
    ax_sq.add_patch(Rectangle((bd_kb - wb_kb, bd_kb), wb_kb, wb_kb, fill=False, ec="#0F172A", lw=1.35, ls="--", zorder=5))

    ax_sq.text(0.96, 0.96, sp["l1"], transform=ax_sq.transAxes, ha="right", va="top", fontsize=6.9, fontweight="bold",
               color=c1_box, bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.5))
    ax_sq.text(0.04, 0.04, sp["l2"], transform=ax_sq.transAxes, ha="left", va="bottom", fontsize=6.9, fontweight="bold",
               color="#A62020", bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.5))
    if show_callouts:
        ax_sq.annotate("WT", xy=(bd_kb + wb_kb * 0.55, bd_kb - wb_kb * 0.45),
                       xytext=(bd_kb + wb_kb * 1.15, bd_kb - wb_kb * 1.40),
                       ha="left", va="center", fontsize=6.8, fontweight="bold", color=c1_box,
                       arrowprops=dict(arrowstyle="->", color=c1_box, lw=0.8),
                       bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.3), zorder=7)
        ax_sq.annotate("Gain", xy=(bd_kb - wb_kb * 0.55, bd_kb + wb_kb * 0.55),
                       xytext=(x0 + (x1 - x0) * 0.06, bd_kb + wb_kb * 1.25),
                       ha="left", va="center", fontsize=6.8, fontweight="bold", color="#A62020",
                       arrowprops=dict(arrowstyle="->", color="#A62020", lw=0.8),
                       bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.3), zorder=7)

    ax_sq.set_title(sp["title"], fontsize=7.4, fontweight="bold", loc="left", pad=2.5)
    step = 20 if res_kb == 2.0 else 50
    ticks_kb = [int(bd_kb - step), int(bd_kb), int(bd_kb + step)]
    ax_sq.set_yticks(ticks_kb); ax_sq.tick_params(axis="y", labelsize=6.9, length=1.8)
    if show_ylabel:
        ax_sq.set_ylabel("Hi-C (kb)", fontsize=7.2, labelpad=1.5)
    if show_cbar:
        cax1 = ax_sq.inset_axes([1.07, 0.56, 0.064, 0.27])
        cb1 = fig.colorbar(im_hi, cax=cax1)
        cb1.set_ticks([vmin_hi, vmax_hi]); cb1.set_ticklabels([sp["hi_t0"], sp["hi_t1"]])
        cb1.ax.tick_params(labelsize=6.4, length=1.4, pad=1.2)
        cb1.ax.set_title("Hi-C", fontsize=6.5, pad=4.0, loc="left", color="#334155")
        cax2 = ax_sq.inset_axes([1.07, 0.02, 0.064, 0.27])
        cb2 = fig.colorbar(im_df, cax=cax2)
        cb2.set_ticks([-vdiff, vdiff]); cb2.set_ticklabels([f"−{vdiff:g}", f"+{vdiff:g}"])
        cb2.ax.tick_params(labelsize=6.4, length=1.4, pad=1.2)
        cb2.ax.set_title("O/E FC", fontsize=6.5, pad=4.2, loc="left", color="#A62020")

    ax_in.axhline(0, color="#CBD5E1", lw=0.45)
    ax_in.axvspan(bd_kb - hl_half, bd_kb + hl_half, color=sp["hl_col"], alpha=0.14, lw=0)
    ax_in.axvline(bd_kb, color=sp["hl_col"], ls=":", lw=0.75)
    ymin_i, ymax_i = 1e9, -1e9
    for lbl_c, arr_i, col_i, ls_i, lw_i in sp["ins_curves"]:
        seg = arr_i[s:e]
        ax_in.plot(x_curve, seg, color=col_i, ls=ls_i, lw=lw_i, label=lbl_c)
        fin = seg[np.isfinite(seg)]
        if len(fin):
            ymin_i = min(ymin_i, float(fin.min())); ymax_i = max(ymax_i, float(fin.max()))
    if sp["show_arrow"]:
        ax_in.annotate("", xy=(bd_kb, sp["ins_curves"][-1][1][idx]), xytext=(bd_kb, sp["ins_curves"][-2][1][idx]),
                       arrowprops=dict(arrowstyle="-|>", mutation_scale=6.0, color=C_SIG, lw=1.0), zorder=6)
    ax_in.set_ylim(ymin_i - 0.35, ymax_i + 0.44)
    ax_in.set_yticks(sp["ins_yticks"])
    ax_in.tick_params(axis="y", labelsize=6.8, length=1.8)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)
    if show_ylabel:
        ax_in.set_ylabel("Insul.", fontsize=7.0, labelpad=1.5)
        ax_in.legend(loc="lower left", bbox_to_anchor=(-0.05, 0.90), frameon=False, ncol=2,
                     fontsize=6.6, handlelength=0.80, columnspacing=0.45, handletextpad=0.22)

    pk_sub = pk[(pk["center"] >= x0 * 1000) & (pk["center"] <= x1 * 1000)]
    ax_ch.axvspan(bd_kb - hl_half, bd_kb + hl_half, color=sp["hl_col"], alpha=0.16, lw=0)
    ax_ch.axvline(bd_kb, color=sp["hl_col"], ls=":", lw=0.75)
    if len(pk_sub) > 0:
        ax_ch.vlines(pk_sub["center"].values / 1000.0, 0, pk_sub["score"].values, color=C_BOUND, lw=1.05, alpha=0.92)
    ax_ch.set_ylim(0, 1.24); ax_ch.set_yticks([0, 1]); ax_ch.set_xticks(ticks_kb)
    ax_ch.tick_params(axis="both", labelsize=6.8, length=1.8)
    ax_ch.set_xlabel("Coord. (kb)", fontsize=7.0, labelpad=1.0)
    ax_ch.spines["top"].set_visible(False); ax_ch.spines["right"].set_visible(False)
    if show_ylabel:
        ax_ch.set_ylabel("ChIP", fontsize=7.0, labelpad=1.5)

    plt.setp(ax_sq.get_xticklabels(), visible=False); ax_sq.tick_params(axis="x", length=0)
    plt.setp(ax_in.get_xticklabels(), visible=False); ax_in.tick_params(axis="x", length=0)
    return (ax_sq, ax_in, ax_ch)


def render_edfig7(wm_pdf: str, out_pdf: str, out_jpg: str, jpg_dpi: int = 400):
    fig = plt.figure(figsize=(8.27, 11.42), dpi=300)

    # ---- ROW 1 (y = 0.748..0.980): a (Circos + Key) | b (b1 WT & b2 napM-KO CI, generously centered!) ----
    axA_circ = fig.add_axes([0.014, 0.748, 0.340, 0.232])
    axA_key  = fig.add_axes([0.358, 0.760, 0.165, 0.210])
    draw_multicircle(axA_circ, axA_key)

    axB1 = fig.add_axes([0.602, 0.782, 0.165, 0.162])
    axB2 = fig.add_axes([0.810, 0.782, 0.165, 0.162])
    draw_mean_ci_panel(axB1, wt1_b, wt1_u, "b1  WT", C_WT, ylim=(-0.228, -0.018),
                       yticks=[-0.20, -0.15, -0.10, -0.05], p_txt="P=0.82 (ns)", sig=False, show_ylabel=True, show_zero=False)
    draw_mean_ci_panel(axB2, ko1_b, ko1_u, "b2  " + r"$\mathbf{\mathit{napM}}$-KO", C_KO, ylim=(-0.125, +0.085),
                       yticks=[-0.10, -0.05, 0.00, 0.05], p_txt="P=0.011*", sig=True, show_ylabel=False, show_zero=True)

    # ---- ROW 2 (y = 0.544..0.706): c (KO vs WT 2-kb split-squares) | d (3-contrast stacked direction bars!) ----
    gsR2 = fig.add_gridspec(1, 2, width_ratios=[0.88, 1.18], wspace=0.45,
                            left=0.068, right=0.978, bottom=0.544, top=0.706)
    gsC = gsR2[0].subgridspec(1, 2, wspace=0.22)
    ko_loci = [
        dict(title="c1  " + r"$\mathbf{\mathit{kstR}}$ (Bound, 1.50×)", idx=2007, res_kb=2.0,
             M1=M2_WT, OE1=OE2_WT, OE2=OE2_KO, l1="WT", l2="KO/WT",
             c1_box=C_WT_D, vlim_hi=(-3.8, -0.2), hi_t0="−3.8", hi_t1="−0.2", vdiff=0.80,
             ins_curves=[("WT", ins2_WT, C_WT, "-", 1.15), ("KO", ins2_KO, C_KO, "-", 1.15)],
             ins_yticks=[-2, -1, 0], hl_col=C_BOUND, show_arrow=True),
        dict(title="c2  " + r"$\mathbf{\mathit{citA}}$ (Bound, 1.31×)", idx=494, res_kb=2.0,
             M1=M2_WT, OE1=OE2_WT, OE2=OE2_KO, l1="WT", l2="KO/WT",
             c1_box=C_WT_D, vlim_hi=(-3.8, -0.2), hi_t0="−3.8", hi_t1="−0.2", vdiff=0.80,
             ins_curves=[("WT", ins2_WT, C_WT, "-", 1.15), ("KO", ins2_KO, C_KO, "-", 1.15)],
             ins_yticks=[-2, -1, 0], hl_col=C_BOUND, show_arrow=True),
    ]
    sq_axes_triples = []
    for ci, sp in enumerate(ko_loci):
        sq_axes_triples.append(draw_split_locus(fig, gsC[ci], sp, show_ylabel=(ci == 0), show_callouts=(ci == 0), show_cbar=(ci == 1)))

    # Panel d: 3 contrasts ONLY (KO vs WT | WT-H vs WT | KO-H vs WT)
    axD = fig.add_subplot(gsR2[1])
    yD = np.array([5.55, 4.65, 3.30, 2.40, 1.05, 0.15])
    pairs_st = [st_ko, st_wh, st_kwt]
    weak_pcts = [v for s in pairs_st for v in (s["pw_b"], s["pw_u"])]
    str_pcts  = [v for s in pairs_st for v in (s["ps_b"], s["ps_u"])]
    w_cnts    = [v for s in pairs_st for v in (s["wb"],   s["wu"])]
    s_cnts    = [v for s in pairs_st for v in (s["sb"],   s["su"])]
    ylbls_D   = [
        f"Bound ({st_ko['cb']})", f"Unbound ({st_ko['cu']:,})",
        f"Bound ({st_wh['cb']})", f"Unbound ({st_wh['cu']})",
        f"Bound ({st_kwt['cb']})", f"Unbound ({st_kwt['cu']})",
    ]
    for yd in [3.975, 1.725]:
        axD.axhline(yd, color="#CBD5E1", ls="--", lw=0.65, zorder=1)
    axD.barh(yD, weak_pcts, height=0.68, color=C_WEAK, edgecolor="none", label="Weakened (Δins > +0.25)", zorder=3)
    axD.barh(yD, str_pcts, left=weak_pcts, height=0.68, color=C_STR, edgecolor="none", label="Strengthened (Δins < −0.25)", zorder=3)
    for yv, wp, sp, wc, sc in zip(yD, weak_pcts, str_pcts, w_cnts, s_cnts):
        axD.text(wp / 2.0, yv, f"{wp:.1f}% ({wc})", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=4)
        axD.text(wp + sp / 2.0, yv, f"{sp:.1f}% ({sc})", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=4)
    brackets = [
        (4.65, 5.55, "#334155", "bold",   "KO vs WT (1,753)\n" r"OR=1.41, $P$=0.022*"),
        (2.40, 3.30, "#64748B", "normal", "WT-H vs WT (550)\n" r"$P$=1.00 (ns)"),
        (0.15, 1.05, C_SIG,     "bold",   "KO-H vs WT (753)\n" r"OR=1.75, $P$=0.024*"),
    ]
    for y0, y1, col, fw, txt in brackets:
        axD.plot([102, 105, 105, 102], [y0, y0, y1, y1], color=col, lw=0.90 if col == C_SIG else 0.80)
        axD.text(107.5, 0.5 * (y0 + y1), txt, ha="left", va="center", fontsize=7.0, fontweight=fw, color=col, linespacing=1.14)
    axD.set_yticks(yD); axD.set_yticklabels(ylbls_D, fontsize=7.1)
    axD.set_xlim(0, 156); axD.set_ylim(-0.45, 7.05); axD.set_xticks([0, 25, 50, 75, 100])
    axD.set_xlabel("Share of altered 1-kb bins (%)", fontsize=7.3, labelpad=1.2)
    axD.xaxis.set_label_coords(50.0 / 156.0, -0.105)
    axD.set_title("Insulation change direction in altered 1-kb bins", fontsize=7.8, fontweight="bold", loc="left", pad=3)
    axD.legend(frameon=False, fontsize=7.0, loc="upper left", bbox_to_anchor=(-0.03, 1.03),
               ncol=2, handlelength=0.82, columnspacing=0.68, handletextpad=0.30)
    style_ax(axD, grid_axis="x")
    axD.spines["bottom"].set_bounds(0, 100)

    # ---- ROW 3 (y = 0.344..0.506): e (KO-H vs WT 2-kb split-squares) | f (f1 |ΔRNA| vs |Δins| + f2 DEGs vs Non-DEGs) ----
    gsR3 = fig.add_gridspec(1, 2, width_ratios=[0.88, 1.18], wspace=0.45,
                            left=0.068, right=0.978, bottom=0.344, top=0.506)
    gsE = gsR3[0].subgridspec(1, 2, wspace=0.22)
    koh_loci = [
        dict(title="e1  " + r"$\mathbf{\mathit{zmp1}}$ (Bound, 1.77×)", idx=117, res_kb=2.0,
             M1=M2_WT, OE1=OE2_WT, OE2=OE2_KOH, l1="WT", l2="KO-H/WT",
             c1_box=C_WT_D, vlim_hi=(-3.8, -0.2), hi_t0="−3.8", hi_t1="−0.2", vdiff=0.80,
             ins_curves=[("WT", ins2_WT, C_WT, "-", 1.15), ("KO-H", ins2_KOH, C_KOH, "-", 1.15)],
             ins_yticks=[-2, -1, 0], hl_col=C_BOUND, show_arrow=True),
        dict(title="e2  " + r"$\mathbf{\mathit{PE\_PGRS10}}$ (Bound, 1.46×)", idx=419, res_kb=2.0,
             M1=M2_WT, OE1=OE2_WT, OE2=OE2_KOH, l1="WT", l2="KO-H/WT",
             c1_box=C_WT_D, vlim_hi=(-3.8, -0.2), hi_t0="−3.8", hi_t1="−0.2", vdiff=0.80,
             ins_curves=[("WT", ins2_WT, C_WT, "-", 1.15), ("KO-H", ins2_KOH, C_KOH, "-", 1.15)],
             ins_yticks=[-3, -1.5, 0], hl_col=C_BOUND, show_arrow=True),
    ]
    for ci, sp in enumerate(koh_loci):
        sq_axes_triples.append(draw_split_locus(fig, gsE[ci], sp, show_ylabel=(ci == 0), show_callouts=False, show_cbar=(ci == 1)))

    gsF = gsR3[1].subgridspec(1, 2, width_ratios=[1.05, 1.00], wspace=0.34)
    axF1 = fig.add_subplot(gsF[0])
    axF1.scatter(x_rna1[~b_rna1], y_ins1[~b_rna1], s=3.8, color=C_UNBND, alpha=0.58, edgecolor="none", zorder=2)
    axF1.scatter(x_rna1[b_rna1], y_ins1[b_rna1], s=4.8, color=C_BOUND, alpha=0.62, edgecolor="none", zorder=3)
    slope, intercept = np.polyfit(x_rna1, y_ins1, 1)
    xx_fit = np.linspace(0.0, 3.2, 50)
    axF1.plot(xx_fit, slope * xx_fit + intercept, color=C_DEG, lw=1.15, zorder=4)
    axF1.text(0.96, 0.96, f"ρ = {rho1:.3f}".replace("-", "−") + f", P = {p_rho1:.2f} (ns)",
              transform=axF1.transAxes, ha="right", va="top", fontsize=6.8, fontweight="bold", color="#1E293B",
              bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.6))
    axF1.text(0.96, 0.78, "All 4 contrasts:\n|ρ| ≤ 0.033 (all ns)",
              transform=axF1.transAxes, ha="right", va="top", fontsize=6.6, color="#475569", linespacing=1.12,
              bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.6))
    axF1.set_xlim(-0.08, 3.35); axF1.set_ylim(-0.05, 1.55)
    axF1.set_xticks([0, 1, 2, 3]); axF1.set_yticks([0.0, 0.5, 1.0, 1.5])
    axF1.set_xlabel("|RNA log2FC| (KO / WT)", fontsize=7.1, labelpad=1.2)
    axF1.set_ylabel("|Δinsulation|", fontsize=7.1, labelpad=1.5)
    axF1.set_title("f1  |ΔRNA| vs |Δins|", fontsize=7.6, fontweight="bold", loc="left", pad=3)
    style_ax(axF1)

    axF2 = fig.add_subplot(gsF[1])
    xF = np.arange(len(deg_stats))
    axF2.bar(xF - 0.18, [r["r_deg"] for r in deg_stats], width=0.34, color=C_DEG, edgecolor="none", label="DEG", zorder=3)
    axF2.bar(xF + 0.18, [r["r_non"] for r in deg_stats], width=0.34, color=C_NONDEG, edgecolor="none", label="Non-DEG", zorder=3)
    for i, r in enumerate(deg_stats):
        axF2.text(i, max(r["r_deg"], r["r_non"]) + 2.0, "ns", ha="center", va="bottom", fontsize=6.9, color="#475569")
    axF2.set_xticks(xF); axF2.set_xticklabels([r["lbl"] for r in deg_stats], fontsize=7.0)
    axF2.set_ylim(0, 56); axF2.set_yticks([0, 25, 50])
    axF2.set_ylabel("|Δins| > 0.25 (%)", fontsize=7.1, labelpad=1.5)
    axF2.set_xlabel("Condition contrast", fontsize=7.1, labelpad=1.2)
    axF2.set_title("f2  DEGs vs Non-DEGs", fontsize=7.6, fontweight="bold", loc="left", pad=3)
    axF2.legend(frameon=False, fontsize=6.8, loc="upper right", ncol=1, handlelength=0.85, labelspacing=0.25)
    axF2.text(0.96, 0.50, "65–91% of changed\nbins lack DEGs", transform=axF2.transAxes, ha="right", va="center",
              fontsize=6.5, color="#475569", linespacing=1.14)
    style_ax(axF2)

    # Snap exact horizontal alignment for all 4 split-square maps
    fig.canvas.draw()
    for ax_sq, ax_in, ax_ch in sq_axes_triples:
        p_sq = ax_sq.get_position()
        for a in (ax_in, ax_ch):
            pa = a.get_position()
            a.set_position([p_sq.x0, pa.y0, p_sq.width, pa.height])

    # Panel Letters a–g
    fig.canvas.draw()
    pA_top = 0.964
    pB1 = axB1.get_position()
    pD  = axD.get_position()
    pF1 = axF1.get_position()

    def fig_lbl(x, y, txt):
        fig.text(x, y, txt, fontsize=11.0, fontweight="bold", va="bottom", ha="left", color="#0F172A")

    X_LEFT = 0.012
    fig_lbl(X_LEFT,         pA_top,        "a")
    fig_lbl(pB1.x0 - 0.068, pA_top,        "b")
    fig_lbl(X_LEFT,         pD.y1 + 0.008, "c")
    fig_lbl(pD.x0  - 0.092, pD.y1 + 0.008, "d")
    fig_lbl(X_LEFT,         pF1.y1 + 0.008,"e")
    fig_lbl(pF1.x0 - 0.056, pF1.y1 + 0.008,"f")
    fig_lbl(X_LEFT,         0.289,         "g")

    base_pdf = f"{OUT}/base_edfig7_v2.pdf"
    fig.savefig(base_pdf)
    plt.close(fig)

    # Stamp 100% pure-vector Working Model v2 into Row 4 via PyMuPDF
    stamp_code = f"""
import fitz
base = fitz.open({base_pdf!r})
wm   = fitz.open({wm_pdf!r})
page = base[0]
pw, ph = page.rect.width, page.rect.height
wm_r = wm[0].rect
wm_ar = wm_r.width / wm_r.height
target_w = pw * 0.940
target_h = target_w / wm_ar
max_h = ph * 0.294
if target_h > max_h:
    target_h = max_h
    target_w = target_h * wm_ar
x0 = (pw - target_w) / 2.0 + pw * 0.008
y1 = ph * (1.0 - 0.007)
y0 = y1 - target_h
rect = fitz.Rect(x0, y0, x0 + target_w, y1)
page.show_pdf_page(rect, wm, 0, keep_proportion=True)
base.save({out_pdf!r}, garbage=4, deflate=True)

chk = fitz.open({out_pdf!r})
fonts = chk[0].get_fonts(full=True)
type3 = [f for f in fonts if "Type3" in str(f[2])]
print(f"FINAL {{ {out_pdf!r} }}: rect={{chk[0].rect}} | fonts={{len(fonts)}} | Type3={{len(type3)}} | wm_rect={{rect}}")
assert len(type3) == 0, f"Type3 found: {{type3}}"
pix = chk[0].get_pixmap(dpi={jpg_dpi}, alpha=False)
pix.save({out_jpg.replace('.jpg', '.png')!r})
"""
    subprocess.run([f"{ROOT}/.venv/bin/python", "-c", stamp_code], check=True)
    png_tmp = out_jpg.replace(".jpg", ".png")
    Image.open(png_tmp).convert("RGB").save(out_jpg, quality=96, dpi=(jpg_dpi, jpg_dpi))
    print(f"Saved {out_pdf} & {out_jpg}")


def main():
    print("1/2 Building revised compact pure-vector Working Model (v2)...")
    wm_pdf = build_compact_working_model_pdf()
    print("2/2 Rendering revised 7-panel Extended Data Fig. 7 (a–g, 400 DPI JPG + vector PDF)...")
    render_edfig7(
        wm_pdf=wm_pdf,
        out_pdf=f"{OUT}/Extended_Data_Fig_7.pdf",
        out_jpg=f"{OUT}/Fig6-sup.jpg",
        jpg_dpi=400,
    )


if __name__ == "__main__":
    main()

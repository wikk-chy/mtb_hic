#!/usr/bin/env python3
"""
Build the revised publication-grade vector Working Model schematic (v3)
(Response_Fig_1_Working_Model.pdf / .jpg) for Reviewer #1.

Revisions from v2:
  - Top-right Hypoxia 2x2 matrix:
      * Removed the right-hand "Further weakening (66.7%)" and
        "Majority strengthening (75.7%)" outcome badges and symmetrically
        rebalanced the WT and napM-KO columns across the full card width.
      * Made napM-KO Unbound visually match WT Unbound (same neutral bare
        chromatin, same baseline Hi-C mini-map, same WT insulation profile)
        to reflect the largely unaltered proportions in unbound regions.
  - Top-left Legend: removed the unused "Strengthened" entry.
  - Bottom-left (Direct) & Bottom-right (Indirect) cards preserved intact.

Rendered via headless Chrome SVG -> pure vector PDF (Type3 = 0) + 300-DPI JPG.
"""

import base64
import io
import math
import os
import subprocess
import numpy as np
from PIL import Image

ROOT = "/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review"
OUT_DIR = f"{ROOT}/analysis/r1_stress_explore_20261203/working_model_v3"
os.makedirs(OUT_DIR, exist_ok=True)


def make_hic_minimap_b64(mode: str, size: int = 160, seed: int = 42) -> str:
    """
    Generate a physically realistic 3-domain / 2-boundary Hi-C mini-map.
    Boundaries sit at 1/3 and 2/3 along the diagonal (matching the 2 insulation valleys).
    Modes:
      - 'wt': 3 crisp diagonal domain triangles separated by 2 clear pale insulating clefts
      - 'ko_weak': cross-boundary contacts bleed across the 2 clefts (weakened insulation)
    """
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
        b_cross = (
            (np.abs(ii - b1) < 2.2)
            | (np.abs(jj - b1) < 2.2)
            | (np.abs(ii - b2) < 2.2)
            | (np.abs(jj - b2) < 2.2)
        )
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

    R = np.interp(v, stops, r_s).astype(np.uint8)
    G = np.interp(v, stops, g_s).astype(np.uint8)
    B = np.interp(v, stops, b_s).astype(np.uint8)
    rgb = np.stack([R, G, B], axis=-1)

    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_wave_path(x0, y0, width, amp=5.0, cycles=3.0, steps=80):
    pts = []
    for k in range(steps + 1):
        t = k / steps
        x = x0 + t * width
        y = y0 + amp * math.sin(2.0 * math.pi * cycles * t)
        pts.append(f"{'M' if k == 0 else 'L'}{x:.2f},{y:.2f}")
    return " ".join(pts)


def build_insulation_path(x0, y_base, width, mode="wt"):
    pts = []
    steps = 120
    for k in range(steps + 1):
        t = k / steps
        x = x0 + t * width
        v1 = math.exp(-((t - 1.0 / 3.0) ** 2) / (2.0 * 0.068 ** 2))
        v2 = math.exp(-((t - 2.0 / 3.0) ** 2) / (2.0 * 0.068 ** 2))
        shoulder = -2.2 * math.sin(math.pi * t) * (1.0 - 0.5 * (v1 + v2))
        if mode == "wt":
            depth = 23.0
            dy = depth * (v1 + 0.96 * v2) + shoulder
        elif mode == "ko_weak":
            depth = 6.2
            dy = depth * (v1 + 0.95 * v2) - 4.0 + 0.6 * shoulder
        else:
            dy = 0.0
        pts.append(f"{'M' if k == 0 else 'L'}{x:.2f},{y_base + dy:.2f}")
    return " ".join(pts)


def build_folded_domain_svg(cx, cy, rx=58, ry=32, uid="d1", seed_shift=0.0):
    s = seed_shift
    d_back = (
        f"M {cx - 56:.1f},{cy + 14:.1f} "
        f"C {cx - 50:.1f},{cy - 18 + s:.1f} {cx - 26:.1f},{cy - 30 - s:.1f} {cx - 14:.1f},{cy - 6:.1f} "
        f"C {cx - 2:.1f},{cy + 18:.1f} {cx + 12:.1f},{cy - 28 + s:.1f} {cx + 28:.1f},{cy - 14:.1f} "
        f"C {cx + 44:.1f},{cy + 0:.1f} {cx + 46:.1f},{cy + 14:.1f} {cx + 56:.1f},{cy + 14:.1f}"
    )
    d_front = (
        f"M {cx - 54:.1f},{cy + 14:.1f} "
        f"C {cx - 54:.1f},{cy - 4:.1f} {cx - 38:.1f},{cy - 24 + s:.1f} {cx - 28:.1f},{cy - 2:.1f} "
        f"C {cx - 18:.1f},{cy + 20:.1f} {cx - 42:.1f},{cy + 22:.1f} {cx - 32:.1f},{cy - 2:.1f} "
        f"C {cx - 22:.1f},{cy - 28 - s:.1f} {cx + 4:.1f},{cy - 30 + s:.1f} {cx + 6:.1f},{cy + 2:.1f} "
        f"C {cx + 8:.1f},{cy + 24:.1f} {cx - 14:.1f},{cy + 20:.1f} {cx - 6:.1f},{cy - 4:.1f} "
        f"C {cx + 2:.1f},{cy - 24 + s:.1f} {cx + 28:.1f},{cy - 26 - s:.1f} {cx + 32:.1f},{cy + 2:.1f} "
        f"C {cx + 36:.1f},{cy + 22:.1f} {cx + 16:.1f},{cy + 22:.1f} {cx + 22:.1f},{cy + 4:.1f} "
        f"C {cx + 28:.1f},{cy - 14:.1f} {cx + 46:.1f},{cy - 12 + s:.1f} {cx + 46:.1f},{cy + 6:.1f} "
        f"C {cx + 46:.1f},{cy + 16:.1f} {cx + 50:.1f},{cy + 14:.1f} {cx + 56:.1f},{cy + 14:.1f}"
    )
    return f"""
    <g id="{uid}">
      <ellipse cx="{cx}" cy="{cy + 1}" rx="{rx}" ry="{ry}" fill="url(#domainCloud)" opacity="0.88"/>
      <path d="{d_back}" fill="none" stroke="#7B99CC" stroke-width="8.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.72"/>
      <path d="{d_back}" fill="none" stroke="#C7DAFA" stroke-width="5.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.78"/>
      <path d="{d_front}" fill="none" stroke="#6482B8" stroke-width="10.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.28" transform="translate(0,2.2)"/>
      <path d="{d_front}" fill="none" stroke="#5372AA" stroke-width="9.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="{d_front}" fill="none" stroke="url(#coilGrad)" stroke-width="6.8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="{d_front}" fill="none" stroke="#FFFFFF" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" opacity="0.68" transform="translate(-0.6,-1.0)"/>
    </g>
    """


def build_svg() -> str:
    W, H = 1120, 626

    # Generate Hi-C mini-maps: WT bound, WT unbound, KO bound (weakened), KO unbound (= WT baseline!)
    hic_wt_b = make_hic_minimap_b64("wt", size=160, seed=42)
    hic_wt_u = make_hic_minimap_b64("wt", size=160, seed=42)
    hic_ko_w = make_hic_minimap_b64("ko_weak", size=160, seed=101)
    hic_ko_u = make_hic_minimap_b64("wt", size=160, seed=42)

    # Circular chromosome geometry (top-left)
    ccx, ccy, cr = 104, 118, 66

    def arc_path(a0_deg, a1_deg, radius=cr):
        a0, a1 = math.radians(a0_deg), math.radians(a1_deg)
        x0, y0 = ccx + radius * math.cos(a0), ccy + radius * math.sin(a0)
        x1, y1 = ccx + radius * math.cos(a1), ccy + radius * math.sin(a1)
        large = 1 if (a1_deg - a0_deg) > 180 else 0
        return f"M {x0:.2f},{y0:.2f} A {radius},{radius} 0 {large},1 {x1:.2f},{y1:.2f}"

    bead_angles = [-90, -28, 32, 108, 152, -148]
    bead_svgs = []
    for ang in bead_angles:
        rad = math.radians(ang)
        bx, by = ccx + cr * math.cos(rad), ccy + cr * math.sin(rad)
        bead_svgs.append(
            f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="7.2" fill="url(#napmSphere)" '
            f'stroke="#4C1D95" stroke-width="0.9" filter="url(#softShadow)"/>'
        )

    def pt_on_c(deg, radius=cr + 5):
        r = math.radians(deg)
        return ccx + radius * math.cos(r), ccy + radius * math.sin(r)

    zb1 = pt_on_c(-40, cr + 7)
    zb2 = pt_on_c(-14, cr + 7)
    zu1 = pt_on_c(6, cr + 7)
    zu2 = pt_on_c(28, cr + 7)

    # Rebalanced symmetrical 2x2 Hypoxia matrix inside x=218..1104 (no right outcome badges!)
    # Row badges: x=232..342 (w=110)
    # Content area: x=358..1088 (w=730), divider at x=723
    # WT col: x=364..706 (w=342, center=535)
    # KO col: x=740..1082 (w=342, center=911)
    r1y, r2y = 142, 254
    fib_w = 100
    map_s = 82
    ins_w = 108

    wt_fib_x = 368
    wt_map_x = 486
    wt_ins_x = 588

    ko_fib_x = 744
    ko_map_x = 862
    ko_ins_x = 964

    wave_wt_b = build_wave_path(wt_fib_x, r1y, fib_w, amp=4.8, cycles=3.0)
    wave_ko_b = build_wave_path(ko_fib_x, r1y, fib_w, amp=4.8, cycles=3.0)
    wave_wt_u = build_wave_path(wt_fib_x, r2y, fib_w, amp=4.8, cycles=3.0)
    wave_ko_u = build_wave_path(ko_fib_x, r2y, fib_w, amp=4.8, cycles=3.0)

    ins_wt_b     = build_insulation_path(wt_ins_x, r1y - 10, ins_w, "wt")
    ins_ko_b_ref = build_insulation_path(ko_ins_x, r1y - 10, ins_w, "wt")
    ins_ko_b     = build_insulation_path(ko_ins_x, r1y - 10, ins_w, "ko_weak")

    ins_wt_u     = build_insulation_path(wt_ins_x, r2y - 10, ins_w, "wt")
    ins_ko_u     = build_insulation_path(ko_ins_x, r2y - 10, ins_w, "wt")

    # Mini insulation curves inside bottom-left Direct card
    dir_ins_wt     = build_insulation_path(52, 492, 148, "wt")
    dir_ins_ko_ref = build_insulation_path(272, 492, 148, "wt")
    dir_ins_ko     = build_insulation_path(272, 492, 148, "ko_weak")

    # 3 sculpted folded chromatin domains in bottom-right Indirect card
    dom1 = build_folded_domain_svg(602, 505, uid="dom1", seed_shift=-2.0)
    dom2 = build_folded_domain_svg(786, 505, uid="dom2", seed_shift=2.5)
    dom3 = build_folded_domain_svg(970, 505, uid="dom3", seed_shift=-1.5)

    svg = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {W}px {H}px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W}px;
    height: {H}px;
    overflow: hidden;
    background: #FFFFFF;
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
      <stop offset="0%" stop-color="#D8B4FE"/>
      <stop offset="32%" stop-color="#9333EA"/>
      <stop offset="78%" stop-color="#6B21A8"/>
      <stop offset="100%" stop-color="#4C1D95"/>
    </radialGradient>

    <linearGradient id="hdrPurple" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#6D3BB8"/>
      <stop offset="50%" stop-color="#7C46CB"/>
      <stop offset="100%" stop-color="#6431AE"/>
    </linearGradient>

    <radialGradient id="glowPurple" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#A855F7" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#A855F7" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowOrange" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#FB923C" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#FB923C" stop-opacity="0"/>
    </radialGradient>

    <linearGradient id="bandPurple" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#DDD6FE" stop-opacity="0.08"/>
      <stop offset="50%" stop-color="#C4B5FD" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#DDD6FE" stop-opacity="0.08"/>
    </linearGradient>
    <linearGradient id="bandOrange" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FED7AA" stop-opacity="0.08"/>
      <stop offset="50%" stop-color="#FDBA74" stop-opacity="0.42"/>
      <stop offset="100%" stop-color="#FED7AA" stop-opacity="0.08"/>
    </linearGradient>

    <linearGradient id="zoomPurple" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#C4B5FD" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#EDE9FE" stop-opacity="0.05"/>
    </linearGradient>
    <linearGradient id="zoomBlue" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#93C5FD" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#DBEAFE" stop-opacity="0.05"/>
    </linearGradient>

    <linearGradient id="coilGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F1F6FF"/>
      <stop offset="55%" stop-color="#DCE8FB"/>
      <stop offset="100%" stop-color="#BBD0F5"/>
    </linearGradient>
    <radialGradient id="domainCloud" cx="50%" cy="50%" r="55%">
      <stop offset="0%" stop-color="#DBEAFE" stop-opacity="0.82"/>
      <stop offset="100%" stop-color="#EFF6FF" stop-opacity="0"/>
    </radialGradient>

    <linearGradient id="directArrow" gradientUnits="userSpaceOnUse" x1="212" y1="444" x2="256" y2="444">
      <stop offset="0%" stop-color="#7C3AED"/>
      <stop offset="100%" stop-color="#EA580C"/>
    </linearGradient>

    <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="2" stdDeviation="3.5" flood-color="#312E81" flood-opacity="0.06"/>
    </filter>
    <filter id="softShadow" x="-30%" y="-30%" width="160%" height="160%">
      <feDropShadow dx="0" dy="1.4" stdDeviation="1.4" flood-color="#1E1B4B" flood-opacity="0.24"/>
    </filter>

    <marker id="arrowSlate" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#475569"/>
    </marker>
    <marker id="arrowOrange" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#EA580C"/>
    </marker>

    <clipPath id="clipHic1"><rect x="{wt_map_x}" y="{r1y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6"/></clipPath>
    <clipPath id="clipHic2"><rect x="{ko_map_x}" y="{r1y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6"/></clipPath>
    <clipPath id="clipHic3"><rect x="{wt_map_x}" y="{r2y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6"/></clipPath>
    <clipPath id="clipHic4"><rect x="{ko_map_x}" y="{r2y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6"/></clipPath>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- ===================================================================== -->
  <!-- TOP-LEFT: CIRCULAR M. TUBERCULOSIS CHROMOSOME + ZOOM + LEGEND         -->
  <!-- ===================================================================== -->
  <polygon points="{zb1[0]:.1f},{zb1[1]:.1f} 218,86 218,188 {zb2[0]:.1f},{zb2[1]:.1f}" fill="url(#zoomPurple)"/>
  <polygon points="{zu1[0]:.1f},{zu1[1]:.1f} 218,202 218,302 {zu2[0]:.1f},{zu2[1]:.1f}" fill="url(#zoomBlue)"/>

  <g>
    <circle cx="{ccx}" cy="{ccy}" r="{cr}" fill="none" stroke="#CBD5E1" stroke-width="10.5"/>
    <circle cx="{ccx}" cy="{ccy}" r="{cr}" fill="none" stroke="#F1F5F9" stroke-width="6.5"/>

    <path d="{arc_path(-42, -14)}" fill="none" stroke="#C4B5FD" stroke-width="11.5" stroke-linecap="round" opacity="0.88"/>
    <path d="{arc_path(-104, -76)}" fill="none" stroke="#C4B5FD" stroke-width="11.5" stroke-linecap="round" opacity="0.72"/>
    <path d="{arc_path(94, 166)}" fill="none" stroke="#C4B5FD" stroke-width="11.5" stroke-linecap="round" opacity="0.65"/>

    <path d="{arc_path(4, 28)}" fill="none" stroke="#93C5FD" stroke-width="11.5" stroke-linecap="round" opacity="0.88"/>
    <path d="{arc_path(48, 80)}" fill="none" stroke="#93C5FD" stroke-width="11.5" stroke-linecap="round" opacity="0.65"/>
    <path d="{arc_path(-136, -112)}" fill="none" stroke="#93C5FD" stroke-width="11.5" stroke-linecap="round" opacity="0.65"/>

    <circle cx="{ccx}" cy="{ccy}" r="{cr + 4.4}" fill="none" stroke="#64748B" stroke-width="0.9" opacity="0.7"/>
    <circle cx="{ccx}" cy="{ccy}" r="{cr - 4.4}" fill="none" stroke="#64748B" stroke-width="0.9" opacity="0.7"/>

    <path d="{arc_path(-40, -14, cr + 9.5)}" fill="none" stroke="#7C3AED" stroke-width="1.6" stroke-linecap="round"/>
    <path d="{arc_path(6, 28, cr + 9.5)}" fill="none" stroke="#2563EB" stroke-width="1.6" stroke-linecap="round"/>

    {"".join(bead_svgs)}

    <text x="{ccx}" y="{ccy - 2}" text-anchor="middle" font-size="13.5" font-style="italic" font-weight="600" fill="#1E293B">M. tuberculosis</text>
    <text x="{ccx}" y="{ccy + 15}" text-anchor="middle" font-size="10.5" fill="#64748B">4.41 Mb</text>
  </g>

  <!-- Clean 4-item Vertical Legend under Chromosome -->
  <g transform="translate(38, 212)" font-size="12.5" fill="#334155">
    <circle cx="14" cy="9" r="6.5" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8"/>
    <text x="32" y="13.5" font-weight="600" fill="#1E293B">NapM</text>

    <rect x="4" y="27" width="20" height="12" rx="3.5" fill="#EDE9FE" stroke="#C4B5FD" stroke-width="1"/>
    <text x="32" y="37.5">Bound</text>

    <rect x="4" y="50" width="20" height="12" rx="3.5" fill="#EBF3FF" stroke="#93C5FD" stroke-width="1"/>
    <text x="32" y="60.5">Unbound</text>

    <path d="M 3,80 Q 9,74 14,80 T 25,80" fill="none" stroke="#EA580C" stroke-width="2.4" stroke-linecap="round"/>
    <text x="32" y="83.5">Weakened</text>
  </g>

  <!-- ===================================================================== -->
  <!-- TOP-RIGHT: HYPOXIA 2x2 COMPARISON CARD (WT vs napM-KO, Symmetrical)   -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="218" y="14" width="886" height="296" rx="14" fill="#FFFFFF" stroke="#CFC2E8" stroke-width="1.35"/>
    <path d="M 218,28 A 14,14 0 0,1 232,14 L 1090,14 A 14,14 0 0,1 1104,28 L 1104,50 L 218,50 Z" fill="url(#hdrPurple)"/>
    <text x="661" y="38.5" text-anchor="middle" font-size="19.5" font-weight="700" fill="#FFFFFF" letter-spacing="0.4">Hypoxia</text>
  </g>

  <!-- Column headers: WT vs napM-KO (symmetrical full-width balance) -->
  <rect x="364" y="57" width="342" height="24" rx="12" fill="#E6F0FF"/>
  <text x="535" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="#1E3A8A">WT</text>

  <rect x="740" y="57" width="342" height="24" rx="12" fill="#FFF0E5"/>
  <text x="911" y="74" text-anchor="middle" font-size="15" font-weight="700" fill="#9A3412"><tspan font-style="italic">napM</tspan>-KO</text>

  <!-- Subtle micro-column descriptors -->
  <g font-size="10.4" fill="#64748B" text-anchor="middle" font-weight="500">
    <text x="{wt_fib_x + fib_w/2:.1f}" y="94">Chromatin</text>
    <text x="{wt_map_x + map_s/2:.1f}" y="94">Hi-C map</text>
    <text x="{wt_ins_x + ins_w/2:.1f}" y="94">Insulation</text>
    <text x="{ko_fib_x + fib_w/2:.1f}" y="94">Chromatin</text>
    <text x="{ko_map_x + map_s/2:.1f}" y="94">Hi-C map</text>
    <text x="{ko_ins_x + ins_w/2:.1f}" y="94">Insulation</text>
  </g>

  <!-- Internal grid dividers -->
  <line x1="723" y1="60" x2="723" y2="298" stroke="#E2E8F0" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="234" y1="198" x2="1088" y2="198" stroke="#E2E8F0" stroke-width="1.2"/>

  <!-- ================= ROW 1: BOUND (NapM-occupied) ================= -->
  <rect x="232" y="111" width="110" height="62" rx="11" fill="#EFE9FA" stroke="#DDD6FE" stroke-width="1"/>
  <circle cx="256" cy="134" r="5.8" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.7"/>
  <text x="268" y="139.5" font-size="15.5" font-weight="700" fill="#3B1D70">Bound</text>
  <text x="287" y="158.5" text-anchor="middle" font-size="11.2" fill="#5B3A91">(NapM-occupied)</text>

  <!-- WT Bound -->
  <ellipse cx="{wt_fib_x + fib_w/2:.1f}" cy="{r1y + 6}" rx="48" ry="12" fill="url(#glowPurple)"/>
  <path d="{wave_wt_b}" fill="none" stroke="#64748B" stroke-width="5.2" stroke-linecap="round"/>
  <path d="{wave_wt_b}" fill="none" stroke="#E2E8F0" stroke-width="2.4" stroke-linecap="round"/>
  <circle cx="{wt_fib_x + 21}" cy="{r1y - 4}" r="6.8" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
  <circle cx="{wt_fib_x + 50}" cy="{r1y - 4}" r="6.8" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
  <circle cx="{wt_fib_x + 79}" cy="{r1y - 4}" r="6.8" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>

  <image href="{hic_wt_b}" x="{wt_map_x}" y="{r1y - map_s/2:.0f}" width="{map_s}" height="{map_s}" clip-path="url(#clipHic1)" preserveAspectRatio="none"/>
  <rect x="{wt_map_x}" y="{r1y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6" fill="none" stroke="#E2A8A8" stroke-width="1"/>

  <rect x="{wt_ins_x + ins_w/3 - 9.5:.1f}" y="{r1y - 26}" width="19" height="58" rx="3" fill="url(#bandPurple)"/>
  <rect x="{wt_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r1y - 26}" width="19" height="58" rx="3" fill="url(#bandPurple)"/>
  <line x1="{wt_ins_x}" y1="{r1y - 10}" x2="{wt_ins_x + ins_w}" y2="{r1y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_wt_b}" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- KO Bound (weakened) -->
  <ellipse cx="{ko_fib_x + fib_w/2:.1f}" cy="{r1y + 4}" rx="48" ry="13" fill="url(#glowOrange)"/>
  <path d="{wave_ko_b}" fill="none" stroke="#9A3412" stroke-width="5.2" stroke-linecap="round" opacity="0.55"/>
  <path d="{wave_ko_b}" fill="none" stroke="#FB923C" stroke-width="2.8" stroke-linecap="round"/>

  <image href="{hic_ko_w}" x="{ko_map_x}" y="{r1y - map_s/2:.0f}" width="{map_s}" height="{map_s}" clip-path="url(#clipHic2)" preserveAspectRatio="none"/>
  <rect x="{ko_map_x}" y="{r1y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6" fill="none" stroke="#FDBA74" stroke-width="1.2"/>

  <rect x="{ko_ins_x + ins_w/3 - 9.5:.1f}" y="{r1y - 26}" width="19" height="58" rx="3" fill="url(#bandOrange)"/>
  <rect x="{ko_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r1y - 26}" width="19" height="58" rx="3" fill="url(#bandOrange)"/>
  <line x1="{ko_ins_x}" y1="{r1y - 10}" x2="{ko_ins_x + ins_w}" y2="{r1y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_ko_b_ref}" fill="none" stroke="#A78BFA" stroke-width="1.4" stroke-dasharray="3,2.5" opacity="0.78"/>
  <path d="{ins_ko_b}" fill="none" stroke="#EA580C" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="{ko_ins_x + ins_w/2:.1f}" y="{r1y + 39}" text-anchor="middle" font-size="9.4" fill="#7C3AED" opacity="0.85">dashed: WT ref.</text>

  <!-- ================= ROW 2: UNBOUND (non-occupied; WT ~ napM-KO) ================= -->
  <rect x="232" y="223" width="110" height="62" rx="11" fill="#EBF3FF" stroke="#C7DCFD" stroke-width="1"/>
  <text x="287" y="249.5" text-anchor="middle" font-size="15.5" font-weight="700" fill="#1E3A8A">Unbound</text>
  <text x="287" y="268.5" text-anchor="middle" font-size="11.2" fill="#3B5BA5">(non-occupied)</text>

  <!-- WT Unbound -->
  <path d="{wave_wt_u}" fill="none" stroke="#64748B" stroke-width="5.2" stroke-linecap="round"/>
  <path d="{wave_wt_u}" fill="none" stroke="#E2E8F0" stroke-width="2.4" stroke-linecap="round"/>

  <image href="{hic_wt_u}" x="{wt_map_x}" y="{r2y - map_s/2:.0f}" width="{map_s}" height="{map_s}" clip-path="url(#clipHic3)" preserveAspectRatio="none"/>
  <rect x="{wt_map_x}" y="{r2y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6" fill="none" stroke="#E2A8A8" stroke-width="1"/>

  <rect x="{wt_ins_x + ins_w/3 - 9.5:.1f}" y="{r2y - 26}" width="19" height="58" rx="3" fill="url(#bandPurple)"/>
  <rect x="{wt_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r2y - 26}" width="19" height="58" rx="3" fill="url(#bandPurple)"/>
  <line x1="{wt_ins_x}" y1="{r2y - 10}" x2="{wt_ins_x + ins_w}" y2="{r2y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_wt_u}" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- KO Unbound (matches WT Unbound: unaltered baseline profile) -->
  <path d="{wave_ko_u}" fill="none" stroke="#64748B" stroke-width="5.2" stroke-linecap="round"/>
  <path d="{wave_ko_u}" fill="none" stroke="#E2E8F0" stroke-width="2.4" stroke-linecap="round"/>

  <image href="{hic_ko_u}" x="{ko_map_x}" y="{r2y - map_s/2:.0f}" width="{map_s}" height="{map_s}" clip-path="url(#clipHic4)" preserveAspectRatio="none"/>
  <rect x="{ko_map_x}" y="{r2y - map_s/2:.0f}" width="{map_s}" height="{map_s}" rx="6" fill="none" stroke="#E2A8A8" stroke-width="1"/>

  <rect x="{ko_ins_x + ins_w/3 - 9.5:.1f}" y="{r2y - 26}" width="19" height="58" rx="3" fill="url(#bandPurple)"/>
  <rect x="{ko_ins_x + 2*ins_w/3 - 9.5:.1f}" y="{r2y - 26}" width="19" height="58" rx="3" fill="url(#bandPurple)"/>
  <line x1="{ko_ins_x}" y1="{r2y - 10}" x2="{ko_ins_x + ins_w}" y2="{r2y - 10}" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
  <path d="{ins_ko_u}" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- ===================================================================== -->
  <!-- BOTTOM-LEFT CARD: DIRECT (bound loci)                                 -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="16" y="328" width="440" height="284" rx="14" fill="#FAF8FE" stroke="#DED4F2" stroke-width="1.3"/>
  </g>
  <text x="38" y="362" font-size="20" font-weight="700" fill="#4C1D95">Direct <tspan font-size="16" font-weight="400" fill="#475569">(bound loci)</tspan></text>
  <text x="434" y="360" text-anchor="end" font-size="11.2" font-weight="500" fill="#7C3AED">Normoxia &amp; hypoxia</text>

  <g>
    <text x="126" y="388" text-anchor="middle" font-size="12.5" font-weight="700" fill="#3B1D70">WT (NapM bound)</text>
    <ellipse cx="126" cy="442" rx="76" ry="26" fill="url(#glowPurple)"/>
    <path d="M 46,456 Q 68,456 84,446 C 68,402 110,394 126,442 C 142,394 184,402 168,446 Q 184,456 206,456"
          fill="none" stroke="#64748B" stroke-width="5.2" stroke-linecap="round"/>
    <path d="M 46,456 Q 68,456 84,446 C 68,402 110,394 126,442 C 142,394 184,402 168,446 Q 184,456 206,456"
          fill="none" stroke="#E2E8F0" stroke-width="2.4" stroke-linecap="round"/>
    <circle cx="84" cy="446" r="7.2" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
    <circle cx="126" cy="444" r="7.6" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
    <circle cx="168" cy="446" r="7.2" fill="url(#napmSphere)" stroke="#4C1D95" stroke-width="0.8" filter="url(#softShadow)"/>
    <line x1="52" y1="492" x2="200" y2="492" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
    <path d="{dir_ins_wt}" fill="none" stroke="#7C3AED" stroke-width="2.2" stroke-linecap="round"/>
    <text x="126" y="537" text-anchor="middle" font-size="10.8" fill="#5B3A91">Stabilized barrier &amp; bound loop</text>
  </g>

  <g>
    <text x="236" y="432" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9A3412"><tspan font-style="italic">napM</tspan>-KO</text>
    <line x1="212" y1="444" x2="253" y2="444" stroke="url(#directArrow)" stroke-width="3.2" stroke-linecap="round" marker-end="url(#arrowOrange)"/>
  </g>

  <g>
    <text x="346" y="388" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9A3412"><tspan font-style="italic">napM</tspan>-KO (NapM lost)</text>
    <ellipse cx="346" cy="444" rx="74" ry="24" fill="url(#glowOrange)"/>
    <path d="M 294,446 Q 346,410 398,446" fill="none" stroke="#EA580C" stroke-width="1.6" stroke-dasharray="4,3" opacity="0.85"/>
    <path d="M 310,449 Q 346,424 382,449" fill="none" stroke="#EA580C" stroke-width="1.4" stroke-dasharray="4,3" opacity="0.72"/>
    <path d="M 268,456 C 296,442 318,454 346,448 C 374,442 396,454 424,456"
          fill="none" stroke="#9A3412" stroke-width="5.2" stroke-linecap="round" opacity="0.55"/>
    <path d="M 268,456 C 296,442 318,454 346,448 C 374,442 396,454 424,456"
          fill="none" stroke="#FB923C" stroke-width="2.6" stroke-linecap="round"/>
    <line x1="272" y1="492" x2="420" y2="492" stroke="#CBD5E1" stroke-width="0.9" stroke-dasharray="3,2"/>
    <path d="{dir_ins_ko_ref}" fill="none" stroke="#A78BFA" stroke-width="1.35" stroke-dasharray="3,2.5" opacity="0.72"/>
    <path d="{dir_ins_ko}" fill="none" stroke="#EA580C" stroke-width="2.4" stroke-linecap="round"/>
    <text x="346" y="537" text-anchor="middle" font-size="10.8" fill="#B43B08">Weakened local barrier &amp; loop loss</text>
  </g>

  <rect x="40" y="556" width="392" height="38" rx="11" fill="#EFE9FA" stroke="#DDD6FE" stroke-width="1"/>
  <text x="236" y="580" text-anchor="middle" font-size="14" font-weight="600" fill="#2E1065">Local stabilization of insulation and bound loops</text>

  <!-- ===================================================================== -->
  <!-- BOTTOM-RIGHT CARD: INDIRECT (genome-wide)                             -->
  <!-- ===================================================================== -->
  <g filter="url(#cardShadow)">
    <rect x="476" y="328" width="628" height="284" rx="14" fill="#FAFBFD" stroke="#D5E0F5" stroke-width="1.3"/>
  </g>
  <text x="498" y="362" font-size="20" font-weight="700" fill="#4C1D95">Indirect <tspan font-size="16" font-weight="400" fill="#475569">(genome-wide)</tspan></text>
  <text x="1082" y="360" text-anchor="end" font-size="11.2" font-weight="500" fill="#2563EB">Candidate pathways</text>

  <g transform="translate(558, 376)">
    <path d="M 18,22 C 6,16 6,2 20,0 C 32,-2 44,4 42,16 C 40,26 28,28 18,22 Z"
          fill="#DDD6FE" stroke="#6D28D9" stroke-width="1.3"/>
    <path d="M 38,16 C 42,4 58,2 64,12 C 70,22 62,34 48,32 C 38,30 34,24 38,16 Z"
          fill="#BFDBFE" stroke="#1D4ED8" stroke-width="1.3"/>
    <text x="36" y="48" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">Protein</text>
    <text x="36" y="63" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">interactions</text>
  </g>

  <g transform="translate(677, 365)">
    <rect x="0" y="0" width="218" height="21" rx="7" fill="#EDF4F0" stroke="#D4E5DC" stroke-width="0.9"/>
    <text x="109" y="14.5" text-anchor="middle" font-size="11.6" font-weight="600" fill="#1E293B">14 interaction partners</text>

    <rect x="0" y="25" width="218" height="21" rx="7" fill="#EDF4F0" stroke="#D4E5DC" stroke-width="0.9"/>
    <text x="109" y="39.5" text-anchor="middle" font-size="11.6" font-weight="600" fill="#1E293B">49 altered transcription factors</text>

    <rect x="0" y="50" width="218" height="33" rx="7" fill="#EDF4F0" stroke="#D4E5DC" stroke-width="0.9"/>
    <text x="109" y="63.5" text-anchor="middle" font-size="11.2" font-weight="600" fill="#1E293B">Altered downstream genes</text>
    <text x="109" y="77.5" text-anchor="middle" font-size="10.4" font-weight="500" fill="#334155">such as <tspan font-style="italic">lsr2</tspan>, <tspan font-style="italic">parA</tspan>, <tspan font-style="italic">parB</tspan>, <tspan font-style="italic">topA</tspan></text>

    <path d="M -7,4 Q -13,4 -13,14 L -13,35 Q -13,41 -19,41 Q -13,41 -13,47 L -13,69 Q -13,79 -7,79"
          fill="none" stroke="#94A3B8" stroke-width="1.2"/>
    <path d="M 225,4 Q 231,4 231,14 L 231,35 Q 231,41 237,41 Q 231,41 231,47 L 231,69 Q 231,79 225,79"
          fill="none" stroke="#94A3B8" stroke-width="1.2"/>
  </g>

  <g transform="translate(944, 376)">
    <path d="M 0,18 Q 22,26 46,12 T 88,16" fill="none" stroke="#2563EB" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M 0,25 Q 22,33 46,19 T 88,23" fill="none" stroke="#60A5FA" stroke-width="1.8" stroke-linecap="round"/>
    <line x1="14" y1="21" x2="14" y2="28" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="28" y1="20" x2="28" y2="27" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="42" y1="14" x2="42" y2="21" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="56" y1="10" x2="56" y2="17" stroke="#93C5FD" stroke-width="1.2"/>
    <line x1="70" y1="11" x2="70" y2="18" stroke="#93C5FD" stroke-width="1.2"/>
    <path d="M 36,12 L 36,2 L 56,2" fill="none" stroke="#1D4ED8" stroke-width="1.8" stroke-linecap="round" marker-end="url(#arrowSlate)"/>
    <text x="44" y="48" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">Downstream</text>
    <text x="44" y="63" text-anchor="middle" font-size="13" font-weight="700" fill="#1E293B">regulation</text>
  </g>

  <path d="M 624,444 Q 656,456 686,462" fill="none" stroke="#64748B" stroke-width="1.6" stroke-dasharray="3.5,3" marker-end="url(#arrowSlate)"/>
  <path d="M 948,444 Q 916,456 886,462" fill="none" stroke="#64748B" stroke-width="1.6" stroke-dasharray="3.5,3" marker-end="url(#arrowSlate)"/>

  <text x="786" y="465" text-anchor="middle" font-size="14" font-weight="700" fill="#3B1D70">Unbound-region remodeling</text>
  <path d="M 544,480 Q 544,474 558,474 L 770,474 Q 786,474 786,469 Q 786,474 802,474 L 1014,474 Q 1028,474 1028,480"
        fill="none" stroke="#94A3B8" stroke-width="1.2"/>

  <path d="M 520,519 Q 535,519 546,519" fill="none" stroke="#5372AA" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M 658,519 Q 694,525 730,519" fill="none" stroke="#5372AA" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M 842,519 Q 878,525 914,519" fill="none" stroke="#5372AA" stroke-width="4.5" stroke-linecap="round"/>
  <path d="M 1026,519 Q 1041,519 1054,519" fill="none" stroke="#5372AA" stroke-width="4.5" stroke-linecap="round"/>

  <line x1="694" y1="487" x2="694" y2="537" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="3,2.5" opacity="0.62"/>
  <line x1="878" y1="487" x2="878" y2="537" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="3,2.5" opacity="0.62"/>

  {dom1}
  {dom2}
  {dom3}

  <rect x="518" y="556" width="536" height="38" rx="11" fill="#EBF1FC" stroke="#C7DCFD" stroke-width="1"/>
  <text x="786" y="580" text-anchor="middle" font-size="14" font-weight="600" fill="#1E3A8A">Candidate pathways for remodeling in unbound regions</text>
</svg>
</body>
</html>
"""
    return svg


def main():
    import tempfile, shutil
    html_path = f"{OUT_DIR}/working_model_v3.html"
    pdf_path = f"{OUT_DIR}/Response_Fig_1_Working_Model_v3.pdf"
    png_path = f"{OUT_DIR}/Response_Fig_1_Working_Model_v3.png"
    jpg_path = f"{OUT_DIR}/Response_Fig_1_Working_Model_v3.jpg"

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(build_svg())

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    tmp_prof = tempfile.mkdtemp(prefix="chrome_wm_")
    try:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_prof}",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf_path}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        shutil.rmtree(tmp_prof, ignore_errors=True)
    print(f"Generated vector PDF: {pdf_path}")

    qa_code = f"""
import fitz
doc = fitz.open({pdf_path!r})
assert len(doc) == 1, f"Expected 1 page, got {{len(doc)}}"
page = doc[0]
fonts = page.get_fonts(full=True)
type3 = [f for f in fonts if "Type3" in str(f[2])]
print(f"Vector PDF: rect={{page.rect}} | fonts={{len(fonts)}} | Type3={{len(type3)}}")
assert len(type3) == 0, f"Type3 fonts found: {{type3}}"
pix = page.get_pixmap(dpi=300, alpha=False)
pix.save({png_path!r})
print(f"Saved preview PNG ({{pix.width}}x{{pix.height}}): {png_path}")
"""
    subprocess.run([f"{ROOT}/.venv/bin/python", "-c", qa_code], check=True)
    Image.open(png_path).convert("RGB").save(jpg_path, quality=96, dpi=(300, 300))
    print(f"Saved JPG: {jpg_path}")


if __name__ == "__main__":
    main()

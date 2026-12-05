#!/usr/bin/env python3
"""
Build finalized 8-panel (A–H) Response Fig. 1 (v5) at exact A4 width (8.27 in = 210 mm),
strict Arial >= 8.0 pt, zero boxed headers, with 4-contrast Panel F (Scheme A):

  Panel F (Direction within changed 1-kb bins, |Δins| > 0.25):
    1. KO vs WT      : Bound 69.3% (169) vs Unbound 61.6% (929) -> OR = 1.41, P = 0.022*
    2. WT-H vs WT    : Bound 71.4% (50)  vs Unbound 70.8% (340) -> P = 1.00 (ns)
    3. KO-H vs WT    : Bound 74.7% (74)  vs Unbound 62.8% (411) -> OR = 1.75, P = 0.024*
    4. KO-H vs WT-H  : Bound 66.7% (18)  vs Unbound 24.3% (45)  -> OR = 6.22, P = 2.2e-5***
"""

import os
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

ROOT = "/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review"
OUT = f"{ROOT}/analysis/r1_stress_explore_20261203"
os.makedirs(OUT, exist_ok=True)

# ---------- Load data ----------
pk = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/01_chip_curated/NapM_binding_curated.tsv", sep="\t")
b5 = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/03_structure_metrics/bin_level_v2.csv")
wt_loops = pd.read_csv(f"{ROOT}/hic_review/review_data/loops/wt-loops.bedpe", sep="\t", header=None)
tr1k = pd.read_csv(f"{OUT}/all5_conditions_1kb_insulation.csv")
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
M5_WTH, ins5_WTH, OE5_WTH = load_5kb_bal_norm("hypoxia_5k.mcool")
M5_KOH, ins5_KOH, OE5_KOH = load_5kb_bal_norm("napmhypoxia_5k.mcool")

def get_1kb_stats(c1, c0, tau=0.25):
    d = (tr1k[f"ins10_{c1}"] - tr1k[f"ins10_{c0}"]).values
    v = np.isfinite(d); vb, vu = v & bm1, v & (~bm1)
    nb_v, nu_v = int(vb.sum()), int(vu.sum())
    bg_b = nb_v / (nb_v + nu_v); bg_u = nu_v / (nb_v + nu_v)
    wb, sb = int(((d > tau) & vb).sum()), int(((d < -tau) & vb).sum())
    wu, su = int(((d > tau) & vu).sum()), int(((d < -tau) & vu).sum())
    cb, cu = wb + sb, wu + su
    or_dir, p_dir = stats.fisher_exact([[wb, sb], [wu, su]])
    out = dict(
        nb=nb_v, nu=nu_v, bg_b=100*bg_b, bg_u=100*bg_u,
        wb=wb, sb=sb, cb=cb, wu=wu, su=su, cu=cu,
        pw_b=100*wb/cb, ps_b=100*sb/cb, pw_u=100*wu/cu, ps_u=100*su/cu,
        or_dir=or_dir, p_dir=p_dir,
    )
    for key, msk in [("weak", d > tau), ("str", d < -tau)]:
        c_b, c_u = int((msk & vb).sum()), int((msk & vu).sum())
        ct = c_b + c_u
        orv, fp = stats.fisher_exact([[c_b, nb_v - c_b], [c_u, nu_v - c_u]])
        out[key] = dict(cb=c_b, cu=c_u, ct=ct, pb=100*c_b/nb_v, pu=100*c_u/nu_v,
                        sh_b=100*c_b/ct if ct else 0.0, sh_u=100*c_u/ct if ct else 0.0,
                        fe_b=(c_b/ct)/bg_b if ct else 0.0, fe_u=(c_u/ct)/bg_u if ct else 0.0,
                        orv=orv, fp=fp)
    return out

st_ko  = get_1kb_stats("KO", "WT", 0.25)
st_wh  = get_1kb_stats("WT_hyp", "WT", 0.25)
st_kwt = get_1kb_stats("KO_hyp", "WT", 0.25)
st_kh  = get_1kb_stats("KO_hyp", "WT_hyp", 0.25)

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
for lbl, dfn, c1, c0 in [
    ("KO", "KOvsWT_supo_DEG_limma.csv", "KO", "WT"),
    ("WT-H", "hypoxiaWTvsWT_supo_DEG_limma.csv", "WT_hyp", "WT"),
    ("Lat", "LatentvsWT_supo_DEG_limma.csv", "WT_lat", "WT"),
    ("KO-H", "hypoxia_KOvsWT_supo_DEG_limma.csv", "KO_hyp", "WT_hyp"),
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

v5_rna = np.isfinite(b5["rna_mean_log2FC_KOvsWT"].values) & np.isfinite(b5["d_ins_KO_WT"].values)
x_rna5 = b5.loc[v5_rna, "rna_mean_log2FC_KOvsWT"].values
y_ins5 = b5.loc[v5_rna, "d_ins_KO_WT"].values
b_rna5 = np.array([int(bi) in b_bins5_ov for bi in b5.loc[v5_rna, "bin"].values])
rho5, p_rho5 = stats.spearmanr(x_rna5, y_ins5)

# ---------- STRICT ARIAL >= 8.0 pt & HARMONIOUS EDITORIAL PALETTE ----------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.65,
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
C_BOUND2  = "#98A2C6"
C_UNBND   = "#CDD5DF"
C_UNBND_D = "#64748B"
C_MIDGREY = "#9AA7B8"
C_NULL    = "#E0E6EE"
C_DEG     = "#C46A52"
C_NONDEG  = "#8EA0B5"
C_SIG     = "#B5382E"
C_DEPL    = "#2C6B9E"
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
        ax.yaxis.grid(True, color="#EDF1F7", lw=0.6, ls="-", zorder=0)
    elif grid_axis == "x":
        ax.xaxis.grid(True, color="#EDF1F7", lw=0.6, ls="-", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2.4, width=0.62, labelsize=8.0)

# ---------- Panel A: Spacious Circos + Dedicated Track Key ----------
def draw_multicircle_A(ax_circ, ax_key):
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
                     [R_IDEO_OUT * np.sin(th), (R_IDEO_OUT + 0.042) * np.sin(th)], color="#334155", lw=0.85)
        r_txt = R_IDEO_OUT + (0.095 if mb == 0 else 0.145)
        lbl = "0 (oriC)" if mb == 0 else f"{mb} Mb"
        ha = "left" if mb == 0 else "center"
        ax_circ.text(r_txt * np.cos(th) + (0.04 if mb == 0 else 0.0),
                     r_txt * np.sin(th) + (0.05 if mb == 0 else 0.0),
                     lbl, ha=ha, va="center", fontsize=8.0,
                     fontweight="bold" if mb == 0 else "normal",
                     color="#0F172A" if mb == 0 else "#475569")
    th_ter = bp_to_rad(2.206e6)
    ax_circ.plot([R_IDEO_OUT * np.cos(th_ter), (R_IDEO_OUT + 0.048) * np.cos(th_ter)],
                 [R_IDEO_OUT * np.sin(th_ter), (R_IDEO_OUT + 0.048) * np.sin(th_ter)], color="#991B1B", lw=1.0)
    ax_circ.text((R_IDEO_OUT + 0.125) * np.cos(th_ter), (R_IDEO_OUT + 0.125) * np.sin(th_ter),
                 "ter", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#991B1B")

    th_g = bp_to_rad(x5_bp)
    for num, _, _, r0, r1, col, fill_c, dark_c, vals in rings:
        rm = 0.5 * (r0 + r1)
        ax_circ.fill(
            np.concatenate([r1 * np.cos(t_arc), r0 * np.cos(t_arc[::-1])]),
            np.concatenate([r1 * np.sin(t_arc), r0 * np.sin(t_arc[::-1])]),
            color="#F8FAFC", edgecolor="#E2E8F0", lw=0.32, zorder=1
        )
        if vals is None:
            for _, row in pk.iterrows():
                tp = bp_to_rad(row["center"])
                h_pk = 0.25 + 0.72 * min(float(row["score"]), 1.0)
                ax_circ.plot([r0 * np.cos(tp), (r0 + (r1 - r0) * h_pk) * np.cos(tp)],
                             [r0 * np.sin(tp), (r0 + (r1 - r0) * h_pk) * np.sin(tp)],
                             color=col, lw=0.45, alpha=0.88, zorder=3)
        else:
            ax_circ.plot(rm * np.cos(t_arc), rm * np.sin(t_arc), color="#CBD5E1", lw=0.25, ls=":", zorder=2)
            v = np.clip(np.where(np.isfinite(vals), vals, 0.0), -1.35, 1.35) / 1.35
            rr = rm + v * (0.44 * (r1 - r0))
            ax_circ.fill(np.concatenate([rr * np.cos(th_g), rm * np.cos(th_g[::-1])]),
                         np.concatenate([rr * np.sin(th_g), rm * np.sin(th_g[::-1])]),
                         color=fill_c, alpha=0.52, lw=0, zorder=2)
            ax_circ.plot(rr * np.cos(th_g), rr * np.sin(th_g), color=dark_c, lw=0.48, zorder=3)
        ax_circ.text(0.0, rm, num, ha="center", va="center", fontsize=8.0, fontweight="bold",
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
                                    lw=0.95 if both else 0.48,
                                    alpha=0.88 if both else 0.50,
                                    zorder=5 if both else 3))
    ax_circ.set_xlim(-1.26, 1.26); ax_circ.set_ylim(-1.24, 1.26)

    ax_key.axis("off"); ax_key.set_xlim(0, 1); ax_key.set_ylim(0, 1)
    ax_key.text(0.0, 0.96, "Mtb chromosome (4.41 Mb)", fontsize=8.0, fontweight="bold", color="#0F172A", va="top")
    ax_key.text(0.0, 0.87, "Rings (outer → inner):", fontsize=8.0, color="#475569", va="top")
    ys = np.linspace(0.76, 0.34, 6)
    for yk, (num, _, desc, _, _, col, _, dark_c, _) in zip(ys, rings):
        ax_key.scatter([0.075], [yk], s=86, color=col, edgecolor="none", zorder=3)
        ax_key.text(0.075, yk, num, ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4)
        ax_key.text(0.175, yk, desc, ha="left", va="center", fontsize=8.0, color="#1E293B")
    ax_key.text(0.0, 0.22, "Center: WT loops (n=41)", fontsize=8.0, color="#475569", va="top")
    ax_key.plot([0.02, 0.14], [0.11, 0.11], color=C_BOUND, lw=1.6)
    ax_key.text(0.18, 0.11, "Bound (17)", ha="left", va="center", fontsize=8.0, color="#1E293B")
    ax_key.plot([0.02, 0.14], [0.02, 0.02], color="#94A3B8", lw=1.2)
    ax_key.text(0.18, 0.02, "Unbound (24)", ha="left", va="center", fontsize=8.0, color="#475569")

# ---------- Hybrid Split-Square Locus Renderer ----------
def draw_split_locus_a4(fig, spec, sp, show_ylabel=False, show_callouts=False, show_cbar=False):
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

    gs_c = spec.subgridspec(4, 1, height_ratios=[2.02, 0.24, 0.72, 0.44], hspace=0.08)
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
    ax_sq.plot([x0, x1], [x0, x1], color="#1E293B", lw=0.75, ls="--")

    c1_box, c2_box = sp["c1_box"], sp["c2_box"]
    ax_sq.add_patch(Rectangle((bd_kb, bd_kb - wb_kb), wb_kb, wb_kb, fill=False, ec=c1_box, lw=1.45, ls="--", zorder=5))
    ax_sq.add_patch(Rectangle((bd_kb - wb_kb, bd_kb), wb_kb, wb_kb, fill=False, ec="#0F172A", lw=1.45, ls="--", zorder=5))

    ax_sq.text(0.96, 0.96, sp["l1"], transform=ax_sq.transAxes, ha="right", va="top", fontsize=8.0, fontweight="bold",
               color=c1_box, bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.7))
    ax_sq.text(0.04, 0.04, sp["l2"], transform=ax_sq.transAxes, ha="left", va="bottom", fontsize=8.0, fontweight="bold",
               color="#A62020", bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.7))
    if show_callouts:
        ax_sq.annotate("WT box", xy=(bd_kb + wb_kb * 0.55, bd_kb - wb_kb * 0.45),
                       xytext=(bd_kb + wb_kb * 1.15, bd_kb - wb_kb * 1.45),
                       ha="left", va="center", fontsize=8.0, fontweight="bold", color=c1_box,
                       arrowprops=dict(arrowstyle="->", color=c1_box, lw=0.85),
                       bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.4), zorder=7)
        ax_sq.annotate("Gain", xy=(bd_kb - wb_kb * 0.55, bd_kb + wb_kb * 0.55),
                       xytext=(x0 + (x1 - x0) * 0.06, bd_kb + wb_kb * 1.25),
                       ha="left", va="center", fontsize=8.0, fontweight="bold", color="#A62020",
                       arrowprops=dict(arrowstyle="->", color="#A62020", lw=0.85),
                       bbox=dict(fc="white", ec="none", alpha=0.86, pad=0.4), zorder=7)

    ax_sq.set_title(sp["title"], fontsize=8.0, fontweight="bold", loc="left", pad=3)
    step = 20 if res_kb == 2.0 else 50
    ticks_kb = [int(bd_kb - step), int(bd_kb), int(bd_kb + step)]
    ax_sq.set_yticks(ticks_kb); ax_sq.tick_params(axis="y", labelsize=8.0, length=2.0)
    if show_ylabel:
        ax_sq.set_ylabel("Hi-C (kb)", fontsize=8.0, labelpad=2)
    if show_cbar:
        cax1 = ax_sq.inset_axes([1.05, 0.54, 0.062, 0.32])
        cb1 = fig.colorbar(im_hi, cax=cax1)
        cb1.set_ticks([vmin_hi, vmax_hi]); cb1.set_ticklabels([sp["hi_t0"], sp["hi_t1"]])
        cb1.ax.tick_params(labelsize=8.0, length=1.6, pad=1.4)
        cb1.ax.set_title("Hi-C", fontsize=8.0, pad=4.0, loc="left", color="#334155")
        cax2 = ax_sq.inset_axes([1.05, 0.03, 0.062, 0.32])
        cb2 = fig.colorbar(im_df, cax=cax2)
        cb2.set_ticks([-vdiff, vdiff]); cb2.set_ticklabels([f"−{vdiff:g}", f"+{vdiff:g}"])
        cb2.ax.tick_params(labelsize=8.0, length=1.6, pad=1.4)
        cb2.ax.set_title("O/E FC", fontsize=8.0, pad=4.0, loc="left", color="#A62020")

    ax_in.axhline(0, color="#CBD5E1", lw=0.45)
    ax_in.axvspan(bd_kb - hl_half, bd_kb + hl_half, color=sp["hl_col"], alpha=0.14, lw=0)
    ax_in.axvline(bd_kb, color=sp["hl_col"], ls=":", lw=0.8)
    ymin_i, ymax_i = 1e9, -1e9
    for lbl_c, arr_i, col_i, ls_i, lw_i in sp["ins_curves"]:
        seg = arr_i[s:e]
        ax_in.plot(x_curve, seg, color=col_i, ls=ls_i, lw=lw_i, label=lbl_c)
        fin = seg[np.isfinite(seg)]
        if len(fin): ymin_i = min(ymin_i, float(fin.min())); ymax_i = max(ymax_i, float(fin.max()))
    if sp["show_arrow"]:
        ax_in.annotate("", xy=(bd_kb, sp["ins_curves"][-1][1][idx]), xytext=(bd_kb, sp["ins_curves"][-2][1][idx]),
                       arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_SIG, lw=1.05), zorder=6)
    ax_in.set_ylim(ymin_i - 0.30, ymax_i + 0.42)
    ax_in.set_yticks(sp["ins_yticks"])
    ax_in.tick_params(axis="y", labelsize=8.0, length=2.0)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)
    if show_ylabel:
        ax_in.set_ylabel("Insulation", fontsize=8.0, labelpad=2)
        ax_in.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.00), frameon=False, ncol=2,
                     fontsize=8.0, handlelength=0.9, columnspacing=0.6, handletextpad=0.3)

    pk_sub = pk[(pk["center"] >= x0 * 1000) & (pk["center"] <= x1 * 1000)]
    ax_ch.axvspan(bd_kb - hl_half, bd_kb + hl_half, color=sp["hl_col"], alpha=0.16, lw=0)
    ax_ch.axvline(bd_kb, color=sp["hl_col"], ls=":", lw=0.8)
    if len(pk_sub) > 0:
        ax_ch.vlines(pk_sub["center"].values / 1000.0, 0, pk_sub["score"].values, color=C_BOUND, lw=1.15, alpha=0.92)
    ax_ch.set_ylim(0, 1.15); ax_ch.set_yticks([0, 1]); ax_ch.set_xticks(ticks_kb)
    ax_ch.tick_params(axis="both", labelsize=8.0, length=2.0)
    ax_ch.set_xlabel("Coord. (kb)", fontsize=8.0, labelpad=1.5)
    ax_ch.spines["top"].set_visible(False); ax_ch.spines["right"].set_visible(False)
    if show_ylabel: ax_ch.set_ylabel("ChIP", fontsize=8.0, labelpad=2)

    plt.setp(ax_sq.get_xticklabels(), visible=False); ax_sq.tick_params(axis="x", length=0)
    plt.setp(ax_in.get_xticklabels(), visible=False); ax_in.tick_params(axis="x", length=0)
    return (ax_sq, ax_in, ax_ch)

# ===========================================================================
# EXACT A4 WIDTH (8.27 in = 210 mm), COMPACT HEIGHT (11.85 in)
# ===========================================================================
fig = plt.figure(figsize=(8.27, 11.85), dpi=300)

# ---------------- ROW 1: Panel A (Circos + Key) | Panel B (Loops: B1 & B2) ----------------
axA_circ = fig.add_axes([0.012, 0.706, 0.394, 0.278])
axA_key  = fig.add_axes([0.412, 0.720, 0.175, 0.252])
draw_multicircle_A(axA_circ, axA_key)

gs_B = fig.add_gridspec(2, 1, left=0.665, right=0.978, bottom=0.724, top=0.964,
                        height_ratios=[1.15, 0.95], hspace=0.52)

axB1 = fig.add_subplot(gs_B[0])
axB1.axhline(26.5, color="#64748B", lw=0.85, ls="--", zorder=2)
axB1.bar([0, 1, 2], [41.5, 30.0, 26.5], width=0.50, color=[C_BOUND, C_BOUND2, C_NULL], edgecolor="none", zorder=3)
axB1.text(0, 42.6, "41.5%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BOUND)
axB1.text(1, 31.1, "30.0%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#525C8A")
axB1.text(2, 27.6, "26.5%", ha="center", va="bottom", fontsize=8.0, color="#64748B")
axB1.plot([0, 0, 2, 2], [53.2, 55.4, 55.4, 53.2], color="#475569", lw=0.65)
axB1.text(1.0, 56.5, "P=0.033*", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_SIG)
axB1.plot([1, 1, 2, 2], [40.8, 42.6, 42.6, 40.8], color="#475569", lw=0.65)
axB1.text(1.5, 43.4, "ns", ha="center", va="bottom", fontsize=8.0, color="#64748B")
axB1.set_xticks([0, 1, 2]); axB1.set_xticklabels(["WT (41)", "KO (100)", "Null"], fontsize=8.0)
axB1.set_ylim(0, 69); axB1.set_yticks([0, 20, 40, 60])
axB1.set_ylabel("Bound loops (%)", fontsize=8.0)
axB1.set_title("B1  Loop-anchor binding", fontsize=8.5, fontweight="bold", loc="left", pad=4)
style_ax(axB1)

axB2 = fig.add_subplot(gs_B[1])
axB2.barh([1, 0], [64.7, 41.7], height=0.54, color=[C_BOUND, C_UNBND], edgecolor="none", zorder=3)
axB2.text(66.2, 1, "64.7% (11/17)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_BOUND)
axB2.text(43.2, 0, "41.7% (10/24)", ha="left", va="center", fontsize=8.0, color="#475569")
axB2.set_yticks([1, 0]); axB2.set_yticklabels(["Bound\n(17)", "Unbound\n(24)"], fontsize=8.0)
axB2.set_xlim(0, 104); axB2.set_ylim(-0.55, 1.55); axB2.set_xticks([0, 25, 50, 75, 100])
axB2.set_xlabel("WT loops lost in KO (%)", fontsize=8.0, labelpad=1.5)
axB2.set_title("B2  Loop loss in napM-KO", fontsize=8.5, fontweight="bold", loc="left", pad=4)
style_ax(axB2, grid_axis="x")

# ---------------- ROW 2: Panel C (C1 WT & C2 KO) | Panel D (KO vs WT Bound rates) ----------------
yR2_bot, yR2_h = 0.534, 0.130

def draw_mean_ci_panel(ax, arr_b, arr_u, title, c_bound_panel, ylim, yticks, p_txt, sig=False, show_ylabel=False, show_zero=False):
    mb, cib = mean_ci95(arr_b)
    mu, ciu = mean_ci95(arr_u)
    c_unb_pt = "#94A3B8"
    c_unb_tx = "#64748B"
    if show_zero:
        ax.axhline(0.0, color="#CBD5E1", lw=0.8, ls="--", zorder=1)
    ax.plot([0, 1], [mb, mu], color="#E2E8F0", lw=1.2, ls="-", zorder=2)
    ax.plot([0, 0], [mb - cib, mb + cib], color=c_bound_panel, lw=2.2, solid_capstyle="round", alpha=0.85, zorder=3)
    ax.plot([1, 1], [mu - ciu, mu + ciu], color=c_unb_pt, lw=2.2, solid_capstyle="round", alpha=0.90, zorder=3)
    cap_w = 0.088
    ax.plot([-cap_w, cap_w], [mb - cib, mb - cib], color=c_bound_panel, lw=1.3, alpha=0.85, zorder=3)
    ax.plot([-cap_w, cap_w], [mb + cib, mb + cib], color=c_bound_panel, lw=1.3, alpha=0.85, zorder=3)
    ax.plot([1 - cap_w, 1 + cap_w], [mu - ciu, mu - ciu], color=c_unb_pt, lw=1.3, alpha=0.90, zorder=3)
    ax.plot([1 - cap_w, 1 + cap_w], [mu + ciu, mu + ciu], color=c_unb_pt, lw=1.3, alpha=0.90, zorder=3)
    ax.scatter([0], [mb], s=56, color=c_bound_panel, edgecolor="white", linewidth=1.1, zorder=5)
    ax.scatter([1], [mu], s=56, color=c_unb_pt, edgecolor="white", linewidth=1.1, zorder=5)
    ax.text(0, mb - cib - 0.008, f"{mb:+.3f}".replace("-", "−"), ha="center", va="top",
            fontsize=8.0, fontweight="bold", color=c_bound_panel)
    ax.text(1, mu - ciu - 0.008, f"{mu:+.3f}".replace("-", "−"), ha="center", va="top",
            fontsize=8.0, color=c_unb_tx)
    y_brk = max(mb + cib, mu + ciu) + 0.017
    ax.plot([0, 0, 1, 1], [y_brk - 0.006, y_brk, y_brk, y_brk - 0.006], color="#94A3B8", lw=0.75)
    ax.text(0.5, y_brk + 0.005, p_txt, ha="center", va="bottom", fontsize=8.0,
            fontweight="bold" if sig else "normal", color=C_SIG if sig else "#64748B")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Bound", "Unbound"], fontsize=8.0)
    ax.set_xlim(-0.44, 1.44); ax.set_ylim(*ylim); ax.set_yticks(yticks)
    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=4, color=c_bound_panel)
    if show_ylabel:
        ax.set_ylabel("1-kb insulation\n(mean ± 95% CI)", fontsize=8.0, labelpad=2)
    style_ax(ax)

axC1 = fig.add_axes([0.076, yR2_bot, 0.165, yR2_h])
axC2 = fig.add_axes([0.296, yR2_bot, 0.165, yR2_h])
draw_mean_ci_panel(axC1, wt1_b, wt1_u, "C1  WT", C_WT, ylim=(-0.228, -0.018),
                   yticks=[-0.20, -0.15, -0.10, -0.05], p_txt="P=0.82 (ns)", sig=False, show_ylabel=True, show_zero=False)
draw_mean_ci_panel(axC2, ko1_b, ko1_u, "C2  napM-KO", C_KO, ylim=(-0.125, +0.085),
                   yticks=[-0.10, -0.05, 0.00, 0.05], p_txt="P=0.011*", sig=True, show_ylabel=False, show_zero=True)

axD = fig.add_axes([0.610, yR2_bot, 0.368, yR2_h])
yD = np.array([1, 0])
pb_vals = [st_ko["weak"]["pb"], st_ko["str"]["pb"]]
pu_vals = [st_ko["weak"]["pu"], st_ko["str"]["pu"]]
axD.barh(yD, pb_vals, height=0.50, color=[C_BOUND, C_BOUND2], edgecolor="none", zorder=3)
for idx_b, (yv, bv, uv, pv) in enumerate(zip(yD, pb_vals, pu_vals, [st_ko["weak"]["fp"], st_ko["str"]["fp"]])):
    axD.vlines(uv, yv - 0.34, yv + 0.34, color="#334155", lw=1.4, ls="--", zorder=5,
               label="Unbound rate" if idx_b == 0 else None)
    if idx_b == 0:
        axD.text(bv + 1.1, yv, f"{bv:.1f}% (unb. {uv:.1f}%, P={pv:.3f}*)", ha="left", va="center",
                 fontsize=8.0, fontweight="bold", color=C_SIG)
    else:
        axD.text(uv + 1.1, yv, f"{bv:.1f}% (unb. {uv:.1f}%, ns)", ha="left", va="center",
                 fontsize=8.0, color="#475569")
axD.set_yticks(yD); axD.set_yticklabels(["Weakened\n(Δins > +0.25)", "Strengthened\n(Δins < −0.25)"], fontsize=8.0)
axD.set_xlim(0, 66); axD.set_ylim(-0.78, 1.56); axD.set_xticks([0, 20, 40, 60])
axD.set_xlabel("NapM-bound 1-kb bins (%)", fontsize=8.0, labelpad=1.5)
axD.set_title(r"KO vs WT: Bound (2.25$\times$, $P=1.7\times10^{-9}$)", fontsize=8.5, fontweight="bold", loc="left", pad=4)
axD.legend(frameon=False, fontsize=8.0, loc="lower right", bbox_to_anchor=(1.02, -0.04), handlelength=1.0)
style_ax(axD, grid_axis="x")

# ---------------- ROWS 3–4: Panel E | Panel F (4 contrasts = 8 bars!)  &  Panel G | Panel H ----------------
gs_bot = fig.add_gridspec(2, 1, height_ratios=[2.98, 2.62], hspace=0.26,
                          left=0.075, right=0.978, top=0.478, bottom=0.035)

# ROW 3: Panel E (Baseline 2-kb split-squares) | Panel F (4-contrast stacked direction bars!)
gsR3 = gs_bot[0].subgridspec(1, 2, width_ratios=[0.88, 1.24], wspace=0.42)
gsE = gsR3[0].subgridspec(1, 2, wspace=0.22)

baseline_contrast_loci = [
    dict(title="E1  zmp1 (Bound, 2.65×)", idx=117, res_kb=2.0,
         M1=M2_WT, OE1=OE2_WT, OE2=OE2_KO, l1="WT", l2="KO/WT",
         c1_box=C_WT_D, c2_box=C_KO_D, vlim_hi=(-3.8, -0.2), hi_t0="−3.8", hi_t1="−0.2", vdiff=0.8,
         ins_curves=[("WT", ins2_WT, C_WT, "-", 1.2), ("KO", ins2_KO, C_KO, "-", 1.2)],
         ins_yticks=[-2, -1, 0], hl_col=C_BOUND, show_arrow=True),
    dict(title="E2  irtA (Unbound, 1.00×)", idx=756, res_kb=2.0,
         M1=M2_WT, OE1=OE2_WT, OE2=OE2_KO, l1="WT", l2="KO/WT",
         c1_box=C_WT_D, c2_box=C_KO_D, vlim_hi=(-3.8, -0.2), hi_t0="−3.8", hi_t1="−0.2", vdiff=0.8,
         ins_curves=[("WT", ins2_WT, C_WT, "-", 1.2), ("KO", ins2_KO, C_KO, "--", 1.2)],
         ins_yticks=[-2, -1, 0], hl_col="#64748B", show_arrow=False),
]
sq_axes_triples = []
for ci, sp in enumerate(baseline_contrast_loci):
    trp = draw_split_locus_a4(fig, gsE[ci], sp, show_ylabel=(ci == 0), show_callouts=(ci == 0), show_cbar=(ci == 1))
    sq_axes_triples.append(trp)

# Panel F: 4 contrasts (8 bars): KO vs WT | WT-H vs WT | KO-H vs WT | KO-H vs WT-H
axF = fig.add_subplot(gsR3[1])
yF = np.array([7.95, 7.05, 5.70, 4.80, 3.45, 2.55, 1.20, 0.30])
pairs_st = [st_ko, st_wh, st_kwt, st_kh]
weak_pcts = [v for s in pairs_st for v in (s["pw_b"], s["pw_u"])]
str_pcts  = [v for s in pairs_st for v in (s["ps_b"], s["ps_u"])]
w_cnts    = [v for s in pairs_st for v in (s["wb"],   s["wu"])]
s_cnts    = [v for s in pairs_st for v in (s["sb"],   s["su"])]
ylbls_F   = [
    f"Bound ({st_ko['cb']})",
    f"Unb. ({st_ko['cu']:,})",
    f"Bound ({st_wh['cb']})",
    f"Unb. ({st_wh['cu']})",
    f"Bound ({st_kwt['cb']})",
    f"Unb. ({st_kwt['cu']})",
    f"Bound ({st_kh['cb']})",
    f"Unb. ({st_kh['cu']})",
]

for yd in [6.375, 4.125, 1.875]:
    axF.axhline(yd, color="#CBD5E1", ls="--", lw=0.68, zorder=1)

axF.barh(yF, weak_pcts, height=0.68, color=C_WEAK, edgecolor="none", label="Weakened (Δins > +0.25)", zorder=3)
axF.barh(yF, str_pcts, left=weak_pcts, height=0.68, color=C_STR, edgecolor="none", label="Strengthened (Δins < −0.25)", zorder=3)

for yv, wp, sp, wc, sc in zip(yF, weak_pcts, str_pcts, w_cnts, s_cnts):
    axF.text(wp / 2.0, yv, f"{wp:.1f}% ({wc})", ha="center", va="center",
             fontsize=8.0, fontweight="bold", color="white", zorder=4)
    axF.text(wp + sp / 2.0, yv, f"{sp:.1f}% ({sc})", ha="center", va="center",
             fontsize=8.0, fontweight="bold", color="white", zorder=4)

# Crisp 2-line statistical brackets on right (x = 102..165)
brackets = [
    (7.05, 7.95, "#334155", "bold",   "KO vs WT\n" r"OR=1.41, $P$=0.022*"),
    (4.80, 5.70, "#64748B", "normal", "WT-H vs WT\n" r"$P$=1.00 (ns)"),
    (2.55, 3.45, "#8C3B2B", "bold",   "KO-H vs WT\n" r"OR=1.75, $P$=0.024*"),
    (0.30, 1.20, C_SIG,     "bold",   "KO-H vs WT-H\n" r"OR=6.22, $P=2.2\times10^{-5}$"),
]
for y0, y1, col, fw, txt in brackets:
    axF.plot([102, 105, 105, 102], [y0, y0, y1, y1], color=col, lw=0.95 if col == C_SIG else 0.85)
    axF.text(107.5, 0.5 * (y0 + y1), txt, ha="left", va="center",
             fontsize=8.0, fontweight=fw, color=col, linespacing=1.12)

axF.set_yticks(yF); axF.set_yticklabels(ylbls_F, fontsize=8.0)
axF.set_xlim(0, 158); axF.set_ylim(-0.35, 9.25); axF.set_xticks([0, 25, 50, 75, 100])
axF.set_xlabel("Share of changed 1-kb bins (%)", fontsize=8.0, labelpad=1.5)
axF.xaxis.set_label_coords(50.0 / 158.0, -0.088)
axF.set_title("Direction within changed 1-kb bins", fontsize=8.5, fontweight="bold", loc="left", pad=4)
axF.legend(frameon=False, fontsize=8.0, loc="upper left", bbox_to_anchor=(-0.03, 1.02),
           ncol=2, handlelength=0.85, columnspacing=0.75, handletextpad=0.35)
style_ax(axF, grid_axis="x")
axF.spines["bottom"].set_bounds(0, 100)

# ROW 4: Panel G (Hypoxia 5-kb O/E split-squares) | Panel H (H1 & H2)
gsR4 = gs_bot[1].subgridspec(1, 2, width_ratios=[0.96, 1.12], wspace=0.42)
gsG = gsR4[0].subgridspec(1, 2, wspace=0.22)

hypoxia_loci = [
    dict(title="G1  umaA (Bound, 1.32×)", idx=111, res_kb=5.0,
         M1=M5_WTH, OE1=OE5_WTH, OE2=OE5_KOH, l1="WT-H", l2="KO-H/WT-H",
         c1_box=C_HYP_D, c2_box=C_KOH_D, vlim_hi=(-2.1, 0.7), hi_t0="−2", hi_t1="+0.7", vdiff=0.6,
         ins_curves=[("WT-H", ins5_WTH, C_HYP, "-", 1.2), ("KO-H", ins5_KOH, C_KOH, "-", 1.2)],
         ins_yticks=[-1, 0, 1], hl_col=C_BOUND, show_arrow=True),
    dict(title="G2  gshA (Bound, 1.21×)", idx=829, res_kb=5.0,
         M1=M5_WTH, OE1=OE5_WTH, OE2=OE5_KOH, l1="WT-H", l2="KO-H/WT-H",
         c1_box=C_HYP_D, c2_box=C_KOH_D, vlim_hi=(-2.1, 0.7), hi_t0="−2", hi_t1="+0.7", vdiff=0.6,
         ins_curves=[("WT-H", ins5_WTH, C_HYP, "-", 1.2), ("KO-H", ins5_KOH, C_KOH, "-", 1.2)],
         ins_yticks=[-1, 0, 1], hl_col=C_BOUND, show_arrow=True),
]
for ci, sp in enumerate(hypoxia_loci):
    trp = draw_split_locus_a4(fig, gsG[ci], sp, show_ylabel=(ci == 0), show_callouts=False, show_cbar=(ci == 1))
    sq_axes_triples.append(trp)

gsH = gsR4[1].subgridspec(2, 1, height_ratios=[1.05, 1.05], hspace=0.60)

axH1 = fig.add_subplot(gsH[0])
axH1.axhline(0, color="#CBD5E1", lw=0.55, ls="--", zorder=1)
axH1.axvline(0, color="#CBD5E1", lw=0.55, ls="--", zorder=1)
axH1.scatter(x_rna5[~b_rna5], y_ins5[~b_rna5], s=7, color=C_UNBND, alpha=0.72, edgecolor="none", zorder=2)
axH1.scatter(x_rna5[b_rna5], y_ins5[b_rna5], s=8, color=C_BOUND, alpha=0.68, edgecolor="none", zorder=3)
slope, intercept = np.polyfit(x_rna5, y_ins5, 1)
xx_fit = np.linspace(-2.5, 2.5, 50)
axH1.plot(xx_fit, slope * xx_fit + intercept, color=C_DEG, lw=1.2, zorder=4)
axH1.text(0.03, 0.95, f"ρ = {rho5:.3f}, P = {p_rho5:.2f} (ns)",
          transform=axH1.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color="#1E293B")
axH1.text(0.03, 0.05, "1-kb (4 contrasts): |ρ| ≤ 0.033 (all ns)",
          transform=axH1.transAxes, ha="left", va="bottom", fontsize=8.0, color="#475569")
axH1.set_xlim(-2.6, 2.6); axH1.set_ylim(-1.05, 1.25); axH1.set_yticks([-1, 0, 1])
axH1.set_xlabel("RNA log2FC (KO / WT)", fontsize=8.0, labelpad=1.5)
axH1.set_ylabel("Δinsulation", fontsize=8.0)
axH1.set_title("H1  ΔRNA vs Δins (5 kb)", fontsize=8.5, fontweight="bold", loc="left", pad=4)
style_ax(axH1)

axH2 = fig.add_subplot(gsH[1])
xH = np.arange(len(deg_stats))
axH2.bar(xH - 0.18, [r["r_deg"] for r in deg_stats], width=0.34, color=C_DEG, edgecolor="none", label="DEG", zorder=3)
axH2.bar(xH + 0.18, [r["r_non"] for r in deg_stats], width=0.34, color=C_NONDEG, edgecolor="none", label="Non-DEG", zorder=3)
for i, r in enumerate(deg_stats):
    top = max(r["r_deg"], r["r_non"])
    axH2.text(i, top + 2.0, "ns", ha="center", va="bottom", fontsize=8.0, color="#475569")
axH2.set_xticks(xH); axH2.set_xticklabels([r["lbl"] for r in deg_stats], fontsize=8.0)
axH2.set_ylim(0, 54); axH2.set_yticks([0, 25, 50])
axH2.set_ylabel("|Δins| > 0.25 (%)", fontsize=8.0)
axH2.set_title("H2  DEGs vs Non-DEGs (65–91% non-DEG)", fontsize=8.5, fontweight="bold", loc="left", pad=4)
axH2.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2, handlelength=0.9, columnspacing=0.6)
style_ax(axH2)

# Snap exact 0.000-px horizontal alignment for ALL FOUR 1:1 square Hi-C maps (E1–E2 & G1–G2)
fig.canvas.draw()
for ax_sq, ax_in, ax_ch in sq_axes_triples:
    p_sq = ax_sq.get_position()
    for a in (ax_in, ax_ch):
        pa = a.get_position()
        a.set_position([p_sq.x0, pa.y0, p_sq.width, pa.height])

# Place aligned Nature panel letters A–H with zero collisions
fig.canvas.draw()
pB1 = axB1.get_position()
pC1 = axC1.get_position(); pD = axD.get_position()
pF  = axF.get_position()
pG  = sq_axes_triples[2][0].get_position()
pH  = axH1.get_position()

def fig_lbl(x, y, txt):
    fig.text(x, y, txt, fontsize=11.0, fontweight="bold", va="bottom", ha="left", color="#0F172A")

X_LEFT = 0.012
fig_lbl(X_LEFT,         pB1.y1 + 0.008, "A")
fig_lbl(pB1.x0 - 0.068, pB1.y1 + 0.008, "B")
fig_lbl(X_LEFT,         pC1.y1 + 0.008, "C")
fig_lbl(pD.x0 - 0.105,  pC1.y1 + 0.008, "D")
fig_lbl(X_LEFT,         pF.y1  + 0.008, "E")
fig_lbl(pF.x0 - 0.088,  pF.y1  + 0.008, "F")
fig_lbl(X_LEFT,         pG.y1  + 0.008, "G")
fig_lbl(pH.x0 - 0.095,  pG.y1  + 0.008, "H")

fig.savefig(f"{OUT}/Preview_A4_Arial8pt_Fig1_v5.png", dpi=300)
fig.savefig(f"{OUT}/Preview_A4_Arial8pt_Fig1_v5.pdf")
plt.close(fig)
print(f"Saved {OUT}/Preview_A4_Arial8pt_Fig1_v5.png & .pdf (8.27 x 11.85 in, strict Arial >= 8.0 pt, 4-contrast Panel F)")

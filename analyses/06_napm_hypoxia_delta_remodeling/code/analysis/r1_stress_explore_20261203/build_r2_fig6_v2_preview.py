#!/usr/bin/env python3
"""
Build PREVIEW v2 of Response Fig. 6 (Reviewer #2, Comment 5), A4 width (8.27 in),
strict Arial >= 8.0 pt, zero boxed headers, old redundant Panel B removed:

  A: WT napM expression across normoxia, hypoxia, and Latent (421 / 584 / 423 CPM).
  B: WT Δ vs napM-KO Δ across nine Hi-C metrics (6/9 reversed, 2/9 shifted, 1/9 P(s) slope preserved).
  C: Co-regulated Mtb NAPs, SMC/ParAB & topoisomerases (12x4 log2FC heatmap).
  D: Directionality within changed 1-kb bins (|Δins| > 0.25): Weakened vs Strengthened proportions
     and exact counts for Bound vs Unbound in both WT-Hyp vs WT (71.4% [50/70] vs 70.8% [340/480], ns)
     and KO-Hyp vs WT-Hyp (66.7% [18/27] vs 24.3% [45/185], OR = 6.22, P = 2.2e-5***).
  E: Direct NapM-bound vs Unbound/indirect 1-kb bin partitioning (counts & %) vs 13.5% genomic baseline:
     Genome (13.5% [593] | 86.5% [3,790]), WT-H vs WT weakened (12.8% [50] | 87.2% [340], ns),
     KO-H vs WT-H weakened (28.6% [18] | 71.4% [45], 2.11x**), KO-H vs WT-H all changed (12.7% [27] | 87.3% [185]).
  F: Hybrid 5-kb O/E split-square Hi-C maps at NapM-bound hypoxic boundaries (F1 umaA 1.32x, F2 gshA 1.21x).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import cooler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from scipy import stats

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
HIC  = ROOT / "hic_review"
OUT  = ROOT / "analysis/r1_stress_explore_20261203"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- Load Panel A–C data ----------
RNA = HIC / "review_data/rnaseq/AKR_RNA_seq_merged.csv"
FP_VEC  = ROOT / "analysis/reviewer2_revision_20261119/tables/fingerprint_response_vectors_fixed.csv"
FP_STAT = ROOT / "analysis/reviewer2_revision_20261119/tables/fingerprint_response_stats_fixed.csv"

rna = pd.read_csv(RNA).set_index("gene")
cpm = rna.loc["Rv0047c"] / rna.sum(axis=0) * 1e6
expr_reps = {
    "WT\n(normoxia)":     np.array([cpm["WT-rep1"], cpm["WT-rep2"]]),
    "Hypoxia":            np.array([cpm["Hypoxia-rep1"], cpm["Hypoxia-rep2"]]),
    "Latent\n(acid/abx)": np.array([cpm["Latent-rep1"], cpm["Latent-rep2"]]),
}

fp_vec_raw = pd.read_csv(FP_VEC).set_index("metric")
fp_stat    = pd.read_csv(FP_STAT).set_index("statistic")
ordered_metrics = [
    "short_frac", "cid_intra_frac", "loop_oe", "ins_mean", "entropy", "boundary_depth",
    "long_frac", "inter_frac", "ps_slope",
]
short_labels = {
    "short_frac":     "Short (<100 kb)",
    "cid_intra_frac": "CID intra-dom.",
    "loop_oe":        "Loop O/E (41)",
    "ins_mean":       "Mean insulation",
    "entropy":        "Dist. entropy",
    "boundary_depth": "CID depth",
    "long_frac":      "Long (>1 Mb)",
    "inter_frac":     "Interm. (0.1–1M)",
    "ps_slope":       "P(s) slope",
}
fp_vec = fp_vec_raw.loc[ordered_metrics].reset_index()
fp_vec["short_lbl"] = [short_labels[m] for m in fp_vec["metric"]]

deg_ko    = pd.read_csv(HIC / "review_data/rnaseq/KOvsWT_supo_DEG_limma.csv", index_col=0)
deg_hyp   = pd.read_csv(HIC / "review_data/rnaseq/hypoxiaWTvsWT_supo_DEG_limma.csv", index_col=0)
deg_kohyp = pd.read_csv(HIC / "review_data/rnaseq/hypoxia_KOvsWT_supo_DEG_limma.csv", index_col=0)
deg_lat   = pd.read_csv(HIC / "review_data/rnaseq/LatentvsWT_supo_DEG_limma.csv", index_col=0)

arch_genes = [
    ("Rv0047c", "napM (NAP)"),    ("Rv3597c", "lsr2 (NAP)"),    ("Rv2986c", "hupB (NAP)"),
    ("Rv3849",  "espR (NAP)"),    ("Rv1388",  "mIHF (NAP)"),    ("Rv0430",  "napA (NAP)"),
    ("Rv2922c", "smc (SMC)"),     ("Rv3918c", "parA (ParAB)"),  ("Rv3917c", "parB (ParAB)"),
    ("Rv0006",  "gyrA (Gyrase)"), ("Rv0005",  "gyrB (Gyrase)"), ("Rv3646c", "topA (Topo I)"),
]
contrasts = [
    ("KO /\nWT", deg_ko), ("WT-H /\nWT", deg_hyp),
    ("KO-H /\nWT-H", deg_kohyp), ("Lat /\nWT", deg_lat),
]
mat_fc  = np.zeros((len(arch_genes), len(contrasts)))
mat_deg = np.empty((len(arch_genes), len(contrasts)), dtype=object)
for r_i, (gid, _) in enumerate(arch_genes):
    for c_i, (_, dtab) in enumerate(contrasts):
        row = dtab.loc[gid]
        mat_fc[r_i, c_i]  = float(row["avg_log2FC"])
        mat_deg[r_i, c_i] = str(row["regulate"])

# ---------- Load Panel D–F data (exact 1-kb & 5-kb hypoxia sources) ----------
pk   = pd.read_csv(HIC / "review_results/R1_mechanism_reanalysis/01_chip_curated/NapM_binding_curated.tsv", sep="\t")
tr1k = pd.read_csv(OUT / "all5_conditions_1kb_insulation.csv")
bm1  = tr1k["napm_bound"].values.astype(bool)

def get_1kb_detail(c1, c0, tau=0.25):
    d = (tr1k[f"ins10_{c1}"] - tr1k[f"ins10_{c0}"]).values
    v = np.isfinite(d); vb, vu = v & bm1, v & (~bm1)
    nb, nu = int(vb.sum()), int(vu.sum())
    wb = int(((d > tau) & vb).sum()); sb = int(((d < -tau) & vb).sum()); cb = wb + sb
    wu = int(((d > tau) & vu).sum()); su = int(((d < -tau) & vu).sum()); cu = wu + su
    or_dir, p_dir = stats.fisher_exact([[wb, sb], [wu, su]])
    or_w, p_w     = stats.fisher_exact([[wb, nb - wb], [wu, nu - wu]])
    or_s, p_s     = stats.fisher_exact([[sb, nb - sb], [su, nu - su]])
    return dict(
        nb=nb, nu=nu, ntot=nb+nu, bg_b=100*nb/(nb+nu),
        wb=wb, sb=sb, cb=cb, wu=wu, su=su, cu=cu,
        tot_w=wb+wu, tot_s=sb+su, tot_c=cb+cu,
        pw_b=100*wb/cb, ps_b=100*sb/cb,
        pw_u=100*wu/cu, ps_u=100*su/cu,
        sh_w=100*wb/(wb+wu), sh_s=100*sb/(sb+su), sh_c=100*cb/(cb+cu),
        fe_w=(wb/(wb+wu))/(nb/(nb+nu)),
        fe_s=(sb/(sb+su))/(nb/(nb+nu)),
        or_dir=or_dir, p_dir=p_dir, or_w=or_w, p_w=p_w, or_s=or_s, p_s=p_s,
    )

st_wh = get_1kb_detail("WT_hyp", "WT", 0.25)
st_kh = get_1kb_detail("KO_hyp", "WT_hyp", 0.25)

def load_5kb_bal_oe(fn):
    c = cooler.Cooler(f"{HIC}/review_data/cool_file/{fn}::/resolutions/5000")
    M = c.matrix(balance=True, sparse=False)[:].astype(float)
    n = M.shape[0]; w = 5
    sc = np.array([np.nanmean(M[np.ix_([(i - k) % n for k in range(w)],
                                       [(i + 1 + k) % n for k in range(w)])]) for i in range(n)])
    gm = np.nanmean(sc)
    OE = np.full_like(M, np.nan)
    for d in range(1, 36):
        e = np.nanmean([M[i, (i + d) % n] for i in range(n)])
        if np.isfinite(e) and e > 0:
            for i in range(n):
                j = (i + d) % n; OE[i, j] = OE[j, i] = M[i, j] / e
    return M / gm, np.log2(sc / gm), OE

M5_WTH, ins5_WTH, OE5_WTH = load_5kb_bal_oe("hypoxia_5k.mcool")
M5_KOH, ins5_KOH, OE5_KOH = load_5kb_bal_oe("napmhypoxia_5k.mcool")

# ---------- STRICT ARIAL >= 8.0 pt & UNIFIED EDITORIAL PALETTE ----------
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

C_WT      = "#35699E"
C_HYP     = "#B87B22"; C_HYP_D = "#7D5012"
C_KOH     = "#227A71"; C_KOH_D = "#154F49"
C_LAT     = "#7A6298"
C_BOUND   = "#3E4C80"
C_UNBND   = "#D3DBE5"
C_WEAK    = "#C45B4D"   # Warm muted coral-red for Weakened
C_STR     = "#5A87AD"   # Calm steel-blue for Strengthened
C_SIG     = "#B5382E"
C_WT_DLT  = "#35699E"
C_KO_DLT  = "#C85D2C"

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

def draw_split_locus_5kb(fig, spec, sp, show_ylabel=False, show_cbar=False):
    res_kb = 5.0; half_bins = 15; wb_kb = 25.0
    idx = sp["idx"]; bd_kb = (idx + 1) * res_kb
    s, e = idx - half_bins + 1, idx + half_bins + 1
    x0, x1 = s * res_kb, e * res_kb
    n_sub = e - s
    x_curve = (np.arange(s, e) + 1) * res_kb
    gs_c = spec.subgridspec(3, 1, height_ratios=[2.25, 0.74, 0.45], hspace=0.11)
    ax_sq = fig.add_subplot(gs_c[0])
    ax_in = fig.add_subplot(gs_c[1], sharex=ax_sq)
    ax_ch = fig.add_subplot(gs_c[2], sharex=ax_sq)

    M1_sub = M5_WTH[s:e, s:e]
    L1 = np.log2(np.where(np.isfinite(M1_sub) & (M1_sub > 0), M1_sub, np.nan))
    O1_sub = OE5_WTH[s:e, s:e]; O2_sub = OE5_KOH[s:e, s:e]
    valid_oe = np.isfinite(O1_sub) & np.isfinite(O2_sub) & (O1_sub > 0) & (O2_sub > 0)
    D_oe = np.where(valid_oe, np.log2(np.where(valid_oe, O2_sub / np.where(valid_oe, O1_sub, 1.0), 1.0)), np.nan)
    up = np.triu(L1, k=1); up[np.tril_indices(n_sub)] = np.nan
    lo = np.tril(D_oe, k=-1); lo[np.triu_indices(n_sub)] = np.nan

    ax_sq.set_facecolor("#F8FAFC")
    im_hi = ax_sq.imshow(up, cmap=juice_editorial, vmin=-2.1, vmax=0.7, origin="upper",
                         extent=[x0, x1, x1, x0], interpolation="nearest", aspect="equal")
    im_df = ax_sq.imshow(lo, cmap=div_diff, vmin=-0.6, vmax=0.6, origin="upper",
                         extent=[x0, x1, x1, x0], interpolation="nearest", aspect="equal")
    ax_sq.set_aspect("equal", adjustable="box")
    ax_sq.plot([x0, x1], [x0, x1], color="#1E293B", lw=0.75, ls="--")
    ax_sq.add_patch(Rectangle((bd_kb, bd_kb - wb_kb), wb_kb, wb_kb, fill=False, ec=C_HYP_D, lw=1.45, ls="--", zorder=5))
    ax_sq.add_patch(Rectangle((bd_kb - wb_kb, bd_kb), wb_kb, wb_kb, fill=False, ec="#0F172A", lw=1.45, ls="--", zorder=5))

    ax_sq.text(0.96, 0.96, "WT-H", transform=ax_sq.transAxes, ha="right", va="top", fontsize=8.0, fontweight="bold",
               color=C_HYP_D, bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.7))
    ax_sq.text(0.04, 0.04, "KO-H/WT-H", transform=ax_sq.transAxes, ha="left", va="bottom", fontsize=8.0, fontweight="bold",
               color="#A62020", bbox=dict(fc="white", ec="none", alpha=0.88, pad=0.7))
    ax_sq.set_title(sp["title"], fontsize=8.0, fontweight="bold", loc="left", pad=3)
    ticks_kb = [int(bd_kb - 50), int(bd_kb), int(bd_kb + 50)]
    ax_sq.set_yticks(ticks_kb); ax_sq.tick_params(axis="y", labelsize=8.0, length=2.0)
    if show_ylabel:
        ax_sq.set_ylabel("Hi-C (kb)", fontsize=8.0, labelpad=2)
    if show_cbar:
        cax1 = ax_sq.inset_axes([1.05, 0.53, 0.062, 0.32])
        cb1 = fig.colorbar(im_hi, cax=cax1)
        cb1.set_ticks([-2.0, 0.7]); cb1.set_ticklabels(["−2", "+0.7"])
        cb1.ax.tick_params(labelsize=8.0, length=1.6, pad=1.4)
        cb1.ax.set_title("Hi-C", fontsize=8.0, pad=4.0, loc="left", color="#334155")
        cax2 = ax_sq.inset_axes([1.05, 0.03, 0.062, 0.32])
        cb2 = fig.colorbar(im_df, cax=cax2)
        cb2.set_ticks([-0.6, 0.6]); cb2.set_ticklabels(["−0.6", "+0.6"])
        cb2.ax.tick_params(labelsize=8.0, length=1.6, pad=1.4)
        cb2.ax.set_title("O/E FC", fontsize=8.0, pad=4.0, loc="left", color="#A62020")

    ax_in.axhline(0, color="#CBD5E1", lw=0.45)
    ax_in.axvspan(bd_kb - 7.5, bd_kb + 7.5, color=C_BOUND, alpha=0.14, lw=0)
    ax_in.axvline(bd_kb, color=C_BOUND, ls=":", lw=0.8)
    s1, s2 = ins5_WTH[s:e], ins5_KOH[s:e]
    ax_in.plot(x_curve, s1, color=C_HYP, lw=1.25, label="WT-H")
    ax_in.plot(x_curve, s2, color=C_KOH, lw=1.25, label="KO-H")
    ax_in.annotate("", xy=(bd_kb, ins5_KOH[idx]), xytext=(bd_kb, ins5_WTH[idx]),
                   arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_SIG, lw=1.05), zorder=6)
    fin = np.concatenate([s1[np.isfinite(s1)], s2[np.isfinite(s2)]])
    ax_in.set_ylim(float(fin.min()) - 0.28, float(fin.max()) + 0.42)
    ax_in.set_yticks([-1, 0, 1]); ax_in.tick_params(axis="y", labelsize=8.0, length=2.0)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)
    if show_ylabel:
        ax_in.set_ylabel("Insulation", fontsize=8.0, labelpad=2)
        ax_in.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), frameon=False, ncol=2,
                     fontsize=8.0, handlelength=0.9, columnspacing=0.65, handletextpad=0.3)

    pk_sub = pk[(pk["center"] >= x0 * 1000) & (pk["center"] <= x1 * 1000)]
    ax_ch.axvspan(bd_kb - 7.5, bd_kb + 7.5, color=C_BOUND, alpha=0.16, lw=0)
    ax_ch.axvline(bd_kb, color=C_BOUND, ls=":", lw=0.8)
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
# EXACT A4 WIDTH (8.27 in = 210 mm), COMPACT HEIGHT (10.75 in), ZERO REDUNDANT B!
# ===========================================================================
fig = plt.figure(figsize=(8.27, 10.75), dpi=300)
gs_root = fig.add_gridspec(3, 1, height_ratios=[2.75, 3.15, 2.75], hspace=0.29,
                           left=0.135, right=0.968, top=0.970, bottom=0.042)

# ---------------- ROW 1: Panel A (WT napM CPM) | Panel B (9-metric WT Δ vs KO Δ) ----------------
gsR1 = gs_root[0].subgridspec(1, 2, width_ratios=[0.78, 1.32], wspace=0.42)

axA = fig.add_subplot(gsR1[0])
conds_A = list(expr_reps.keys())
cols_A  = [C_WT, C_HYP, C_LAT]
means_A = [expr_reps[c].mean() for c in conds_A]
xA = np.arange(3)
axA.bar(xA, means_A, width=0.54, color=cols_A, edgecolor="none", alpha=0.88, zorder=3)
for i, c in enumerate(conds_A):
    axA.scatter(np.full(2, i) + np.array([-0.07, 0.07]), expr_reps[c], s=20, color="#0F172A", edgecolor="white", lw=0.4, zorder=4)
    if i == 1:
        axA.text(i + 0.16, means_A[i] + 15, f"{means_A[i]:.0f}", ha="left", va="bottom", fontsize=8.0, fontweight="bold")
    else:
        axA.text(i, max(expr_reps[c].max(), means_A[i]) + 22, f"{means_A[i]:.0f}", ha="center", va="bottom", fontsize=8.0)
axA.axhline(means_A[0], color="#64748B", ls="--", lw=0.8, zorder=2)
axA.set_xticks(xA); axA.set_xticklabels(conds_A, fontsize=8.0)
axA.set_ylim(0, 1080); axA.set_yticks([0, 250, 500, 750, 1000])
axA.set_ylabel(r"$\mathit{napM}$ expression (CPM)", fontsize=8.0)
axA.text(0.03, 0.96,
         r"Hyp log2FC: +0.93 ($q=2.5\times10^{-4}$)" "\n"
         r"Lat log2FC: +0.15 ($q=8.0\times10^{-3}$)",
         transform=axA.transAxes, va="top", ha="left", fontsize=8.0, linespacing=1.32, color="#334155")
axA.set_title(r"WT $\mathit{napM}$ expression", fontsize=8.5, fontweight="bold", loc="left", pad=5)
style_ax(axA)

axB = fig.add_subplot(gsR1[1])
yB = np.arange(len(fp_vec)); h = 0.36
axB.axvline(0, color="#475569", lw=0.75, zorder=2)
axB.axhspan(-0.48, 5.48, color="#FFF7F0", alpha=0.65, zorder=0)
axB.axhspan(5.52, 7.48, color="#F3F6FA", alpha=0.75, zorder=0)
axB.axhspan(7.52, 8.48, color="#EEF8F4", alpha=0.65, zorder=0)
axB.axhline(5.5, color="#CBD5E1", ls="--", lw=0.65, zorder=1)
axB.axhline(7.5, color="#CBD5E1", ls="--", lw=0.65, zorder=1)
axB.barh(yB - h/2, fp_vec["R_WT"], height=h, color=C_WT_DLT, edgecolor="none", label="WT Δ", zorder=3)
axB.barh(yB + h/2, fp_vec["R_KO"], height=h, color=C_KO_DLT, edgecolor="none", label="KO Δ", zorder=3)
axB.set_yticks(yB); axB.set_yticklabels(fp_vec["short_lbl"], fontsize=8.0)
axB.invert_yaxis()
axB.set_ylim(8.65, -1.95); axB.set_xlim(-2.35, 3.60); axB.set_xticks([-2, -1, 0, 1, 2, 3])
axB.set_xlabel("Hypoxia Δ (z-scored Hi-C units)", fontsize=8.0)

def draw_bracket(ax, y0, y1, x_b, text, col):
    ax.plot([x_b - 0.08, x_b, x_b, x_b - 0.08], [y0, y0, y1, y1], color=col, lw=0.9, zorder=4)
    ax.text(x_b + 0.10, (y0 + y1)/2, text, ha="left", va="center", fontsize=8.0, fontweight="bold", color=col, linespacing=1.12)

draw_bracket(axB, -0.25, 5.25, 1.98, "Reversed\n(6/9)", "#A84316")
draw_bracket(axB, 5.75, 7.25, 1.98, "Shifted\n(2/9)", "#475569")
draw_bracket(axB, 7.75, 8.25, 1.98, "Same (1/9)", "#1B6B56")

euc_v = fp_stat.loc["euclidean_distance", "observed"]
axB.text(0.02, 0.98, rf"$d$={euc_v:.2f}, $P$=$4.08\times10^{{-4}}$",
         transform=axB.transAxes, va="top", ha="left", fontsize=8.0, color="#334155")
axB.legend(loc="upper right", bbox_to_anchor=(1.02, 1.02), frameon=False, ncol=2,
           fontsize=8.0, handlelength=0.9, columnspacing=0.6, handletextpad=0.3)
axB.set_title(r"WT $\Delta$ vs KO $\Delta$ across nine Hi-C metrics", fontsize=8.5, fontweight="bold", loc="left", pad=5)
style_ax(axB, grid_axis="x")

# ---------------- ROW 2: Panel C (12 core NAPs/SMC/Topo heatmap) | Panel D (Changed 1-kb bins: Weak vs Str!) ----------------
gsR2 = gs_root[1].subgridspec(1, 2, width_ratios=[0.96, 1.04], wspace=0.42)

axC = fig.add_subplot(gsR2[0])
normC = TwoSlopeNorm(vmin=-3.2, vcenter=0.0, vmax=2.0)
imC = axC.imshow(mat_fc, cmap="RdBu_r", norm=normC, aspect="auto")
axC.set_xticks(range(len(contrasts))); axC.set_xticklabels([c[0] for c in contrasts], fontsize=8.0)
axC.set_yticks(range(len(arch_genes))); axC.set_yticklabels([g[1] for g in arch_genes], fontsize=8.0)
for r_i in range(len(arch_genes)):
    for c_i in range(len(contrasts)):
        v = mat_fc[r_i, c_i]; reg = mat_deg[r_i, c_i]
        star = "*" if reg in ("Up", "Down") else ""
        if abs(v) > 8:
            lbl = "KO*"; tcol = "white"
        else:
            lbl = f"{v:+.2f}{star}"
            tcol = "white" if (v < -1.75 or v > 1.25) else "#0F172A"
        axC.text(c_i, r_i, lbl, ha="center", va="center", fontsize=8.0,
                 fontweight="bold" if star else "normal", color=tcol)
axC.set_xticks(np.arange(-0.5, len(contrasts), 1), minor=True)
axC.set_yticks(np.arange(-0.5, len(arch_genes), 1), minor=True)
axC.grid(which="minor", color="white", lw=0.9)
axC.tick_params(which="minor", bottom=False, left=False)
cbarC = fig.colorbar(imC, ax=axC, fraction=0.055, pad=0.03)
cbarC.set_ticks([-3, -2, -1, 0, 1, 2]); cbarC.ax.tick_params(labelsize=8.0)
cbarC.ax.set_title("log2FC", fontsize=8.0, pad=5.0, loc="left", color="#334155")
axC.set_title("Co-regulated NAPs, SMC & topos", fontsize=8.5, fontweight="bold", loc="left", pad=5)

# Panel D: Within ALL changed 1-kb bins (|Δins|>0.25), Weakened vs Strengthened % and exact counts!
# Compares BOTH WT-Hyp vs WT (P = 1.00, ns) AND KO-Hyp vs WT-Hyp (OR = 6.22, P = 2.2e-5***)!
axD = fig.add_subplot(gsR2[1])
yD = np.array([3.2, 2.2, 1.0, 0.0])
weak_pcts = [st_wh["pw_b"], st_wh["pw_u"], st_kh["pw_b"], st_kh["pw_u"]]
str_pcts  = [st_wh["ps_b"], st_wh["ps_u"], st_kh["ps_b"], st_kh["ps_u"]]
w_cnts    = [st_wh["wb"],   st_wh["wu"],   st_kh["wb"],   st_kh["wu"]]
s_cnts    = [st_wh["sb"],   st_wh["su"],   st_kh["sb"],   st_kh["su"]]
ylbls_D   = [
    f"Bound\n(n={st_wh['cb']})",
    f"Unbound\n(n={st_wh['cu']})",
    f"Bound\n(n={st_kh['cb']})",
    f"Unbound\n(n={st_kh['cu']})",
]

axD.axhline(1.60, color="#CBD5E1", ls="--", lw=0.75, zorder=1)
axD.barh(yD, weak_pcts, height=0.56, color=C_WEAK, edgecolor="none", label="Weakened (Δins > +0.25)", zorder=3)
axD.barh(yD, str_pcts, left=weak_pcts, height=0.56, color=C_STR, edgecolor="none", label="Strengthened (Δins < −0.25)", zorder=3)

for yv, wp, sp, wc, sc in zip(yD, weak_pcts, str_pcts, w_cnts, s_cnts):
    axD.text(wp / 2.0, yv, f"{wp:.1f}%\n({wc})", ha="center", va="center",
             fontsize=8.0, fontweight="bold", color="white", linespacing=1.05, zorder=4)
    axD.text(wp + sp / 2.0, yv, f"{sp:.1f}%\n({sc})", ha="center", va="center",
             fontsize=8.0, fontweight="bold", color="white", linespacing=1.05, zorder=4)

# Contrast group labels & significance brackets cleanly on the right side (x = 103..132)
axD.plot([102, 105, 105, 102], [2.2, 2.2, 3.2, 3.2], color="#64748B", lw=0.85)
axD.text(107.5, 2.70, "WT-H vs WT\n" r"$P$ = 1.00 (ns)", ha="left", va="center", fontsize=8.0, color="#64748B", linespacing=1.18)

axD.plot([102, 105, 105, 102], [0.0, 0.0, 1.0, 1.0], color=C_SIG, lw=1.05)
axD.text(107.5, 0.50, r"KO-H vs WT-H" "\n" r"OR = 6.22" "\n" r"$P = 2.2\times10^{-5}$",
         ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_SIG, linespacing=1.15)

axD.set_yticks(yD); axD.set_yticklabels(ylbls_D, fontsize=8.0)
axD.set_xlim(0, 146); axD.set_ylim(-0.62, 4.25); axD.set_xticks([0, 25, 50, 75, 100])
axD.set_xlabel("Share of altered 1-kb bins (%)", fontsize=8.0, labelpad=1.5)
axD.xaxis.set_label_coords(50.0 / 146.0, -0.095)
axD.set_title("Insulation change direction in altered 1-kb bins", fontsize=8.5, fontweight="bold", loc="left", pad=5)
axD.legend(frameon=False, fontsize=8.0, loc="upper left", bbox_to_anchor=(-0.02, 1.01),
           ncol=1, handlelength=0.9, labelspacing=0.25)
style_ax(axD, grid_axis="x")
axD.spines["bottom"].set_bounds(0, 100)

# ---------------- ROW 3: Panel E (Direct Bound vs Unbound/Indirect Partition!) | Panel F (F1 umaA & F2 gshA) ----------------
gsR3 = gs_root[2].subgridspec(1, 3, width_ratios=[1.12, 1.02, 0.14], wspace=0.28)

axE = fig.add_subplot(gsR3[0])
yE = np.array([4.0, 3.0, 2.0, 1.0, 0.0])
b_sh = [st_kh["bg_b"], st_wh["sh_w"], st_kh["sh_w"], st_kh["sh_s"], st_kh["sh_c"]]
u_sh = [100.0 - x for x in b_sh]
b_cn = [st_kh["nb"],   st_wh["wb"],   st_kh["wb"],   st_kh["sb"],   st_kh["cb"]]
u_cn = [st_kh["nu"],   st_wh["wu"],   st_kh["wu"],   st_kh["su"],   st_kh["cu"]]
ylbls_E = [
    "Genome\n(n=4,383)",
    "WT-H vs WT\nweak. (390)",
    "KO-H vs WT-H\nweak. (63)",
    "KO-H vs WT-H\nstr. (149)",
    "KO-H vs WT-H\nall chg. (212)",
]
fe_tags = [
    ("Baseline",   "#64748B", "normal"),
    ("0.95× (ns)", "#64748B", "normal"),
    ("2.11×**",    C_SIG,     "bold"),
    ("0.45×**",    "#2B6491", "bold"),
    ("0.94× (ns)", "#64748B", "normal"),
]

axE.barh(yE, b_sh, height=0.58, color=C_BOUND, edgecolor="none", label="Direct NapM-bound", zorder=3)
axE.barh(yE, u_sh, left=b_sh, height=0.58, color=C_UNBND, edgecolor="none", label="Unbound (indirect)", zorder=3)
axE.plot([st_kh["bg_b"], st_kh["bg_b"]], [-0.50, 4.45], color="#334155", ls="--", lw=0.95, zorder=5)

x_col_b = st_kh["bg_b"] + 2.2
for idx_e, (yv, bp, up, bc, uc, (ftxt, fcol, fw)) in enumerate(zip(yE, b_sh, u_sh, b_cn, u_cn, fe_tags)):
    uc_str = f"{uc:,}"
    bc_str = f"{bc:,}"
    if idx_e == 2:
        axE.text(bp / 2.0, yv, f"{bp:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)
        axE.text(bp + 2.0, yv, f"({bc_str})", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_SIG, zorder=6)
        axE.text(98.0, yv, f"{up:.1f}% ({uc_str})", ha="right", va="center", fontsize=8.0, color="#334155", zorder=6)
    elif idx_e == 3:
        axE.text(x_col_b, yv, f"{bp:.1f}% ({bc_str})", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#2B6491", zorder=6)
        axE.text(98.0, yv, f"{up:.1f}% ({uc_str})", ha="right", va="center", fontsize=8.0, color="#334155", zorder=6)
    else:
        axE.text(x_col_b, yv, f"{bp:.1f}% ({bc_str})", ha="left", va="center", fontsize=8.0, color="#1E293B", zorder=6)
        axE.text(98.0, yv, f"{up:.1f}% ({uc_str})", ha="right", va="center", fontsize=8.0, color="#475569", zorder=6)
    axE.text(103.0, yv, ftxt, ha="left", va="center", fontsize=8.0, fontweight=fw, color=fcol, zorder=6)

axE.set_yticks(yE); axE.set_yticklabels(ylbls_E, fontsize=8.0)
axE.set_xlim(0, 134); axE.set_ylim(-0.55, 5.15); axE.set_xticks([0, 25, 50, 75, 100])
axE.set_xlabel("Proportion of 1-kb bins (%)", fontsize=8.0, labelpad=1.5)
axE.xaxis.set_label_coords(50.0 / 134.0, -0.105)
axE.set_title("Direct bound vs unbound share (1 kb)", fontsize=8.5, fontweight="bold", loc="left", pad=4)
axE.legend(frameon=False, fontsize=8.0, loc="upper left", bbox_to_anchor=(-0.02, 1.02),
           ncol=2, handlelength=0.9, columnspacing=0.65)
style_ax(axE, grid_axis="x")
axE.spines["bottom"].set_bounds(0, 100)

# Panel F: Two hypoxia O/E split-square Hi-C loci (F1 umaA 1.32x, F2 gshA 1.21x)
gsF = gsR3[1].subgridspec(1, 2, wspace=0.30)
sq_triples = []
for ci, sp in enumerate([
    dict(title="F1  umaA (Bound, 1.32×)", idx=111),
    dict(title="F2  gshA (Bound, 1.21×)", idx=829),
]):
    sq_triples.append(draw_split_locus_5kb(fig, gsF[ci], sp, show_ylabel=(ci == 0), show_cbar=(ci == 1)))

fig.canvas.draw()
for ax_sq, ax_in, ax_ch in sq_triples:
    p_sq = ax_sq.get_position()
    for a in (ax_in, ax_ch):
        pa = a.get_position()
        a.set_position([p_sq.x0, pa.y0, p_sq.width, pa.height])

# Place aligned Nature panel letters A–F with zero collisions
fig.canvas.draw()
pA, pB, pC, pD, pE, pF = (
    axA.get_position(), axB.get_position(), axC.get_position(),
    axD.get_position(), axE.get_position(), sq_triples[0][0].get_position()
)

def fig_lbl(x, y, txt):
    fig.text(x, y, txt, fontsize=11.0, fontweight="bold", va="bottom", ha="left", color="#0F172A")

X_L = 0.012
fig_lbl(X_L,           pA.y1 + 0.008, "A")
fig_lbl(pB.x0 - 0.130, pB.y1 + 0.008, "B")
fig_lbl(X_L,           pC.y1 + 0.008, "C")
fig_lbl(pD.x0 - 0.088, pD.y1 + 0.008, "D")
fig_lbl(X_L,           pE.y1 + 0.008, "E")
fig_lbl(pF.x0 - 0.072, pE.y1 + 0.008, "F")

png_p = OUT / "Preview_R2_Fig6_v2.png"
pdf_p = OUT / "Preview_R2_Fig6_v2.pdf"
fig.savefig(png_p, dpi=300)
fig.savefig(pdf_p)
plt.close(fig)
print(f"Saved {png_p} & {pdf_p} (8.27 x 10.75 in, strict Arial >= 8.0 pt)")

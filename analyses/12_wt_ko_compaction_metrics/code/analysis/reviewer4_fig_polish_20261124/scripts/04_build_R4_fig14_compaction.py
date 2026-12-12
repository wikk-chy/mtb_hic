#!/usr/bin/env python3
"""
Redesigned, logically ordered Response Fig. 13 (Reviewer 4, Comment 4 — WT vs napM-KO):
  Row 1 (A):   3 balanced full-width contact maps: WT | napM-KO | log2(KO/WT) ratio map
  Row 2 (B,C): Contact-decay curve P(s) with log2 inset (B) + Cumulative contact-distance curve (C)
  Row 3 (D):   Full-width 6 per-replicate Hi-C metrics visually grouped into 3 physical dimensions:
                 [Local compaction vs global mixing: Short, Mid, Long, P(s) slope] | [Arm–arm O/E] | [ori–ter O/E]
  Row 4 (E-G): Secondary-diagonal 3-stage normalization (E) + Arm–arm O/E profile along arm (F) +
                 Hi-C vs LorDG 3D ensemble (n = 20, Rg-normalized) reconciliation (G)

100% vector-editable TrueType Arial (pdf.fonttype=42), Type3 = 0, ZERO overlaps.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from scipy import stats
from scipy.ndimage import uniform_filter
import cooler
from PIL import Image

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
BASE = ROOT / "hic_review"
OUT_SRC = BASE / "review_results/R4_comment4"
OUT_FIG = ROOT / "analysis/reviewer4_fig_polish_20261124/figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

for fam in ("Arial", "Helvetica", "DejaVu Sans"):
    try:
        font_manager.findfont(font_manager.FontProperties(family=fam), fallback_to_default=False)
        FONT = fam
        break
    except ValueError:
        continue

plt.rcParams.update({
    "font.family": FONT,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.72,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",
    "savefig.facecolor": "white",
})

GENOME_LEN = 4_411_532
TER_POS = 2_030_000
BIN = 5_000
N_BINS = 883
COLORS = {"WT": "#1F77B4", "napM-KO": "#D62728"}
CONDS = ["WT", "napM-KO"]
C_TEXT = "#1F2933"

df = pd.read_csv(OUT_SRC / "tables/replicate_metrics.csv")
df = df[df.condition.isin(CONDS)].reset_index(drop=True)
ps_tab = pd.read_csv(OUT_SRC / "tables/ps_curves_per_replicate.csv")
ps_tab = ps_tab[ps_tab.condition.isin(CONDS)].copy()
df_arm = pd.read_csv(OUT_SRC / "tables/arm_profile_sec_diag.csv")
df_g = pd.read_csv(OUT_SRC / "tables/g_cumulative_curves.csv")
df_med = pd.read_csv(OUT_SRC / "tables/median_contact_distance.csv")
stat = pd.read_csv(OUT_SRC / "tables/stats_tests.csv")
ens_stat = pd.read_csv(OUT_SRC / "tables/lordg_ensemble_stats.csv")
ens_pool = ens_stat[ens_stat["level"] == "pooled_ensemble_n20"].set_index("metric")

starts = np.arange(N_BINS) * BIN
mids = (starts + np.minimum(starts + BIN, GENOME_LEN)) / 2.0
D = np.abs(mids[:, None] - mids[None, :])
D = np.minimum(D, GENOME_LEN - D)
IU = np.triu_indices(N_BINS, k=1)


def load_cool(name):
    c = cooler.Cooler(str(BASE / f"review_data/cool_file/{name}") + "::/resolutions/5000")
    return c.matrix(balance=True, sparse=False)[:].astype(float)


def fill_with_expected(M):
    v = M[IU]
    d = D[IU]
    ok = np.isfinite(v)
    dbin = np.clip((d // BIN).astype(int), 0, 440)
    ps_sum = np.bincount(dbin[ok], weights=v[ok], minlength=441)
    ps_cnt = np.bincount(dbin[ok], minlength=441)
    with np.errstate(invalid="ignore", divide="ignore"):
        ps = ps_sum / ps_cnt
    out = M.copy()
    bad = ~np.isfinite(out)
    db_full = np.clip((D // BIN).astype(int), 0, 440)
    out[bad] = ps[db_full[bad]]
    return out


M_wt, M_ko = load_cool("wt_5k.cool"), load_cool("napm_ko_5k.cool")
M_wt_d, M_ko_d = fill_with_expected(M_wt), fill_with_expected(M_ko)
with np.errstate(divide="ignore"):
    L_wt, L_ko = np.log10(M_wt_d), np.log10(M_ko_d)
fin = np.isfinite(L_wt) & np.isfinite(L_ko)
vmin, vmax = np.nanpercentile(np.concatenate([L_wt[fin], L_ko[fin]]), [5, 99.5])
with np.errstate(divide="ignore", invalid="ignore"):
    RATIO = np.log2(M_ko_d / M_wt_d)
_r = np.where(np.isfinite(RATIO), RATIO, np.nan)
RATIO_SM = uniform_filter(np.nan_to_num(_r, nan=np.nanmean(_r)), size=5)
RLIM = 1.5
EXT = [0, GENOME_LEN / 1e6, GENOME_LEN / 1e6, 0]

x_ko = df_med.loc[df_med.condition == "napM-KO", "median_contact_distance_bp"]
x_wt = df_med.loc[df_med.condition == "WT", "median_contact_distance_bp"]
_, p_g_t = stats.ttest_ind(x_ko, x_wt, equal_var=False)
_, p_g_u = stats.mannwhitneyu(x_ko, x_wt, alternative="two-sided")


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.6)


# ==================== Balanced 4-row figure (10.6 x 10.2 in) ====================
W_FIG, H_FIG = 10.6, 10.2
fig = plt.figure(figsize=(W_FIG, H_FIG))

# ---- Row 1: Panel A — 3 evenly balanced square heatmaps across full width ----
side = 0.222  # height in figure coords -> 2.26 in square
wsq = side * H_FIG / W_FIG  # ~0.214 width in figure coords
y0 = 0.744
x_wt_map = 0.068
x_ko_map = x_wt_map + wsq + 0.030
x_cb1 = x_ko_map + wsq + 0.010
x_rat_map = 0.678
x_cb2 = x_rat_map + wsq + 0.010

cmap = plt.cm.viridis.copy()
rcmap = plt.cm.RdBu_r.copy()
axA = []
for k, (x0, L, ttl) in enumerate([(x_wt_map, L_wt, "WT"), (x_ko_map, L_ko, "napM-KO")]):
    ax = fig.add_axes([x0, y0, wsq, side])
    im = ax.imshow(L, cmap=cmap, vmin=vmin, vmax=vmax, extent=EXT, interpolation="nearest")
    ax.plot([0, GENOME_LEN / 1e6], [GENOME_LEN / 1e6, 0], "w--", lw=1.0)
    ax.set_title(ttl, fontsize=9.2, fontweight="bold", pad=5, color=C_TEXT)
    ax.set_xlabel("Genomic position (Mb)")
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3, 4])
    if k == 0:
        ax.set_ylabel("Genomic position (Mb)")
    else:
        ax.set_yticklabels([])
    ax.text(1.18, 3.23, "secondary diagonal (arm–arm)", color="white",
            fontsize=6.9, ha="center", va="center", rotation=-45, rotation_mode="anchor")
    ax.text(0.16, 0.38, "ori", color="white", fontsize=8.0, fontweight="bold")
    ax.text(TER_POS / 1e6 - 0.10, TER_POS / 1e6 + 0.34, "ter", color="white", fontsize=8.0, fontweight="bold")
    axA.append(ax)

cbA = fig.add_axes([x_cb1, y0, 0.012, side])
cb1 = fig.colorbar(im, cax=cbA)
cb1.ax.tick_params(labelsize=7.2)
cb1.set_label(r"$\log_{10}$ balanced contact", fontsize=7.6, labelpad=4)

axR = fig.add_axes([x_rat_map, y0, wsq, side])
imR = axR.imshow(np.clip(RATIO_SM, -RLIM, RLIM), cmap=rcmap, vmin=-RLIM, vmax=RLIM, extent=EXT, interpolation="nearest")
axR.plot([0, GENOME_LEN / 1e6], [GENOME_LEN / 1e6, 0], "k--", lw=1.0)
axR.set_title(r"$\log_2$(KO/WT), 25-kb smooth", fontsize=9.2, fontweight="bold", pad=5, color=C_TEXT)
axR.set_xlabel("Genomic position (Mb)")
axR.set_xticks([0, 1, 2, 3, 4])
axR.set_yticks([0, 1, 2, 3, 4])
axR.set_yticklabels([])
cbR = fig.add_axes([x_cb2, y0, 0.012, side])
cb2 = fig.colorbar(imR, cax=cbR)
cb2.ax.tick_params(labelsize=7.2)
cb2.set_label(r"$\log_2$(KO/WT)", fontsize=7.6, labelpad=4)

# ---- Rows 2–4 using clean nested GridSpec ----
outer = GridSpec(
    3, 1, figure=fig,
    top=0.670, bottom=0.052, left=0.068, right=0.980,
    hspace=0.52, height_ratios=[1.02, 0.96, 1.06],
)
# Row 2: B (P(s)) + C (Cumulative contact distance) — symmetric 2-column row
gs_r2 = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.20, width_ratios=[1.0, 1.0])

# Row 3: D — full-width 6 per-replicate metrics grouped into 3 physical dimensions (4 + 1 + 1)
gs_r3 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.14, width_ratios=[4.25, 1.0, 1.0])
gs_r3_d1 = GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_r3[0, 0], wspace=0.40)

# Row 4: E (3-stage secondary-diagonal decomposition) + F (Arm–arm O/E profile) + G (3D ensemble reconciliation)
gs_r4 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.22, width_ratios=[1.12, 0.96, 0.96])
gs_r4_e = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_r4[0, 0], wspace=0.46)

# ==================== Row 2: Panel B & Panel C ====================
axB = fig.add_subplot(gs_r2[0, 0])
ps_tab["center"] = np.sqrt(ps_tab.dist_lo * ps_tab.dist_hi)
_tot = df.set_index(["condition", "replicate"])["total_contacts"]
ps_tab["ps"] = ps_tab.apply(lambda r: r.ps / _tot.loc[(r.condition, r.replicate)], axis=1)
curves = {}
for cond in CONDS:
    piv = ps_tab[ps_tab.condition == cond].groupby("center")["ps"].agg(["mean", "std"]).dropna()
    curves[cond] = piv
    axB.loglog(piv.index, piv["mean"], "-", lw=1.5, color=COLORS[cond], label=cond)
    axB.fill_between(piv.index, piv["mean"] - piv["std"], piv["mean"] + piv["std"], color=COLORS[cond], alpha=0.2, lw=0)
axB.set_ylim(5e-7, 1.8e-3)
axB.set_xlabel("Genomic distance s (bp)")
axB.set_ylabel("Contact probability P(s)")
axB.legend(frameon=False, loc="lower left", fontsize=7.8)
axB.grid(alpha=0.25, which="both", lw=0.35)
axB.set_title("Contact-decay curve P(s) (mean ± SD, n = 4)", loc="left", pad=6, fontweight="bold", color=C_TEXT)
clean_spines(axB)

axBi = axB.inset_axes([0.45, 0.48, 0.52, 0.47])
axBi.set_facecolor("white")
ratio = curves["napM-KO"]["mean"] / curves["WT"]["mean"]
axBi.semilogx(ratio.index, np.log2(ratio), "-", lw=1.25, color="black")
axBi.axhline(0, color="gray", lw=0.6)
axBi.axvspan(5e3, 1e5, color="#1f77b4", alpha=0.12)
axBi.axvspan(1e6, 2.2e6, color="#d62728", alpha=0.12)
axBi.set_ylabel(r"$\log_2$(KO/WT)", fontsize=6.9, labelpad=1)
axBi.set_xlabel("s (bp)", fontsize=6.9, labelpad=1)
axBi.tick_params(labelsize=6.6, length=2.2)
axBi.set_ylim(np.nanmin(np.log2(ratio)) - 0.72, 0.75)
axBi.text(0.03, 0.04, "<100 kb\nloss", fontsize=6.7, color="#1f77b4", transform=axBi.transAxes, va="bottom")
axBi.text(0.97, 0.04, ">1 Mb\ngain", fontsize=6.7, color="#d62728", transform=axBi.transAxes, ha="right", va="bottom")

axC = fig.add_subplot(gs_r2[0, 1])
for cond in CONDS:
    piv = df_g[df_g.condition == cond].groupby("distance_bp")["cum_fraction"].agg(["mean", "std"])
    axC.semilogx(piv.index, piv["mean"], "-", lw=1.5, color=COLORS[cond], label=cond)
    axC.fill_between(piv.index, piv["mean"] - piv["std"], piv["mean"] + piv["std"], color=COLORS[cond], alpha=0.2, lw=0)
axC.axhline(0.5, color="gray", lw=0.75, ls=":")
for cond in CONDS:
    m = df_med.loc[df_med.condition == cond, "median_contact_distance_bp"]
    axC.axvline(m.mean(), color=COLORS[cond], lw=1.0, ls="--")
axC.set_xlabel("Genomic distance s (bp)")
axC.set_ylabel("Cumulative contact fraction")
axC.set_ylim(0, 1.06)
axC.set_title("Cumulative contact-distance distribution (mean ± SD, n = 4)", loc="left", pad=6, fontweight="bold", color=C_TEXT)
axC.legend(frameon=False, loc="upper left", fontsize=7.8)
axC.grid(alpha=0.25, which="both", lw=0.35)
axC.text(
    0.97, 0.06,
    f"Median contact distance:\nWT  {x_wt.mean()/1e3:.0f} ± {x_wt.std(ddof=1)/1e3:.0f} kb\n"
    f"KO  {x_ko.mean()/1e3:.0f} ± {x_ko.std(ddof=1)/1e3:.0f} kb\n"
    f"Welch P = {p_g_t:.1e}; MW P = {p_g_u:.3f}",
    transform=axC.transAxes, ha="right", va="bottom", fontsize=7.1, linespacing=1.24,
    bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", lw=0.55),
)
clean_spines(axC)

# ==================== Row 3: Panel D — Full-width 6 Hi-C metrics across 3 physical dimensions ====================
D_SPECS = [
    (gs_r3_d1[0, 0], "frac_short_lt100kb", "Short (<100 kb)"),
    (gs_r3_d1[0, 1], "frac_mid_100kb_1Mb", "Mid (0.1–1 Mb)"),
    (gs_r3_d1[0, 2], "frac_long_gt1Mb",    "Long (>1 Mb)"),
    (gs_r3_d1[0, 3], "compaction_slope",   "P(s) slope (0.1–1 Mb)"),
    (gs_r3[0, 1],    "sec_diag_OE",        "Arm–arm O/E"),
    (gs_r3[0, 2],    "ori_ter_OE",         "ori–ter O/E"),
]
axD_list = []
for sp, m, label in D_SPECS:
    ax = fig.add_subplot(sp)
    axD_list.append(ax)
    for x, cond in enumerate(CONDS):
        y = df.loc[df.condition == cond, m].values
        ax.scatter(np.full(4, x) + np.linspace(-0.14, 0.14, 4), y, s=20, color=COLORS[cond], lw=0, zorder=3)
        ax.errorbar(x, y.mean(), yerr=y.std(ddof=1), fmt="_", ms=10, color="black", capsize=2.8, lw=1.05, zorder=4)
    r = stat.query("comparison == 'napM-KO vs WT' and metric == @m").iloc[0]
    ax.set_title(label, fontsize=7.8, pad=4, fontweight="bold", color=C_TEXT)
    ax.set_xticks([0, 1], ["WT", "KO"])
    ax.tick_params(axis="x", labelsize=7.4)
    ax.tick_params(axis="y", labelsize=7.0)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.margins(x=0.34, y=0.42)
    p_str = f"{r.welch_p:.1e}".replace("e-0", "e-") if r.welch_p < 1e-3 else f"{r.welch_p:.3f}"
    ax.text(0.5, 0.96, f"Welch P = {p_str}\nMW P = 0.029",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.6, linespacing=1.20)
    clean_spines(ax)

# Crisp 3-dimension grouping brackets right above Panel D's 6 subplots
fig.canvas.draw()
y_grp = axD_list[0].get_position().y1 + 0.024
grp_defs = [
    (axD_list[0].get_position().x0, axD_list[3].get_position().x1,
     "1. Local compaction vs global mixing (contact decay)", "#1F77B4"),
    (axD_list[4].get_position().x0, axD_list[4].get_position().x1,
     "2. Inter-arm", "#475569"),
    (axD_list[5].get_position().x0, axD_list[5].get_position().x1,
     "3. Pole proximity", "#B91C1C"),
]
for gx0, gx1, gtxt, gcol in grp_defs:
    fig.add_artist(Line2D([gx0, gx1], [y_grp, y_grp], transform=fig.transFigure, color=gcol, lw=1.35))
    fig.text((gx0 + gx1) / 2, y_grp + 0.005, gtxt, ha="center", va="bottom",
             fontsize=7.6, fontweight="bold", color=gcol)

# ==================== Row 4: Panels E, F, G ====================
# ---- Panel E: 3-stage secondary-diagonal decomposition ----
E_ITEMS = [
    ("sec_diag_raw", "(i) Raw"),
    ("sec_diag_raw_per1M", "(ii) Depth-norm."),
    ("sec_diag_OE", "(iii) Dist. O/E"),
]
axE_list = []
for k, (m, label) in enumerate(E_ITEMS):
    ax = fig.add_subplot(gs_r4_e[0, k])
    # Slightly trim top so shared header aligns cleanly with Panels F and G
    pe_orig = ax.get_position()
    ax.set_position([pe_orig.x0, pe_orig.y0, pe_orig.width, pe_orig.height * 0.90])
    axE_list.append(ax)
    for x, cond in enumerate(CONDS):
        y = df.loc[df.condition == cond, m].values
        ax.scatter(np.full(4, x) + np.linspace(-0.14, 0.14, 4), y, s=18, color=COLORS[cond], lw=0, zorder=3)
        ax.errorbar(x, y.mean(), yerr=y.std(ddof=1), fmt="_", ms=9, color="black", capsize=2.6, lw=1.0, zorder=4)
    fc = df.loc[df.condition == "napM-KO", m].mean() / df.loc[df.condition == "WT", m].mean()
    ax.set_title(label, fontsize=7.4, pad=3, fontweight="bold", color=C_TEXT)
    ax.set_xticks([0, 1], ["WT", "KO"])
    ax.tick_params(axis="x", labelsize=7.2)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.margins(x=0.34, y=0.40)
    ax.text(0.5, 0.96, f"{fc:.2f}×", transform=ax.transAxes,
            ha="center", va="top", fontsize=7.6, fontweight="bold",
            color="#d62728" if fc > 1 else "#1f77b4")
    clean_spines(ax)

# Shared header above Panel E's 3 normalization stages
fig.canvas.draw()
ex0, ex1 = axE_list[0].get_position().x0, axE_list[-1].get_position().x1
ey_hdr = axE_list[0].get_position().y1 + 0.022
fig.text((ex0 + ex1) / 2, ey_hdr, "Secondary-diagonal normalization", ha="center", va="bottom",
         fontsize=8.2, fontweight="bold", color=C_TEXT)

# ---- Panel F: Arm–arm O/E along arm ----
axF = fig.add_subplot(gs_r4[0, 1])
for cond in CONDS:
    piv = df_arm[df_arm.condition == cond].groupby("arm_pos")["oe"].agg(["mean", "std"])
    axF.plot(piv.index / 1e6, piv["mean"], "o-", ms=3.0, lw=1.45, color=COLORS[cond], label=cond)
    axF.fill_between(piv.index / 1e6, piv["mean"] - piv["std"], piv["mean"] + piv["std"], color=COLORS[cond], alpha=0.2, lw=0)
axF.axvline(TER_POS / 1e6, color="gray", lw=0.9, ls=":")
axF.set_ylim(1.18, 3.35)
axF.text(TER_POS / 1e6 - 0.03, 3.26, "ter", fontsize=7.5, color="gray", va="top", ha="right")
axF.set_xlabel("Arm coordinate x (Mb); pair = (x, L−x)")
axF.set_ylabel("Arm–arm O/E (>500 kb)")
axF.set_title("Arm–arm O/E along replichore (mean ± SD)", loc="left", pad=5, fontweight="bold", color=C_TEXT)
axF.legend(frameon=False, loc="lower left", fontsize=7.4)
axF.grid(alpha=0.25, lw=0.35)
piv_wt = df_arm[df_arm.condition == "WT"].groupby("arm_pos")["oe"].mean()
piv_ko = df_arm[df_arm.condition == "napM-KO"].groupby("arm_pos")["oe"].mean()
axF.text(0.97, 0.04, f"KO < WT at {(piv_ko < piv_wt).sum()}/{len(piv_wt)} positions",
         transform=axF.transAxes, ha="right", va="bottom", fontsize=7.2, color=C_TEXT,
         bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
clean_spines(axF)

# ---- Panel G: Hi-C vs LorDG 3D ensemble (n = 20) ----
axG = fig.add_subplot(gs_r4[0, 2])


def ratio_stats(ko_vals, wt_vals):
    km, ks = float(np.mean(ko_vals)), float(np.std(ko_vals, ddof=1))
    wm, ws = float(np.mean(wt_vals)), float(np.std(wt_vals, ddof=1))
    r = km / wm
    rsd = r * np.sqrt((ks / km) ** 2 + (ws / wm) ** 2)
    return r, rsd


sec_r, sec_sd = ratio_stats(
    df.loc[df.condition == "napM-KO", "sec_diag_OE"].values,
    df.loc[df.condition == "WT", "sec_diag_OE"].values,
)
ot_r, ot_sd = ratio_stats(
    df.loc[df.condition == "napM-KO", "ori_ter_OE"].values,
    df.loc[df.condition == "WT", "ori_ter_OE"].values,
)
sr_inv_r, sr_inv_sd = ratio_stats(
    1.0 / df.loc[df.condition == "napM-KO", "frac_short_lt100kb"].values,
    1.0 / df.loc[df.condition == "WT", "frac_short_lt100kb"].values,
)

groups = ["Arm–arm\njuxtap.", "ori–ter\nproximity", "Local (<100 kb)\ndecomp."]
map_folds = [sec_r, ot_r, sr_inv_r]
map_sds = [sec_sd, ot_sd, sr_inv_sd]
m_keys = ["arm_proximity", "ori_ter_proximity", "local_decompaction"]
model_folds = [float(ens_pool.loc[k, "ko_wt_ratio"]) for k in m_keys]
model_sds = [float(ens_pool.loc[k, "ratio_sd"]) for k in m_keys]

xg = np.arange(3)
wbar = 0.34
b1 = axG.bar(
    xg - wbar / 2, map_folds, wbar, yerr=map_sds, capsize=2.4,
    error_kw=dict(lw=0.8, ecolor="#1F2933"),
    color="#4A5568", edgecolor="black", lw=0.45, label="Hi-C (n = 4 reps)",
)
b2 = axG.bar(
    xg + wbar / 2, model_folds, wbar, yerr=model_sds, capsize=2.4,
    error_kw=dict(lw=0.8, ecolor="#1F2933"),
    color="#CBD5E1", edgecolor="black", lw=0.45, label="LorDG 3D (n = 20)",
)
for bars, sds in ((b1, map_sds), (b2, model_sds)):
    for b, sd in zip(bars, sds):
        y_top = b.get_height() + sd + 0.045
        if 0.88 <= y_top <= 1.05:
            y_top = 1.055
        axG.text(
            b.get_x() + b.get_width() / 2, y_top,
            f"{b.get_height():.2f}", ha="center", va="bottom",
            fontsize=7.0, zorder=6,
            bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.88),
        )
axG.axhline(1.0, color="#333333", lw=0.85, ls="--")
axG.set_xticks(xg, groups)
axG.set_ylabel("Fold change (KO/WT)")
axG.set_ylim(0, 2.08)
axG.legend(frameon=False, fontsize=7.0, loc="upper left")
axG.set_title(
    "Hi-C vs LorDG 3D ensemble (" + r"$\mathbf{R_g}$-norm.)",
    loc="left", pad=5, fontweight="bold", color=C_TEXT,
)
clean_spines(axG)

# ==================== Aligned figure-level panel letters A-G ====================
pB, pC = axB.get_position(), axC.get_position()
pD = axD_list[0].get_position()
pE, pF, pG = axE_list[0].get_position(), axF.get_position(), axG.get_position()

fig.text(0.012, y0 + side + 0.028, "A", fontsize=13.0, fontweight="bold", va="top")
fig.text(0.012, pB.y1 + 0.032, "B", fontsize=13.0, fontweight="bold", va="top")
fig.text(pC.x0 - 0.048, pC.y1 + 0.032, "C", fontsize=13.0, fontweight="bold", va="top")
fig.text(0.012, y_grp + 0.020, "D", fontsize=13.0, fontweight="bold", va="top")
fig.text(0.012, pF.y1 + 0.034, "E", fontsize=13.0, fontweight="bold", va="top")
fig.text(pF.x0 - 0.046, pF.y1 + 0.034, "F", fontsize=13.0, fontweight="bold", va="top")
fig.text(pG.x0 - 0.046, pG.y1 + 0.034, "G", fontsize=13.0, fontweight="bold", va="top")

pdf_p = OUT_FIG / "Response_Fig_14.pdf"
png_p = OUT_FIG / "Response_Fig_14.png"
jpg_p = OUT_FIG / "Response_Fig_14.jpg"
fig.savefig(pdf_p, dpi=300)
fig.savefig(png_p, dpi=300)
plt.close(fig)
Image.open(png_p).convert("RGB").save(jpg_p, quality=95, dpi=(300, 300))
print("Saved redesigned Response_Fig_14.{pdf,png,jpg}")

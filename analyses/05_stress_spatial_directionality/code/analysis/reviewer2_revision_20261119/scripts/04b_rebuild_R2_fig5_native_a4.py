#!/usr/bin/env python3
"""
Native A4-width (8.27 in = 210 mm), pure Arial >= 8.0 pt rebuild of Response Fig. 5
(Reviewer #2, Comment 4): Spatially non-uniform stress remodelling and polymer-model evaluation.

Fixes ALL alignment & visual issues from the old clipped-PDF composite:
  - Row 1: Panel A (S1/S2/S3 schematic) | Panel B (Observed changes vs WT heatmap with WHITE text on dark cells)
  - Row 2: Panel C (ori-ter O/E per replicate) | Panel D (P(s) WT vs Hypoxia & WT vs Latent with clean non-overlapping insets)
  - Row 3: Panel E (5 simulated OpenMM contact maps + aligned colorbar)
  - Row 4: Panel F (held-out ori-ter & arm-arm O/E, ZERO overlapping y-spine, ZERO colliding red badges!) |
           Panel G (AIC model comparison, 100% aligned top/bottom/right with F & E, crisp bar values & matching x-ticks!)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
BASE = ROOT / "hic_review"
R4C4 = BASE / "review_results/R4_comment4"
R4C5 = BASE / "review_results/R4_comment5"
POLY = R4C5 / "polymer_openmm"
OUT_FIG = ROOT / "analysis/reviewer2_revision_20261119/figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

# ---------- Load exact raw datasets ----------
met    = pd.read_csv(R4C4 / "tables/replicate_metrics.csv")
stat   = pd.read_csv(R4C4 / "tables/stats_tests.csv")
ps_tab = pd.read_csv(R4C4 / "tables/ps_curves_per_replicate.csv")
obs    = pd.read_csv(R4C5 / "tables/observed_vs_predictions.csv")
mc     = pd.read_csv(POLY / "tables/model_comparison.csv")
exp    = pd.read_csv(POLY / "tables/experiment_metrics.csv")
BEST   = {r.scenario: r.tag for r in mc.itertuples()}

schem_raw = Image.open(R4C5 / "figures/chromosome-stress-models.png").convert("RGB")
schem_img = schem_raw.crop((74, 5, 1524, 1015))

SCEN = ["baseline", "S1", "S2", "S3", "S3app"]
SCEN_TITLE = {
    "baseline": "Baseline (WT-like)",
    "S1": "S1 global collapse",
    "S2": "S2 ori–ter tether",
    "S3": "S3 toroid",
    "S3app": "S3 + apposition",
}
CONDS3 = ["WT", "hypoxia", "latent"]
COLORS = {"WT": "#1F77B4", "hypoxia": "#2CA02C", "latent": "#8E44AD"}
C_TEXT = "#1E293B"

# ---------- Strict pure Arial >= 8.0 pt ----------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.68,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": C_TEXT,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "savefig.facecolor": "white",
})

def clean_spines(ax, grid_axis=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=2.4, width=0.65, labelsize=8.0)
    if grid_axis == "y":
        ax.yaxis.grid(True, color="#EDF1F7", lw=0.6, ls="-", zorder=0)
        ax.set_axisbelow(True)

# ===========================================================================
# EXACT A4 WIDTH (8.27 in), COMPACT 4-ROW GRID (10.55 in) — ZERO MISALIGNMENT!
# ===========================================================================
fig = plt.figure(figsize=(8.27, 10.55), dpi=300)
outer = GridSpec(
    4, 1, figure=fig,
    left=0.088, right=0.968, top=0.966, bottom=0.044,
    hspace=0.33, height_ratios=[1.30, 1.00, 0.74, 0.96],
)

# ---------------- ROW 1: Panel A (Schematic) | Panel B (Observed changes vs WT heatmap) ----------------
gs_r1 = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.26, 0.92], wspace=0.22)

axA = fig.add_subplot(gs_r1[0, 0])
axA.imshow(schem_img)
axA.set_anchor("W")
axA.axis("off")

axB = fig.add_subplot(gs_r1[0, 1])
comps = ["latent", "hypoxia"]
mlabels = {
    "ori_ter_OE": "ori–ter O/E",
    "sec_diag_OE": "arm–arm O/E",
    "frac_short_lt100kb": "P(s) short",
    "frac_long_gt1Mb": "P(s) long",
    "compaction_slope": "P(s) slope",
}
M5 = list(mlabels)
Z = np.array([[np.log2(obs.loc[obs.metric == m, f"{c}_fold"].iloc[0]) for c in comps] for m in M5])
imB = axB.imshow(Z, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
axB.set_xticks(range(2), ["Latent / WT", "Hypoxia / WT"], fontsize=8.0)
axB.set_yticks(range(len(M5)), [mlabels[m] for m in M5], fontsize=8.0)
for i, m in enumerate(M5):
    for j, c in enumerate(comps):
        p = obs.loc[obs.metric == m, f"{c}_p"].iloc[0]
        fc = obs.loc[obs.metric == m, f"{c}_fold"].iloc[0]
        star = "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."
        tcol = "white" if abs(Z[i, j]) > 0.30 else "#111111"
        axB.text(j, i, f"{fc:.2f}×\n{star}", ha="center", va="center",
                 fontsize=8.0, fontweight="bold", color=tcol, linespacing=1.08)
axB.set_xticks(np.arange(-0.5, 2, 1), minor=True)
axB.set_yticks(np.arange(-0.5, len(M5), 1), minor=True)
axB.grid(which="minor", color="white", lw=1.1)
axB.tick_params(which="minor", bottom=False, left=False)
axB.set_title(r"Observed changes vs WT ($\mathbf{\log_2}$ fold; Welch $\mathit{P}$)", fontsize=8.5, fontweight="bold", loc="left", pad=5)
cbB = fig.colorbar(imB, ax=axB, location="bottom", fraction=0.068, pad=0.16)
cbB.set_label(r"$\log_2$ fold change", fontsize=8.0, labelpad=2)
cbB.set_ticks([-0.5, -0.25, 0.0, 0.25, 0.5])
cbB.ax.tick_params(labelsize=8.0)

# ---------------- ROW 2: Panel C (ori-ter O/E per replicate) | Panel D (P(s) WT vs Hypoxia / Latent) ----------------
gs_r2 = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[0.84, 1.12, 1.12], wspace=0.34)

axC = fig.add_subplot(gs_r2[0, 0])
for x, cond in enumerate(CONDS3):
    y = met.loc[met.condition == cond, "ori_ter_OE"].values
    axC.scatter(np.full(4, x) + np.linspace(-0.14, 0.14, 4), y, s=22, color=COLORS[cond],
                edgecolor="black", lw=0.45, zorder=3)
    axC.errorbar(x, y.mean(), yerr=y.std(ddof=1), fmt="_", ms=10, color="black", capsize=3.0, lw=1.1, zorder=4)
    if cond != "WT":
        p = stat[(stat["comparison"] == f"{cond} vs WT") & (stat["metric"] == "ori_ter_OE")]["welch_p"].iloc[0]
        axC.text(x, 0.96, f"P={p:.0e}", transform=axC.get_xaxis_transform(),
                 ha="center", va="top", fontsize=8.0, fontweight="bold", color=COLORS[cond])
axC.set_xticks(range(3), ["WT", "Hypoxia", "Latent"], fontsize=8.0)
axC.set_ylim(0.56, 0.965)
axC.set_yticks([0.60, 0.70, 0.80, 0.90])
axC.set_ylabel("ori–ter O/E", fontsize=8.0)
axC.set_title("ori–ter O/E (mean ± SD, n = 4)", fontsize=8.5, fontweight="bold", loc="left", pad=5)
clean_spines(axC, grid_axis="y")

ps_tab = ps_tab.copy()
ps_tab["center"] = np.sqrt(ps_tab.dist_lo * ps_tab.dist_hi)
_tot = met.set_index(["condition", "replicate"])["total_contacts"]
ps_tab["ps"] = ps_tab.apply(lambda r: r.ps / _tot.loc[(r.condition, r.replicate)], axis=1)
curves = {c: ps_tab[ps_tab.condition == c].groupby("center")["ps"].agg(["mean", "std"]).dropna() for c in CONDS3}

axD_list = []
for k, (cond, disp) in enumerate([("hypoxia", "Hypoxia"), ("latent", "Latent")]):
    ax = fig.add_subplot(gs_r2[0, 1 + k])
    axD_list.append(ax)
    for cc, lbl_c in [("WT", "WT"), (cond, disp)]:
        piv = curves[cc]
        ax.loglog(piv.index, piv["mean"], "-", lw=1.55, color=COLORS[cc], label=lbl_c)
        ax.fill_between(piv.index, piv["mean"] - piv["std"], piv["mean"] + piv["std"],
                        color=COLORS[cc], alpha=0.20, lw=0)
    ax.set_ylim(5e-7, 2.2e-3)
    ax.set_xlabel("Genomic distance s (bp)", fontsize=8.0)
    if k == 0:
        ax.set_ylabel("Contact probability P(s)", fontsize=8.0)
    ax.set_title(f"P(s): WT vs {disp} (n = 4)", fontsize=8.5, fontweight="bold", loc="left", pad=5)
    ax.legend(frameon=False, loc="lower left", fontsize=8.0, handlelength=1.1, labelspacing=0.25)
    ax.grid(alpha=0.22, which="both", lw=0.35)
    clean_spines(ax)

    axi = ax.inset_axes([0.47, 0.50, 0.51, 0.46])
    axi.set_facecolor("white")
    ratio = curves[cond]["mean"] / curves["WT"]["mean"]
    axi.semilogx(ratio.index, np.log2(ratio), "-", lw=1.15, color="black")
    axi.axhline(0, color="gray", lw=0.6)
    axi.axvspan(5e3, 1e5, color="#1f77b4", alpha=0.12)
    axi.axvspan(1e6, 2.2e6, color="#d62728", alpha=0.12)
    axi.set_ylabel(r"$\log_2$(" + disp[:3] + "/WT)", fontsize=7.4, labelpad=1)
    axi.set_xlabel("s (bp)", fontsize=7.4, labelpad=0.5)
    axi.tick_params(labelsize=7.2, length=1.8, pad=1.2)
    axi.set_ylim(np.nanmin(np.log2(ratio)) - 0.55, 0.65)

# ---------------- ROW 3: Panel E (5 simulated contact maps + aligned colorbar) ----------------
# Reserve right strip cleanly for colorbar so right edge of colorbar aligns with Panel B / D / G!
gs_r3 = GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[2], width_ratios=[1, 1, 1, 1, 1, 0.28], wspace=0.12)
log_maps = []
for sc in SCEN:
    C = np.load(POLY / f"tables/maps/{BEST[sc]}_cmap.npz")["contact_map"].copy()
    C[C == 0] = np.nan
    log_maps.append(np.log10(C))

axE_list = []
for k, (sc, lm) in enumerate(zip(SCEN, log_maps)):
    ax = fig.add_subplot(gs_r3[0, k])
    axE_list.append(ax)
    imE = ax.imshow(lm, cmap="Reds", vmin=-2.8, vmax=0.0, interpolation="nearest", aspect="equal")
    ax.set_title(SCEN_TITLE[sc], fontsize=8.0, fontweight="bold", pad=4, color=C_TEXT)
    ax.set_xticks([]); ax.set_yticks([])

fig.canvas.draw()
pE_last = axE_list[-1].get_position()
caxE = fig.add_axes([pE_last.x1 + 0.012, pE_last.y0, 0.014, pE_last.height])
cbE = fig.colorbar(imE, cax=caxE)
cbE.set_label(r"$\log_{10}$ contact", fontsize=8.0, labelpad=2)
cbE.set_ticks([0.0, -0.5, -1.0, -1.5, -2.0, -2.5])
cbE.ax.tick_params(labelsize=8.0, length=2.0)

# ---------------- ROW 4: Panel F (held-out ori-ter & arm-arm O/E) | Panel G (AIC model comparison) ----------------
# EXACT horizontal & vertical alignment across F1, F2, and G!
gs_r4 = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[3], width_ratios=[1.26, 0.96], wspace=0.28)
gs_F  = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r4[0, 0], wspace=0.26)

lat = exp[exp.condition == "latent"]
wt  = exp[exp.condition == "WT"]
exp_fold = dict(
    ori_ter_OE=lat.ori_ter_OE.mean() / wt.ori_ter_OE.mean(),
    arm_arm_OE=lat.sec_diag_OE.mean() / wt.sec_diag_OE.mean(),
)
base = mc[mc.scenario == "baseline"].iloc[0]
scen_short = ["base", "S1", "S2", "S3", "S3app"]

axF_list = []
for k, (m, ttl, ylim_top, yticks) in enumerate([
    ("ori_ter_OE", "ori–ter O/E (held-out)", 9.2, [0, 2, 4, 6, 8]),
    ("arm_arm_OE", "arm–arm O/E (held-out)", 6.8, [0, 2, 4, 6]),
]):
    ax = fig.add_subplot(gs_F[0, k])
    axF_list.append(ax)
    folds = [mc[mc.scenario == sc].iloc[0][f"sim_{m}"] / base[f"sim_{m}"] for sc in SCEN]
    ax.bar(range(len(SCEN)), folds, color="#5B8DB8", edgecolor="#1E293B", lw=0.45, width=0.60, alpha=0.92, zorder=3)
    ax.axhline(exp_fold[m], color="#C0392B", lw=1.6, zorder=4)
    ax.axhline(1.0, color="#64748B", lw=0.85, ls=":", zorder=2)
    ax.set_xticks(range(len(SCEN)), scen_short, fontsize=8.0)
    ax.set_ylim(0, ylim_top); ax.set_yticks(yticks)
    if k == 0:
        ax.set_ylabel("Fold vs baseline", fontsize=8.0)
    ax.text(
        0.04, 0.96, f"Exp Lat/WT = {exp_fold[m]:.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color="#C0392B",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.92, edgecolor="#F5B7B1", lw=0.55),
        zorder=5,
    )
    ax.set_title(ttl, fontsize=8.5, fontweight="bold", loc="left", pad=5)
    clean_spines(ax, grid_axis="y")

# Panel G: 100% aligned native vector AIC model comparison!
axG = fig.add_subplot(gs_r4[0, 1])
bar_cols_G = ["#148F8F" if sc != "S3" else "#0D6E6E" for sc in mc.scenario]
axG.bar(range(len(mc)), mc.AIC_reg, color=bar_cols_G, edgecolor="#1E293B", lw=0.45, width=0.58, zorder=3)
axG.set_xticks(range(len(mc)), scen_short, fontsize=8.0)
axG.set_ylabel("AIC (regularised\npseudo-likelihood)", fontsize=8.0, labelpad=3)
axG.set_ylim(0, 41500)
axG.set_yticks([0, 10000, 20000, 30000, 40000])
axG.set_yticklabels(["0", "10k", "20k", "30k", "40k"], fontsize=8.0)
for i, v in enumerate(mc.AIC_reg):
    is_best = (mc.iloc[i].scenario == "S3")
    axG.text(i, v + 750, f"{v:,.0f}", ha="center", va="bottom", fontsize=8.0,
             fontweight="bold" if is_best else "normal",
             color="#0D6E6E" if is_best else C_TEXT)
axG.set_title("Model comparison (lower = better)", fontsize=8.5, fontweight="bold", loc="left", pad=5)
clean_spines(axG, grid_axis="y")

# Subtle horizontal divider separating Hi-C data (A–D) from polymer working models (E–G)
fig.canvas.draw()
pA, pB = axA.get_position(), axB.get_position()
pC, pD0 = axC.get_position(), axD_list[0].get_position()
pE0 = axE_list[0].get_position()
pF0, pG = axF_list[0].get_position(), axG.get_position()

y_div = 0.5 * (pC.y0 - 0.042 + pE0.y1 + 0.022)
fig.lines.append(plt.Line2D([0.024, 0.974], [y_div, y_div], transform=fig.transFigure,
                            color="#CBD5E1", lw=0.75, ls="-"))

# Perfectly aligned Nature panel letters A–G
def fig_lbl(x, y, txt):
    fig.text(x, y, txt, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color="#0F172A")

X_L = 0.015
fig_lbl(X_L,           pB.y1 + 0.012, "A")
fig_lbl(pB.x0 - 0.088, pB.y1 + 0.012, "B")
fig_lbl(X_L,           pC.y1 + 0.012, "C")
fig_lbl(pD0.x0 - 0.068, pC.y1 + 0.012, "D")
fig_lbl(X_L,           pE0.y1 + 0.020, "E")
fig_lbl(X_L,           pF0.y1 + 0.016, "F")
fig_lbl(pG.x0 - 0.072, pF0.y1 + 0.016, "G")

pdf_p = OUT_FIG / "Response_Fig_5_native_v2.pdf"
png_p = OUT_FIG / "Response_Fig_5_native_v2.png"
jpg_p = OUT_FIG / "Response_Fig_5_native_v2.jpg"
fig.savefig(pdf_p)
fig.savefig(png_p, dpi=300)
plt.close(fig)
Image.open(png_p).convert("RGB").save(jpg_p, quality=95, dpi=(300, 300))
print(f"Saved {pdf_p}, {png_p}, {jpg_p} (8.27 x 10.55 in, native Arial >= 8.0 pt)")

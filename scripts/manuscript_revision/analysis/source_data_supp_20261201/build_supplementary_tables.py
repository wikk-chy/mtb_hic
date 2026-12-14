#!/usr/bin/env python3
"""
Build Supplementary_Tables.xlsx (Plan A — Supplementary Tables 1–6) and
Supplementary_Information.tex/.pdf for NSMB-A53134.

Tabs (all flat, single-header, filterable, zero stacked schemas):
  - Overview                     : Complete guide & table descriptions
  - Table_S1a_HiC_19_Replicates  : All 19 Hi-C replicates (WT 4, KO 4, WT-Hyp 4, WT-Lat 4, KO-Hyp 3)
  - Table_S1b_HiC_Stats_Tests    : Between-condition Welch t-test & exact Mann-Whitney U statistics
  - Table_S2a_Loops_41           : 41 validated Chromosight loops + WT/KO O/E + shared proteins
  - Table_S2b_CID_Boundaries_18  : 18 validated CID boundaries + DI jump + replicate confirmation
  - Table_S3a_DEGs_All_Contrasts : All 4 RNA-seq DEG contrasts (KO/WT, Hyp/WT, Lat/WT, KO-Hyp/WT-Hyp)
  - Table_S3b_NapM_KO_GO_KEGG    : Separate Up/Down GO & KEGG enrichment for napM-KO DEGs (BH q<0.05 marked)
  - Table_S4_NapM_ChIP_Peaks_634 : All 634 curated NapM ChIP-seq peaks + gene/bin annotations
  - Table_S5a_DBP_229_Multilayer : All 229 DNA-binding proteins across Loop/Operon/PPI layers
  - Table_S5b_Loop_Proteins_49   : Bipartite degree ranking of all 49 shared loop-anchor proteins
  - Table_S6_COHs_WT_Hyp_Lat     : Reconstructed COH operon pairs in WT (61), Hypoxia (50), Latent (36)
"""
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
import pandas as pd
from scipy import stats

ROOT = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
BASE = ROOT / "hic_review"
SD = ROOT / "NSMB_A53134_Submission_Package/05_Source_Data"
PROJ = ROOT / "Establishment_and_remodeling_of_the_Mycobacterium_tuberculosis"
PKG_SUPP = ROOT / "NSMB_A53134_Submission_Package/06_Supplementary_Information"

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Arial", size=12, bold=True, color="1F4E78")
SUB_FONT = Font(name="Arial", size=10, italic=True, color="333333")
BODY_FONT = Font(name="Arial", size=10)


def compute_ko_hypoxia_replicates():
    """Run exact 01_replicate_metrics.py computation for ko-hypoxia_1..3."""
    GENOME_LEN, TER_POS, BIN, N_BINS = 4_411_532, 2_030_000, 5_000, 883
    starts = np.arange(N_BINS) * BIN
    ends = np.minimum(starts + BIN, GENOME_LEN)
    mids = (starts + ends) / 2.0
    D = np.abs(mids[:, None] - mids[None, :])
    D = np.minimum(D, GENOME_LEN - D)
    IU = np.triu_indices(N_BINS, k=1)
    D_UT = D[IU]
    DBIN_UT = np.clip((D_UT // BIN).astype(int), 0, 440)
    mirror_i = (GENOME_LEN - mids[IU[0]]) % GENOME_LEN
    off = np.abs(mids[IU[1]] - mirror_i)
    off = np.minimum(off, GENOME_LEN - off)
    SEC_MASK = (off <= 10_000) & (D_UT > 500_000)
    d_ori_i = np.minimum(mids[IU[0]], GENOME_LEN - mids[IU[0]])
    d_ori_j = np.minimum(mids[IU[1]], GENOME_LEN - mids[IU[1]])
    in_ori_i, in_ori_j = d_ori_i <= 50_000, d_ori_j <= 50_000
    in_ter_i = np.abs(mids[IU[0]] - TER_POS) <= 50_000
    in_ter_j = np.abs(mids[IU[1]] - TER_POS) <= 50_000
    TER_MASK = (in_ori_i & in_ter_j) | (in_ter_i & in_ori_j)
    TER_DBIN = int(TER_POS // BIN)
    RANGE_IDX = np.digitize(D_UT, [100_000, 1_000_000])
    SLOPE_BINS = np.arange(20, 200)
    SLOPE_X = np.log10((SLOPE_BINS + 0.5) * BIN)

    data_dir = BASE / "review_data/rep_icedmatrix"
    out_rows = []
    for rep in [1, 2, 3]:
        a = np.loadtxt(data_dir / f"ko-hypoxia_{rep}_5000_iced.matrix")
        i, j, val = a[:, 0].astype(int) - 1, a[:, 1].astype(int) - 1, a[:, 2]
        M = np.zeros((N_BINS, N_BINS))
        M[i, j] = val
        M[j, i] = val
        bad = M.sum(axis=0) == 0
        M[bad, :] = np.nan
        M[:, bad] = np.nan

        v = M[IU]
        ok = np.isfinite(v)
        v_ok, dbin, ridx = v[ok], DBIN_UT[ok], RANGE_IDX[ok]
        sec, ter = SEC_MASK[ok], TER_MASK[ok]
        tot = float(v_ok.sum())
        fr = np.bincount(ridx, weights=v_ok, minlength=3) / tot
        ps_sum = np.bincount(dbin, weights=v_ok, minlength=441)
        ps_cnt = np.bincount(dbin, minlength=441)
        with np.errstate(invalid="ignore", divide="ignore"):
            ps = ps_sum / ps_cnt
        oe = v_ok[sec] / ps[dbin[sec]]
        ok2 = np.isfinite(oe) & (ps[dbin[sec]] > 0)
        sec_oe = float(oe[ok2].mean())
        ori_ter_oe = float(v_ok[ter].mean() / ps[TER_DBIN])
        y = ps[SLOPE_BINS]
        ok3 = np.isfinite(y) & (y > 0)
        slope = float(np.polyfit(SLOPE_X[ok3], np.log10(y[ok3]), 1)[0])
        sec_raw = float(v_ok[sec].mean())

        # Weighted median contact distance
        order = np.argsort(D_UT[ok])
        csum = np.cumsum(v_ok[order]) / tot
        med_d = float(D_UT[ok][order][np.searchsorted(csum, 0.5)])

        out_rows.append(dict(
            condition="napM-KO-hypoxia",
            replicate=rep,
            n_bad_bins=int(bad.sum()),
            bad_bin_pct=round(int(bad.sum()) / N_BINS * 100.0, 2),
            total_contacts=tot,
            frac_short_lt100kb=float(fr[0]),
            frac_mid_100kb_1Mb=float(fr[1]),
            frac_long_gt1Mb=float(fr[2]),
            sec_diag_OE=sec_oe,
            ori_ter_OE=ori_ter_oe,
            compaction_slope=slope,
            sec_diag_raw=sec_raw,
            sec_diag_raw_per1M=sec_raw / tot * 1e6,
            median_contact_distance_bp=med_d,
        ))
    return pd.DataFrame(out_rows)


def add_df_sheet(wb, title, df, sci_cols=()):
    ws = wb.create_sheet(title=title)
    ws.append(list(df.columns))
    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="left", vertical="center")
    for row in df.itertuples(index=False, name=None):
        ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
    ws.freeze_panes = "A2"
    col_map = {c: i + 1 for i, c in enumerate(df.columns)}
    for col_name in sci_cols:
        if col_name in col_map:
            ci = col_map[col_name]
            for r in range(2, ws.max_row + 1):
                c = ws.cell(r, ci)
                if isinstance(c.value, (int, float)) and 0 < abs(c.value) < 1e-3:
                    c.number_format = "0.00E+00"
    # Auto column widths (capped nicely)
    for ci, col_name in enumerate(df.columns, 1):
        max_len = len(str(col_name))
        for r in range(2, min(ws.max_row + 1, 80)):
            val = ws.cell(r, ci).value
            if val is not None:
                max_len = max(max_len, min(len(str(val)), 42))
        ws.column_dimensions[get_column_letter(ci)].width = min(max(max_len + 3, 10), 46)
    return ws


def main():
    # --- Table S1a: All 19 Hi-C biological replicates ---
    rep16 = pd.read_csv(BASE / "review_results/R4_comment4/tables/replicate_metrics.csv")
    med_d = pd.read_csv(BASE / "review_results/R4_comment4/tables/median_contact_distance.csv")
    rep16 = rep16.merge(med_d, on=["condition", "replicate"], how="left")
    rep16["bad_bin_pct"] = (rep16["n_bad_bins"] / 883.0 * 100.0).round(2)
    rep16["condition"] = rep16["condition"].replace({"hypoxia": "WT-hypoxia", "latent": "WT-latent"})
    cols_s1 = [
        "condition", "replicate", "n_bad_bins", "bad_bin_pct", "total_contacts",
        "frac_short_lt100kb", "frac_mid_100kb_1Mb", "frac_long_gt1Mb",
        "sec_diag_OE", "ori_ter_OE", "compaction_slope",
        "sec_diag_raw", "sec_diag_raw_per1M", "median_contact_distance_bp",
    ]
    rep_kohyp = compute_ko_hypoxia_replicates()[cols_s1]
    t_s1a = pd.concat([rep16[cols_s1], rep_kohyp], ignore_index=True)

    # --- Table S1b: Between-condition replicate statistical tests (all 5 contrasts x 7 metrics = 35 rows) ---
    all_tests = []
    for cond_a, cond_b in [
        ("napM-KO", "WT"),
        ("WT-hypoxia", "WT"),
        ("WT-latent", "WT"),
        ("napM-KO-hypoxia", "napM-KO"),
        ("napM-KO-hypoxia", "WT-hypoxia"),
    ]:
        da = t_s1a[t_s1a.condition == cond_a]
        db = t_s1a[t_s1a.condition == cond_b]
        for met in [
            "frac_short_lt100kb", "frac_mid_100kb_1Mb", "frac_long_gt1Mb",
            "sec_diag_OE", "ori_ter_OE", "compaction_slope", "median_contact_distance_bp",
        ]:
            xa, xb = da[met].values, db[met].values
            wt_stat, wt_p = stats.ttest_ind(xa, xb, equal_var=False)
            mw_u, mw_p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            all_tests.append(dict(
                comparison=f"{cond_a} vs {cond_b}", metric=met,
                mean_cond=float(xa.mean()), sd_cond=float(xa.std(ddof=1)),
                mean_ref=float(xb.mean()), sd_ref=float(xb.std(ddof=1)),
                diff=float(xa.mean() - xb.mean()),
                welch_t=float(wt_stat), welch_p=float(wt_p),
                mw_U=float(mw_u), mw_p=float(mw_p),
            ))
    t_s1b = pd.DataFrame(all_tests)

    # --- Table S2a & S2b: 41 Loops & 18 CID boundaries ---
    loops_41 = pd.read_excel(SD / "Source_Data_Fig_1.xlsx", sheet_name="Fig1d_Loops_41")
    loop_prot = pd.read_excel(SD / "Source_Data_Fig_2.xlsx", sheet_name="Fig2ab_Loop_Edges_41")
    t_s2a = loops_41.merge(
        loop_prot[["source_bin_0based", "target_bin_0based", "shared_anchor_protein_count", "shared_anchor_proteins"]],
        left_on=["bin1", "bin2"], right_on=["source_bin_0based", "target_bin_0based"], how="left",
    ).drop(columns=["source_bin_0based", "target_bin_0based"])
    t_s2b = pd.read_excel(SD / "Source_Data_Fig_1.xlsx", sheet_name="Fig1d_CID_Boundaries_18")

    # --- Table S3a & S3b: All 4 RNA-seq DEG contrasts + napM-KO GO/KEGG enrichment ---
    deg_dfs = []
    for contrast, fname, sname in [
        ("napM-KO vs WT", "Source_Data_Extended_Data_Fig_3.xlsx", "Ext3a_DEG_KO_vs_WT"),
        ("WT-hypoxia vs WT", "Source_Data_Fig_3.xlsx", "Fig3g_DEG_Hypoxia_vs_WT"),
        ("WT-latent vs WT", "Source_Data_Fig_3.xlsx", "Fig3h_DEG_Latent_vs_WT"),
        ("napM-KO-hypoxia vs WT-hypoxia", "Source_Data_Fig_4.xlsx", "Fig4e_DEG_KOHyp_vs_WTHyp"),
    ]:
        d = pd.read_excel(SD / fname, sheet_name=sname)
        d = d[d["regulate"].isin(["Up", "Down"])].copy()
        d.insert(0, "contrast", contrast)
        deg_dfs.append(d)
    t_s3a = pd.concat(deg_dfs, ignore_index=True)

    go_dir = BASE / "review_results/R2_comments/go_kegg_enrichment/tables"
    enrich_dfs = []
    for fn, db, direction in [
        ("GO_enrichment_Up.csv", "GO", "Up_in_napM_KO"),
        ("GO_enrichment_Down.csv", "GO", "Down_in_napM_KO"),
        ("KEGG_enrichment_Up.csv", "KEGG", "Up_in_napM_KO"),
        ("KEGG_enrichment_Down.csv", "KEGG", "Down_in_napM_KO"),
    ]:
        d = pd.read_csv(go_dir / fn)
        d["database"] = db
        d["deg_direction"] = direction
        d["BH_significant_q_lt_0_05"] = d["q_val"] < 0.05
        d = d[d["p_val"] < 0.05].sort_values("q_val").copy()
        cols_order = ["database", "deg_direction", "term", "name", "namespace", "overlap", "term_size",
                      "query_size", "bg_size", "fold_enrichment", "p_val", "q_val", "BH_significant_q_lt_0_05", "genes"]
        d = d[[c for c in cols_order if c in d.columns]]
        enrich_dfs.append(d)
    t_s3b = pd.concat(enrich_dfs, ignore_index=True)

    # --- Table S4: 634 curated NapM ChIP-seq peaks ---
    t_s4 = pd.read_csv(BASE / "review_results/R1_mechanism_reanalysis/01_chip_curated/NapM_binding_curated.tsv", sep="\t")
    t_s4 = t_s4.rename(columns={"center_bin": "bin_5kb"})
    t_s4["bin_1kb"] = (t_s4["center"] // 1000).astype(int)
    t_s4["source_reference"] = "Minch et al. (2015) Nat. Commun. 6, 5829"
    t_s4 = t_s4.drop(columns=["source_sheet"], errors="ignore")
    # Annotate DEG status of target_gene in napM-KO vs WT
    ko_deg_all = pd.read_excel(SD / "Source_Data_Extended_Data_Fig_3.xlsx", sheet_name="Ext3a_DEG_KO_vs_WT")
    ko_map = ko_deg_all.set_index("gene_id")[["avg_log2FC", "p_val", "regulate"]].to_dict("index")
    t_s4["target_gene_KO_log2FC"] = [ko_map.get(g, {}).get("avg_log2FC", np.nan) for g in t_s4["target_gene"]]
    t_s4["target_gene_KO_qval"] = [ko_map.get(g, {}).get("p_val", np.nan) for g in t_s4["target_gene"]]
    t_s4["target_gene_KO_status"] = [ko_map.get(g, {}).get("regulate", "Unmatched") for g in t_s4["target_gene"]]
    cols_s4 = [
        "chrom", "start", "end", "center", "bin_1kb", "bin_5kb", "target_gene",
        "score", "vpm", "p_value", "target_gene_KO_log2FC", "target_gene_KO_qval",
        "target_gene_KO_status", "source_reference",
    ]
    t_s4 = t_s4[[c for c in cols_s4 if c in t_s4.columns]]

    # --- Table S5a & S5b: 229 DBPs & 49 shared loop-anchor proteins ---
    dbp_raw = pd.read_excel(SD / "Source_Data_Fig_2.xlsx", sheet_name="Fig2f_DBP_229_Metrics")
    t_s5a = dbp_raw.iloc[:229].copy()
    for c in ["cid_boundary", "loop", "operon", "ppi"]:
        t_s5a[c] = pd.to_numeric(t_s5a[c])
    t_s5a["loop_percentile_pct"] = (t_s5a["loop"].rank(pct=True) * 100).round(2)
    t_s5a["operon_percentile_pct"] = (t_s5a["operon"].rank(pct=True) * 100).round(2)
    t_s5a["ppi_percentile_pct"] = (t_s5a["ppi"].rank(pct=True) * 100).round(2)
    t_s5b = pd.read_excel(SD / "Source_Data_Fig_2.xlsx", sheet_name="Fig2d_Protein_Degrees")

    # --- Table S6: Reconstructed COHs across WT (61), Hypoxia (50), Latent (36) ---
    coh_wt = pd.read_excel(SD / "Source_Data_Fig_1.xlsx", sheet_name="Fig1h-j_COH_Pairs_61").rename(columns={
        "interaction_strength": "log_interaction_strength",
        "normalized_expr1": "expr_op1",
        "normalized_expr2": "expr_op2",
    })
    coh_wt.insert(0, "condition", "WT")
    coh_hyp = pd.read_excel(SD / "Source_Data_Extended_Data_Fig_5.xlsx", sheet_name="Ext5a_Hypoxia_COHs_50").rename(columns={
        "interaction": "log_interaction_strength",
        "expression1": "expr_op1",
        "expression2": "expr_op2",
    })
    coh_hyp.insert(0, "condition", "WT-hypoxia")
    coh_lat = pd.read_excel(SD / "Source_Data_Extended_Data_Fig_5.xlsx", sheet_name="Ext5b_Latent_COHs_36").rename(columns={
        "interaction": "log_interaction_strength",
        "expression1": "expr_op1",
        "expression2": "expr_op2",
    })
    coh_lat.insert(0, "condition", "WT-latent")
    cols_s6 = ["condition", "operon1", "operon2", "log_interaction_strength", "expression_similarity", "distance", "expr_op1", "expr_op2"]
    t_s6 = pd.concat([coh_wt[cols_s6], coh_hyp[cols_s6], coh_lat[cols_s6]], ignore_index=True)

    # --- Assemble Supplementary_Tables.xlsx ---
    wb = openpyxl.Workbook()
    ws0 = wb.active
    ws0.title = "Overview"
    ws0.append(["Supplementary Tables 1–6 — Manuscript NSMB-A53134"])
    ws0["A1"].font = TITLE_FONT
    ws0.append(["Establishment and Remodeling of the Mycobacterium tuberculosis 3D Genome Orchestrate Context-Dependent Transcriptional Program"])
    ws0["A2"].font = SUB_FONT
    ws0.append(["Raw sequencing data: NCBI SRA PRJNA1452606 | Analysis code & intermediate files: https://github.com/wikk-chy/mtb_hic"])
    ws0["A3"].font = BODY_FONT
    ws0.append([])
    ws0.append(["Supplementary_Table", "Worksheet_Name", "Rows", "Description"])
    for cell in ws0[5]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT

    overview_rows = [
        ("Supplementary Table 1", "Table_S1a_HiC_19_Replicates", len(t_s1a),
         "Per-replicate Hi-C QC and chromosome-organization metrics across all 19 biological replicates (WT n=4, napM-KO n=4, WT-hypoxia n=4, WT-latent n=4, napM-KO-hypoxia n=3)"),
        ("Supplementary Table 1", "Table_S1b_HiC_Stats_Tests", len(t_s1b),
         "Between-condition two-sided Welch's t-test and exact Mann-Whitney U test statistics across all five contrasts and seven Hi-C metrics (including median contact distance)"),
        ("Supplementary Table 2", "Table_S2a_Loops_41", len(t_s2a),
         "All 41 Chromosight-validated WT chromatin loops (30–995 kb) with coordinates, scores, WT/napM-KO anchor O/E, and shared anchor binding proteins"),
        ("Supplementary Table 2", "Table_S2b_CID_Boundaries_18", len(t_s2b),
         "All 18 DI-defined WT CID boundaries (5-kb bins, 100-kb window) with DI jump, left/right DI, and replicate confirmation"),
        ("Supplementary Table 3", "Table_S3a_DEGs_All_Contrasts", len(t_s3a),
         "All significant differentially expressed genes (limma q<0.05, |log2FC|>1) across all four RNA-seq contrasts (napM-KO vs WT: 822; WT-hypoxia vs WT: 1,507; WT-latent vs WT: 1,922; napM-KO-hypoxia vs WT-hypoxia: 511)"),
        ("Supplementary Table 3", "Table_S3b_NapM_KO_GO_KEGG", len(t_s3b),
         "Separate GO and KEGG one-sided hypergeometric enrichment results (Benjamini-Hochberg corrected) for upregulated (n=460) and downregulated (n=362) napM-KO DEGs"),
        ("Supplementary Table 4", "Table_S4_NapM_ChIP_Peaks_634", len(t_s4),
         "All 634 curated NapM (Rv0047c) ChIP-seq peaks (Minch et al. 2015) with genomic coordinates, 1-kb and 5-kb bin indices, nearest target gene, and napM-KO differential expression status"),
        ("Supplementary Table 5", "Table_S5a_DBP_229_Multilayer", len(t_s5a),
         "Multilayer connectivity metrics (loop double-anchor occupancy, operon links, PPI degree, CID boundaries) and percentile rankings across all 229 M. tuberculosis DNA-binding proteins"),
        ("Supplementary Table 5", "Table_S5b_Loop_Proteins_49", len(t_s5b),
         "Bipartite degree ranking of all 49 proteins bound to both anchors of at least one validated WT loop (NapM degree=40, rank 6/49)"),
        ("Supplementary Table 6", "Table_S6_COHs_WT_Hyp_Lat", len(t_s6),
         "Reconstructed cooperative operon hubs (COHs) across WT (n=61 pairs), WT-hypoxia (n=50 pairs), and WT-latent (n=36 pairs)"),
    ]
    for row in overview_rows:
        ws0.append(list(row))
    ws0.column_dimensions["A"].width = 24
    ws0.column_dimensions["B"].width = 30
    ws0.column_dimensions["C"].width = 10
    ws0.column_dimensions["D"].width = 100

    add_df_sheet(wb, "Table_S1a_HiC_19_Replicates", t_s1a)
    add_df_sheet(wb, "Table_S1b_HiC_Stats_Tests", t_s1b, sci_cols=("welch_p", "mw_p"))
    add_df_sheet(wb, "Table_S2a_Loops_41", t_s2a, sci_cols=("pvalue", "qvalue"))
    add_df_sheet(wb, "Table_S2b_CID_Boundaries_18", t_s2b)
    add_df_sheet(wb, "Table_S3a_DEGs_All_Contrasts", t_s3a, sci_cols=("p_val",))
    add_df_sheet(wb, "Table_S3b_NapM_KO_GO_KEGG", t_s3b, sci_cols=("p_val", "q_val"))
    add_df_sheet(wb, "Table_S4_NapM_ChIP_Peaks_634", t_s4, sci_cols=("p_value", "target_gene_KO_qval"))
    add_df_sheet(wb, "Table_S5a_DBP_229_Multilayer", t_s5a)
    add_df_sheet(wb, "Table_S5b_Loop_Proteins_49", t_s5b)
    add_df_sheet(wb, "Table_S6_COHs_WT_Hyp_Lat", t_s6)

    out_pkg = PKG_SUPP / "Supplementary_Tables.xlsx"
    out_root = ROOT / "Supplementary_Tables.xlsx"
    out_ms = PROJ / "Supplementary_Tables.xlsx"
    PKG_SUPP.mkdir(parents=True, exist_ok=True)
    wb.save(out_pkg)
    import shutil
    shutil.copy2(out_pkg, out_root)
    shutil.copy2(out_pkg, out_ms)
    print(f"Saved & synced {out_pkg} ({out_pkg.stat().st_size/1024:.1f} KB, {len(wb.sheetnames)} tabs)")
    for row in overview_rows:
        print(f"  {row[0]} :: {row[1]:30s} -> {row[2]:5d} rows")


if __name__ == "__main__":
    main()

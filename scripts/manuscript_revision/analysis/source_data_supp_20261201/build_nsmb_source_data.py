#!/usr/bin/env python3
"""
Build NSMB-compliant Source Numerical Data Excel workbooks (NSMB-A53134).
One Excel file (.xlsx) per figure max, one panel (or closely paired subtable) per tab.
All values come strictly from verified final analysis tables on disk; zero fabricated numbers.
"""

import json
import math
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

BASE = "/Users/caihuaiyuan/Desktop/mtb_hic_analysis"
REV = os.path.join(BASE, "mtb_hic_review")
RDATA = os.path.join(REV, "hic_review", "review_data")
RRES = os.path.join(REV, "hic_review", "review_results")
OUT_DIR = os.path.join(REV, "Source_Data_NSMB")
os.makedirs(OUT_DIR, exist_ok=True)

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
SUBHEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
SUBHEADER_FONT = Font(name="Arial", size=10, bold=True, color="1F4E78")
BODY_FONT = Font(name="Arial", size=10)
TITLE_FONT = Font(name="Arial", size=12, bold=True, color="1F4E78")
NOTE_FONT = Font(name="Arial", size=10, italic=True, color="595959")
TODO_FILL = PatternFill("solid", fgColor="FFF2CC")
TODO_FONT = Font(name="Arial", size=10, bold=True, color="9C0006")
THIN_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)


def clean_val(v):
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        if math.isnan(v) or math.isinf(v):
            return None
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if pd.isna(v):
        return None
    return v


def style_sheet_table(ws, df, start_row=1, freeze=True, max_col_width=42, fast_threshold=5000):
    """Write a DataFrame to an openpyxl worksheet with clean styling."""
    cols = list(df.columns)
    for c_idx, col_name in enumerate(cols, 1):
        cell = ws.cell(row=start_row, column=c_idx, value=str(col_name))
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    nrows = len(df)
    fast = nrows > fast_threshold
    for r_offset, row_vals in enumerate(df.itertuples(index=False, name=None), 1):
        r_idx = start_row + r_offset
        for c_idx, val in enumerate(row_vals, 1):
            c = ws.cell(row=r_idx, column=c_idx, value=clean_val(val))
            if not fast:
                c.font = BODY_FONT

    if freeze:
        ws.freeze_panes = f"A{start_row + 1}"

    # Auto-fit column widths using header + sample rows
    sample = df.head(200)
    for c_idx, col_name in enumerate(cols, 1):
        max_len = len(str(col_name))
        for val in sample.iloc[:, c_idx - 1]:
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                s = f"{val:.4g}" if isinstance(val, (float, np.floating)) else str(val)
                if len(s) > max_len:
                    max_len = len(s)
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 10), max_col_width)


def add_index_sheet(wb, fig_title, panel_rows, notes=None):
    ws = wb.active
    ws.title = "Index"
    ws.cell(row=1, column=1, value=f"Source Data — {fig_title}").font = TITLE_FONT
    ws.cell(
        row=2,
        column=1,
        value="Manuscript NSMB-A53134: Establishment and Remodeling of the Mycobacterium tuberculosis 3D Genome Orchestrate Context-Dependent Transcriptional Program",
    ).font = NOTE_FONT
    ws.cell(
        row=3,
        column=1,
        value="Raw sequencing data: NCBI SRA PRJNA1452606 | Code & intermediate files: https://github.com/wikk-chy/mtb_hic",
    ).font = NOTE_FONT

    idx_df = pd.DataFrame(panel_rows, columns=["Panel", "Worksheet_Name", "Data_Description", "Status"])
    style_sheet_table(ws, idx_df, start_row=5, freeze=False, max_col_width=65)
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 28
    ws.column_dimensions["C"].width = 68
    ws.column_dimensions["D"].width = 34

    if notes:
        r0 = 5 + len(idx_df) + 2
        ws.cell(row=r0, column=1, value="Notes:").font = SUBHEADER_FONT
        for i, note in enumerate(notes, 1):
            ws.cell(row=r0 + i, column=1, value=f"- {note}").font = BODY_FONT


def write_saddle_sheet(wb, title, npy_path, summary_row=None):
    ws = wb.create_sheet(title=title)
    arr = np.load(npy_path)
    q_labels = [f"Q{i:02d}" for i in range(1, arr.shape[0] + 1)]
    df = pd.DataFrame(np.round(arr, 6), columns=q_labels)
    df.insert(0, "PC1_Quantile_Bin", q_labels)
    style_sheet_table(ws, df, start_row=1, freeze=True, max_col_width=18)
    if summary_row is not None:
        r0 = len(df) + 3
        ws.cell(row=r0, column=1, value="Summary Metrics").font = SUBHEADER_FONT
        s_df = pd.DataFrame([summary_row])
        style_sheet_table(ws, s_df, start_row=r0 + 1, freeze=False, max_col_width=24)


def load_di_vector(csv_path):
    df = pd.read_csv(csv_path, header=None)
    vals = df.values.flatten().astype(float)
    return vals


def build_di_df(cond_paths):
    vecs = {name: load_di_vector(path) for name, path in cond_paths.items()}
    n = min(len(v) for v in vecs.values())
    df = pd.DataFrame({
        "bin_index_0based": np.arange(n, dtype=int),
        "start_bp": np.arange(n, dtype=int) * 5000,
        "end_bp": np.minimum((np.arange(n, dtype=int) + 1) * 5000, 4411532),
    })
    for name, v in vecs.items():
        df[f"DI_{name}"] = np.round(v[:n], 6)
    return df


def parse_homologs():
    header_dict = {}
    with open(os.path.join(BASE, "同源性比对", "fasta.fasta"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                cur = line[1:]
                sid = cur.split()[0]
                js = cur.find("{")
                if js != -1:
                    try:
                        header_dict[sid] = json.loads(cur[js:])
                    except Exception:
                        header_dict[sid] = {}
    rows = []
    with open(os.path.join(BASE, "同源性比对", "rv0047c.txt"), "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.strip().split("\t")
            if len(p) < 12:
                continue
            sid = p[1]
            hi = header_dict.get(sid, {})
            org = hi.get("organism_name", "Unknown")
            genus = org.split()[0] if org else "Unknown"
            ev = float(p[10])
            neg_log10_ev = -math.log10(ev) if ev > 0 else 300.0
            rows.append({
                "query_id": p[0],
                "subject_id": sid,
                "organism_name": org,
                "genus": genus,
                "identity_pct": float(p[2]),
                "alignment_length": int(p[3]),
                "mismatches": int(p[4]),
                "gap_opens": int(p[5]),
                "e_value": ev,
                "neg_log10_evalue": round(neg_log10_ev, 4),
                "bit_score": float(p[11]),
            })
    return pd.DataFrame(rows)


def write_fast_large_sheet(wb, title, df):
    """Write a large (>20k rows) DataFrame rapidly without per-cell styling overhead."""
    ws = wb.create_sheet(title=title)
    cols = list(df.columns)
    for c_idx, col_name in enumerate(cols, 1):
        cell = ws.cell(row=1, column=c_idx, value=str(col_name))
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    for row_vals in df.itertuples(index=False, name=None):
        ws.append([clean_val(v) for v in row_vals])
    ws.freeze_panes = "A2"
    for c_idx, col_name in enumerate(cols, 1):
        ws.column_dimensions[get_column_letter(c_idx)].width = max(len(str(col_name)) + 4, 14)


# ==============================================================================
# FIGURE 1
# ==============================================================================
def build_fig1():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Figure 1",
        [
            ("a, b", "N/A (Hi-C map / 3D model)", "Genome-wide WT Hi-C contact map & LorDG 3D PDB model (available in SRA PRJNA1452606 & GitHub)", "Archived in SRA/GitHub"),
            ("c", "Fig1c_WT_Saddle_Matrix", "WT 20x20 circular-distance-normalized mean O/E saddle matrix & segregation summary (strength=1.293 log2 / 1.30)", "Complete"),
            ("c", "Fig1c_WT_Saddle_Null", "100 WT label-permutation null segregation strengths (max |null|=0.028, empirical P<0.01)", "Complete"),
            ("d", "Fig1d_Loops_41", "All 41 Chromosight-called WT loops (30-995 kb) with coordinates, score, P/Q values, and APA/KO O/E", "Complete"),
            ("d", "Fig1d_CID_Boundaries_18", "All 18 DI-defined WT CID boundaries (bin, coordinates, DI jump, left/right DI)", "Complete"),
            ("d", "Fig1d_WT_DI_Track", "Genome-wide 5-kb WT Directionality Index (DI) track (883 bins)", "Complete"),
            ("e", "Fig1e_Loop_Divergence", "Loop anchor gene expression divergence (n=41 loops) vs 3 control sets (random, distance-matched, distance+expr-matched)", "Complete"),
            ("f", "Fig1f_CID_Coexpression", "Per-CID mean pairwise Pearson r for all 19 observed CIDs + global empirical permutation test (P=0.045)", "Complete"),
            ("f", "Fig1f_CID_Null_19000", "Full 19,000 same-size random gene-set co-expression values across 1,000 randomizations plotted in Fig. 1f", "Complete"),
            ("g", "Fig1g_Operon_List_749", "Annotation metadata for all 749 operons in the WT operon interaction matrix", "Complete"),
            ("g", "Fig1g_Operon_Matrix_749", "749x749 log(interaction count) WT operon-operon contact matrix", "Complete"),
            ("h-j", "Fig1h-j_COH_Pairs_61", "61 WT cooperative operon hubs (COHs): log(interaction strength), expression similarity, distance, normalized expressions", "Complete (COHs)"),
            ("k, l", "N/A (3D / RNA-seq track)", "Representative COH 3D localization & RNA-seq coverage tracks (Rv3001_opn-Rv3049c_opn, Rv2616_opn-Rv2688c_opn)", "Archived in SRA/GitHub"),
            ("m, n", "Fig1mn_COH_GO_KEGG_NOTE", "Template note: DAVID GO/KEGG summary tables for COH genes (please paste raw DAVID output if available)", "Requires external DAVID table"),
        ],
        notes=[
            "Fig. 1c saddle segregation strength equals 1.2934 log2 (displayed as 1.30 in manuscript text/panel title).",
            "Fig. 1h-j random operon-pair draw was generated with an unseeded R script (random_pairs.R) on an external machine; all 61 observed WT COHs are included here.",
        ],
    )

    # Fig 1c
    c9 = pd.read_csv(os.path.join(RRES, "R4_comment1_AB_compartment/tables/control9_final_saddle.csv"))
    wt_row = c9[c9["condition"] == "WT"].iloc[0].to_dict()
    write_saddle_sheet(
        wb,
        "Fig1c_WT_Saddle_Matrix",
        os.path.join(RRES, "R4_comment1_AB_compartment/data/saddle20q_WT.npy"),
        summary_row=wt_row,
    )
    shuf = pd.read_csv(os.path.join(RRES, "R4_comment1_AB_compartment/tables/control9_shuffle_strengths.csv"))
    shuf = shuf.rename(columns={"Unnamed: 0": "permutation_id"})[["permutation_id", "WT"]]
    shuf.columns = ["permutation_id", "WT_null_segregation_strength_log2"]
    style_sheet_table(wb.create_sheet("Fig1c_WT_Saddle_Null"), shuf)

    # Fig 1d: 41 loops (merge chromosight_out/wt.tsv with validated APA/OE metrics where present)
    loops41 = pd.read_csv(os.path.join(RRES, "R4_comment3_loops/chromosight_out/wt.tsv"), sep="\t")
    loops_val = pd.read_csv(os.path.join(RRES, "R4_comment3_loops/tables/chromosight_loops_validated.csv"))
    loops41["span_kb"] = (loops41["start2"] - loops41["start1"]) / 1000.0
    loops41 = loops41.merge(
        loops_val[["bin1", "bin2", "oe", "oe_ko"]],
        on=["bin1", "bin2"],
        how="left",
    ).rename(columns={"oe": "WT_anchor_OE", "oe_ko": "napM_KO_anchor_OE"})
    style_sheet_table(wb.create_sheet("Fig1d_Loops_41"), loops41)

    cids18 = pd.read_csv(os.path.join(RRES, "R4_comment2_CID/tables/cid_boundaries_recalled.csv"))
    style_sheet_table(wb.create_sheet("Fig1d_CID_Boundaries_18"), cids18)

    di_wt = build_di_df({"WT": os.path.join(RDATA, "DI_Score_results/wt.csv")})
    style_sheet_table(wb.create_sheet("Fig1d_WT_DI_Track"), di_wt)

    # Fig 1e: Loop divergence + 3 controls + stats
    l_div = pd.read_csv(os.path.join(RRES, "R4_comment3_loops/fig1f_loop_coexpression/tables/loops_divergence.csv"))
    r1 = pd.read_csv(os.path.join(RRES, "R4_comment3_loops/fig1f_loop_coexpression/tables/R1_random_anchors.csv"))
    r2 = pd.read_csv(os.path.join(RRES, "R4_comment3_loops/fig1f_loop_coexpression/tables/R2_distance_matched.csv"))
    r3 = pd.read_csv(os.path.join(RRES, "R4_comment3_loops/fig1f_loop_coexpression/tables/R3_distance_expr_matched.csv"))
    fig1e_rows = pd.concat(
        [
            pd.DataFrame({
                "group": "Observed_loops",
                "loop_id": l_div["loop"],
                "gene_1": l_div["gene_anchor1"],
                "gene_2": l_div["gene_anchor2"],
                "divergence_maxmin_minus1": l_div["divergence_maxmin_minus1"],
            }),
            pd.DataFrame({
                "group": "Random_anchors",
                "loop_id": r1["loop"],
                "gene_1": r1.iloc[:, 2],
                "gene_2": r1.iloc[:, 3],
                "divergence_maxmin_minus1": r1["divergence_maxmin_minus1"],
            }),
            pd.DataFrame({
                "group": "Distance_matched",
                "loop_id": r2["loop"],
                "gene_1": r2.iloc[:, 2],
                "gene_2": r2.iloc[:, 3],
                "divergence_maxmin_minus1": r2["divergence_maxmin_minus1"],
            }),
            pd.DataFrame({
                "group": "Distance_and_expr_matched",
                "loop_id": r3["loop"],
                "gene_1": r3.iloc[:, 2],
                "gene_2": r3.iloc[:, 3],
                "divergence_maxmin_minus1": r3["divergence_maxmin_minus1"],
            }),
        ],
        ignore_index=True,
    )
    style_sheet_table(wb.create_sheet("Fig1e_Loop_Divergence"), fig1e_rows)

    # Fig 1f: Per-CID + tests + 19,000 boxplot points
    per_cid = pd.read_csv(os.path.join(REV, "docx_latex_conversion/generated/Fig1f_CID_gene_set_coordination_18_boundaries_per_CID.csv"))
    cid_tests = pd.read_csv(os.path.join(REV, "docx_latex_conversion/generated/Fig1f_CID_gene_set_coordination_18_boundaries_tests.csv"))
    ws_1f = wb.create_sheet("Fig1f_CID_Coexpression")
    style_sheet_table(ws_1f, per_cid, start_row=1)
    r0 = len(per_cid) + 3
    ws_1f.cell(row=r0, column=1, value="Global Empirical Permutation Test Summary").font = SUBHEADER_FONT
    style_sheet_table(ws_1f, cid_tests, start_row=r0 + 1, freeze=False)

    cid_box = pd.read_csv(os.path.join(REV, "docx_latex_conversion/generated/Fig1f_CID_coexpression_boxplot_data.csv"))
    write_fast_large_sheet(wb, "Fig1f_CID_Null_19000", cid_box)

    # Fig 1g: 749 operons + 749x749 matrix
    op_list = pd.read_csv(os.path.join(RDATA, "operon_metadata/operon_list_updated_with_bin_coverage.csv"))
    style_sheet_table(wb.create_sheet("Fig1g_Operon_List_749"), op_list)

    op_mat = pd.read_csv(os.path.join(BASE, "operon_interaction_matrix_wt_log.csv"), index_col=0)
    op_mat_rounded = op_mat.round(4).reset_index().rename(columns={"index": "operon_id"})
    write_fast_large_sheet(wb, "Fig1g_Operon_Matrix_749", op_mat_rounded)

    # Fig 1h-j: 61 WT COHs
    cohs = pd.read_csv(os.path.join(BASE, "filtered_operon_pairs.csv"))
    style_sheet_table(wb.create_sheet("Fig1h-j_COH_Pairs_61"), cohs)

    # Fig 1m,n note tab
    ws_mn = wb.create_sheet("Fig1mn_COH_GO_KEGG_NOTE")
    ws_mn.cell(row=1, column=1, value="TODO: Paste DAVID GO (BP/CC/MF) and KEGG enrichment tables for Fig. 1m,n if available.").font = TODO_FONT
    ws_mn.cell(row=1, column=1).fill = TODO_FILL
    tmpl = pd.DataFrame(columns=["Category_GO_or_KEGG", "Term", "Gene_Count", "P_value", "neg_log10_P", "Genes"])
    style_sheet_table(ws_mn, tmpl, start_row=3, freeze=False)

    out_path = os.path.join(OUT_DIR, "Source_Data_Fig_1.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# FIGURE 2
# ==============================================================================
def build_fig2():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Figure 2",
        [
            ("a, b", "Fig2ab_Loop_Edges_41", "41 validated DNA-DNA loop edges with 0-based bins, coordinates, and shared anchor binding proteins", "Complete"),
            ("c", "N/A (Schematic)", "Conceptual schematic of multi-scale DNA-protein-protein interaction network", "Schematic"),
            ("d", "Fig2d_Loop_Protein_Net", "Complete loop-anchor DNA-protein bipartite edges (49 shared proteins x 75 anchor bins; 1,061 DP + 41 DD = 1,102 edges)", "Complete"),
            ("d", "Fig2d_Protein_Degrees", "Degree ranking of all 49 shared loop-anchor proteins (NapM/Rv0047c degree=40, rank 6/49)", "Complete"),
            ("e", "Fig2e_NapM_Anchor_Enrich", "Observed NapM occupancy at loop anchors (51/82, P=0.022) & both anchors (17/41, P=0.015) vs 1,000 distance-matched permutations", "Complete"),
            ("f", "Fig2f_DBP_229_Metrics", "Loop, operon, and PPI connectivity metrics for all 229 DNA-binding proteins (NapM: 17, 470, 14 vs other-228 means: 1.04, 102.73, 4.27)", "Complete"),
            ("g", "Fig2g_Rv0047c_Homologs", "All 2,434 OrthoDB/BLAST homolog hits across 303 bacterial genera (identity %, E-value, -log10 E-value, organism, genus)", "Complete"),
            ("h", "Fig2h_Mcosti_Alignment", "Pairwise BLAST statistics between M. tuberculosis Rv0047c and Micromonospora costi (Identity 59.2%, E=4.52e-58)", "Complete"),
            ("i, j", "Fig2ij_WT_KO_DI_Tracks", "Genome-wide 5-kb Directionality Index (DI) tracks for WT and napM-KO (883 bins)", "Complete"),
            ("i, j", "Fig2ij_WT_KO_CumContact", "Per-replicate cumulative contact probability curves for WT (n=4) and napM-KO (n=4)", "Complete"),
            ("k", "N/A (3D model)", "Reconstructed 3D chromosome model for napM-KO (LorDG PDB available on GitHub)", "Archived on GitHub"),
            ("l", "Fig2l_COH_WT_vs_KO", "WT COH operon expression pairs (n=61, r=0.9967) and napM-KO operon expression comparison table", "Complete (see note)"),
        ],
        notes=[
            "Full multilayer network edge/node tables (3,875 nodes; 25,307 edges) are also archived in full_nodes.csv and full_edges.csv on GitHub.",
            "In Fig. 2l, WT_r=0.9967 comes from operon_compared_press/wt.csv (n=61); Napm_analysis/superoperon_pairs_napmko.csv (n=53) is included alongside it.",
        ],
    )

    # Fig 2a,b
    l41 = pd.read_csv(os.path.join(REV, "docx_latex_conversion/generated/Fig2ab_DNA_DNA_41_loop_edges.csv"))
    style_sheet_table(wb.create_sheet("Fig2ab_Loop_Edges_41"), l41)

    # Fig 2d: bipartite network (49 proteins, 75 bins, 1061 DP + 41 DD = 1102 edges)
    full_edges = pd.read_csv(os.path.join(RRES, "R4_comment6/network/full_edges.csv"))
    bins75 = set(l41["source"]) | set(l41["target"])
    shared_prots = set()
    for s in l41["shared_anchor_proteins"].dropna():
        for p in str(s).split(";"):
            if p.strip():
                shared_prots.add(p.strip())
    dp = full_edges[
        (full_edges["interaction_type"] == "DNA-Protein")
        & (full_edges["source"].isin(shared_prots))
        & (full_edges["target"].isin(bins75))
    ][["source", "target", "interaction_type", "weight"]].copy()
    dd = pd.DataFrame({
        "source": l41["source"],
        "target": l41["target"],
        "interaction_type": "DNA-DNA_Loop",
        "weight": 1,
    })
    net2d = pd.concat([dd, dp], ignore_index=True)
    style_sheet_table(wb.create_sheet("Fig2d_Loop_Protein_Net"), net2d)

    deg2d = (
        dp.groupby("source")["target"]
        .nunique()
        .reset_index()
        .rename(columns={"source": "protein", "target": "bipartite_degree_unique_anchor_bins"})
        .sort_values(["bipartite_degree_unique_anchor_bins", "protein"], ascending=[False, True])
        .reset_index(drop=True)
    )
    deg2d.insert(0, "rank_of_49", np.arange(1, len(deg2d) + 1))
    style_sheet_table(wb.create_sheet("Fig2d_Protein_Degrees"), deg2d)

    # Fig 2e: NapM loop anchor occupancy vs 1,000 permutations
    with open(os.path.join(RRES, "R4_comment6/loop_network_analysis/tables/summary.json")) as f:
        s2e = json.load(f)
    df_2e = pd.DataFrame(s2e["summary"])
    ws_2e = wb.create_sheet("Fig2e_NapM_Anchor_Enrich")
    style_sheet_table(ws_2e, df_2e)
    bs_path = os.path.join(RRES, "R4_comment6/loop_network_analysis/tables/binding_summary.csv")
    if os.path.exists(bs_path):
        bs = pd.read_csv(bs_path)
        r0 = len(df_2e) + 3
        ws_2e.cell(row=r0, column=1, value="Detailed Binding Summary").font = SUBHEADER_FONT
        style_sheet_table(ws_2e, bs, start_row=r0 + 1, freeze=False)

    # Fig 2f: 229 DBPs
    df_2f = pd.read_csv(os.path.join(RRES, "R4_comment6/tables/fig2f_metrics.csv"))
    df_2f = df_2f.sort_values(["loop", "operon", "ppi"], ascending=False).reset_index(drop=True)
    ws_2f = wb.create_sheet("Fig2f_DBP_229_Metrics")
    style_sheet_table(ws_2f, df_2f)
    with open(os.path.join(RRES, "R4_comment6/tables/fig2f_summary.json")) as f:
        s2f = json.load(f)
    summary_2f = pd.DataFrame([
        {
            "layer": k,
            "NapM_count": s2f["napm"][k],
            "Other_228_DBP_mean": round(s2f["average_dna_binding_proteins"][k], 4),
            "Fold_enrichment": round(s2f["napm"][k] / s2f["average_dna_binding_proteins"][k], 3),
            "NapM_percentile_of_229": round(s2f["napm_percentile_vs_dna_binding_proteins"][k], 2),
        }
        for k in ["Loop", "Operon", "PPI"]
    ])
    r0 = len(df_2f) + 3
    ws_2f.cell(row=r0, column=1, value="NapM vs 228 Other DBPs Summary").font = SUBHEADER_FONT
    style_sheet_table(ws_2f, summary_2f, start_row=r0 + 1, freeze=False)

    # Fig 2g & 2h: OrthoDB / BLAST homologs
    df_hom = parse_homologs()
    style_sheet_table(wb.create_sheet("Fig2g_Rv0047c_Homologs"), df_hom)
    mcosti = df_hom[df_hom["organism_name"].str.contains("Micromonospora costi", case=False, na=False)]
    style_sheet_table(wb.create_sheet("Fig2h_Mcosti_Alignment"), mcosti)

    # Fig 2i,j: DI tracks & cumulative contact curves
    di_2ij = build_di_df({
        "WT": os.path.join(RDATA, "DI_Score_results/wt.csv"),
        "napM_KO": os.path.join(RDATA, "DI_Score_results/napm-ko.csv"),
    })
    style_sheet_table(wb.create_sheet("Fig2ij_WT_KO_DI_Tracks"), di_2ij)

    cum = pd.read_csv(os.path.join(RRES, "R4_comment4/tables/g_cumulative_curves.csv"))
    cum_wtko = cum[cum["condition"].isin(["WT", "napM-KO"])].copy()
    style_sheet_table(wb.create_sheet("Fig2ij_WT_KO_CumContact"), cum_wtko)

    # Fig 2l: COH WT vs KO
    wt_coh = pd.read_csv(os.path.join(BASE, "filtered_operon_pairs.csv"))
    ko_coh = pd.read_csv(os.path.join(BASE, "Napm_analysis/superoperon_pairs_napmko.csv"))
    keep_ko_cols = [c for c in ["operon1", "operon2", "interaction", "expression_similarity", "distance", "expression1", "expression2", "WT", "NapM_ko"] if c in ko_coh.columns]
    ws_2l = wb.create_sheet("Fig2l_COH_WT_vs_KO")
    ws_2l.cell(row=1, column=1, value="WT COH pairs (n=61, Pearson r=0.9967)").font = SUBHEADER_FONT
    style_sheet_table(ws_2l, wt_coh, start_row=2, freeze=False)
    r0 = len(wt_coh) + 5
    ws_2l.cell(row=r0, column=1, value="napM-KO operon pair table (Napm_analysis/superoperon_pairs_napmko.csv, n=53)").font = SUBHEADER_FONT
    style_sheet_table(ws_2l, ko_coh[keep_ko_cols], start_row=r0 + 1, freeze=False)

    out_path = os.path.join(OUT_DIR, "Source_Data_Fig_2.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# FIGURE 3
# ==============================================================================
def build_fig3():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Figure 3",
        [
            ("a, b", "N/A (Hi-C contact maps)", "WT vs WT-hypoxia & WT vs WT-latent Hi-C contact and difference matrices (SRA PRJNA1452606 & GitHub)", "Archived in SRA/GitHub"),
            ("c", "Fig3c_CumContact_Curves", "Cumulative contact probability curves across replicates for WT, WT-hypoxia, and WT-latent", "Complete"),
            ("d", "Fig3d_DI_WT_Hyp_Lat", "Genome-wide 5-kb Directionality Index (DI) tracks for WT, WT-hypoxia, and WT-latent (883 bins)", "Complete"),
            ("e", "N/A (3D models)", "LorDG 3D chromosome reconstructions under hypoxia and latency-like stress (PDBs on GitHub)", "Archived on GitHub"),
            ("f", "Fig3f_OriTer_Metrics", "Per-replicate ori-ter O/E, secondary-diagonal O/E, distance fractions, and compaction slopes (WT, hypoxia, latent; n=4 each) + statistical tests", "Complete"),
            ("g", "Fig3g_DEG_Hypoxia_vs_WT", "Full limma differential expression table for WT-hypoxia vs WT (4,065 genes: 709 Up, 798 Down, 2,558 Stable)", "Complete"),
            ("h", "Fig3h_DEG_Latent_vs_WT", "Full limma differential expression table for WT-latent vs WT (4,081 genes: 939 Up, 983 Down, 2,159 Stable)", "Complete"),
            ("i, j", "Fig3ij_DEG_vs_Stable_Stat", "Summary statistics for DEG-DEG vs Stable-Stable interaction change amplitude (Hypoxia P=0.00518; Latent P=0.00102)", "Complete"),
            ("i", "Fig3i_Hypoxia_Pairs", "All 186,242 distance-matched DEG-DEG and Stable-Stable bin pairs (WT-hypoxia vs WT)", "Complete"),
            ("j", "Fig3j_Latent_Pairs", "All 84,076 distance-matched DEG-DEG and Stable-Stable bin pairs (WT-latent vs WT)", "Complete"),
            ("k", "Fig3k_COH_WT_vs_Latent", "61 WT COH operon expression pairs in WT (r=0.9967) vs WT-latent (r=0.3188), raw & min-max normalized", "Complete"),
            ("l", "Fig3l_COH_WT_vs_Hypoxia", "61 WT COH operon expression pairs in WT (r=0.9967) vs WT-hypoxia (r=0.2075), raw & min-max normalized", "Complete"),
        ],
    )

    # Fig 3c
    cum = pd.read_csv(os.path.join(RRES, "R4_comment4/tables/g_cumulative_curves.csv"))
    cum3 = cum[cum["condition"].isin(["WT", "hypoxia", "latent"])].copy()
    style_sheet_table(wb.create_sheet("Fig3c_CumContact_Curves"), cum3)

    # Fig 3d
    di3 = build_di_df({
        "WT": os.path.join(RDATA, "DI_Score_results/wt.csv"),
        "WT_Hypoxia": os.path.join(RDATA, "DI_Score_results/hypoxia.csv"),
        "WT_Latent": os.path.join(RDATA, "DI_Score_results/latent.csv"),
    })
    style_sheet_table(wb.create_sheet("Fig3d_DI_WT_Hyp_Lat"), di3)

    # Fig 3f
    rep_m = pd.read_csv(os.path.join(RRES, "R4_comment4/tables/replicate_metrics.csv"))
    rep_m3 = rep_m[rep_m["condition"].isin(["WT", "hypoxia", "latent"])].copy()
    ws_3f = wb.create_sheet("Fig3f_OriTer_Metrics")
    style_sheet_table(ws_3f, rep_m3)
    st_path = os.path.join(RRES, "R4_comment4/tables/stats_tests.csv")
    if os.path.exists(st_path):
        st = pd.read_csv(st_path)
        r0 = len(rep_m3) + 3
        ws_3f.cell(row=r0, column=1, value="Between-Condition Replicate Statistical Tests").font = SUBHEADER_FONT
        style_sheet_table(ws_3f, st, start_row=r0 + 1, freeze=False)

    # Fig 3g, h
    deg_h = pd.read_csv(os.path.join(RDATA, "rnaseq/hypoxiaWTvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    style_sheet_table(wb.create_sheet("Fig3g_DEG_Hypoxia_vs_WT"), deg_h)
    deg_l = pd.read_csv(os.path.join(RDATA, "rnaseq/LatentvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    style_sheet_table(wb.create_sheet("Fig3h_DEG_Latent_vs_WT"), deg_l)

    # Fig 3i, j stats + pairs
    st_h = pd.read_csv(os.path.join(BASE, "operon_compared_press/2/results/hypoxia/deg_vs_stable_interaction_change.stats.tsv"), sep="\t")
    st_h.insert(0, "panel_comparison", "Fig3i_WT_Hypoxia_vs_WT")
    st_l = pd.read_csv(os.path.join(BASE, "operon_compared_press/2/results/latent/deg_vs_stable_interaction_change.stats.tsv"), sep="\t")
    st_l.insert(0, "panel_comparison", "Fig3j_WT_Latent_vs_WT")
    style_sheet_table(wb.create_sheet("Fig3ij_DEG_vs_Stable_Stat"), pd.concat([st_h, st_l], ignore_index=True))

    p_h = pd.read_csv(
        os.path.join(BASE, "operon_compared_press/2/results/hypoxia/deg_vs_stable_interaction_change.pairs.tsv"),
        sep="\t",
        usecols=["set_label", "bin1", "bin2", "dist_bin", "wt", "latent", "abs_log2_fc"],
    ).rename(columns={"wt": "contact_WT", "latent": "contact_WT_Hypoxia"})
    p_h["abs_log2_fc"] = p_h["abs_log2_fc"].round(5)
    write_fast_large_sheet(wb, "Fig3i_Hypoxia_Pairs", p_h)

    p_l = pd.read_csv(
        os.path.join(BASE, "operon_compared_press/2/results/latent/deg_vs_stable_interaction_change.pairs.tsv"),
        sep="\t",
        usecols=["set_label", "bin1", "bin2", "dist_bin", "wt", "latent", "abs_log2_fc"],
    ).rename(columns={"wt": "contact_WT", "latent": "contact_WT_Latent"})
    p_l["abs_log2_fc"] = p_l["abs_log2_fc"].round(5)
    write_fast_large_sheet(wb, "Fig3j_Latent_Pairs", p_l)

    # Fig 3k, l: WT vs Latent and WT vs Hypoxia COH expression pairs (n=61)
    wt_f = pd.read_csv(os.path.join(BASE, "filtered_operon_pairs.csv"))
    wt_xy = pd.read_csv(os.path.join(BASE, "operon_compared_press/wt.csv"))
    la_xy = pd.read_csv(os.path.join(BASE, "operon_compared_press/la.csv"))
    hy_xy = pd.read_csv(os.path.join(BASE, "operon_compared_press/hy.csv"))

    def mm(s):
        return (s - s.min()) / (s.max() - s.min())

    df_3k = pd.DataFrame({
        "operon1": wt_f["operon1"],
        "operon2": wt_f["operon2"],
        "WT_expr_op1": wt_xy["V1"],
        "WT_expr_op2": wt_xy["V2"],
        "WT_norm_op1": mm(wt_xy["V1"]).round(6),
        "WT_norm_op2": mm(wt_xy["V2"]).round(6),
        "Latent_expr_op1": la_xy["V1"],
        "Latent_expr_op2": la_xy["V2"],
        "Latent_norm_op1": mm(la_xy["V1"]).round(6),
        "Latent_norm_op2": mm(la_xy["V2"]).round(6),
    })
    style_sheet_table(wb.create_sheet("Fig3k_COH_WT_vs_Latent"), df_3k)

    df_3l = pd.DataFrame({
        "operon1": wt_f["operon1"],
        "operon2": wt_f["operon2"],
        "WT_expr_op1": wt_xy["V1"],
        "WT_expr_op2": wt_xy["V2"],
        "WT_norm_op1": mm(wt_xy["V1"]).round(6),
        "WT_norm_op2": mm(wt_xy["V2"]).round(6),
        "Hypoxia_expr_op1": hy_xy["V1"],
        "Hypoxia_expr_op2": hy_xy["V2"],
        "Hypoxia_norm_op1": mm(hy_xy["V1"]).round(6),
        "Hypoxia_norm_op2": mm(hy_xy["V2"]).round(6),
    })
    style_sheet_table(wb.create_sheet("Fig3l_COH_WT_vs_Hypoxia"), df_3l)

    out_path = os.path.join(OUT_DIR, "Source_Data_Fig_3.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# FIGURE 4
# ==============================================================================
def build_fig4():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Figure 4",
        [
            ("a, c", "N/A (Hi-C maps)", "WT-hypoxia vs napM-KO-hypoxia Hi-C contact and difference matrices (SRA PRJNA1452606 & GitHub)", "Archived in SRA/GitHub"),
            ("b", "Fig4b_DI_KO_Hypoxia", "Genome-wide 5-kb DI tracks for WT-hypoxia and napM-KO-hypoxia (883 bins)", "Complete"),
            ("d", "N/A (3D model)", "Reconstructed LorDG 3D chromosome model for napM-KO-hypoxia (PDB on GitHub)", "Archived on GitHub"),
            ("e", "Fig4e_DEG_KOHyp_vs_WTHyp", "Full limma DEG table for napM-KO-hypoxia vs WT-hypoxia (4,048 genes: 231 Up, 280 Down, 3,537 Stable)", "Complete"),
            ("f", "N/A (Spot assay photo)", "Representative survival spot assay (3 biological replicates)", "Image panel"),
            ("g", "Fig4g_Entropy_MoransI", "Shannon entropy and 1D Moran's I calculated from genome-wide DI profiles across all 5 conditions", "Complete"),
            ("h", "N/A (Conceptual model)", "Conceptual hypothesis diagram integrating entropy and Moran's I trends", "Schematic"),
            ("i, j", "Fig4ij_DEG_Venn_Overlap", "DEG counts, Venn overlap breakdown (WT-Hypoxia 1,507 vs WT-Latent 1,922; shared 896; Jaccard 0.354), and gene membership table", "Complete"),
            ("k", "N/A (SVD projection)", "Exploratory rank-1 SVD projection matrix (code in napmkolatentpre_comparedrsmd.ipynb on GitHub)", "Archived on GitHub"),
            ("l", "Fig4l_RMSD_Summary", "Global Kabsch alignment RMSD (2.42, 3.21, 3.14, 5.80), mean/max displacement, and Fig. 4m-n Mann-Whitney U test P values", "Complete"),
            ("m, n", "Fig4mn_PerBin_Displace", "Per-bin Kabsch 3D displacement for all 883 genomic bins across all four pairwise comparisons", "Complete"),
        ],
    )

    # Fig 4b
    di4 = build_di_df({
        "WT_Hypoxia": os.path.join(RDATA, "DI_Score_results/hypoxia.csv"),
        "napM_KO_Hypoxia": os.path.join(RDATA, "DI_Score_results/napm-ko-hypoxia.csv"),
    })
    style_sheet_table(wb.create_sheet("Fig4b_DI_KO_Hypoxia"), di4)

    # Fig 4e
    deg_kh = pd.read_csv(os.path.join(RDATA, "rnaseq/hypoxia_KOvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    style_sheet_table(wb.create_sheet("Fig4e_DEG_KOHyp_vs_WTHyp"), deg_kh)

    # Fig 4g: Exact Shannon entropy & 1D Moran's I from moran's_shannon.ipynb algorithm
    def shannon_entropy(data):
        _, counts = np.unique(data, return_counts=True)
        probs = counts / len(data)
        return float(-np.sum(probs * np.log2(probs)))

    def morans_i_1d(data):
        n = len(data)
        m = np.mean(data)
        diff = data - m
        num = 2.0 * np.sum(diff[:-1] * diff[1:])
        den = np.sum(diff ** 2)
        w_sum = 2.0 * (n - 1)
        return float((n * num) / (den * w_sum))

    ent_rows = []
    for cond_lbl, fname in [
        ("WT", "wt.csv"),
        ("WT-Hypoxia", "hypoxia.csv"),
        ("WT-Latent", "latent.csv"),
        ("napM-KO", "napm-ko.csv"),
        ("napM-KO-Hypoxia", "napm-ko-hypoxia.csv"),
    ]:
        vec = np.clip(load_di_vector(os.path.join(RDATA, "DI_Score_results", fname)), -2.0, 2.0)
        ent_rows.append({
            "condition": cond_lbl,
            "n_genomic_bins": len(vec),
            "shannon_entropy": round(shannon_entropy(vec), 6),
            "morans_I_1d": round(morans_i_1d(vec), 6),
        })
    style_sheet_table(wb.create_sheet("Fig4g_Entropy_MoransI"), pd.DataFrame(ent_rows))

    # Fig 4i, j: Venn summary + gene membership across WT-Hypoxia, WT-Latent, napM-KO vs WT
    df_h = pd.read_csv(os.path.join(RDATA, "rnaseq/hypoxiaWTvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    df_l = pd.read_csv(os.path.join(RDATA, "rnaseq/LatentvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    df_k = pd.read_csv(os.path.join(RDATA, "rnaseq/KOvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    s_h = set(df_h.loc[df_h["regulate"].isin(["Up", "Down"]), "gene_id"])
    s_l = set(df_l.loc[df_l["regulate"].isin(["Up", "Down"]), "gene_id"])
    s_k = set(df_k.loc[df_k["regulate"].isin(["Up", "Down"]), "gene_id"])

    summary_venn = pd.DataFrame([
        {"Panel": "Fig4j", "Comparison": "WT-Hypoxia vs WT (total DEGs)", "Gene_Count": len(s_h), "Jaccard_Index": None},
        {"Panel": "Fig4j", "Comparison": "WT-Latent vs WT (total DEGs)", "Gene_Count": len(s_l), "Jaccard_Index": None},
        {"Panel": "Fig4j", "Comparison": "WT-Hypoxia only", "Gene_Count": len(s_h - s_l), "Jaccard_Index": None},
        {"Panel": "Fig4j", "Comparison": "WT-Latent only", "Gene_Count": len(s_l - s_h), "Jaccard_Index": None},
        {"Panel": "Fig4j", "Comparison": "Shared (WT-Hypoxia & WT-Latent)", "Gene_Count": len(s_h & s_l), "Jaccard_Index": round(len(s_h & s_l) / len(s_h | s_l), 4)},
        {"Panel": "Fig4i", "Comparison": "napM-KO vs WT (total DEGs)", "Gene_Count": len(s_k), "Jaccard_Index": None},
    ])
    all_deg_genes = sorted(s_h | s_l | s_k)
    mem_df = pd.DataFrame({
        "gene_id": all_deg_genes,
        "DEG_WT_Hypoxia_vs_WT": [g in s_h for g in all_deg_genes],
        "DEG_WT_Latent_vs_WT": [g in s_l for g in all_deg_genes],
        "DEG_napM_KO_vs_WT": [g in s_k for g in all_deg_genes],
        "Shared_Hypoxia_and_Latent": [(g in s_h) and (g in s_l) for g in all_deg_genes],
    })
    ws_4ij = wb.create_sheet("Fig4ij_DEG_Venn_Overlap")
    style_sheet_table(ws_4ij, summary_venn, start_row=1, freeze=False)
    r0 = len(summary_venn) + 3
    ws_4ij.cell(row=r0, column=1, value="Gene-Level DEG Overlap Membership Table").font = SUBHEADER_FONT
    style_sheet_table(ws_4ij, mem_df, start_row=r0 + 1, freeze=False)

    # Fig 4l, m, n: RMSD & per-bin displacement
    sd = pd.read_csv(os.path.join(BASE, "matrix_pdb/pairwise_disp/summary_disp.csv"))
    sd = sd[["reference", "condition", "RMSD", "mean_disp", "max_disp"]].copy()
    d_wh = pd.read_csv(os.path.join(BASE, "matrix_pdb/pairwise_disp/disp_Hypoxia_vs_WT.csv"))
    d_wl = pd.read_csv(os.path.join(BASE, "matrix_pdb/pairwise_disp/disp_Latent_vs_WT.csv"))
    d_kh = pd.read_csv(os.path.join(BASE, "matrix_pdb/pairwise_disp/disp_KO-Hypoxia_vs_KO.csv"))
    d_kl = pd.read_csv(os.path.join(BASE, "matrix_pdb/pairwise_disp/disp_KO-Latent_vs_KO.csv"))

    mw_rows = [
        ("Fig4m_left", "WT-Hypoxia vs WT-Latent", len(d_wh), len(d_wl), mannwhitneyu(d_wh["displacement"], d_wl["displacement"]).pvalue),
        ("Fig4m_right", "KO-Hypoxia vs KO-Latent (SVD)", len(d_kh), len(d_kl), mannwhitneyu(d_kh["displacement"], d_kl["displacement"]).pvalue),
        ("Fig4n_left", "WT-Hypoxia vs KO-Hypoxia", len(d_wh), len(d_kh), mannwhitneyu(d_wh["displacement"], d_kh["displacement"]).pvalue),
        ("Fig4n_right", "WT-Latent vs KO-Latent (SVD)", len(d_wl), len(d_kl), mannwhitneyu(d_wl["displacement"], d_kl["displacement"]).pvalue),
    ]
    mw_df = pd.DataFrame(mw_rows, columns=["Panel", "Comparison", "n_bins_group1", "n_bins_group2", "two_sided_MannWhitney_P"])
    ws_4l = wb.create_sheet("Fig4l_RMSD_Summary")
    style_sheet_table(ws_4l, sd, start_row=1, freeze=False)
    r0 = len(sd) + 3
    ws_4l.cell(row=r0, column=1, value="Fig. 4m,n Per-Bin Displacement Mann-Whitney U Tests").font = SUBHEADER_FONT
    style_sheet_table(ws_4l, mw_df, start_row=r0 + 1, freeze=False)

    disp_all = pd.DataFrame({
        "bin_index_0based": d_wh["index"].astype(int),
        "start_bp": d_wh["index"].astype(int) * 5000,
        "end_bp": np.minimum((d_wh["index"].astype(int) + 1) * 5000, 4411532),
        "disp_WT_Hypoxia_vs_WT": d_wh["displacement"].round(6),
        "disp_WT_Latent_vs_WT": d_wl["displacement"].round(6),
        "disp_KO_Hypoxia_vs_KO": d_kh["displacement"].round(6),
        "disp_KO_Latent_SVD_vs_KO": d_kl["displacement"].round(6),
    })
    style_sheet_table(wb.create_sheet("Fig4mn_PerBin_Displace"), disp_all)

    out_path = os.path.join(OUT_DIR, "Source_Data_Fig_4.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# EXTENDED DATA FIGURE 1
# ==============================================================================
def build_ext1():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Extended Data Figure 1",
        [
            ("a", "N/A (Gel images)", "Uncropped gel images submitted as separate Source Data Gels PDF", "Submitted separately"),
            ("b", "N/A (Hi-C maps)", "Replicate 1-4 Hi-C contact maps at 10-kb resolution (SRA PRJNA1452606 & GitHub)", "Archived in SRA/GitHub"),
            ("c", "Ext1c_Replicate_Corr", "Pairwise biological replicate correlation metrics (HiCExplorer Pearson r, Spearman rho, P(s) Pearson r, QC summary)", "Complete"),
            ("d", "Ext1d_GC_Content_Skew", "Genome-wide 5-kb GC content (%) and GC skew (G-C)/(G+C) along the 4,411,532-bp M. tuberculosis chromosome", "Complete"),
        ],
    )

    rep_pair = pd.read_csv(os.path.join(REV, "analysis/reproducibility_qc_20261105/replicate_pairwise_metrics.csv"))
    rep_qc = pd.read_csv(os.path.join(REV, "analysis/reproducibility_qc_20261105/replicate_QC_summary.csv"))
    rep_r4 = pd.read_csv(os.path.join(RRES, "R4_comment4/tables/replicate_correlations.csv"))
    ws_1c = wb.create_sheet("Ext1c_Replicate_Corr")
    style_sheet_table(ws_1c, rep_pair, start_row=1, freeze=False)
    r0 = len(rep_pair) + 3
    ws_1c.cell(row=r0, column=1, value="Per-Replicate Hi-C Contact Matrix Correlations (R4 Replicate Analysis)").font = SUBHEADER_FONT
    style_sheet_table(ws_1c, rep_r4, start_row=r0 + 1, freeze=False)
    r1 = r0 + len(rep_r4) + 4
    ws_1c.cell(row=r1, column=1, value="Replicate QC Summary").font = SUBHEADER_FONT
    style_sheet_table(ws_1c, rep_qc, start_row=r1 + 1, freeze=False)

    # GC content and GC skew in 5-kb windows from H37Rv.fa
    seq_parts = []
    with open(os.path.join(BASE, "H37Rv.fa")) as f:
        for line in f:
            if not line.startswith(">"):
                seq_parts.append(line.strip().upper())
    genome = "".join(seq_parts)
    L = len(genome)
    gc_rows = []
    cum_skew = 0.0
    for b in range(0, L, 5000):
        e = min(b + 5000, L)
        sub = genome[b:e]
        g = sub.count("G")
        c = sub.count("C")
        gc_pct = 100.0 * (g + c) / len(sub)
        skew = (g - c) / (g + c) if (g + c) > 0 else 0.0
        cum_skew += skew
        gc_rows.append({
            "bin_index_0based": b // 5000,
            "start_bp": b,
            "end_bp": e,
            "window_len_bp": len(sub),
            "G_count": g,
            "C_count": c,
            "GC_content_pct": round(gc_pct, 4),
            "GC_skew": round(skew, 6),
            "cumulative_GC_skew": round(cum_skew, 6),
        })
    style_sheet_table(wb.create_sheet("Ext1d_GC_Content_Skew"), pd.DataFrame(gc_rows))

    out_path = os.path.join(OUT_DIR, "Source_Data_Extended_Data_Fig_1.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# EXTENDED DATA FIGURE 2
# ==============================================================================
def build_ext2():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Extended Data Figure 2",
        [
            ("a", "Ext2a_Network_Summary", "Exact node (Protein=2,992; DNA=883) and edge (PPI=8,043; DNA-Protein=17,223; DNA-DNA=41) summary counts", "Complete"),
            ("b", "N/A (Network graph)", "Operon-protein interaction network diagram (full network CSVs archived on GitHub)", "Archived on GitHub"),
            ("c", "N/A (Diff Hi-C map)", "Differential Hi-C contact heatmap (napM-KO minus WT; matrices in SRA & GitHub)", "Archived in SRA/GitHub"),
            ("d", "Ext2d_Rep_Alignments", "Pairwise BLAST identity & E-value for all 5 representative homolog species displayed in panel d", "Complete"),
            ("e", "Ext2e_Genus_Dist_303", "Genus-level taxonomic summary of Rv0047c homologs across all 303 bacterial genera", "Complete"),
        ],
    )

    nodes = pd.read_csv(os.path.join(RRES, "R4_comment6/network/full_nodes.csv"))
    edges = pd.read_csv(os.path.join(RRES, "R4_comment6/network/full_edges.csv"))
    n_counts = nodes["type"].value_counts().reset_index()
    n_counts.columns = ["Category", "Count"]
    n_counts.insert(0, "Network_Element", "Node")
    e_counts = edges["interaction_type"].value_counts().reset_index()
    e_counts.columns = ["Category", "Count"]
    e_counts.insert(0, "Network_Element", "Edge")
    style_sheet_table(wb.create_sheet("Ext2a_Network_Summary"), pd.concat([n_counts, e_counts], ignore_index=True))

    df_hom = parse_homologs()
    rep_patterns = [
        "Saccharopolyspora terrae",
        "Gordonia paraffinivorans",
        "KC723",
        "Bacillus subtilis",
        "Streptococcus criceti",
    ]
    rep_dfs = [df_hom[df_hom["organism_name"].str.contains(pat, case=False, na=False)].head(1) for pat in rep_patterns]
    style_sheet_table(wb.create_sheet("Ext2d_Rep_Alignments"), pd.concat(rep_dfs, ignore_index=True))

    genus_df = (
        df_hom.groupby("genus")
        .agg(
            n_homolog_proteins=("subject_id", "count"),
            n_unique_organisms=("organism_name", "nunique"),
            median_identity_pct=("identity_pct", "median"),
            max_identity_pct=("identity_pct", "max"),
            min_e_value=("e_value", "min"),
            median_neg_log10_evalue=("neg_log10_evalue", "median"),
        )
        .reset_index()
        .sort_values(["n_homolog_proteins", "genus"], ascending=[False, True])
        .reset_index(drop=True)
    )
    genus_df["median_identity_pct"] = genus_df["median_identity_pct"].round(3)
    genus_df["max_identity_pct"] = genus_df["max_identity_pct"].round(3)
    genus_df["median_neg_log10_evalue"] = genus_df["median_neg_log10_evalue"].round(3)
    style_sheet_table(wb.create_sheet("Ext2e_Genus_Dist_303"), genus_df)

    out_path = os.path.join(OUT_DIR, "Source_Data_Extended_Data_Fig_2.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# EXTENDED DATA FIGURE 3
# ==============================================================================
def build_ext3():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Extended Data Figure 3",
        [
            ("a", "Ext3a_DEG_KO_vs_WT", "Full limma DEG table for napM-KO vs WT (4,060 genes: 460 Up, 362 Down, 3,238 Stable)", "Complete"),
            ("b", "Ext3b_DEG_vs_Stable_Stat", "Summary statistics for DEG-DEG vs Stable-Stable interaction change amplitude (KO vs WT, n=57,404 matched pairs/group, P=0.00134)", "Complete"),
            ("b", "Ext3b_KO_Pairs", "All 114,808 distance-matched DEG-DEG and Stable-Stable bin pairs (napM-KO vs WT)", "Complete"),
            ("c, e, f", "N/A (Genome tracks)", "Circos RNA-seq/ChIP-seq tracks and representative locus browser views (Rv2629, Rv1195; SRA & BigWig on GitHub)", "Archived in SRA/GitHub"),
            ("d", "Ext3d_ChIP_RNA_4Quad", "4-quadrant ChIP-seq + RNA-seq integration table (4,060 genes; exact display-range counts: Peak-up 65, Peak-down 78, NonPeak-up 394, NonPeak-down 282)", "Complete"),
        ],
    )

    deg_ko = pd.read_csv(os.path.join(RDATA, "rnaseq/KOvsWT_supo_DEG_limma.csv")).rename(columns={"Unnamed: 0": "gene_id"})
    style_sheet_table(wb.create_sheet("Ext3a_DEG_KO_vs_WT"), deg_ko)

    st_ko = pd.read_csv(os.path.join(BASE, "operon_compared_press/2/results/napm_ko_deg_vs_stable_interaction_change.stats.tsv"), sep="\t")
    style_sheet_table(wb.create_sheet("Ext3b_DEG_vs_Stable_Stat"), st_ko)

    p_ko = pd.read_csv(
        os.path.join(BASE, "operon_compared_press/2/results/napm_ko_deg_vs_stable_interaction_change.pairs.tsv"),
        sep="\t",
        usecols=["set_label", "bin1", "bin2", "dist_bin", "group1_contact", "group2_contact", "abs_log2_fc"],
    ).rename(columns={"group1_contact": "contact_WT", "group2_contact": "contact_napM_KO"})
    p_ko["abs_log2_fc"] = p_ko["abs_log2_fc"].round(5)
    write_fast_large_sheet(wb, "Ext3b_KO_Pairs", p_ko)

    # Ext 3d: Exact four_zone_volcano peak overlap
    wb_m = openpyxl.load_workbook(os.path.join(RDATA, "chip_seq_data/41467_2015_BFncomms6829_MOESM46_ESM.xlsx"), read_only=True)
    ws_m = wb_m.active
    peaks_u = sorted({(int(r[5]), int(r[6])) for r in ws_m.iter_rows(values_only=True) if r[0] == "Rv0047c" and r[5] is not None and r[6] is not None})
    wb_m.close()

    genes = {}
    with open(os.path.join(BASE, "H37Rv.gtf")) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "gene":
                continue
            m = re.search(r'gene_id "([^"]+)"', p[8])
            if m:
                genes[m.group(1)] = (p[0], int(p[3]) - 1, int(p[4]), p[6])

    rows_3d = []
    for r in deg_ko.itertuples(index=False):
        gid = r.gene_id
        chrom, gs, ge, strand = genes.get(gid, (None, None, None, None))
        on_peak = False
        if gs is not None:
            for ps, pe in peaks_u:
                if max(gs, ps) < min(ge, pe):
                    on_peak = True
                    break
        reg = str(r.regulate).strip()
        if reg == "Up":
            cat = "Peak_Up" if on_peak else "NonPeak_Up"
        elif reg == "Down":
            cat = "Peak_Down" if on_peak else "NonPeak_Down"
        else:
            cat = "Peak_Stable" if on_peak else "NonPeak_Stable"
        pv = r.p_val if (r.p_val is not None and r.p_val > 0) else 1e-300
        neg_p = -math.log10(pv)
        fc = float(r.avg_log2FC)
        signed_y = (neg_p if on_peak else -neg_p) if fc >= 0 else (neg_p if not on_peak else -neg_p)
        rows_3d.append({
            "gene_id": gid,
            "chrom": chrom,
            "start_0based": gs,
            "end_bp": ge,
            "strand": strand,
            "avg_log2FC": round(fc, 6),
            "p_val": r.p_val,
            "regulate": reg,
            "on_NapM_ChIP_peak": on_peak,
            "quadrant_category": cat,
            "signed_neg_log10_p": round(signed_y, 6),
            "within_plot_xlim_neg5_to_5": (-5.0 <= fc <= 5.0),
        })
    style_sheet_table(wb.create_sheet("Ext3d_ChIP_RNA_4Quad"), pd.DataFrame(rows_3d))

    out_path = os.path.join(OUT_DIR, "Source_Data_Extended_Data_Fig_3.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# EXTENDED DATA FIGURE 4 (Wet-lab template — zero fabricated values!)
# ==============================================================================
def build_ext4():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Extended Data Figure 4",
        [
            ("a, d", "N/A (Schematics)", "Experimental workflows for hypoxic and acid/antibiotic-induced latency-like stress models", "Schematic"),
            ("b, e, g", "N/A (Photos)", "Methylene blue decolorization, Alamar Blue dye reduction, and 10-day spot assay images", "Image panels"),
            ("c", "Ext4c_RTqPCR_FILL_RAW", "TEMPLATE: Raw RT-qPCR biological replicate values for narK2, narX, and dosR (Normoxia vs Hypoxia)", "USER MUST PASTE WET-LAB DATA"),
            ("f", "Ext4f_OD600_FILL_RAW", "TEMPLATE: Raw OD600 measurements over Days 1-6 after transfer to fresh 7H9 broth", "USER MUST PASTE WET-LAB DATA"),
        ],
        notes=[
            "Raw wet-lab bench spreadsheets (RT-qPCR and OD600) were not stored in the computational workspace.",
            "Please paste your raw replicate measurements from GraphPad Prism / lab notebook into the yellow-highlighted cells before submission.",
        ],
    )

    ws_4c = wb.create_sheet("Ext4c_RTqPCR_FILL_RAW")
    ws_4c.cell(row=1, column=1, value="ACTION REQUIRED: Replace TODO cells with exact raw biological replicate values from GraphPad Prism.").font = TODO_FONT
    ws_4c.cell(row=1, column=1).fill = TODO_FILL
    df_4c = pd.DataFrame([
        {"Gene": "narK2", "Condition": "Normoxia", "Replicate_1": "TODO", "Replicate_2": "TODO", "Replicate_3": "TODO", "Mean": "TODO", "SD": "TODO", "Two_tailed_t_test_P": 0.0552},
        {"Gene": "narK2", "Condition": "Hypoxia", "Replicate_1": "TODO", "Replicate_2": "TODO", "Replicate_3": "TODO", "Mean": "TODO", "SD": "TODO", "Two_tailed_t_test_P": 0.0552},
        {"Gene": "narX", "Condition": "Normoxia", "Replicate_1": "TODO", "Replicate_2": "TODO", "Replicate_3": "TODO", "Mean": "TODO", "SD": "TODO", "Two_tailed_t_test_P": 0.0273},
        {"Gene": "narX", "Condition": "Hypoxia", "Replicate_1": "TODO", "Replicate_2": "TODO", "Replicate_3": "TODO", "Mean": "TODO", "SD": "TODO", "Two_tailed_t_test_P": 0.0273},
        {"Gene": "dosR", "Condition": "Normoxia", "Replicate_1": "TODO", "Replicate_2": "TODO", "Replicate_3": "TODO", "Mean": "TODO", "SD": "TODO", "Two_tailed_t_test_P": 0.0089},
        {"Gene": "dosR", "Condition": "Hypoxia", "Replicate_1": "TODO", "Replicate_2": "TODO", "Replicate_3": "TODO", "Mean": "TODO", "SD": "TODO", "Two_tailed_t_test_P": 0.0089},
    ])
    style_sheet_table(ws_4c, df_4c, start_row=3, freeze=False)
    for r in range(4, 10):
        for c in range(3, 8):
            ws_4c.cell(row=r, column=c).fill = TODO_FILL

    ws_4f = wb.create_sheet("Ext4f_OD600_FILL_RAW")
    ws_4f.cell(row=1, column=1, value="ACTION REQUIRED: Replace TODO cells with exact daily OD600 readings (d1-d6) from lab notebook/Prism.").font = TODO_FONT
    ws_4f.cell(row=1, column=1).fill = TODO_FILL
    df_4f = pd.DataFrame([
        {"Day": f"d{d}", "OD600_Replicate_1": "TODO", "OD600_Replicate_2": "TODO", "OD600_Replicate_3": "TODO", "Mean_OD600": "TODO", "SD_OD600": "TODO"}
        for d in range(1, 7)
    ])
    style_sheet_table(ws_4f, df_4f, start_row=3, freeze=False)
    for r in range(4, 10):
        for c in range(2, 7):
            ws_4f.cell(row=r, column=c).fill = TODO_FILL

    out_path = os.path.join(OUT_DIR, "Source_Data_Extended_Data_Fig_4.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# EXTENDED DATA FIGURE 5
# ==============================================================================
def build_ext5():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Extended Data Figure 5",
        [
            ("a", "Ext5a_Hypoxia_COHs_50", "All 50 hypoxia-reconstructed COH operon pairs", "Complete"),
            ("a", "Ext5a_Hypoxia_Matrix_749", "749x749 log(interaction strength) operon-operon contact matrix under WT-hypoxia", "Complete"),
            ("b", "Ext5b_Latent_COHs_36", "All 36 latency-like stress reconstructed COH operon pairs", "Complete"),
            ("b", "Ext5b_Latent_Matrix_749", "749x749 log(interaction strength) operon-operon contact matrix under WT-latent", "Complete"),
            ("c, d", "Ext5cd_COH_GO_NOTE", "Template note: DAVID GO enrichment tables for hypoxia- and latency-reconstructed COHs", "Requires external DAVID table"),
        ],
    )

    h50 = pd.read_csv(os.path.join(BASE, "operon_compared_press/superoperon_pairs_filtered_hypoxia.csv"))
    style_sheet_table(wb.create_sheet("Ext5a_Hypoxia_COHs_50"), h50)

    hm = pd.read_csv(os.path.join(BASE, "operon_interaction_matrix_hypoxia_log.csv"), index_col=0).round(4).reset_index().rename(columns={"index": "operon_id"})
    write_fast_large_sheet(wb, "Ext5a_Hypoxia_Matrix_749", hm)

    l36 = pd.read_csv(os.path.join(BASE, "operon_compared_press/superoperon_pairs_filtered_latent.csv"))
    style_sheet_table(wb.create_sheet("Ext5b_Latent_COHs_36"), l36)

    lm = pd.read_csv(os.path.join(BASE, "operon_interaction_matrix_latent_log.csv"), index_col=0).round(4).reset_index().rename(columns={"index": "operon_id"})
    write_fast_large_sheet(wb, "Ext5b_Latent_Matrix_749", lm)

    ws_cd = wb.create_sheet("Ext5cd_COH_GO_NOTE")
    ws_cd.cell(row=1, column=1, value="TODO: Paste DAVID GO (BP/MF) tables for hypoxia- and latency-reconstructed COHs (panels c, d) if available.").font = TODO_FONT
    ws_cd.cell(row=1, column=1).fill = TODO_FILL
    style_sheet_table(ws_cd, pd.DataFrame(columns=["Condition", "GO_Category", "Term", "Gene_Count", "P_value", "neg_log10_P", "Genes"]), start_row=3, freeze=False)

    out_path = os.path.join(OUT_DIR, "Source_Data_Extended_Data_Fig_5.xlsx")
    wb.save(out_path)
    return out_path


# ==============================================================================
# EXTENDED DATA FIGURE 6
# ==============================================================================
def build_ext6():
    wb = openpyxl.Workbook()
    add_index_sheet(
        wb,
        "Extended Data Figure 6",
        [
            ("a, b", "Ext6ab_DEG_GO_NOTE", "Template note: DAVID/clusterProfiler GO enrichment tables for WT-hypoxia & WT-latent DEGs (full DEG lists in Fig. 3g,h)", "Requires external GO table"),
            ("c", "Ext6c_Saddle_WT", "20x20 circular-distance-normalized mean O/E saddle matrix for WT control (strength=1.293 / 1.30 log2)", "Complete"),
            ("c", "Ext6c_Saddle_WT_Hypoxia", "20x20 mean O/E saddle matrix for WT-hypoxia (strength=0.842 log2)", "Complete"),
            ("c", "Ext6c_Saddle_WT_Latent", "20x20 mean O/E saddle matrix for WT-latent (strength=0.600 log2)", "Complete"),
            ("d", "Ext6d_Saddle_KO", "20x20 mean O/E saddle matrix for napM-KO (strength=1.064 log2)", "Complete"),
            ("d", "Ext6d_Saddle_KO_Hypoxia", "20x20 mean O/E saddle matrix for napM-KO-hypoxia (strength=0.900 log2)", "Complete"),
            ("e", "Ext6e_Seg_Strength", "Segregation strength (log2), jackknife mean/SE/95% CI, pairwise two-sided jackknife z-test P values, and 100 null permutations", "Complete"),
            ("f", "Ext6f_Saddle_Similarity", "Flattened 20x20 saddle Pearson correlation vs WT, WT replicate ceiling (r=0.990), and 100-permutation null max (r=0.210)", "Complete"),
        ],
    )

    ws_ab = wb.create_sheet("Ext6ab_DEG_GO_NOTE")
    ws_ab.cell(row=1, column=1, value="TODO: Paste DAVID/clusterProfiler GO enrichment tables for WT-hypoxia (panel a) and WT-latent (panel b) DEGs if available.").font = TODO_FONT
    ws_ab.cell(row=1, column=1).fill = TODO_FILL
    style_sheet_table(ws_ab, pd.DataFrame(columns=["Comparison", "GO_Category", "Term", "Gene_Count", "P_value", "neg_log10_P", "Genes"]), start_row=3, freeze=False)

    c9 = pd.read_csv(os.path.join(RRES, "R4_comment1_AB_compartment/tables/control9_final_saddle.csv"))
    saddle_map = [
        ("Ext6c_Saddle_WT", "WT", "saddle20q_WT.npy"),
        ("Ext6c_Saddle_WT_Hypoxia", "WT-hypoxia", "saddle20q_WT-hypoxia.npy"),
        ("Ext6c_Saddle_WT_Latent", "WT-latent", "saddle20q_WT-latent.npy"),
        ("Ext6d_Saddle_KO", "napM-KO", "saddle20q_napM-KO.npy"),
        ("Ext6d_Saddle_KO_Hypoxia", "napM-KO-hypoxia", "saddle20q_napM-KO-hypoxia.npy"),
    ]
    for tab, cond, npy in saddle_map:
        row_d = c9[c9["condition"] == cond].iloc[0].to_dict()
        write_saddle_sheet(wb, tab, os.path.join(RRES, "R4_comment1_AB_compartment/data", npy), summary_row=row_d)

    # Ext 6e: Segregation strength + CI95 + pairwise P + 100 shuffles
    c9_ci = c9.copy()
    c9_ci["CI95_lower"] = (c9_ci["strength_log2"] - 1.96 * c9_ci["jackknife_se"]).round(6)
    c9_ci["CI95_upper"] = (c9_ci["strength_log2"] + 1.96 * c9_ci["jackknife_se"]).round(6)
    pw = pd.read_csv(os.path.join(RRES, "R4_comment1_AB_compartment/tables/control9_pairwise_pvalues.csv"))
    shuf = pd.read_csv(os.path.join(RRES, "R4_comment1_AB_compartment/tables/control9_shuffle_strengths.csv")).rename(columns={"Unnamed: 0": "permutation_id"})
    ws_6e = wb.create_sheet("Ext6e_Seg_Strength")
    style_sheet_table(ws_6e, c9_ci, start_row=1, freeze=False)
    r0 = len(c9_ci) + 3
    ws_6e.cell(row=r0, column=1, value="Pairwise Two-Sided Jackknife z-Tests").font = SUBHEADER_FONT
    style_sheet_table(ws_6e, pw, start_row=r0 + 1, freeze=False)
    r1 = r0 + len(pw) + 4
    ws_6e.cell(row=r1, column=1, value="100 Label-Permutation Null Segregation Strengths (log2)").font = SUBHEADER_FONT
    style_sheet_table(ws_6e, shuf, start_row=r1 + 1, freeze=False)

    # Ext 6f: Saddle similarity
    sim = pd.read_csv(os.path.join(RRES, "R4_comment1_AB_compartment/tables/control9_saddle_similarity.csv"))
    style_sheet_table(wb.create_sheet("Ext6f_Saddle_Similarity"), sim)

    out_path = os.path.join(OUT_DIR, "Source_Data_Extended_Data_Fig_6.xlsx")
    wb.save(out_path)
    return out_path


def main():
    builders = [
        ("Fig 1", build_fig1),
        ("Fig 2", build_fig2),
        ("Fig 3", build_fig3),
        ("Fig 4", build_fig4),
        ("Ext Data Fig 1", build_ext1),
        ("Ext Data Fig 2", build_ext2),
        ("Ext Data Fig 3", build_ext3),
        ("Ext Data Fig 4", build_ext4),
        ("Ext Data Fig 5", build_ext5),
        ("Ext Data Fig 6", build_ext6),
    ]
    manifest = []
    for label, fn in builders:
        path = fn()
        size_mb = os.path.getsize(path) / 1e6
        wb = openpyxl.load_workbook(path, read_only=True)
        sheets = wb.sheetnames
        wb.close()
        print(f"[OK] {label:15s} -> {os.path.basename(path):38s} | {size_mb:5.2f} MB | {len(sheets)} tabs: {sheets}")
        manifest.append((label, os.path.basename(path), round(size_mb, 2), ", ".join(sheets)))

    # Write README_Source_Data.txt inside OUT_DIR
    readme_path = os.path.join(OUT_DIR, "README_Source_Data.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("Source Numerical Data Package — NSMB-A53134\n")
        f.write("=========================================\n\n")
        f.write("Format: One Excel (.xlsx) workbook per figure, one panel (or paired subtable) per tab.\n\n")
        for lbl, fn, sz, sh in manifest:
            f.write(f"- {lbl}: {fn} ({sz:.2f} MB)\n  Tabs: {sh}\n")
        f.write("\nItems requiring author bench/external tables before final upload:\n")
        f.write("1. Source_Data_Extended_Data_Fig_4.xlsx: Paste raw RT-qPCR biological replicate values (panel c) and 6-day OD600 readings (panel f) from lab notebook / GraphPad Prism.\n")
        f.write("2. Optional DAVID GO/KEGG summary tabs in Fig. 1 (panels m,n), Extended Data Fig. 5 (panels c,d), and Extended Data Fig. 6 (panels a,b): paste raw DAVID/clusterProfiler output tables from Windows if available.\n")
        f.write("3. Uncropped gel images for Extended Data Fig. 1a: upload separately as a single Source Data Gels PDF.\n")
    print(f"\nWrote manifest: {readme_path}")


if __name__ == "__main__":
    main()

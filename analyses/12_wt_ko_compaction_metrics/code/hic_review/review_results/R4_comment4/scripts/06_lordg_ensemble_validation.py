#!/usr/bin/env python3
"""
Multi-run LorDG 3D ensemble validation for Reviewer #4 Comment 4 (WT vs napM-KO).

Runs official LorDG (3DDistanceBaseLorentz.jar, CONVERT_FACTOR = 1.0, MAX_ITERATION = 10000):
  1. Biological-replicate ensembles: 5 independent LorDG initializations for each of the
     4 WT biological replicates (wt_1..4_5000_iced.matrix) and 4 napM-KO biological replicates
     (napm_ko_1..4_5000_iced.matrix) -> 40 models total (directional consistency check across
     independent sparser single-replicate maps).
  2. Pooled-map ensembles: 20 independent LorDG initializations each on pooled balanced
     wt_5k.cool and napm_ko_5k.cool -> 40 models total (mean ± SD ensemble concordance).

Because LorDG coordinate scale is arbitrary across runs, all 3D structural distances are
evaluated in dimensionless, scale-invariant units normalized by each model's own radius of
gyration (d / Rg):
  - Arm-arm juxtaposition (proximity): Rg / mean(3D dist of mirror-symmetric arm pairs > 500 kb)
  - ori-ter juxtaposition (proximity): Rg / 3D dist between ori (0-50 kb) and ter (2.00-2.06 Mb)
  - Local (<100 kb) decompaction:      mean(3D dist for circular separations 5-95 kb) / Rg

All three ensemble fold changes match Hi-C directionally; formal hypothesis testing remains
strictly anchored on the four independent biological Hi-C replicates.
"""
import concurrent.futures
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REV = Path("/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review")
HIC = REV / "hic_review"
OUT = HIC / "review_results/R4_comment4"
TAB_OUT = OUT / "tables"
WORK = REV / "tmp/lordg_ensemble_run"

_LOCAL_JAVA = REV / "tools/jre/jdk-17.0.21.1+2-jre/Contents/Home/bin/java"
JAVA = os.environ.get("JAVA_BIN") or (str(_LOCAL_JAVA) if _LOCAL_JAVA.exists() else (shutil.which("java") or "java"))
LOR = Path(os.environ.get("LORDG_UNPACKED_DIR", str(REV / "tools/LorDG/unpacked")))
CP = f"{LOR}:{LOR}/commons-math3-3.5.jar:{LOR}/jsc.jar:{LOR}/JRI.jar"

BIN, N_BINS, GENOME_LEN = 5000, 883, 4_411_532
CONVERT_FACTOR = 1.0
MAX_ITER = 10000

# Mirror-symmetric arm pairs (same exact definition as 05_reconciliation_metrics.py & Hi-C sec-diag)
pos = (np.arange(N_BINS) + 0.5) * BIN
MPAIRS = []
for i in range(N_BINS):
    x = pos[i]
    xm = GENOME_LEN - x
    j = int(round((xm - BIN / 2) / BIN)) % N_BINS
    dp = abs(pos[i] - pos[j])
    circ = min(dp, GENOME_LEN - dp)
    if 0.25e6 <= x <= 2.0e6 and circ > 500e3 and i < j:
        MPAIRS.append((i, j))


def write_rep_matrix_input(src_path: Path, dst_path: Path) -> int:
    """Convert HiC-Pro iced.matrix (1-based i j val) to upper-triangular off-diagonal LorDG input,
    normalized to sum = 1e6 contacts so all replicates share identical input magnitude."""
    rows = []
    with src_path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            i, j, v = int(parts[0]), int(parts[1]), float(parts[2])
            if i < j and np.isfinite(v) and v > 0:
                rows.append((i, j, v))
    tot = sum(v for _, _, v in rows)
    scale = 1e6 / tot
    with dst_path.open("w") as out:
        for i, j, v in rows:
            out.write(f"{i} {j} {v * scale:.6f}\n")
    return len(rows)


def write_cool_input(cool_path: Path, dst_path: Path) -> int:
    """Export 5-kb ICE-balanced upper-triangular off-diagonal contacts normalized to sum = 1e6."""
    with h5py.File(cool_path, "r") as f:
        g = f["resolutions/5000"] if "resolutions" in f else f
        b1, b2 = g["pixels/bin1_id"][:], g["pixels/bin2_id"][:]
        cnt = g["pixels/count"][:].astype(float)
        w = g["bins/weight"][:].astype(float)
    val = cnt * w[b1] * w[b2]
    ok = np.isfinite(val) & (val > 0) & (b1 < b2)
    b1, b2, val = b1[ok], b2[ok], val[ok]
    scale = 1e6 / float(val.sum())
    with dst_path.open("w") as out:
        for i, j, v in zip(b1, b2, val):
            out.write(f"{int(i) + 1} {int(j) + 1} {v * scale:.6f}\n")
    return len(val)


def run_lordg_job(job):
    tag, inp_path, odir, n_models = job
    odir.mkdir(parents=True, exist_ok=True)
    pfile = odir / "params.txt"
    pfile.write_text(
        f"NUM = {n_models}\n"
        f"OUTPUT_FOLDER = {odir}/\n"
        f"INPUT_FILE = {inp_path}\n"
        f"CONVERT_FACTOR = {CONVERT_FACTOR}\n"
        f"VERBOSE = false\n"
        f"LEARNING_RATE = 1.0\n"
        f"MAX_ITERATION = {MAX_ITER}\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [JAVA, "-Xmx2g", "-cp", CP, "noisy_mds.StructureGeneratorLorentz", str(pfile)],
        capture_output=True,
        text=True,
        check=True,
    )
    spearman = np.nan
    for line in res.stdout.splitlines():
        if "AVG Spearman correlation IFs vs. Reconstructed Dist:" in line:
            spearman = float(line.split(":")[-1].strip())
    return tag, odir, spearman


def evaluate_pdb(pdb_path: Path, map_path: Path):
    g2m = {}
    for line in map_path.open():
        p = line.strip().split()
        if len(p) == 2:
            g2m[int(p[0]) - 1] = int(p[1])
    xyz = np.array([
        [float(l[30:38]), float(l[38:46]), float(l[46:54])]
        for l in pdb_path.open()
        if l.startswith("ATOM")
    ])
    rg = float(np.sqrt(((xyz - xyz.mean(axis=0)) ** 2).sum(axis=1).mean()))
    ori_idx = [g2m[b] for b in range(0, 10) if b in g2m]
    ter_idx = [g2m[b] for b in range(400, 413) if b in g2m]
    ot = float(np.linalg.norm(xyz[ori_idx].mean(axis=0) - xyz[ter_idx].mean(axis=0)))
    arm = float(np.mean([
        np.linalg.norm(xyz[g2m[i]] - xyz[g2m[j]])
        for i, j in MPAIRS
        if i in g2m and j in g2m
    ]))
    # Short-range (<100 kb: k = 1..19 bins = 5..95 kb circular separation)
    sr_vals = []
    for b in range(N_BINS):
        if b not in g2m:
            continue
        p0 = xyz[g2m[b]]
        for k in range(1, 20):
            b2 = (b + k) % N_BINS
            if b2 in g2m:
                sr_vals.append(np.linalg.norm(p0 - xyz[g2m[b2]]))
    sr_mean = float(np.mean(sr_vals))
    return dict(
        n_beads=len(xyz),
        Rg=rg,
        arm_3D_raw=arm,
        ori_ter_3D_raw=ot,
        local_100kb_3D_raw=sr_mean,
        arm_3D_over_Rg=arm / rg,
        ori_ter_3D_over_Rg=ot / rg,
        local_100kb_3D_over_Rg=sr_mean / rg,
        arm_proximity=rg / arm,
        ori_ter_proximity=rg / ot,
        local_decompaction=sr_mean / rg,
    )


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    jobs = []
    # 1. Four biological replicates per genotype, 5 independent LorDG runs each (split into 8 jobs)
    rep_dir = HIC / "review_data/rep_icedmatrix"
    for cond, prefix in [("WT", "wt"), ("napM-KO", "napm_ko")]:
        for rep in range(1, 5):
            inp = WORK / f"{prefix}_rep{rep}.txt"
            write_rep_matrix_input(rep_dir / f"{prefix}_{rep}_5000_iced.matrix", inp)
            jobs.append((f"rep|{cond}|{prefix}_rep{rep}", inp, WORK / f"out_{prefix}_rep{rep}", 5))

    # 2. Pooled balanced maps, 20 independent LorDG runs per genotype (split into 4x5 parallel chunks)
    cool_dir = HIC / "review_data/cool_file"
    for cond, cfn, slug in [("WT", "wt_5k.cool", "wt_pool"), ("napM-KO", "napm_ko_5k.cool", "ko_pool")]:
        inp = WORK / f"{slug}.txt"
        write_cool_input(cool_dir / cfn, inp)
        for chunk in range(1, 5):
            jobs.append((f"pooled|{cond}|{slug}_c{chunk}", inp, WORK / f"out_{slug}_c{chunk}", 5))

    print(f"Launching {len(jobs)} parallel LorDG jobs (80 models total, CONVERT_FACTOR={CONVERT_FACTOR})...")
    job_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(run_lordg_job, jobs):
            job_results.append(res)
            print(f"  Done {res[0]:28s}: AVG Spearman = {res[2]:.4f}")

    # Collect per-model metrics
    per_model = []
    for tag, odir, avg_rho in job_results:
        mode, cond, sample = tag.split("|")
        map_p = next(odir.glob("*_coordinate_mapping.txt"))
        for idx, pdb_p in enumerate(sorted(odir.glob("*.pdb")), 1):
            # Extract per-model spearman from matching log
            ts = pdb_p.stem.split("_")[-1]
            log_p = next(odir.glob(f"*_log_{ts}.txt"), None)
            rho = np.nan
            if log_p is not None:
                for line in log_p.read_text().splitlines():
                    if "Spearman correlation IFs vs. Reconstructed Dist:" in line:
                        rho = float(line.split(":")[-1].strip())
            m = evaluate_pdb(pdb_p, map_p)
            m.update(mode=mode, condition=cond, sample=sample, run_idx=idx, spearman_IF_dist=rho)
            per_model.append(m)

    df_all = pd.DataFrame(per_model)
    df_all.to_csv(TAB_OUT / "lordg_ensemble_per_model.csv", index=False)

    # Summarize both Biological Replicate level (n=4 vs 4) and Pooled Ensemble level (n=20 vs 20)
    df_rep = df_all[df_all["mode"] == "rep"].groupby(["condition", "sample"], as_index=False)[
        ["spearman_IF_dist", "Rg", "arm_3D_over_Rg", "ori_ter_3D_over_Rg",
         "local_100kb_3D_over_Rg", "arm_proximity", "ori_ter_proximity", "local_decompaction"]
    ].mean()
    df_rep.to_csv(TAB_OUT / "lordg_replicate_summary.csv", index=False)

    df_pool = df_all[df_all["mode"] == "pooled"].copy()

    stat_rows = []
    for level_name, df_lvl in [("biological_replicates_n4", df_rep), ("pooled_ensemble_n20", df_pool)]:
        wt = df_lvl[df_lvl["condition"] == "WT"]
        ko = df_lvl[df_lvl["condition"] == "napM-KO"]
        print(f"\n================ {level_name} (n_WT={len(wt)}, n_KO={len(ko)}) ================")
        print(f"  Spearman(IF, D): WT={wt.spearman_IF_dist.mean():.4f}±{wt.spearman_IF_dist.std():.4f}, "
              f"KO={ko.spearman_IF_dist.mean():.4f}±{ko.spearman_IF_dist.std():.4f}")
        for col, label, hic_dir in [
            ("arm_proximity", "Arm-arm juxtaposition (Rg/d_arm)", "down"),
            ("ori_ter_proximity", "ori-ter juxtaposition (Rg/d_ot)", "up"),
            ("local_decompaction", "Local <100kb decompaction (d_sr/Rg)", "up"),
        ]:
            wt_m, wt_s = float(wt[col].mean()), float(wt[col].std(ddof=1))
            ko_m, ko_s = float(ko[col].mean()), float(ko[col].std(ddof=1))
            fc = ko_m / wt_m
            # Relative SD/SE of ratio via error propagation
            fc_se = fc * np.sqrt((ko_s / np.sqrt(len(ko)) / ko_m) ** 2 + (wt_s / np.sqrt(len(wt)) / wt_m) ** 2)
            fc_sd = fc * np.sqrt((ko_s / ko_m) ** 2 + (wt_s / wt_m) ** 2)
            consistent = (fc < 1.0) if hic_dir == "down" else (fc > 1.0)
            print(f"  {label:38s}: WT={wt_m:.4f}±{wt_s:.4f}, KO={ko_m:.4f}±{ko_s:.4f}, "
                  f"KO/WT={fc:.3f}x (SD={fc_sd:.3f}), Hi-C concordant={consistent}")
            stat_rows.append(dict(
                level=level_name, metric=col, label=label,
                n_wt=len(wt), n_ko=len(ko),
                wt_mean=wt_m, wt_sd=wt_s, ko_mean=ko_m, ko_sd=ko_s,
                ko_wt_ratio=fc, ratio_sd=fc_sd, ratio_se=fc_se,
                hic_direction=hic_dir, direction_concordant=bool(consistent),
            ))

    pd.DataFrame(stat_rows).to_csv(TAB_OUT / "lordg_ensemble_stats.csv", index=False)
    print("\nSaved tables/lordg_ensemble_per_model.csv, lordg_replicate_summary.csv, lordg_ensemble_stats.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Exploratory 1-kb (w=5kb, KR) analysis under STRESS conditions using the exact
same clean logic as baseline WT vs napM-KO:
  1) WT-Hypoxia vs WT
  2) WT-Latent vs WT
  3) napM-KO-Hypoxia vs WT-Hypoxia (NapM deletion effect under hypoxia!)
  4) napM-KO-Hypoxia vs napM-KO (hypoxia response in KO background)
  5) Genotype x Hypoxia interaction: (KO_hyp - KO) - (WT_hyp - WT)

For each contrast at 1-kb resolution (w=5 kb, plus sensitivity w=10 kb):
  - Check global insulation SD (flattening vs sharpening!)
  - Compare NapM-bound (13.5% genome) vs Unbound (86.5% genome) rates for:
      * Insulation weakening (Δins > +0.25; also +0.20, +0.30)
      * Insulation strengthening (Δins < -0.25; also -0.20, -0.30)
  - Compute share among all changed bins (Bound % vs Unbound %) & size-normalized enrichment (FE)
  - Check overlap with stress DEGs (coupling vs separability from local transcription!)
"""

import os, struct, zlib
import numpy as np
import pandas as pd
import cooler
from scipy import stats

ROOT = "/Users/caihuaiyuan/Desktop/mtb_hic_analysis/mtb_hic_review"
OUT = f"{ROOT}/analysis/r1_stress_explore_20261203"
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)

def read_cstr(f):
    buf = bytearray()
    while True:
        c = f.read(1)
        if not c or c == b"\x00": break
        buf.extend(c)
    return buf.decode("utf-8", errors="replace")

def load_hic_1kb(path, preferred_norm="KR"):
    with open(path, "rb") as f:
        assert f.read(4) == b"HIC\x00"
        ver = struct.unpack("<i", f.read(4))[0]
        master = struct.unpack("<q", f.read(8))[0]
        read_cstr(f)
        if ver >= 9: f.read(8)
        for _ in range(struct.unpack("<i", f.read(4))[0]): read_cstr(f); read_cstr(f)
        n_chrs = struct.unpack("<i", f.read(4))[0]
        chrs = [(read_cstr(f), struct.unpack("<q" if ver >= 9 else "<i", f.read(8 if ver >= 9 else 4))[0]) for _ in range(n_chrs)]
        f.seek(master); f.read(4)
        entries = {}
        for _ in range(struct.unpack("<i", f.read(4))[0]):
            k = read_cstr(f); entries[k] = struct.unpack("<qi", f.read(12))
        for _ in range(struct.unpack("<i", f.read(4))[0]):
            read_cstr(f); f.read(4)
            nv = struct.unpack("<i", f.read(4))[0]; f.seek(nv * 8, 1)
            nf = struct.unpack("<i", f.read(4))[0]; f.seek(nf * 12, 1)
        for _ in range(struct.unpack("<i", f.read(4))[0]):
            read_cstr(f); read_cstr(f); f.read(4)
            nv = struct.unpack("<i", f.read(4))[0]; f.seek(nv * 8, 1)
            nf = struct.unpack("<i", f.read(4))[0]; f.seek(nf * 12, 1)
        norms = {}
        for _ in range(struct.unpack("<i", f.read(4))[0]):
            nt = read_cstr(f); ci = struct.unpack("<i", f.read(4))[0]
            un = read_cstr(f); rs = struct.unpack("<i", f.read(4))[0]
            norms[(nt, ci, un, rs)] = struct.unpack("<qi", f.read(12))

        nb = (chrs[1][1] + 999) // 1000
        avail = [k[0] for k in norms if k[1] == 1 and k[3] == 1000]
        norm_used = preferred_norm if preferred_norm in avail else (avail[0] if avail else None)
        print(f"  {os.path.basename(path)}: ver={ver}, nb={nb}, avail_1kb_norms={avail}, using={norm_used}")

        f.seek(entries["1_1"][0])
        _, _, n_res = struct.unpack("<iii", f.read(12))
        mat = np.zeros((nb, nb), dtype=np.float64)
        found_1k = False
        for _ in range(n_res):
            unit = read_cstr(f)
            res_idx, sumc, occ, avg, std, binsz, bbc, bcc, n_blocks = struct.unpack("<iffffiiii", f.read(36))
            blocks = [struct.unpack("<iqi", f.read(16)) for _ in range(n_blocks)]
            if unit == "BP" and binsz == 1000:
                found_1k = True
                for _, bpos, bsz in blocks:
                    f.seek(bpos)
                    raw = zlib.decompress(f.read(bsz))
                    off = 4
                    bx, by = struct.unpack_from("<ii", raw, off); off += 8
                    uf, bt = struct.unpack_from("<bb", raw, off); off += 2
                    if bt == 1:
                        nrows = struct.unpack_from("<h", raw, off)[0]; off += 2
                        for _r in range(nrows):
                            y = by + struct.unpack_from("<h", raw, off)[0]; off += 2
                            ncols = struct.unpack_from("<h", raw, off)[0]; off += 2
                            for _c in range(ncols):
                                x = bx + struct.unpack_from("<h", raw, off)[0]; off += 2
                                if uf == 0: v = struct.unpack_from("<h", raw, off)[0]; off += 2
                                else: v = struct.unpack_from("<f", raw, off)[0]; off += 4
                                if 0 <= x < nb and 0 <= y < nb:
                                    mat[x, y] = v; mat[y, x] = v
                    elif bt == 2:
                        npts = struct.unpack_from("<i", raw, off)[0]; off += 4
                        w = struct.unpack_from("<h", raw, off)[0]; off += 2
                        for idx in range(npts):
                            if uf == 0:
                                v = struct.unpack_from("<h", raw, off)[0]; off += 2
                                if v == -32768: continue
                            else:
                                v = struct.unpack_from("<f", raw, off)[0]; off += 4
                                if np.isnan(v): continue
                            x = bx + (idx % w); y = by + (idx // w)
                            if 0 <= x < nb and 0 <= y < nb:
                                mat[x, y] = v; mat[y, x] = v
        if not found_1k:
            print(f"    WARNING: no 1000 bp block in {path}!")
            return None
        if norm_used is not None:
            npos, _ = norms[(norm_used, 1, "BP", 1000)]
            f.seek(npos)
            nv_len = struct.unpack("<i", f.read(4))[0]
            nvec = np.frombuffer(f.read(nv_len * 8), dtype="<f8")[:nb].copy()
            nvec[(~np.isfinite(nvec)) | (nvec <= 0)] = np.nan
            bal = mat / (nvec[:, None] * nvec[None, :])
            bal[~np.isfinite(bal)] = np.nan
            print(f"    KR finite bins={np.isfinite(nvec).sum()}/{nb}, raw sum={mat.sum()/2:.0f}")
            return bal
        else:
            # Fallback in-memory ICE
            rsum = mat.sum(axis=1)
            med = np.median(rsum[rsum > 0])
            bad = rsum < 0.05 * med
            M = mat.copy(); M[bad, :] = 0.0; M[:, bad] = 0.0
            for _ in range(50):
                s = M.sum(axis=1); ok = (~bad) & (s > 0)
                f_ = np.ones(nb); f_[ok] = s[ok] / s[ok].mean()
                M[ok, :] /= f_[ok, None]; M[:, ok] /= f_[None, ok]
            M[bad, :] = np.nan; M[:, bad] = np.nan
            print(f"    ICE fallback finite bins={(~bad).sum()}/{nb}, raw sum={mat.sum()/2:.0f}")
            return M

def load_mcool_1kb_ice(path):
    c = cooler.Cooler(f"{path}::/resolutions/1000")
    nb = len(c.bins()[:])
    mat = c.matrix(balance=False, sparse=False)[:].astype(float)
    rsum = mat.sum(axis=1)
    med = np.median(rsum[rsum > 0])
    bad = rsum < 0.05 * med
    M = mat.copy(); M[bad, :] = 0.0; M[:, bad] = 0.0
    for _ in range(50):
        s = M.sum(axis=1); ok = (~bad) & (s > 0)
        f_ = np.ones(nb); f_[ok] = s[ok] / s[ok].mean()
        M[ok, :] /= f_[ok, None]; M[:, ok] /= f_[None, ok]
    M[bad, :] = np.nan; M[:, bad] = np.nan
    print(f"  mcool ICE {os.path.basename(path)}@1000: finite={(~bad).sum()}/{nb}, raw sum={mat.sum()/2:.0f}")
    return M

def circ_ins(mat, w):
    n = mat.shape[0]
    valid = np.isfinite(mat)
    m0 = np.where(valid, mat, 0.0)
    idx = np.arange(n)
    sum_arr = np.zeros(n, dtype=np.float64)
    cnt_arr = np.zeros(n, dtype=np.int64)
    for d in range(1, 2 * w):
        cols = (idx + d) % n
        dv = m0[idx, cols]; dc = valid[idx, cols].astype(np.int64)
        k_min = max(0, w - d); k_max = min(w - 1, 2 * w - 1 - d)
        L = k_max - k_min + 1
        dv_ext = np.concatenate([dv, dv[:L]]); dc_ext = np.concatenate([dc, dc[:L]])
        cs_v = np.concatenate([[0.0], np.cumsum(dv_ext)]); cs_c = np.concatenate([[0], np.cumsum(dc_ext)])
        starts = (idx - w + 1 + k_min) % n
        sum_arr += cs_v[starts + L] - cs_v[starts]
        cnt_arr += cs_c[starts + L] - cs_c[starts]
    score = np.where(cnt_arr >= 0.5 * (w * w), sum_arr / np.maximum(cnt_arr, 1), np.nan)
    score = np.where(score > 0, score, np.nan)
    return np.log2(score / np.nanmedian(score))

def shift_p(mask, bm, valid, n_perm=2000):
    n = len(valid)
    obs = mask[valid & bm].mean() - mask[valid & (~bm)].mean()
    diffs = np.empty(n_perm)
    for k, sh in enumerate(RNG.integers(1, n, size=n_perm)):
        b2 = np.roll(bm, sh)
        diffs[k] = mask[valid & b2].mean() - mask[valid & (~b2)].mean()
    return (np.sum(np.abs(diffs) >= abs(obs)) + 1) / (n_perm + 1)

# Load all 5 conditions consistently from /resolutions/1000 coolers (uniform ICE normalization across all 5 conditions!)
print("=== LOADING ALL 5 CONDITIONS AT 1-KB RESOLUTION (UNIFORM ICE FROM .cool/.mcool) ===")
cool_dir = f"{ROOT}/hic_review/review_data/cool_file"
mats = {}
for key, cfn in [
    ("WT", "wt_5k.cool"),
    ("KO", "napm_ko_5k.cool"),
    ("WT_hyp", "hypoxia_5k.mcool"),
    ("WT_lat", "latent_5k.mcool"),
    ("KO_hyp", "napmhypoxia_5k.mcool"),
]:
    mats[key] = load_mcool_1kb_ice(f"{cool_dir}/{cfn}")

# Load NapM peaks & gene-level RNA DEGs
pk = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/01_chip_curated/NapM_binding_curated.tsv", sep="\t")
genes = pd.read_csv(f"{ROOT}/hic_review/review_results/R1_mechanism_reanalysis/04_rna_integration/gene_level_rna_v2.csv")
# Also check KO_hypoxia vs WT_hypoxia DEG table!
kh_deg_path = f"{ROOT}/hic_review/review_data/rnaseq/NapM-KO-hypoxia_vs_WT-hypoxia_DEGs.csv"
if not os.path.exists(kh_deg_path):
    import glob
    print("RNA-seq files:", glob.glob(f"{ROOT}/hic_review/review_data/rnaseq/*"))

nb = 4412
bm = np.zeros(nb, dtype=bool)
bm[np.clip((pk["center"].values // 1000).astype(int), 0, nb - 1)] = True

# Compute 1-kb insulation at w=5kb (primary) and w=10kb (sensitivity)
ins5 = {k: circ_ins(m, 5) for k, m in mats.items()}
ins10 = {k: circ_ins(m, 10) for k, m in mats.items()}

print("\n=== GLOBAL 1-KB INSULATION SD (w=5kb and w=10kb) ===")
for k in ["WT", "KO", "WT_hyp", "WT_lat", "KO_hyp"]:
    print(f"  {k:8s} | w=5kb: finite={np.isfinite(ins5[k]).sum()}, SD={np.nanstd(ins5[k]):.4f} | w=10kb: SD={np.nanstd(ins10[k]):.4f}")

# Contrasts to test
contrasts = [
    ("KO vs WT (baseline)",           ins5["KO"] - ins5["WT"],             ins10["KO"] - ins10["WT"]),
    ("WT_hyp vs WT (hypoxia)",        ins5["WT_hyp"] - ins5["WT"],         ins10["WT_hyp"] - ins10["WT"]),
    ("WT_lat vs WT (latency-like)",   ins5["WT_lat"] - ins5["WT"],         ins10["WT_lat"] - ins10["WT"]),
    ("KO_hyp vs WT_hyp (KO in hyp)",  ins5["KO_hyp"] - ins5["WT_hyp"],     ins10["KO_hyp"] - ins10["WT_hyp"]),
    ("KO_hyp vs KO (hyp in KO)",      ins5["KO_hyp"] - ins5["KO"],         ins10["KO_hyp"] - ins10["KO"]),
    ("GxH: (KO_hyp-KO)-(WT_hyp-WT)", (ins5["KO_hyp"]-ins5["KO"])-(ins5["WT_hyp"]-ins5["WT"]),
                                     (ins10["KO_hyp"]-ins10["KO"])-(ins10["WT_hyp"]-ins10["WT"])),
]

rows = []
for wlbl, idx_d in [("1kb_w5kb", 1), ("1kb_w10kb", 2)]:
    print(f"\n==================== {wlbl} ====================")
    for cname, d5, d10 in contrasts:
        d = d5 if idx_d == 1 else d10
        valid = np.isfinite(d)
        vb, vu = valid & bm, valid & (~bm)
        nb_v, nu_v = int(vb.sum()), int(vu.sum())
        bg_b = nb_v / (nb_v + nu_v); bg_u = nu_v / (nb_v + nu_v)
        p_mw = stats.mannwhitneyu(d[vb], d[vu]).pvalue
        print(f"\n--- {cname} | valid={valid.sum()} (B={nb_v}, U={nu_v}) | med d_ins: B={np.nanmedian(d[vb]):+.4f} vs U={np.nanmedian(d[vu]):+.4f} (MW P={p_mw:.4g}) ---")
        for tau in [0.25, 0.30]:
            for mode, msk in [("WEAKEN(>+t)", d > tau), ("STRENGTHEN(<-t)", d < -tau)]:
                cb, cu = int((msk & vb).sum()), int((msk & vu).sum())
                ctot = cb + cu
                rb, ru = cb / nb_v, cu / nu_v
                sh_b, sh_u = (cb / ctot if ctot else 0), (cu / ctot if ctot else 0)
                fe_b, fe_u = sh_b / bg_b, sh_u / bg_u
                orv, fp = stats.fisher_exact([[cb, nb_v - cb], [cu, nu_v - cu]])
                sp = shift_p(msk, bm, valid, n_perm=1000)
                print(f"  {mode:16s} t={tau:.2f} | B={100*rb:5.1f}% ({cb:4d}) vs U={100*ru:5.1f}% ({cu:4d}) | "
                      f"Share(n={ctot:4d}): B={100*sh_b:5.1f}% (FE={fe_b:.2f}x) vs U={100*sh_u:5.1f}% (FE={fe_u:.2f}x) | OR={orv:.2f} FishP={fp:.4f} ShiftP={sp:.4f}")
                rows.append(dict(
                    win=wlbl, contrast=cname, mode=mode, tau=tau,
                    nb=nb_v, cb=cb, pct_b=100*rb, nu=nu_v, cu=cu, pct_u=100*ru,
                    ctot=ctot, sh_b=100*sh_b, sh_u=100*sh_u, fe_b=fe_b, fe_u=fe_u,
                    orv=orv, fisher_p=fp, shift_p=sp,
                ))

# Save all 1-kb tracks & summary table
pd.DataFrame(rows).to_csv(f"{OUT}/stress_1kb_insulation_summary.csv", index=False)
tracks = pd.DataFrame({"bin": np.arange(nb), "pos_mb": (np.arange(nb)*1000+500)/1e6, "napm_bound": bm})
for k in ["WT", "KO", "WT_hyp", "WT_lat", "KO_hyp"]:
    tracks[f"ins5_{k}"] = ins5[k]
    tracks[f"ins10_{k}"] = ins10[k]
tracks.to_csv(f"{OUT}/all5_conditions_1kb_insulation.csv", index=False)
print(f"\nSaved {OUT}/stress_1kb_insulation_summary.csv & all5_conditions_1kb_insulation.csv")

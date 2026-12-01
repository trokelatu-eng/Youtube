"""Round 7 Phase 1: Reproducible structural anatomy of Arcus Grid.

Uses research/recording_all_validation.json without modifying any validated source files.
Reports exact subset sizes (576 all / 563 strict) for every test.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261201
N_PERM = 2000
N_PERM_MAT = 150

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r7_anatomy_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_7_Bericht.txt"


def mutual_info(xs: list, ys: list) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((v / n) * math.log2((v * n) / (cx[x] * cy[y])) for (x, y), v in cxy.items())


def mi_perm_test(xs: list, ys: list, n_perm: int, rng: random.Random) -> dict:
    n = len(xs)
    if n == 0:
        return {"obs": 0.0, "null_mean": 0.0, "null_sd": 0.0, "z": 0.0, "p_ge": 1.0}
    ux = {v: i for i, v in enumerate(dict.fromkeys(xs))}
    uy = {v: i for i, v in enumerate(dict.fromkeys(ys))}
    kx, ky = len(ux), len(uy)
    xi = [ux[v] for v in xs]
    yi = [uy[v] for v in ys]
    cx = [0] * kx
    cy = [0] * ky
    for a, b in zip(xi, yi):
        cx[a] += 1
        cy[b] += 1
    # Precompute log2((c * n) / (cx[a] * cy[b])) / n? Even simpler: fast table over flat kxy
    inv_n = 1.0 / n
    log2 = math.log2
    base_xy = [log2(n / (cx[a] * cy[b])) for a in range(kx) for b in range(ky)]

    def fast_mi(y_seq: list[int]) -> float:
        cxy = [0] * (kx * ky)
        for a, b in zip(xi, y_seq):
            cxy[a * ky + b] += 1
        total = 0.0
        for idx, v in enumerate(cxy):
            if v:
                total += v * (log2(v) + base_xy[idx])
        return total * inv_n

    obs = fast_mi(yi)
    y_work = list(yi)
    vals = []
    for _ in range(n_perm):
        rng.shuffle(y_work)
        vals.append(fast_mi(y_work))
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var)
    z = (obs - mean) / sd if sd > 0 else 0.0
    p_ge = (sum(1 for v in vals if v >= obs) + 1) / (len(vals) + 1)
    return {"obs": round(obs, 6), "null_mean": round(mean, 6), "null_sd": round(sd, 6), "z": round(z, 3), "p_ge": round(p_ge, 6)}


def jacobi_top_eigenvalues(mat: list[list[float]], max_sweeps: int = 25) -> list[float]:
    """Return sorted descending eigenvalues of a real symmetric matrix using cyclic Jacobi sweeps."""
    n = len(mat)
    a = [row[:] for row in mat]
    for _ in range(max_sweeps):
        off_sum = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-11:
                    continue
                off_sum += abs(apq)
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for i in range(n):
                    if i != p and i != q:
                        aip, aiq = a[i][p], a[i][q]
                        a[i][p] = a[p][i] = c * aip - s * aiq
                        a[i][q] = a[q][i] = s * aip + c * aiq
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
        if off_sum < 1e-9:
            break
    return sorted((max(0.0, a[i][i]) for i in range(n)), reverse=True)


def singular_values_from_counts(rows: list, cols: list, row_labels: list, col_labels: list) -> list[float]:
    """Compute singular values of the standardized residual matrix (O - E) / sqrt(E) or raw count matrix."""
    r_idx = {k: i for i, k in enumerate(row_labels)}
    c_idx = {k: j for j, k in enumerate(col_labels)}
    nr, nc = len(row_labels), len(col_labels)
    mat = [[0.0] * nc for _ in range(nr)]
    for r, c in zip(rows, cols):
        mat[r_idx[r]][c_idx[c]] += 1.0
    # Compute A * A^T (nr x nr)
    gram = [[0.0] * nr for _ in range(nr)]
    for i in range(nr):
        for j in range(i, nr):
            s = sum(mat[i][k] * mat[j][k] for k in range(nc))
            gram[i][j] = gram[j][i] = s
    eigs = jacobi_top_eigenvalues(gram)
    return [round(math.sqrt(e), 4) for e in eigs]


def standardized_residual_singular_values(rows: list, cols: list, row_labels: list, col_labels: list) -> list[float]:
    """Compute singular values of Pearson residual matrix (O_ij - E_ij) / sqrt(E_ij)."""
    r_idx = {k: i for i, k in enumerate(row_labels)}
    c_idx = {k: j for j, k in enumerate(col_labels)}
    nr, nc = len(row_labels), len(col_labels)
    n = len(rows)
    obs = [[0.0] * nc for _ in range(nr)]
    rc = [0.0] * nr
    cc = [0.0] * nc
    for r, c in zip(rows, cols):
        ri, ci = r_idx[r], c_idx[c]
        obs[ri][ci] += 1.0
        rc[ri] += 1.0
        cc[ci] += 1.0
    res = [[0.0] * nc for _ in range(nr)]
    for i in range(nr):
        for j in range(nc):
            exp = (rc[i] * cc[j]) / n if n else 0.0
            if exp > 0:
                res[i][j] = (obs[i][j] - exp) / math.sqrt(exp)
    gram = [[0.0] * nr for _ in range(nr)]
    for i in range(nr):
        for j in range(i, nr):
            s = sum(res[i][k] * res[j][k] for k in range(nc))
            gram[i][j] = gram[j][i] = s
    eigs = jacobi_top_eigenvalues(gram)
    return [round(math.sqrt(e), 4) for e in eigs]


def bipartite_stats(left_vals: list[str], right_vals: list[str]) -> dict:
    adj = defaultdict(set)
    edge_counts = Counter(zip(left_vals, right_vals))
    for l, r in edge_counts:
        ln, rn = f"L:{l}", f"R:{r}"
        adj[ln].add(rn)
        adj[rn].add(ln)
    seen = set()
    comps = []
    for node in adj:
        if node in seen:
            continue
        stack = [node]
        comp = []
        seen.add(node)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    left_nodes = [n for n in adj if n.startswith("L:")]
    right_nodes = [n for n in adj if n.startswith("R:")]
    return {
        "n_events": len(left_vals),
        "unique_edges": len(edge_counts),
        "n_left": len(left_nodes),
        "n_right": len(right_nodes),
        "n_components": len(comps),
        "component_sizes_top10": [len(c) for c in comps[:10]],
        "isolated_1_to_1_edges": sum(1 for c in comps if len(c) == 2),
        "left_degree_dist": dict(sorted(Counter(len(adj[n]) for n in left_nodes).items())),
        "right_degree_dist": dict(sorted(Counter(len(adj[n]) for n in right_nodes).items())),
    }


def main() -> None:
    rng = random.Random(SEED)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    records = data["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]
    assert len(records) == 576
    assert len(strict) == 563

    results: dict = {
        "seed": SEED,
        "n_perm": N_PERM,
        "dataset_counts": {"all": len(records), "strict": len(strict)},
    }

    # 1. Pairwise MI & Z-scores (ALL 576 for XY/pos/blk; STRICT 563 for color-involving checks)
    def extract_cols(rows: list[dict]) -> dict[str, list]:
        return {
            "Mcol": [r["morse"][0] for r in rows],
            "Mrow": [r["morse"][1] for r in rows],
            "Mclr": [r["morse"][2] for r in rows],
            "Mxy": [r["morse"][:2] for r in rows],
            "Mfull": [r["morse"] for r in rows],
            "Vcol": [r["visual"][0] for r in rows],
            "Vrow": [r["visual"][1] for r in rows],
            "Vclr": [r["visual"][2] for r in rows],
            "Vxy": [r["visual"][:2] for r in rows],
            "Vfull": [r["visual"] for r in rows],
            "pos": [r["position"] for r in rows],
            "blk16": [(r["video"] - 1) // 16 for r in rows],
        }

    cols_all = extract_cols(records)
    cols_strict = extract_cols(strict)

    xy_pairs = [
        ("Mcol", "Vcol"), ("Mcol", "Vrow"), ("Mcol", "Vclr"), ("Mcol", "Vxy"),
        ("Mrow", "Vcol"), ("Mrow", "Vrow"), ("Mrow", "Vclr"), ("Mrow", "Vxy"),
        ("Mxy", "Vcol"), ("Mxy", "Vrow"), ("Mxy", "Vclr"), ("Mxy", "Vxy"),
        ("Vcol", "Vrow"), ("Vxy", "Vclr"),
        ("Mrow", "blk16"), ("Mcol", "blk16"), ("Vrow", "blk16"), ("Vcol", "blk16"),
        ("Mcol", "pos"), ("Mrow", "pos"), ("Vcol", "pos"), ("Vrow", "pos"), ("Vclr", "pos"),
    ]
    strict_pairs = [
        ("Mclr", "Vcol"), ("Mclr", "Vrow"), ("Mclr", "Vclr"), ("Mclr", "Vxy"),
        ("Mclr", "Mcol"), ("Mclr", "Mrow"), ("Mclr", "pos"), ("Mclr", "blk16"),
        ("Mfull", "Vfull"),
    ]

    pairwise_all = {}
    for k1, k2 in xy_pairs:
        pairwise_all[f"{k1}<->{k2}"] = mi_perm_test(cols_all[k1], cols_all[k2], N_PERM, rng)

    pairwise_strict = {}
    for k1, k2 in strict_pairs + [("Mcol", "Vxy"), ("Mrow", "Vxy"), ("Mxy", "Vxy")]:
        pairwise_strict[f"{k1}<->{k2}"] = mi_perm_test(cols_strict[k1], cols_strict[k2], N_PERM, rng)

    results["pairwise_mi_all_576"] = pairwise_all
    results["pairwise_mi_strict_563"] = pairwise_strict

    # 2. Cross-lag MI (lag -6..+6) on all 576
    cross_lag = {}
    for lag in range(-6, 7):
        if lag >= 0:
            mc = cols_all["Mcol"][:len(records) - lag]
            mxy = cols_all["Mxy"][:len(records) - lag]
            vxy = cols_all["Vxy"][lag:]
        else:
            mc = cols_all["Mcol"][-lag:]
            mxy = cols_all["Mxy"][-lag:]
            vxy = cols_all["Vxy"][:len(records) + lag]
        cross_lag[str(lag)] = {
            "Mcol_Vxy": mi_perm_test(mc, vxy, 500, rng),
            "Mxy_Vxy": mi_perm_test(mxy, vxy, 500, rng),
        }
    results["cross_lag_all_576"] = cross_lag

    # 3. Split-half Vxy -> dom_Mcol (V1-48 vs V49-96) and V1-24 reference
    dom_h1, dom_h2, dom_all, dom_v1_24 = {}, {}, {}, {}
    cells_36 = [c + r for c in "ABCDEF" for r in "123456"]
    cell_table = {}
    for xy in cells_36:
        c_all = Counter(r["morse"][0] for r in records if r["visual"][:2] == xy)
        c_h1 = Counter(r["morse"][0] for r in records if r["video"] <= 48 and r["visual"][:2] == xy)
        c_h2 = Counter(r["morse"][0] for r in records if r["video"] > 48 and r["visual"][:2] == xy)
        c_24 = Counter(r["morse"][0] for r in records if r["video"] <= 24 and r["visual"][:2] == xy)
        dom_all[xy] = c_all.most_common(1)[0][0]
        dom_h1[xy] = c_h1.most_common(1)[0][0] if c_h1 else None
        dom_h2[xy] = c_h2.most_common(1)[0][0] if c_h2 else None
        dom_v1_24[xy] = c_24.most_common(1)[0][0] if c_24 else dom_all[xy]
        cell_table[xy] = {
            "total": sum(c_all.values()),
            "counts": {k: c_all[k] for k in "ABCDEF"},
            "dom_all": dom_all[xy],
            "dom_h1": dom_h1[xy],
            "dom_h2": dom_h2[xy],
            "dom_v1_24": dom_v1_24[xy],
        }
    both_present = [xy for xy in cells_36 if dom_h1[xy] and dom_h2[xy]]
    h1_h2_matches = sum(1 for xy in both_present if dom_h1[xy] == dom_h2[xy])
    results["vxy_to_mcol_split_half"] = {
        "cells_with_both": len(both_present),
        "exact_dominant_matches": h1_h2_matches,
        "cell_table": cell_table,
    }

    # 4. Fine-grained 3-timescale decay timeline
    def window_stats(size: int, step: int) -> list[dict]:
        out = []
        for start in range(1, 97 - size + 2, step):
            end = start + size - 1
            sub_all = [r for r in records if start <= r["video"] <= end]
            sub_str = [r for r in strict if start <= r["video"] <= end]
            vy_all = [r["visual"][:2] for r in sub_all]
            mc_all = [r["morse"][0] for r in sub_all]
            mr_all = [r["morse"][1] for r in sub_all]
            mk_str = [r["morse"][2] for r in sub_str]
            vy_str = [r["visual"][:2] for r in sub_str]
            hits_v1_24 = sum(1 for r in sub_all if dom_v1_24[r["visual"][:2]] == r["morse"][0])
            hits_all_dom = sum(1 for r in sub_all if dom_all[r["visual"][:2]] == r["morse"][0])
            out.append({
                "start": start,
                "end": end,
                "n_all": len(sub_all),
                "n_strict": len(sub_str),
                "Mcol_Vxy": mi_perm_test(mc_all, vy_all, 400, rng),
                "Mrow_Vxy": mi_perm_test(mr_all, vy_all, 400, rng),
                "Mclr_Vxy_strict": mi_perm_test(mk_str, vy_str, 400, rng),
                "dom_v1_24_acc": round(hits_v1_24 / len(sub_all), 4),
                "dom_all_acc": round(hits_all_dom / len(sub_all), 4),
            })
        return out

    results["decay_6vid_nonoverlap"] = window_stats(6, 6)
    results["decay_8vid_nonoverlap"] = window_stats(8, 8)
    results["decay_8vid_sliding2"] = window_stats(8, 2)

    # Per-video hit counts (Vxy -> dom_Mcol_V1_24 and Vxy -> dom_Mcol_all)
    per_video = []
    for v in range(1, 97):
        vr = [r for r in records if r["video"] == v]
        h24 = sum(1 for r in vr if dom_v1_24[r["visual"][:2]] == r["morse"][0])
        hall = sum(1 for r in vr if dom_all[r["visual"][:2]] == r["morse"][0])
        mrow_c = {k: sum(1 for r in vr if r["morse"][1] == k) for k in "123456"}
        per_video.append({"video": v, "hits_dom24": h24, "hits_dom_all": hall, "mrow_counts": mrow_c})
    results["per_video_mcol_hits"] = per_video

    # 5. Mrow temporal shift analysis (V1-36 vs V49-72 and 6-video blocks)
    mrow_blocks_6 = []
    for b in range(16):
        lo, hi = b * 6 + 1, (b + 1) * 6
        sub = [r for r in records if lo <= r["video"] <= hi]
        cnt = [sum(1 for r in sub if r["morse"][1] == k) for k in "123456"]
        mrow_blocks_6.append({"start": lo, "end": hi, "counts_1_to_6": cnt})
    p_early = [sum(1 for r in records if r["video"] <= 36 and r["morse"][1] == k) for k in "123456"]
    p_mid = [sum(1 for r in records if 49 <= r["video"] <= 72 and r["morse"][1] == k) for k in "123456"]

    def corr(a: list[float], b: list[float]) -> float:
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
        return num / den if den > 0 else 0.0

    shift_corrs = {}
    for s in range(6):
        shifted_early = [p_early[(i - s) % 6] for i in range(6)]
        shift_corrs[str(s)] = round(corr(shifted_early, p_mid), 4)
    results["mrow_drift"] = {
        "blocks_6vid": mrow_blocks_6,
        "v1_36_counts": p_early,
        "v49_72_counts": p_mid,
        "circular_shift_corrs_early_plus_s_to_mid": shift_corrs,
    }

    # 6. Conditional Vclr refinement: (Vxy, Vclr) -> Mcol (within-Vxy permutation null!)
    vxy_vclr = [(r["visual"][:2], r["visual"][2]) for r in records]
    mcol_all = cols_all["Mcol"]
    obs_mi_vxy = mutual_info(cols_all["Vxy"], mcol_all)
    obs_mi_joint = mutual_info(vxy_vclr, mcol_all)
    obs_gain = obs_mi_joint - obs_mi_vxy

    # Group indices by Vxy to permute Vclr ONLY within each fixed Vxy cell
    by_vxy_indices = defaultdict(list)
    for idx, r in enumerate(records):
        by_vxy_indices[r["visual"][:2]].append(idx)

    null_gains = []
    vclr_orig = [r["visual"][2] for r in records]
    for _ in range(N_PERM):
        vclr_perm = list(vclr_orig)
        for idxs in by_vxy_indices.values():
            if len(idxs) > 1:
                sub_c = [vclr_orig[i] for i in idxs]
                rng.shuffle(sub_c)
                for i, cval in zip(idxs, sub_c):
                    vclr_perm[i] = cval
        joint_perm = [(records[i]["visual"][:2], vclr_perm[i]) for i in range(len(records))]
        null_gains.append(mutual_info(joint_perm, mcol_all) - obs_mi_vxy)

    mg = sum(null_gains) / len(null_gains)
    sdg = math.sqrt(sum((v - mg) ** 2 for v in null_gains) / len(null_gains))
    zg = (obs_gain - mg) / sdg if sdg > 0 else 0.0
    pg = (sum(1 for v in null_gains if v >= obs_gain) + 1) / (len(null_gains) + 1)

    # Also test (Vxy, Vclr) -> Mrow and (Vxy, Vclr) -> Mclr (strict 563) with within-Vxy Vclr perm
    obs_mi_vxy_mrow = mutual_info(cols_all["Vxy"], cols_all["Mrow"])
    obs_gain_mrow = mutual_info(vxy_vclr, cols_all["Mrow"]) - obs_mi_vxy_mrow
    null_gains_mrow = []
    for _ in range(500):
        vclr_perm = list(vclr_orig)
        for idxs in by_vxy_indices.values():
            if len(idxs) > 1:
                sub_c = [vclr_orig[i] for i in idxs]
                rng.shuffle(sub_c)
                for i, cval in zip(idxs, sub_c):
                    vclr_perm[i] = cval
        joint_perm = [(records[i]["visual"][:2], vclr_perm[i]) for i in range(len(records))]
        null_gains_mrow.append(mutual_info(joint_perm, cols_all["Mrow"]) - obs_mi_vxy_mrow)
    mg_r = sum(null_gains_mrow) / len(null_gains_mrow)
    sdg_r = math.sqrt(sum((v - mg_r) ** 2 for v in null_gains_mrow) / len(null_gains_mrow))

    # Strict subset (Vxy, Vclr) -> Mclr
    by_vxy_str = defaultdict(list)
    for idx, r in enumerate(strict):
        by_vxy_str[r["visual"][:2]].append(idx)
    vclr_str = [r["visual"][2] for r in strict]
    vxy_vclr_str = [(r["visual"][:2], r["visual"][2]) for r in strict]
    obs_mi_vxy_mclr = mutual_info(cols_strict["Vxy"], cols_strict["Mclr"])
    obs_gain_mclr = mutual_info(vxy_vclr_str, cols_strict["Mclr"]) - obs_mi_vxy_mclr
    null_gains_mclr = []
    for _ in range(500):
        vclr_perm = list(vclr_str)
        for idxs in by_vxy_str.values():
            if len(idxs) > 1:
                sub_c = [vclr_str[i] for i in idxs]
                rng.shuffle(sub_c)
                for i, cval in zip(idxs, sub_c):
                    vclr_perm[i] = cval
        joint_perm = [(strict[i]["visual"][:2], vclr_perm[i]) for i in range(len(strict))]
        null_gains_mclr.append(mutual_info(joint_perm, cols_strict["Mclr"]) - obs_mi_vxy_mclr)
    mg_k = sum(null_gains_mclr) / len(null_gains_mclr)
    sdg_k = math.sqrt(sum((v - mg_k) ** 2 for v in null_gains_mclr) / len(null_gains_mclr))

    # Conditional (Mxy, Mclr) -> Vxy / Vcol / Vrow in V1-24 (strict) and ALL (strict)
    v1_24_str = [r for r in strict if r["video"] <= 24]
    by_mxy_24 = defaultdict(list)
    for idx, r in enumerate(v1_24_str):
        by_mxy_24[r["morse"][:2]].append(idx)
    mclr_24 = [r["morse"][2] for r in v1_24_str]
    vxy_24 = [r["visual"][:2] for r in v1_24_str]
    obs_mxy24 = mutual_info([r["morse"][:2] for r in v1_24_str], vxy_24)
    obs_joint24 = mutual_info([(r["morse"][:2], r["morse"][2]) for r in v1_24_str], vxy_24)
    obs_gain24 = obs_joint24 - obs_mxy24
    ng24 = []
    for _ in range(500):
        mp = list(mclr_24)
        for idxs in by_mxy_24.values():
            if len(idxs) > 1:
                sub_c = [mclr_24[i] for i in idxs]
                rng.shuffle(sub_c)
                for i, cval in zip(idxs, sub_c):
                    mp[i] = cval
        ng24.append(mutual_info([(v1_24_str[i]["morse"][:2], mp[i]) for i in range(len(v1_24_str))], vxy_24) - obs_mxy24)
    mg24 = sum(ng24) / len(ng24)
    sdg24 = math.sqrt(sum((v - mg24) ** 2 for v in ng24) / len(ng24))

    results["conditional_color_tests"] = {
        "Vxy_Vclr_to_Mcol_576": {
            "mi_vxy": round(obs_mi_vxy, 6),
            "mi_joint": round(obs_mi_joint, 6),
            "gain": round(obs_gain, 6),
            "null_gain_mean": round(mg, 6),
            "null_gain_sd": round(sdg, 6),
            "z": round(zg, 3),
            "p_ge": round(pg, 6),
        },
        "Vxy_Vclr_to_Mrow_576": {
            "gain": round(obs_gain_mrow, 6),
            "null_gain_mean": round(mg_r, 6),
            "z": round((obs_gain_mrow - mg_r) / sdg_r if sdg_r else 0.0, 3),
        },
        "Vxy_Vclr_to_Mclr_563": {
            "gain": round(obs_gain_mclr, 6),
            "null_gain_mean": round(mg_k, 6),
            "z": round((obs_gain_mclr - mg_k) / sdg_k if sdg_k else 0.0, 3),
        },
        "Mxy_Mclr_to_Vxy_V1_24": {
            "mi_mxy": round(obs_mxy24, 6),
            "mi_joint": round(obs_joint24, 6),
            "gain": round(obs_gain24, 6),
            "null_gain_mean": round(mg24, 6),
            "z": round((obs_gain24 - mg24) / sdg24 if sdg24 else 0.0, 3),
        },
    }

    # 7. Bipartite graph & SVD spectral analysis
    sv_6x36_obs = standardized_residual_singular_values(cols_all["Mcol"], cols_all["Vxy"], list("ABCDEF"), cells_36)
    null_sv6 = [[] for _ in range(6)]
    vy_shuf = list(cols_all["Vxy"])
    for _ in range(N_PERM_MAT):
        rng.shuffle(vy_shuf)
        svs = standardized_residual_singular_values(cols_all["Mcol"], vy_shuf, list("ABCDEF"), cells_36)
        for idx, val in enumerate(svs):
            null_sv6[idx].append(val)
    sv_6x36_summary = []
    for idx, val in enumerate(sv_6x36_obs):
        nl = null_sv6[idx]
        m = sum(nl) / len(nl)
        sd = math.sqrt(sum((v - m) ** 2 for v in nl) / len(nl))
        sv_6x36_summary.append({"rank": idx + 1, "obs": val, "null_mean": round(m, 4), "z": round((val - m) / sd if sd else 0.0, 2)})

    sv_36x36_obs = standardized_residual_singular_values(cols_all["Mxy"], cols_all["Vxy"], cells_36, cells_36)
    null_sv36 = [[] for _ in range(10)]
    for _ in range(N_PERM_MAT):
        rng.shuffle(vy_shuf)
        svs = standardized_residual_singular_values(cols_all["Mxy"], vy_shuf, cells_36, cells_36)
        for idx in range(10):
            null_sv36[idx].append(svs[idx])
    sv_36x36_summary = []
    for idx in range(10):
        val = sv_36x36_obs[idx]
        nl = null_sv36[idx]
        m = sum(nl) / len(nl)
        sd = math.sqrt(sum((v - m) ** 2 for v in nl) / len(nl))
        sv_36x36_summary.append({"rank": idx + 1, "obs": val, "null_mean": round(m, 4), "z": round((val - m) / sd if sd else 0.0, 2)})

    # 2-step similarity of Mxy via shared Vxy, and Vxy via shared Mxy
    mxy_to_vxy = defaultdict(Counter)
    vxy_to_mxy = defaultdict(Counter)
    for r in records:
        mxy_to_vxy[r["morse"][:2]][r["visual"][:2]] += 1
        vxy_to_mxy[r["visual"][:2]][r["morse"][:2]] += 1

    def top_shared_pairs(table: dict[str, Counter], top_n: int = 15) -> list[dict]:
        keys = sorted(table.keys())
        sims = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                shared = sum(min(table[a][k], table[b][k]) for k in table[a] if k in table[b])
                dot = sum(table[a][k] * table[b][k] for k in table[a] if k in table[b])
                na = math.sqrt(sum(v * v for v in table[a].values()))
                nb = math.sqrt(sum(v * v for v in table[b].values()))
                cos = dot / (na * nb) if na and nb else 0.0
                if shared >= 2:
                    sims.append({"a": a, "b": b, "overlap_min": shared, "cosine": round(cos, 4)})
        sims.sort(key=lambda x: (-x["cosine"], -x["overlap_min"]))
        return sims[:top_n]

    results["bipartite_and_svd"] = {
        "graph_Mfull_Vfull_strict_563": bipartite_stats(cols_strict["Mfull"], cols_strict["Vfull"]),
        "graph_Mxy_Vxy_all_576": bipartite_stats(cols_all["Mxy"], cols_all["Vxy"]),
        "svd_pearson_6x36_Mcol_Vxy": sv_6x36_summary,
        "svd_pearson_36x36_Mxy_Vxy_top10": sv_36x36_summary,
        "top_similar_Mxy_via_Vxy": top_shared_pairs(mxy_to_vxy, 15),
        "top_similar_Vxy_via_Mxy": top_shared_pairs(vxy_to_mxy, 15),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Write concise human-readable report
    lines = [
        "ARCUS GRID – RUNDE 7: STRUKTURANATOMIE & HYPOTHESENPRÜFUNG",
        "Stand: 1. Dezember 2026",
        f"Datenbasis: research/recording_all_validation.json ({len(records)} Events gesamt, {len(strict)} streng gestützte Paare).",
        f"Seed: {SEED}, Permutationen: {N_PERM} (Fenster: 400, Matrizen: {N_PERM_MAT}).",
        "",
        "=== 1. PAARWEISE MUTUAL INFORMATION (ALL 576 / STRICT 563) ===",
    ]
    for k, v in pairwise_all.items():
        lines.append(f"  [576] {k:14s}: MI={v['obs']:.4f} (null={v['null_mean']:.4f}, z={v['z']:+6.2f}, p={v['p_ge']:.5f})")
    for k, v in pairwise_strict.items():
        lines.append(f"  [563] {k:14s}: MI={v['obs']:.4f} (null={v['null_mean']:.4f}, z={v['z']:+6.2f}, p={v['p_ge']:.5f})")

    lines += ["", "=== 2. CROSS-LAG MI: M[i] <-> V[i+lag] (ALL 576) ==="]
    for lag in range(-6, 7):
        d = cross_lag[str(lag)]
        lines.append(
            f"  lag={lag:+2d}: Mcol<->Vxy={d['Mcol_Vxy']['obs']:.4f} (z={d['Mcol_Vxy']['z']:+5.2f}) | "
            f"Mxy<->Vxy={d['Mxy_Vxy']['obs']:.4f} (z={d['Mxy_Vxy']['z']:+5.2f})"
        )

    lines += [
        "",
        f"=== 3. SPLIT-HALF Vxy -> dom_Mcol (V1-48 vs V49-96): {h1_h2_matches}/{len(both_present)} MATCH ===",
        "",
        "=== 4. DREI-ZEITSKALEN-ZERFALL (8-VIDEO-BLÖCKE) ===",
    ]
    for w in results["decay_8vid_nonoverlap"]:
        lines.append(
            f"  V{w['start']:02d}-{w['end']:02d}: z(Mcol->Vxy)={w['Mcol_Vxy']['z']:+6.2f} | "
            f"z(Mrow->Vxy)={w['Mrow_Vxy']['z']:+6.2f} | "
            f"z(Mclr->Vxy)={w['Mclr_Vxy_strict']['z']:+6.2f} | "
            f"dom24_acc={w['dom_v1_24_acc']:.3f}"
        )

    lines += ["", "=== 4b. ÜBERLAPPENDE 8-VIDEO-FENSTER (SCHRITT 2) FÜR ÜBERGANGSPUNKTE ==="]
    for w in results["decay_8vid_sliding2"]:
        lines.append(
            f"  V{w['start']:02d}-{w['end']:02d}: z(Mcol)={w['Mcol_Vxy']['z']:+5.2f}, "
            f"z(Mrow)={w['Mrow_Vxy']['z']:+5.2f}, z(Mclr)={w['Mclr_Vxy_strict']['z']:+5.2f}, "
            f"dom24_acc={w['dom_v1_24_acc']:.3f}"
        )

    lines += [
        "",
        "=== 5. Mrow-ZEITDRIFT ===",
        f"  V01-36 (1..6): {p_early}",
        f"  V49-72 (1..6): {p_mid}",
        f"  Zirkuläre Korrelation (V1-36 + s mod 6 vs V49-72): {shift_corrs}",
        "",
        "=== 6. BEDINGTE FARB-TESTS (WITHIN-CELL PERMUTATION NULL) ===",
    ]
    for name, val in results["conditional_color_tests"].items():
        lines.append(f"  {name}: {val}")

    lines += ["", "=== 7. BIPARTITE GRAPH & SVD SPEKTRUM ==="]
    lines.append(f"  Graph (563 strict Mfull->Vfull): {results['bipartite_and_svd']['graph_Mfull_Vfull_strict_563']}")
    lines.append(f"  Graph (576 all Mxy->Vxy):       {results['bipartite_and_svd']['graph_Mxy_Vxy_all_576']}")
    lines.append("  SVD Pearson Residuen (6x36 Mcol x Vxy):")
    for row in sv_6x36_summary:
        lines.append(f"    rank {row['rank']}: obs={row['obs']:.3f} (null={row['null_mean']:.3f}, z={row['z']:+5.2f})")
    lines.append("  SVD Pearson Residuen (36x36 Mxy x Vxy Top 10):")
    for row in sv_36x36_summary:
        lines.append(f"    rank {row['rank']:2d}: obs={row['obs']:.3f} (null={row['null_mean']:.3f}, z={row['z']:+5.2f})")

    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_REPORT}")


if __name__ == "__main__":
    main()

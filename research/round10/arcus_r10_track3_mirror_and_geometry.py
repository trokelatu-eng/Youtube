#!/usr/bin/env python3
"""
Arcus Grid Round 10 - Track 3: Mirror-X Symmetry, Arch/Rainbow Geometry & V01-36 -> V37-96 Grid Transform Search
Seed: 20261219
"""

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round10/arcus_r10_track3_results.json")
SEED = 20261219

COLS = "ABCDEF"
ROWS = "123456"
MCOLS = ["A", "B", "C", "D", "E", "F"]


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def cosine(v1, v2):
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 == 0 or n2 == 0:
        return None
    return sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)


def mi_bits(xs, ys):
    n = len(xs)
    if n == 0:
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())


def symmetry_eval(recs, coord_fn, tgt_fn, tgt_vocab, sym_fn, label):
    """Evaluate a 2D symmetry (x, y) -> (x', y') on grid->target distribution."""
    grid_cnt = defaultdict(lambda: [0] * len(tgt_vocab))
    t_idx = {t: i for i, t in enumerate(tgt_vocab)}
    coords = []
    tgts = []
    folded = []
    for r in recs:
        x, y = coord_fn(r)
        t = tgt_fn(r)
        if x is None or y is None or t is None:
            continue
        p = (x, y)
        q = sym_fn(x, y)
        pair_key = tuple(sorted([p, q]))
        coords.append(p)
        tgts.append(t)
        folded.append(pair_key)
        grid_cnt[p][t_idx[t]] += 1

    # Mean cosine over non-self pairs
    seen_pairs = set()
    cos_vals = []
    for x in range(6):
        for y in range(6):
            p = (x, y)
            q = sym_fn(x, y)
            if p == q:
                continue
            pk = (min(p, q), max(p, q))
            if pk in seen_pairs:
                continue
            seen_pairs.add(pk)
            c = cosine(grid_cnt[p], grid_cnt[q])
            if c is not None:
                cos_vals.append(c)

    raw_mi = mi_bits(coords, tgts)
    fold_mi = mi_bits(folded, tgts)
    return {
        "symmetry": label,
        "n": len(tgts),
        "raw_mi_bits": round(raw_mi, 4),
        "folded_mi_bits": round(fold_mi, 4),
        "mi_retained_frac": round(fold_mi / raw_mi, 4) if raw_mi > 0 else 0.0,
        "n_pairs": len(cos_vals),
        "mean_cosine": round(sum(cos_vals) / len(cos_vals), 4) if cos_vals else None,
    }


def arch_ring_scan(recs, rng):
    """Test arch/concentric-ring projections r^2 = a*(x-2.5)^2 + (y-cy)^2 quantized into 6 equal-pair bands."""
    pairs_18 = [(c, r) for r in range(6) for c in range(3)]  # 18 mirror-X pairs
    vxys = [(COLS.index(r["visual"][0]), ROWS.index(r["visual"][1])) for r in recs]
    mcols = [r["morse"][0] for r in recs]
    mcol_mi_vxy = mi_bits(vxys, mcols)

    # Targets on all 576 / identified
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]

    scans = []
    for a in [0.25, 0.5, 1.0, 2.0, 4.0]:
        for k_cy in range(13):
            cy = k_cy * 0.5
            ranked = sorted(pairs_18, key=lambda cr: (a * ((cr[0] - 2.5) ** 2) + ((cr[1] - cy) ** 2), cr[1], cr[0]))
            band_map = {}
            for idx, (c, r) in enumerate(ranked):
                b = idx // 3  # 6 equal-size bands of 3 mirror-X pairs = 6 cells each
                band_map[(c, r)] = b
                band_map[(5 - c, r)] = b
            bands = [band_map[(x, y)] for x, y in vxys]
            mi_mcol = mi_bits(bands, mcols)
            scans.append({"a": a, "cy": cy, "mi_mcol_bits": round(mi_mcol, 4), "frac_of_vxy_mi": round(mi_mcol / mcol_mi_vxy, 4)})

    scans.sort(key=lambda d: -d["mi_mcol_bits"])
    best = scans[0]

    # Compare against 1000 random 6-way balanced partitions of the 18 mirror-X pairs
    pair_ids = list(range(18))
    null_mis = []
    vxys_mir = [(min(x, 5 - x), y) for x, y in vxys]
    mir_to_idx = {cr: i for i, cr in enumerate(pairs_18)}
    rec_mir_idx = [mir_to_idx[m] for m in vxys_mir]
    for _ in range(1000):
        rng.shuffle(pair_ids)
        bmap = [0] * 18
        for pos_i, pid in enumerate(pair_ids):
            bmap[pid] = pos_i // 3
        bands = [bmap[idx] for idx in rec_mir_idx]
        null_mis.append(mi_bits(bands, mcols))
    mu = sum(null_mis) / len(null_mis)
    sd = math.sqrt(sum((x - mu) ** 2 for x in null_mis) / len(null_mis))
    z_best = (best["mi_mcol_bits"] - mu) / sd if sd > 0 else 0.0
    p_best = (sum(1 for x in null_mis if x >= best["mi_mcol_bits"]) + 1) / 1001

    # Also evaluate best arch on Vclr, Mrow, Mclr (strict 563)
    best_a, best_cy = best["a"], best["cy"]
    ranked = sorted(pairs_18, key=lambda cr: (best_a * ((cr[0] - 2.5) ** 2) + ((cr[1] - best_cy) ** 2), cr[1], cr[0]))
    bmap = {}
    for idx, (c, r) in enumerate(ranked):
        bmap[(c, r)] = bmap[(5 - c, r)] = idx // 3
    s_bands = [bmap[(COLS.index(r["visual"][0]), ROWS.index(r["visual"][1]))] for r in strict]
    other_tgts = {
        "Vclr": round(mi_bits(s_bands, [r["visual"][2] for r in strict]), 4),
        "Mrow": round(mi_bits(s_bands, [r["morse"][1] for r in strict]), 4),
        "Mclr": round(mi_bits(s_bands, [r["morse"][2] for r in strict]), 4),
    }

    # Exact |x - 2.5| x y contingency table with Mcol
    mir_table = {}
    by_mir = defaultdict(Counter)
    for r in recs:
        x = COLS.index(r["visual"][0])
        y = ROWS.index(r["visual"][1])
        dist_lbl = ["CD", "BE", "AF"][abs(x - 2.5) == 0.5 and 0 or (1 if abs(x - 2.5) == 1.5 else 2)]
        by_mir[f"{dist_lbl}_r{y + 1}"][r["morse"][0]] += 1
    for k, cnt in sorted(by_mir.items()):
        mir_table[k] = {m: cnt[m] for m in MCOLS if cnt[m] > 0}

    return {
        "vxy_to_mcol_total_mi": round(mcol_mi_vxy, 4),
        "top5_arch_scans": scans[:5],
        "best_arch_vs_1000_random_6partitions_of_18pairs": {
            "best": best,
            "null_mean_bits": round(mu, 4),
            "z": round(z_best, 3),
            "p": round(p_best, 4),
            "best_arch_mi_other_targets_strict563": other_tgts,
        },
        "mir_3x6_table": mir_table,
    }


def per_pair_mirror_audit(recs, rng):
    """Exact 18 mirror-X pair audit + left vs right systematic comparison."""
    cell_recs = defaultdict(list)
    for r in recs:
        x = COLS.index(r["visual"][0])
        y = ROWS.index(r["visual"][1])
        cell_recs[(x, y)].append(r)

    def llr_2x6(c1, c2):
        def ll(c):
            n = sum(c)
            return sum(k * math.log(k / n) for k in c if k > 0) if n > 0 else 0.0
        cb = [a + b for a, b in zip(c1, c2)]
        return 2.0 * (ll(c1) + ll(c2) - ll(cb))

    pair_rows = []
    for row in range(6):
        for c in range(3):
            pL = (c, row)
            pR = (5 - c, row)
            rL = cell_recs[pL]
            rR = cell_recs[pR]
            vecL = [sum(1 for r in rL if r["morse"][0] == m) for m in MCOLS]
            vecR = [sum(1 for r in rR if r["morse"][0] == m) for m in MCOLS]
            obs_llr = llr_2x6(vecL, vecR)
            obs_cos = cosine(vecL, vecR)
            # 1000 within-pair permutations
            pool = [r["morse"][0] for r in rL] + [r["morse"][0] for r in rR]
            nL = len(rL)
            null_llrs = []
            for _ in range(1000):
                rng.shuffle(pool)
                v1 = [pool[:nL].count(m) for m in MCOLS]
                v2 = [pool[nL:].count(m) for m in MCOLS]
                null_llrs.append(llr_2x6(v1, v2))
            pval = (sum(1 for x in null_llrs if x >= obs_llr) + 1) / 1001
            pair_rows.append({
                "pair": f"{COLS[c]}{row+1}<->{COLS[5-c]}{row+1}",
                "nL": nL,
                "nR": len(rR),
                "vecL": vecL,
                "vecR": vecR,
                "cosine": round(obs_cos, 4) if obs_cos is not None else None,
                "2dLL": round(obs_llr, 3),
                "perm_p": round(pval, 4),
            })

    # Systematic Left (A,B,C) vs Right (D,E,F) checks
    left = [r for r in recs if r["visual"][0] in "ABC"]
    right = [r for r in recs if r["visual"][0] in "DEF"]
    sys_lr = {}
    for attr_name, fn in [
        ("era_late_rate", lambda r: "L" if r["video"] >= 37 else "E"),
        ("Vclr", lambda r: r["visual"][2]),
        ("Mrow", lambda r: r["morse"][1]),
        ("Mclr", lambda r: r["morse"][2]),
        ("Mcol", lambda r: r["morse"][0]),
    ]:
        cL = Counter(fn(r) for r in left if fn(r) != "?")
        cR = Counter(fn(r) for r in right if fn(r) != "?")
        keys = sorted(set(cL) | set(cR))
        nL, nR = sum(cL.values()), sum(cR.values())
        obs_l = 2.0 * (
            sum(cL[k] * math.log(cL[k] / nL) for k in keys if cL[k] > 0)
            + sum(cR[k] * math.log(cR[k] / nR) for k in keys if cR[k] > 0)
            - sum((cL[k] + cR[k]) * math.log((cL[k] + cR[k]) / (nL + nR)) for k in keys if cL[k] + cR[k] > 0)
        )
        sys_lr[attr_name] = {"nL": nL, "nR": nR, "2dLL": round(obs_l, 3), "L": dict(cL), "R": dict(cR)}

    return {"pairs_18": pair_rows, "left_vs_right_systematic": sys_lr}


def d4_transforms():
    """All 8 D4 transforms on 0..5 x 0..5."""
    return [
        ("id", lambda x, y: (x, y)),
        ("rot90", lambda x, y: (5 - y, x)),
        ("rot180", lambda x, y: (5 - x, 5 - y)),
        ("rot270", lambda x, y: (y, 5 - x)),
        ("flipX", lambda x, y: (5 - x, y)),
        ("flipY", lambda x, y: (x, 5 - y)),
        ("diag", lambda x, y: (y, x)),
        ("antidiag", lambda x, y: (5 - y, 5 - x)),
    ]


def cross_era_transform_search(recs, rng):
    """
    Search all 288 spatial transforms (36 cyclic shifts x 8 D4) and 6! Mcol label perms
    aligning V01-36 P(Mcol | Vxy) to V37-96 observations.
    """
    early = [r for r in recs if r["video"] <= 36]
    late = [r for r in recs if r["video"] >= 37]
    m_to_i = {m: i for i, m in enumerate(MCOLS)}

    def make_era_tables(e_recs, l_recs):
        e_cnt = [[0] * 6 for _ in range(36)]
        l_cnt = [[0] * 6 for _ in range(36)]
        for r in e_recs:
            idx = COLS.index(r["visual"][0]) * 6 + ROWS.index(r["visual"][1])
            e_cnt[idx][m_to_i[r["morse"][0]]] += 1
        for r in l_recs:
            idx = COLS.index(r["visual"][0]) * 6 + ROWS.index(r["visual"][1])
            l_cnt[idx][m_to_i[r["morse"][0]]] += 1
        # Smoothed log probs log P_early(m | cell)
        e_logp = []
        e_top = []
        for idx in range(36):
            tot = sum(e_cnt[idx]) + 3.0
            probs = [(c + 0.5) / tot for c in e_cnt[idx]]
            e_logp.append([math.log2(p) for p in probs])
            e_top.append(max(range(6), key=lambda m: probs[m]))
        return e_logp, e_top, l_cnt

    # Precompute the 288 cell mappings: T(src_idx_for_cell)
    spatial_maps = []
    for dname, dfn in d4_transforms():
        for dx in range(6):
            for dy in range(6):
                mp = []
                for x in range(6):
                    for y in range(6):
                        sx, sy = dfn((x + dx) % 6, (y + dy) % 6)
                        mp.append(sx * 6 + sy)
                spatial_maps.append((f"{dname}_dx{dx}_dy{dy}", mp))

    def score_spatial_only(e_logp, e_top, l_cnt, mp):
        ll = 0.0
        hits = 0
        for c_idx in range(36):
            s_idx = mp[c_idx]
            row_l = l_cnt[c_idx]
            row_e = e_logp[s_idx]
            hits += row_l[e_top[s_idx]]
            for m in range(6):
                ll += row_l[m] * row_e[m]
        return ll, hits

    e_logp, e_top, l_cnt = make_era_tables(early, late)
    n_late = len(late)
    id_ll, id_hits = score_spatial_only(e_logp, e_top, l_cnt, spatial_maps[0][1])

    spatial_scored = []
    for sname, mp in spatial_maps:
        ll, hits = score_spatial_only(e_logp, e_top, l_cnt, mp)
        spatial_scored.append((ll / n_late, hits, sname, mp))
    spatial_scored.sort(reverse=True)

    # Search 720 Mcol perms for Identity + Top 5 spatial transforms
    perms = list(itertools.permutations(range(6)))
    joint_scored = []
    candidates = [spatial_scored[0]] + [x for x in spatial_scored if x[2] == "id_dx0_dy0"]
    for item in spatial_scored[:6]:
        if item not in candidates:
            candidates.append(item)

    for _, _, sname, mp in candidates:
        for pi in perms:
            ll = 0.0
            hits = 0
            for c_idx in range(36):
                s_idx = mp[c_idx]
                row_l = l_cnt[c_idx]
                row_e = e_logp[s_idx]
                hits += row_l[pi[e_top[s_idx]]]
                for m in range(6):
                    ll += row_l[pi[m]] * row_e[m]
            joint_scored.append((ll / n_late, hits, sname, [MCOLS[i] for i in pi]))
    joint_scored.sort(reverse=True)
    best_joint = joint_scored[0]

    # 300 era-permutation nulls for max over 288 spatial transforms (and best joint vs id)
    by_vid = defaultdict(list)
    for r in recs:
        by_vid[r["video"]].append(r)
    vids = list(range(1, 97))
    null_sp_gain = []
    null_joint_top1_gain = []
    for iter_i in range(300):
        rng.shuffle(vids)
        ev = [r for v in vids[:36] for r in by_vid[v]]
        lv = [r for v in vids[36:] for r in by_vid[v]]
        el, et, lc = make_era_tables(ev, lv)
        n_l = len(lv)
        base_ll, _ = score_spatial_only(el, et, lc, spatial_maps[0][1])
        mx_sp = max(score_spatial_only(el, et, lc, mp)[0] for _, mp in spatial_maps)
        null_sp_gain.append((mx_sp - base_ll) / n_l)
        if iter_i < 100:
            # Also allow 720 Mcol perms on identity spatial map to calibrate label permutation
            mx_j = -1e18
            id_mp = spatial_maps[0][1]
            for pi in perms:
                ll = 0.0
                for c_idx in range(36):
                    s_idx = id_mp[c_idx]
                    row_l = lc[c_idx]
                    row_e = el[s_idx]
                    for m in range(6):
                        ll += row_l[pi[m]] * row_e[m]
                if ll > mx_j:
                    mx_j = ll
            null_joint_top1_gain.append((mx_j - base_ll) / n_l)

    obs_sp_gain = spatial_scored[0][0] - (id_ll / n_late)
    obs_j_gain = best_joint[0] - (id_ll / n_late)
    p_sp = (sum(1 for x in null_sp_gain if x >= obs_sp_gain) + 1) / (len(null_sp_gain) + 1)
    p_j = (sum(1 for x in null_joint_top1_gain if x >= obs_j_gain) + 1) / (len(null_joint_top1_gain) + 1)

    return {
        "n_early": len(early),
        "n_late": n_late,
        "identity": {"mean_log2_score": round(id_ll / n_late, 5), "hits": id_hits, "acc": round(id_hits / n_late, 4)},
        "top5_spatial_288": [{"transform": s[2], "mean_log2_score": round(s[0], 5), "hits": s[1], "acc": round(s[1] / n_late, 4)} for s in spatial_scored[:5]],
        "spatial_max_gain_vs_id": round(obs_sp_gain, 5),
        "spatial_300perm_p": round(p_sp, 4),
        "top5_joint_spatial_x_720mcol": [{"spatial": j[2], "mcol_perm": "".join(j[3]), "mean_log2_score": round(j[0], 5), "hits": j[1], "acc": round(j[1] / n_late, 4)} for j in joint_scored[:5]],
        "joint_gain_vs_id": round(obs_j_gain, 5),
        "joint_id_720_100perm_p": round(p_j, 4),
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    coord_v = lambda r: (COLS.index(r["visual"][0]), ROWS.index(r["visual"][1]))
    coord_m = lambda r: (COLS.index(r["morse"][0]), ROWS.index(r["morse"][1]))

    sym_fns = [
        ("mirror_X (5-x,y)", lambda x, y: (5 - x, y)),
        ("mirror_Y (x,5-y)", lambda x, y: (x, 5 - y)),
        ("rot180 (5-x,5-y)", lambda x, y: (5 - x, 5 - y)),
        ("diag (y,x)", lambda x, y: (y, x)),
        ("antidiag (5-y,5-x)", lambda x, y: (5 - y, 5 - x)),
    ]

    d4_results = {}
    for target_name, sub, cfn, tfn, tvocab in [
        ("Vxy_to_Mcol_576", recs, coord_v, lambda r: r["morse"][0], MCOLS),
        ("Vxy_to_Mrow_563", strict, coord_v, lambda r: r["morse"][1], list(ROWS)),
        ("Vxy_to_Vclr_576", recs, coord_v, lambda r: r["visual"][2], list("ROYGBIV")),
        ("Vxy_to_Mclr_563", strict, coord_v, lambda r: r["morse"][2], list("ROYGBIV")),
        ("Mxy_to_Vcol_563", strict, coord_m, lambda r: r["visual"][0], MCOLS),
        ("Mxy_to_Vrow_563", strict, coord_m, lambda r: r["visual"][1], list(ROWS)),
        ("Mxy_to_Vclr_563", strict, coord_m, lambda r: r["visual"][2], list("ROYGBIV")),
        ("Mxy_to_Mclr_563", strict, coord_m, lambda r: r["morse"][2], list("ROYGBIV")),
    ]:
        d4_results[target_name] = [symmetry_eval(sub, cfn, tfn, tvocab, sf, sname) for sname, sf in sym_fns]

    arch_res = arch_ring_scan(recs, rng)
    mir_audit = per_pair_mirror_audit(recs, rng)
    era_search = cross_era_transform_search(recs, rng)

    out = {
        "seed": SEED,
        "d4_folded_symmetries": d4_results,
        "arch_ring_geometry": arch_res,
        "mirror_x_pair_audit": mir_audit,
        "v01_36_to_v37_96_transform_search": era_search,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 10 Track 3 Summary ===")
    for tname in ["Vxy_to_Mcol_576", "Mxy_to_Vcol_563", "Mxy_to_Vrow_563", "Mxy_to_Vclr_563"]:
        print(f"\n[{tname}]")
        for s in d4_results[tname]:
            print(f"  {s['symmetry']:20s}: raw={s['raw_mi_bits']:.4f} fold={s['folded_mi_bits']:.4f} ({s['mi_retained_frac']:.3f}) cos={s['mean_cosine']}")
    print("\nArch/Ring scan:", arch_res["best_arch_vs_1000_random_6partitions_of_18pairs"])
    print("Left vs Right systematic:", {k: v["2dLL"] for k, v in mir_audit["left_vs_right_systematic"].items()})
    print("Significant mirror-X asymmetries (p < 0.05):", [p["pair"] for p in mir_audit["pairs_18"] if p["perm_p"] < 0.05])
    print("\nV01-36 -> V37-96 Transform Search:", {k: era_search[k] for k in ["identity", "top5_spatial_288", "spatial_300perm_p", "top5_joint_spatial_x_720mcol", "joint_id_720_100perm_p"]})


if __name__ == "__main__":
    main()

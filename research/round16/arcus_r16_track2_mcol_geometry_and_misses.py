#!/usr/bin/env python3
"""
Round 16 Track 2: 2D Spatial Contiguity of Vxy -> Mcol on the 6x6 Grid,
Neighbor-Miss & Top-2 Miss-Concentration Tests, and Inner-4x4 Self-Match Audit.
Deterministic seed 20261244; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261244
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round16/arcus_r16_track2_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_records():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = []
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = r["visual"][2]
        mclr = r["morse"][2]
        recs.append({
            "v": r["video"],
            "p": r["position"],
            "vx": vx,
            "vy": vy,
            "vxy": vx * 6 + vy,
            "mx": mx,
            "my": my if r["morse_character_statuses"][1] == "identified" else None,
            "mxy": (mx * 6 + my) if r["morse_character_statuses"][1] == "identified" else None,
            "vclr": vclr,
            "mclr": mclr,
            "strict_xy": (r["morse_character_statuses"][1] == "identified"),
            "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
            "vis_str": r["visual"],
            "mrs_str": r["morse"],
        })
    return recs


def build_grid_graphs():
    rook = []
    queen = []
    torus_rook = []
    mirror_x = []
    dist_bins = defaultdict(list)
    rook_nbrs = [[] for _ in range(36)]
    queen_nbrs = [[] for _ in range(36)]
    mirror_nbr = [0] * 36
    for x in range(6):
        for y in range(6):
            u = x * 6 + y
            mirror_nbr[u] = (5 - x) * 6 + y
            if x < 5 - x:
                mirror_x.append((u, (5 - x) * 6 + y))
            for x2 in range(6):
                for y2 in range(6):
                    w = x2 * 6 + y2
                    dx, dy = abs(x - x2), abs(y - y2)
                    if u < w:
                        d2 = dx * dx + dy * dy
                        dist_bins[d2].append((u, w))
                        if dx + dy == 1:
                            rook.append((u, w))
                        if max(dx, dy) == 1:
                            queen.append((u, w))
                    if u != w and max(dx, dy) == 1:
                        queen_nbrs[u].append(w)
                        if dx + dy == 1:
                            rook_nbrs[u].append(w)
            # Torus rook
            right = ((x + 1) % 6) * 6 + y
            down = x * 6 + ((y + 1) % 6)
            torus_rook.append((u, right))
            torus_rook.append((u, down))
    return rook, queen, torus_rook, mirror_x, dist_bins, rook_nbrs, queen_nbrs, mirror_nbr


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def spatial_autocorr(items, label, graphs, rng, n_perm=1000):
    rook, queen, torus_rook, mirror_x, dist_bins, _, _, _ = graphs
    tab = [[0] * 6 for _ in range(36)]
    tots = [0] * 36
    marg = [0] * 6
    n = len(items)
    for r in items:
        tab[r["vxy"]][r["mx"]] += 1
        tots[r["vxy"]] += 1
        marg[r["mx"]] += 1
    marg_p = [m / n for m in marg]
    c_vecs = []
    u_vecs = []
    modes = []
    for c in range(36):
        den = tots[c] + 3.0
        uv = [(tab[c][k] + 0.5) / den for k in range(6)]
        cv = [uv[k] - marg_p[k] for k in range(6)]
        u_vecs.append(uv)
        c_vecs.append(cv)
        modes.append(max(range(6), key=lambda k: uv[k]))

    def eval_perm(perm):
        # cell idx i has profile c_vecs[perm[i]]
        def edge_stats(edges):
            cs = sum(cosine(c_vecs[perm[a]], c_vecs[perm[b]]) for a, b in edges) / len(edges)
            us = sum(cosine(u_vecs[perm[a]], u_vecs[perm[b]]) for a, b in edges) / len(edges)
            sm = sum(1 for a, b in edges if modes[perm[a]] == modes[perm[b]]) / len(edges)
            return cs, us, sm

        rk_c, rk_u, rk_m = edge_stats(rook)
        qn_c, qn_u, qn_m = edge_stats(queen)
        tr_c, tr_u, tr_m = edge_stats(torus_rook)
        mx_c, mx_u, mx_m = edge_stats(mirror_x)
        # Check d2 == 2 (diagonal), d2 == 4 (step 2 orthogonal)
        d2_c, _, d2_m = edge_stats(dist_bins[2])
        d4_c, _, d4_m = edge_stats(dist_bins[4])
        return (rk_c, rk_m, qn_c, qn_m, tr_c, tr_m, mx_c, mx_m, d2_c, d4_c)

    id_perm = list(range(36))
    obs = eval_perm(id_perm)
    names = ["rook_ccos", "rook_samemode", "queen_ccos", "queen_samemode",
             "torus_ccos", "torus_samemode", "mirrorX_ccos", "mirrorX_samemode",
             "diag_d2_ccos", "orth_d4_ccos"]
    nulls = [[] for _ in names]
    p = list(id_perm)
    for _ in range(n_perm):
        rng.shuffle(p)
        vals = eval_perm(p)
        for idx, v in enumerate(vals):
            nulls[idx].append(v)

    res = {"label": label, "n": n}
    for idx, nm in enumerate(names):
        arr = nulls[idx]
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        o = obs[idx]
        res[nm] = {
            "obs": o, "null_mean": mu, "null_std": sd,
            "z": (o - mu) / sd if sd > 1e-12 else 0.0,
            "p_high": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1),
        }
    return res


def neighbor_miss_and_top2(items, full_by_v, label, graphs, rng, n_perm=1000):
    """Evaluate LOVO Mcol misses: neighbor-mode match, Mirror-X match, adj-pos match, and Top-2 concentration."""
    _, _, _, _, _, rook_nbrs, queen_nbrs, mirror_nbr = graphs
    by_vid = defaultdict(list)
    for r in items:
        by_vid[r["v"]].append(r)

    tot_tab = [[0] * 6 for _ in range(36)]
    tot_row = [0] * 36
    tot_marg = [0] * 6
    N = len(items)
    for r in items:
        tot_tab[r["vxy"]][r["mx"]] += 1
        tot_row[r["vxy"]] += 1
        tot_marg[r["mx"]] += 1

    # Also compute per-cell global modes (for neighbor maps; or LOVO neighbor modes per video!)
    miss_records = []
    lovo_miss_ll_marg = 0.0
    lovo_miss_ll_cell = 0.0
    top2_hits = 0
    hits_top1 = 0

    for v, vitems in by_vid.items():
        v_sub = Counter((r["vxy"], r["mx"]) for r in vitems)
        v_rt = Counter(r["vxy"] for r in vitems)
        v_mc = Counter(r["mx"] for r in vitems)
        nv = len(vitems)

        # Compute LOVO modal Mcol for ALL 36 cells excluding video v
        cell_modes = [0] * 36
        cell_top2 = [0] * 36
        cell_probs = []
        marg_p = [(tot_marg[k] - v_mc[k] + 1.0) / (N - nv + 6.0) for k in range(6)]
        for c in range(36):
            rn = tot_row[c] - v_rt[c]
            cts = [tot_tab[c][k] - v_sub[(c, k)] for k in range(6)]
            pv = [(cts[k] + 4.0 * marg_p[k]) / (rn + 4.0) for k in range(6)]
            order = sorted(range(6), key=lambda k: -pv[k])
            cell_modes[c] = order[0]
            cell_top2[c] = order[1]
            cell_probs.append(pv)

        # Full video recs for adjacent pos check
        full_vr = {fr["p"]: fr["mx"] for fr in full_by_v[v]}

        for r in vitems:
            vxy, mc, p = r["vxy"], r["mx"], r["p"]
            t1 = cell_modes[vxy]
            t2 = cell_top2[vxy]
            if mc == t1:
                hits_top1 += 1
                continue
            # It's a miss! Evaluate conditional P(mc | mc != t1)
            if mc == t2:
                top2_hits += 1
            # Renormalize marg_p and cell_probs excluding t1
            rem_m = [marg_p[k] if k != t1 else 0.0 for k in range(6)]
            sm_m = sum(rem_m)
            rem_c = [cell_probs[vxy][k] if k != t1 else 0.0 for k in range(6)]
            sm_c = sum(rem_c)
            lovo_miss_ll_marg += -math.log2(max(rem_m[mc] / sm_m, 1e-12))
            lovo_miss_ll_cell += -math.log2(max(rem_c[mc] / sm_c, 1e-12))

            adj_cols = set()
            if (p - 1) in full_vr:
                adj_cols.add(full_vr[p - 1])
            if (p + 1) in full_vr:
                adj_cols.add(full_vr[p + 1])
            miss_records.append((vxy, mc, t1, t2, cell_modes, mc in adj_cols))

    n_miss = len(miss_records)
    if n_miss == 0:
        return {"label": label, "n": N, "n_miss": 0}

    # Evaluate neighbor hits under true grid vs 1000 cell-label permutations
    # Note: keep each miss's own t1 fixed, permute the 36 cell_modes across the neighbor graph!
    # Wait: equivalently permute the 36 vertex labels pi[0..35] on rook_nbrs/queen_nbrs/mirror_nbr!
    def eval_grid_perm(pi):
        rk_h = 0
        qn_h = 0
        mx_h = 0
        for vxy, mc, t1, _, cell_modes, _ in miss_records:
            u = pi[vxy]
            if any(cell_modes[pi.index(w)] == mc for w in rook_nbrs[u]):
                rk_h += 1
            if any(cell_modes[pi.index(w)] == mc for w in queen_nbrs[u]):
                qn_h += 1
            if cell_modes[pi.index(mirror_nbr[u])] == mc:
                mx_h += 1
        return rk_h / n_miss, qn_h / n_miss, mx_h / n_miss

    # Precompute inv_pi inside fast loop
    id_p = list(range(36))
    obs_rk, obs_qn, obs_mx = eval_grid_perm(id_p)

    null_rk, null_qn, null_mx = [], [], []
    perm = list(range(36))
    for _ in range(n_perm):
        rng.shuffle(perm)
        inv = [0] * 36
        for i, pi in enumerate(perm):
            inv[pi] = i
        rk_h = qn_h = mx_h = 0
        for vxy, mc, _, _, cell_modes, _ in miss_records:
            u = perm[vxy]
            # Wait: neighbors of u in grid are rook_nbrs[u]; their assigned cell is inv[w]
            if any(cell_modes[inv[w]] == mc for w in rook_nbrs[u]):
                rk_h += 1
            if any(cell_modes[inv[w]] == mc for w in queen_nbrs[u]):
                qn_h += 1
            if cell_modes[inv[mirror_nbr[u]]] == mc:
                mx_h += 1
        null_rk.append(rk_h / n_miss)
        null_qn.append(qn_h / n_miss)
        null_mx.append(mx_h / n_miss)

    def summ(o, arr):
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        return {"obs": o, "null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1)}

    # Top-2 hit binomial Z vs 0.200 (uniform over 5 remaining Mcols)
    top2_rate = top2_hits / n_miss
    top2_z = (top2_rate - 0.20) / math.sqrt(0.20 * 0.80 / n_miss)
    adj_hit = sum(1 for x in miss_records if x[5]) / n_miss

    return {
        "label": label,
        "n": N,
        "top1_hits": hits_top1,
        "top1_acc": hits_top1 / N,
        "n_miss": n_miss,
        "top2_hits_on_miss": top2_hits,
        "top2_rate_on_miss": top2_rate,
        "top2_z_vs_020": top2_z,
        "miss_ll_marg_bits": lovo_miss_ll_marg / n_miss,
        "miss_ll_cell_bits": lovo_miss_ll_cell / n_miss,
        "miss_ll_gain_bits": (lovo_miss_ll_marg - lovo_miss_ll_cell) / n_miss,
        "adj_pos_mcol_match_rate": adj_hit,
        "rook_neighbor_miss_match": summ(obs_rk, null_rk),
        "queen_neighbor_miss_match": summ(obs_qn, null_qn),
        "mirrorX_miss_match": summ(obs_mx, null_mx),
    }


def self_match_audit(recs, rng, n_sim=1000):
    strict_xy = [r for r in recs if r["strict_xy"]]
    self_matches = [r for r in strict_xy if r["vxy"] == r["mxy"]]
    inner_4x4 = [r for r in self_matches if 1 <= r["vx"] <= 4 and 1 <= r["vy"] <= 4]
    diff_clr = [r for r in self_matches if r["vclr"] != r["mclr"]]

    # Empirical probabilities for factorized null preserving (Vxy, Vclr) and era Mrow
    mc_given_vxy = [[0.0] * 6 for _ in range(36)]
    vc_cnt = Counter()
    for r in strict_xy:
        mc_given_vxy[r["vxy"]][r["mx"]] += 1.0
        vc_cnt[r["vxy"]] += 1
    for c in range(36):
        s = vc_cnt[c]
        mc_given_vxy[c] = [x / s for x in mc_given_vxy[c]]

    mr_early = Counter(r["my"] for r in strict_xy if r["v"] <= 36)
    mr_late = Counter(r["my"] for r in strict_xy if r["v"] >= 37)
    p_mr_e = [mr_early[k] / sum(mr_early.values()) for k in range(6)]
    p_mr_l = [mr_late[k] / sum(mr_late.values()) for k in range(6)]
    mclr_cnt = Counter(r["mclr"] for r in strict_xy if r["mclr"] in CLRS)
    tot_mcl = sum(mclr_cnt.values())
    clrs_list = list(CLRS)
    p_mclr = [mclr_cnt[c] / tot_mcl for c in clrs_list]

    # Analytic expected Vxy == Mxy probability for each event
    exp_tot = 0.0
    exp_inner = 0.0
    exp_diff_clr = 0.0
    for r in strict_xy:
        p_mr = p_mr_e if r["v"] <= 36 else p_mr_l
        p_same_xy = mc_given_vxy[r["vxy"]][r["vx"]] * p_mr[r["vy"]]
        exp_tot += p_same_xy
        if 1 <= r["vx"] <= 4 and 1 <= r["vy"] <= 4:
            exp_inner += p_same_xy
        p_diff_c = 1.0 - (mclr_cnt[r["vclr"]] / tot_mcl)
        exp_diff_clr += p_same_xy * p_diff_c

    # Simulate n_sim exact draws for p-values
    def cum(probs):
        s = 0.0
        out = []
        for p in probs:
            s += p
            out.append(s)
        return out

    sim_tot = []
    sim_inner = []
    sim_diff_clr_given_all = 0
    for _ in range(n_sim):
        t = inn = dc = 0
        for r in strict_xy:
            p_mr = p_mr_e if r["v"] <= 36 else p_mr_l
            p_same = mc_given_vxy[r["vxy"]][r["vx"]] * p_mr[r["vy"]]
            if rng.random() < p_same:
                t += 1
                if 1 <= r["vx"] <= 4 and 1 <= r["vy"] <= 4:
                    inn += 1
                if rng.random() >= (mclr_cnt[r["vclr"]] / tot_mcl):
                    dc += 1
        sim_tot.append(t)
        sim_inner.append(inn)
        if t > 0 and t == inn:
            pass

    # Exact probability that 12 independent draws fall in inner 4x4 (conditional on total=12): (exp_inner / exp_tot)^12
    p_all_inner_cond = (exp_inner / exp_tot) ** len(self_matches) if exp_tot > 0 else 0.0
    p_all_diff_clr_cond = (exp_diff_clr / exp_tot) ** len(self_matches) if exp_tot > 0 else 0.0

    return {
        "n_strict_xy": len(strict_xy),
        "obs_self_match_count": len(self_matches),
        "obs_inner_4x4_count": len(inner_4x4),
        "obs_diff_clr_count": len(diff_clr),
        "events": [{"v": r["v"], "p": r["p"], "vis": r["vis_str"], "mrs": r["mrs_str"]} for r in self_matches],
        "expected_under_factorized": {
            "exp_total": exp_tot,
            "exp_inner_4x4": exp_inner,
            "exp_diff_clr": exp_diff_clr,
            "inner_share": exp_inner / exp_tot,
            "p_all_12_inner_conditional": p_all_inner_cond,
            "p_all_12_diff_clr_conditional": p_all_diff_clr_cond,
            "p_tot_ge_obs": (1 + sum(1 for x in sim_tot if x >= len(self_matches))) / (n_sim + 1),
        },
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["v"]].append(r)

    graphs = build_grid_graphs()

    # Datasets: all 576, V01-36 (216), V37-96 (360), V25-96 dedup strict (unique vis_str+mrs_str on strictly supported)
    v01_36 = [r for r in recs if r["v"] <= 36]
    v37_96 = [r for r in recs if r["v"] >= 37]
    seen_mv = set()
    v25_96_dedup = []
    for r in recs:
        if r["v"] >= 25 and r["strict_all"]:
            k = (r["vis_str"], r["mrs_str"])
            if k not in seen_mv:
                seen_mv.add(k)
                v25_96_dedup.append(r)

    seen_mv_all = set()
    all_dedup_xy = []
    for r in recs:
        if r["strict_xy"]:
            k = (r["vxy"], r["mxy"])
            if k not in seen_mv_all:
                seen_mv_all.add(k)
                all_dedup_xy.append(r)

    spatial = {
        "all_576": spatial_autocorr(recs, "all_576", graphs, rng, 1000),
        "V01-36": spatial_autocorr(v01_36, "V01-36", graphs, rng, 1000),
        "V37-96": spatial_autocorr(v37_96, "V37-96", graphs, rng, 1000),
        "V25-96_dedup": spatial_autocorr(v25_96_dedup, "V25-96_dedup", graphs, rng, 1000),
    }

    misses = {
        "all_576": neighbor_miss_and_top2(recs, by_v, "all_576", graphs, rng, 1000),
        "V01-36": neighbor_miss_and_top2(v01_36, by_v, "V01-36", graphs, rng, 1000),
        "V37-96": neighbor_miss_and_top2(v37_96, by_v, "V37-96", graphs, rng, 1000),
        "V25-96_dedup": neighbor_miss_and_top2(v25_96_dedup, by_v, "V25-96_dedup", graphs, rng, 1000),
    }

    self_audit = self_match_audit(recs, rng, n_sim=1000)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": len(recs), "n_v25_96_dedup": len(v25_96_dedup), "elapsed_s": elapsed},
        "spatial_autocorr": spatial,
        "neighbor_miss_and_top2": misses,
        "self_match_audit": self_audit,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 2 done in {elapsed:.2f}s (V25-96 dedup={len(v25_96_dedup)})")
    for k, sp in spatial.items():
        print(f"  Spatial {k} (n={sp['n']}): "
              f"rook_ccos={sp['rook_ccos']['obs']:+.3f}(z={sp['rook_ccos']['z']:+.2f}) "
              f"queen_ccos={sp['queen_ccos']['obs']:+.3f}(z={sp['queen_ccos']['z']:+.2f}) "
              f"mirrorX_ccos={sp['mirrorX_ccos']['obs']:+.3f}(z={sp['mirrorX_ccos']['z']:+.2f}) "
              f"d2_ccos={sp['diag_d2_ccos']['obs']:+.3f}(z={sp['diag_d2_ccos']['z']:+.2f})")
    for k, ms in misses.items():
        rk = ms["rook_neighbor_miss_match"]
        qn = ms["queen_neighbor_miss_match"]
        mx = ms["mirrorX_miss_match"]
        print(f"  Misses {k} (n_miss={ms['n_miss']}/{ms['n']}): "
              f"top2={ms['top2_hits_on_miss']}/{ms['n_miss']}({ms['top2_rate_on_miss']:.3f}, z={ms['top2_z_vs_020']:+.2f}) "
              f"miss_ll_gain={ms['miss_ll_gain_bits']:+.4f} | "
              f"rook={rk['obs']:.3f}(z={rk['z']:+.2f}) queen={qn['obs']:.3f}(z={qn['z']:+.2f}) mirrorX={mx['obs']:.3f}(z={mx['z']:+.2f}) adj={ms['adj_pos_mcol_match_rate']:.3f}")
    print("Self-match audit:", self_audit)


if __name__ == "__main__":
    main()

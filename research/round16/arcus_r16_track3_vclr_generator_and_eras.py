#!/usr/bin/env python3
"""
Round 16 Track 3: Exact Vclr Generator Shootout (Strict Past-Only on V13-96),
Era Heterogeneity Scan (V13-36 dip vs V37-96), Lag>=2 Pair Memory, and Cross-Channel Coupling.
Deterministic seed 20261245; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261245
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round16/arcus_r16_track3_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}
# Fixed OY/GB/IV pairing (1-indexed XOR==1: R=0:-1, O=1<->Y=2, G=3<->B=4, I=5<->V=6)
OYGBIV_MAP = [-1, 2, 1, 4, 3, 6, 5]
# Directed directions: forward (O->Y, G->B, I->V) vs backward (Y->O, B->G, V->I)
FWD_PAIRS = {(1, 2), (3, 4), (5, 6)}
BWD_PAIRS = {(2, 1), (4, 3), (6, 5)}


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_by_v():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    by_v = {v: [None] * 6 for v in range(1, 97)}
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = CLR_IDX[r["visual"][2]]
        mc_char = r["morse"][2]
        st_mc = r["morse_character_statuses"][2]
        mclr = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"],
            "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy,
            "mx": mx, "my": my if strict_xy else None,
            "vclr": vclr, "mclr": mclr,
            "strict_xy": strict_xy, "strict_mclr": (mclr is not None),
        }
    return by_v


def binom_2dll(k1, n1, k2, n2):
    n = n1 + n2
    k = k1 + k2
    if k == 0 or k == n:
        return 0.0
    p0 = k / n
    ll0 = k * math.log(p0) + (n - k) * math.log(1.0 - p0)
    ll1 = 0.0
    if 0 < k1 < n1:
        ll1 += k1 * math.log(k1 / n1) + (n1 - k1) * math.log(1.0 - k1 / n1)
    if 0 < k2 < n2:
        ll1 += k2 * math.log(k2 / n2) + (n2 - k2) * math.log(1.0 - k2 / n2)
    return 2.0 * (ll1 - ll0)


def vclr_heterogeneity_scan(by_v, rng, n_perm=1000):
    """Scan across 96 videos for shifts in within-video OY/GB/IV, uniq/vid, adj_same, and R frequency."""
    xor1_per_v = []
    uniq_per_v = []
    adj_same_per_v = []
    r_cnt_per_v = []
    for v in range(1, 97):
        cs = [r["vclr"] for r in by_v[v]]
        uniq_per_v.append(len(set(cs)))
        r_cnt_per_v.append(sum(1 for c in cs if c == 0))
        x1 = sum(1 for k in range(5) if OYGBIV_MAP[cs[k]] == cs[k + 1])
        sm = sum(1 for k in range(5) if cs[k] == cs[k + 1])
        xor1_per_v.append(x1)
        adj_same_per_v.append(sm)

    # Era means: V01-12, V13-36, V37-96
    def era_stat(vs):
        n_v = len(vs)
        x1 = sum(xor1_per_v[v - 1] for v in vs)
        sm = sum(adj_same_per_v[v - 1] for v in vs)
        uq = sum(uniq_per_v[v - 1] for v in vs)
        rc = sum(r_cnt_per_v[v - 1] for v in vs)
        return {
            "n_vid": n_v,
            "xor1": x1, "xor1_tot": 5 * n_v, "xor1_rate": x1 / (5 * n_v),
            "adj_same": sm, "adj_same_rate": sm / (5 * n_v),
            "uniq_mean": uq / n_v,
            "r_count": rc, "r_rate": rc / (6 * n_v),
        }

    eras = {
        "V01-12": era_stat(range(1, 13)),
        "V13-36": era_stat(range(13, 37)),
        "V37-96": era_stat(range(37, 97)),
        "V01-36": era_stat(range(1, 37)),
    }

    # Exact test of V13-36 xor1 (17/120) vs V37-96 (71/300) + V01-12 (13/60) & global changepoint scan (s in 6..90)
    def max_2dll_scan(arr, trials_per_v=5):
        tot_k = sum(arr)
        tot_n = len(arr) * trials_per_v
        ps = [0]
        for x in arr:
            ps.append(ps[-1] + x)
        best = -1.0
        best_s = -1
        for s in range(6, len(arr) - 5):
            k1 = ps[s]
            n1 = s * trials_per_v
            d = binom_2dll(k1, n1, tot_k - k1, tot_n - n1)
            if d > best:
                best = d
                best_s = s
        return best, best_s

    obs_cp, obs_s = max_2dll_scan(xor1_per_v, 5)
    # 2*dLL specifically for V13-36 vs V37-96
    dll_v13_36_vs_37_96 = binom_2dll(
        eras["V13-36"]["xor1"], eras["V13-36"]["xor1_tot"],
        eras["V37-96"]["xor1"], eras["V37-96"]["xor1_tot"]
    )
    # Also chi2 / 2*dLL across the 8 blocks of 12 videos
    blk_counts = [sum(xor1_per_v[b * 12:(b + 1) * 12]) for b in range(8)]
    p_glob = sum(blk_counts) / 480.0
    obs_8blk_2dll = 2.0 * sum(
        (c * math.log((c / 60.0) / p_glob) if c > 0 else 0.0) +
        ((60 - c) * math.log(((60 - c) / 60.0) / (1.0 - p_glob)) if c < 60 else 0.0)
        for c in blk_counts
    )

    null_cp = []
    null_8blk = []
    arr = list(xor1_per_v)
    for _ in range(n_perm):
        rng.shuffle(arr)
        c1, _ = max_2dll_scan(arr, 5)
        null_cp.append(c1)
        bc = [sum(arr[b * 12:(b + 1) * 12]) for b in range(8)]
        d8 = 2.0 * sum(
            (c * math.log((c / 60.0) / p_glob) if c > 0 else 0.0) +
            ((60 - c) * math.log(((60 - c) / 60.0) / (1.0 - p_glob)) if c < 60 else 0.0)
            for c in bc
        )
        null_8blk.append(d8)

    return {
        "eras": eras,
        "v13_36_vs_v37_96_2dll": dll_v13_36_vs_37_96,
        "changepoint_xor1": {
            "obs_max_2dll": obs_cp,
            "split_after_video": obs_s,
            "left_rate": sum(xor1_per_v[:obs_s]) / (5 * obs_s),
            "right_rate": sum(xor1_per_v[obs_s:]) / (5 * (96 - obs_s)),
            "max_p": (1 + sum(1 for x in null_cp if x >= obs_cp)) / (n_perm + 1),
        },
        "blocks8_heterogeneity": {
            "counts_out_of_60": blk_counts,
            "obs_2dll_7df": obs_8blk_2dll,
            "p": (1 + sum(1 for x in null_8blk if x >= obs_8blk_2dll)) / (n_perm + 1),
        },
    }


def directed_and_lag_memory_audit(by_v, rng, n_perm=1000):
    """Test O->Y/G->B/I->V vs reverse asymmetry AND lag>=2 OY/GB/IV pair memory vs within-vid perms."""
    def calc_stats(seq_by_v):
        fwd = bwd = both = 0
        # Lag >= 2 within video: target color c at pos t (t>=2) where partner(c) appeared at <= t-2 (AND partner != seq[t-1])
        lag2_partner_hits = 0
        lag2_partner_elig = 0
        lag2_same_hits = 0
        lag2_same_elig = 0
        # Check cross-video pos6 -> next pos1
        cross_fwd = cross_bwd = cross_same = 0
        for v in range(1, 97):
            cs = seq_by_v[v]
            for k in range(5):
                a, b = cs[k], cs[k + 1]
                if (a, b) in FWD_PAIRS:
                    fwd += 1
                    both += 1
                elif (a, b) in BWD_PAIRS:
                    bwd += 1
                    both += 1
                if a == b:
                    both += 0
            for t in range(2, 6):
                cur = cs[t]
                prev = cs[t - 1]
                earlier = set(cs[:t - 1])
                for cand in range(7):
                    if cand in earlier and cand != prev:
                        lag2_same_elig += 1
                        if cur == cand:
                            lag2_same_hits += 1
                # Any color whose partner is in earlier (excluding prev) and cand itself not in earlier+prev
                for pc in earlier:
                    part = OYGBIV_MAP[pc]
                    if part >= 0 and part != prev and part not in earlier:
                        lag2_partner_elig += 1
                        if cur == part:
                            lag2_partner_hits += 1
            if v < 96:
                a = cs[5]
                b = seq_by_v[v + 1][0]
                if (a, b) in FWD_PAIRS:
                    cross_fwd += 1
                elif (a, b) in BWD_PAIRS:
                    cross_bwd += 1
                if a == b:
                    cross_same += 1
        return {
            "within_fwd": fwd, "within_bwd": bwd, "within_tot": both,
            "cross_fwd": cross_fwd, "cross_bwd": cross_bwd, "cross_tot": cross_fwd + cross_bwd,
            "cross_same": cross_same,
            "lag2_partner_rate": lag2_partner_hits / lag2_partner_elig if lag2_partner_elig else 0.0,
            "lag2_partner_hits": lag2_partner_hits, "lag2_partner_elig": lag2_partner_elig,
            "lag2_same_rate": lag2_same_hits / lag2_same_elig if lag2_same_elig else 0.0,
        }

    orig = {v: [r["vclr"] for r in by_v[v]] for v in range(1, 97)}
    obs = calc_stats(orig)

    # Null: within-video position permutation (preserves exact multiset per video!)
    null_within = []
    null_lag2_part = []
    null_asym = []
    for _ in range(n_perm):
        perm = {}
        for v in range(1, 97):
            arr = list(orig[v])
            rng.shuffle(arr)
            perm[v] = arr
        st = calc_stats(perm)
        null_within.append(st["within_tot"])
        null_lag2_part.append(st["lag2_partner_rate"])
        null_asym.append(st["within_fwd"] - st["within_bwd"])

    def summ(o, arr):
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        return {"obs": o, "null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p_high": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1)}

    return {
        "observed": obs,
        "vs_within_vid_perm": {
            "within_tot_xor1": summ(obs["within_tot"], null_within),
            "within_fwd_minus_bwd": summ(obs["within_fwd"] - obs["within_bwd"], null_asym),
            "lag2_partner_rate": summ(obs["lag2_partner_rate"], null_lag2_part),
        },
    }


def generator_shootout(by_v, rng, n_boot=2000):
    """Strict causal prequential comparison G0..G4 on V13-96 (all 504, pos1 84, pos2-6 420)."""
    def nll(p):
        return -math.log2(max(p, 1e-15))

    def norm(w):
        s = sum(w)
        return [x / s for x in w]

    counts = [0.0] * 7
    tot = 0.0
    excl_grid = [0.0, 0.1, 0.25, 0.4, 0.6, 1.0]
    pb_grid = [1.0, 1.3, 1.6, 2.0, 2.5, 3.2]
    dir_ratios = [0.6, 0.8, 1.0, 1.25, 1.6]  # multiplier on FWD vs BWD
    cross_grid = [1.0, 1.3, 1.6, 2.0, 2.5, 3.2]

    cum_g1 = [0.0] * len(excl_grid)
    cum_g2 = [[0.0] * len(pb_grid) for _ in excl_grid]
    cum_g3_pos1 = [0.0] * len(cross_grid)
    cum_g4 = [[[0.0] * len(dir_ratios) for _ in pb_grid] for _ in excl_grid]

    per_vid = {}
    for v in range(1, 97):
        be_1 = min(range(len(excl_grid)), key=lambda i: cum_g1[i]) if v >= 3 else 1
        be_2, bp_2 = min(
            ((ei, bi) for ei in range(len(excl_grid)) for bi in range(len(pb_grid))),
            key=lambda x: cum_g2[x[0]][x[1]]
        ) if v >= 3 else (1, 2)
        bc_3 = min(range(len(cross_grid)), key=lambda i: cum_g3_pos1[i]) if v >= 3 else 0
        be_4, bp_4, bd_4 = min(
            ((ei, bi, di) for ei in range(len(excl_grid)) for bi in range(len(pb_grid)) for di in range(len(dir_ratios))),
            key=lambda x: cum_g4[x[0]][x[1]][x[2]]
        ) if v >= 3 else (1, 2, 2)

        p_marg = [(counts[k] + 1.0) / (tot + 7.0) for k in range(7)]
        seen = [0] * 7
        vl = {"g0": [], "g1": [], "g2": [], "g3": [], "g4": [],
              "p1_g0": [], "p1_g3": [], "p26_g0": [], "p26_g2": [], "p26_g4": []}

        for p_idx in range(6):
            vc = by_v[v][p_idx]["vclr"]
            p0 = p_marg[vc]
            prev_c = by_v[v][p_idx - 1]["vclr"] if p_idx >= 1 else (by_v[v - 1][5]["vclr"] if v >= 2 else None)

            if p_idx == 0:
                chosen_g1 = p0
                chosen_g2 = p0
                chosen_g4 = p0
                chosen_g3 = p0
                if v >= 2:
                    part = OYGBIV_MAP[prev_c]
                    for ci, cb in enumerate(cross_grid):
                        w = list(p_marg)
                        if part >= 0:
                            w[part] *= cb
                        d = norm(w)
                        cum_g3_pos1[ci] += nll(d[vc])
                        if ci == bc_3:
                            chosen_g3 = d[vc]
            else:
                chosen_g1 = chosen_g2 = chosen_g3 = chosen_g4 = p0
                prev_w = by_v[v][p_idx - 1]["vclr"]
                part = OYGBIV_MAP[prev_w]
                for ei, ex in enumerate(excl_grid):
                    bw = [p_marg[k] * (ex if seen[k] > 0 else 1.0) for k in range(7)]
                    d1 = norm(bw)
                    cum_g1[ei] += nll(d1[vc])
                    if ei == be_1:
                        chosen_g1 = d1[vc]
                    for bi, pb in enumerate(pb_grid):
                        w2 = list(bw)
                        if part >= 0:
                            w2[part] *= pb
                        d2 = norm(w2)
                        cum_g2[ei][bi] += nll(d2[vc])
                        if ei == be_2 and bi == bp_2:
                            chosen_g2 = d2[vc]
                            chosen_g3 = d2[vc]
                        for di, dr in enumerate(dir_ratios):
                            w4 = list(bw)
                            if part >= 0:
                                mult = pb * dr if (prev_w, part) in FWD_PAIRS else pb / dr
                                w4[part] *= mult
                            d4 = norm(w4)
                            cum_g4[ei][bi][di] += nll(d4[vc])
                            if ei == be_4 and bi == bp_4 and di == bd_4:
                                chosen_g4 = d4[vc]

            if v >= 13:
                vl["g0"].append(nll(p0))
                vl["g1"].append(nll(chosen_g1))
                vl["g2"].append(nll(chosen_g2))
                vl["g3"].append(nll(chosen_g3))
                vl["g4"].append(nll(chosen_g4))
                if p_idx == 0:
                    vl["p1_g0"].append(nll(p0))
                    vl["p1_g3"].append(nll(chosen_g3))
                else:
                    vl["p26_g0"].append(nll(p0))
                    vl["p26_g2"].append(nll(chosen_g2))
                    vl["p26_g4"].append(nll(chosen_g4))
            seen[vc] += 1

        if v >= 13:
            per_vid[v] = vl
        for p_idx in range(6):
            counts[by_v[v][p_idx]["vclr"]] += 1.0
            tot += 1.0

    def boot(vids, kb, kc):
        vp = [(sum(per_vid[v][kb]), sum(per_vid[v][kc]), len(per_vid[v][kb])) for v in vids]
        tb = sum(x[0] for x in vp)
        tc = sum(x[1] for x in vp)
        tn = sum(x[2] for x in vp)
        gain = (tb - tc) / tn
        nv = len(vp)
        gs = []
        for _ in range(n_boot):
            bs = cs = ns = 0
            for _j in range(nv):
                sb, sc, n = vp[rng.randrange(nv)]
                bs += sb; cs += sc; ns += n
            gs.append((bs - cs) / ns)
        mu = sum(gs) / n_boot
        sd = math.sqrt(sum((x - mu) ** 2 for x in gs) / n_boot)
        return {"n": tn, "base": tb / tn, "cand": tc / tn, "gain": gain, "z": gain / sd if sd > 1e-12 else 0.0}

    v13_96 = list(range(13, 97))
    v13_36 = list(range(13, 37))
    v37_96 = list(range(37, 97))
    return {
        "V13-96": {
            "G1_excl_vs_G0": boot(v13_96, "g0", "g1"),
            "G2_excl_oy_vs_G1": boot(v13_96, "g1", "g2"),
            "G2_excl_oy_vs_G0": boot(v13_96, "g0", "g2"),
            "G3_plus_cross_vs_G2": boot(v13_96, "g2", "g3"),
            "G3_pos1_only_vs_G0": boot(v13_96, "p1_g0", "p1_g3"),
            "G4_directed_vs_G2": boot(v13_96, "g2", "g4"),
        },
        "V13-36": {
            "G1_excl_vs_G0": boot(v13_36, "g0", "g1"),
            "G2_excl_oy_vs_G0": boot(v13_36, "g0", "g2"),
        },
        "V37-96": {
            "G1_excl_vs_G0": boot(v37_96, "g0", "g1"),
            "G2_excl_oy_vs_G1": boot(v37_96, "g1", "g2"),
            "G2_excl_oy_vs_G0": boot(v37_96, "g0", "g2"),
            "G3_pos1_only_vs_G0": boot(v37_96, "p1_g0", "p1_g3"),
            "G4_directed_vs_G2": boot(v37_96, "g2", "g4"),
        },
    }


def xor1_cross_channel_coupling(by_v, rng, n_perm=1000):
    """Compare within-video Vclr XOR==1 transitions (n=101) vs non-XOR1 (n=379)."""
    # Precompute global LOVO modal Mcol per event
    tot_tab = [[0] * 6 for _ in range(36)]
    for v in range(1, 97):
        for r in by_v[v]:
            tot_tab[r["vxy"]][r["mx"]] += 1

    trans = []
    for v in range(1, 97):
        vr = by_v[v]
        vsub = Counter((r["vxy"], r["mx"]) for r in vr)
        for k in range(5):
            r0, r1 = vr[k], vr[k + 1]
            is_x1 = 1 if OYGBIV_MAP[r0["vclr"]] == r1["vclr"] else 0
            # LOVO Mcol hit at r1
            mode1 = max(range(6), key=lambda c: tot_tab[r1["vxy"]][c] - vsub[(r1["vxy"], c)])
            mc_hit1 = 1 if r1["mx"] == mode1 else 0
            dx = abs(r1["vx"] - r0["vx"])
            dy = abs(r1["vy"] - r0["vy"])
            manh = dx + dy
            euc = math.sqrt(dx * dx + dy * dy)
            same_vc = 1 if r0["vx"] == r1["vx"] else 0
            same_vr = 1 if r0["vy"] == r1["vy"] else 0
            same_mc = 1 if r0["mx"] == r1["mx"] else 0
            same_mr = (1 if r0["my"] == r1["my"] else 0) if (r0["strict_xy"] and r1["strict_xy"]) else None
            same_mcl = (1 if r0["mclr"] == r1["mclr"] else 0) if (r0["strict_mclr"] and r1["strict_mclr"]) else None
            mcl_x1 = (1 if OYGBIV_MAP[r0["mclr"]] == r1["mclr"] else 0) if (r0["strict_mclr"] and r1["strict_mclr"]) else None
            trans.append((is_x1, manh, euc, same_vc, same_vr, mc_hit1, same_mc, same_mr, same_mcl, mcl_x1))

    metrics = [
        ("manh_dist", 1), ("eucl_dist", 2), ("same_vcol", 3), ("same_vrow", 4),
        ("mcol_lovo_acc_at_t1", 5), ("same_mcol", 6), ("same_mrow", 7), ("same_mclr", 8), ("mclr_xor1", 9),
    ]
    flags = [t[0] for t in trans]
    res = {"n_xor1": sum(flags), "n_non_xor1": len(flags) - sum(flags)}
    for nm, idx in metrics:
        valid = [(flags[i], trans[i][idx]) for i in range(len(trans)) if trans[i][idx] is not None]
        f_sub = [x[0] for x in valid]
        v_sub = [x[1] for x in valid]
        n1 = sum(f_sub)
        n0 = len(f_sub) - n1
        obs1 = sum(v_sub[i] for i in range(len(valid)) if f_sub[i]) / n1
        obs0 = sum(v_sub[i] for i in range(len(valid)) if not f_sub[i]) / n0
        diff = obs1 - obs0
        perm_v = list(v_sub)
        diffs = []
        tot_v = sum(v_sub)
        for _ in range(n_perm):
            rng.shuffle(perm_v)
            s1 = sum(perm_v[i] for i in range(len(valid)) if f_sub[i])
            diffs.append((s1 / n1) - ((tot_v - s1) / n0))
        mu = sum(diffs) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / n_perm)
        p2 = (1 + sum(1 for x in diffs if abs(x) >= abs(diff))) / (n_perm + 1)
        res[nm] = {
            "n_valid": len(valid), "mean_xor1": obs1, "mean_non_xor1": obs0,
            "diff": diff, "z": (diff - mu) / sd if sd > 1e-12 else 0.0, "p_two_sided": p2,
        }
    return res


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v = load_by_v()

    het = vclr_heterogeneity_scan(by_v, rng, n_perm=1000)
    dir_lag = directed_and_lag_memory_audit(by_v, rng, n_perm=1000)
    shoot = generator_shootout(by_v, rng, n_boot=2000)
    coup = xor1_cross_channel_coupling(by_v, rng, n_perm=1000)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": 576, "elapsed_s": elapsed},
        "heterogeneity_scan": het,
        "directed_and_lag_memory": dir_lag,
        "generator_shootout": shoot,
        "xor1_cross_channel_coupling": coup,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 3 done in {elapsed:.2f}s")
    print("Heterogeneity:", het)
    print("Directed & lag memory:", dir_lag)
    print("Generator shootout:")
    for era, d in shoot.items():
        print(f"  {era}:")
        for k, v in d.items():
            print(f"    {k:24s}: gain={v['gain']:+.5f} z={v['z']:+.2f} (n={v['n']})")
    print("Coupling (n_xor1=%d vs %d):" % (coup["n_xor1"], coup["n_non_xor1"]))
    for k, v in coup.items():
        if isinstance(v, dict):
            print(f"  {k:22s}: xor1={v['mean_xor1']:.4f} non={v['mean_non_xor1']:.4f} z={v['z']:+.2f} p={v['p_two_sided']:.3f}")


if __name__ == "__main__":
    main()

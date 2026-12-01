#!/usr/bin/env python3
"""
Round 17 Track 2: Exact Audit of Mclr Lag-1 Self-Avoidance (z=-2.92),
7x7 Lag-1 Transition Matrix, Lag 1..5 Decay Profile, and Strict-Causal Mclr Benchmark (V13-96).
Deterministic seed 20261248; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261248
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round17/arcus_r17_track2_results.json"

CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}
# RY/GB/IV pairing (O=1 singleton; R=0<->Y=2, G=3<->B=4, I=5<->V=6)
RYGBIV_MAP = [2, -1, 0, 4, 3, 6, 5]


def gen_105_pairings():
    out = []
    for single in range(7):
        rem = [x for x in range(7) if x != single]
        subs = []
        def rec(r, cur):
            if not r:
                subs.append(cur)
                return
            a = r[0]
            for i in range(1, len(r)):
                rec(r[1:i] + r[i + 1:], cur + [(a, r[i])])
        rec(rem, [])
        for prs in subs:
            pmap = [-1] * 7
            for u, w in prs:
                pmap[u] = w
                pmap[w] = u
            out.append(pmap)
    return out


PAIRINGS_105 = gen_105_pairings()


def load_mclr_seqs():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    by_v_strict = {v: [None] * 6 for v in range(1, 97)}
    by_v_allid = {v: [None] * 6 for v in range(1, 97)}
    for r in raw["records"]:
        v, p = r["video"], r["position"] - 1
        ch = r["morse"][2]
        st = r["morse_character_statuses"][2]
        if ch in CLR_IDX and st in ("identified", "identified_terminal_fragment"):
            by_v_strict[v][p] = CLR_IDX[ch]
        if ch in CLR_IDX and r["all_characters_identified"]:
            by_v_allid[v][p] = CLR_IDX[ch]
    return by_v_strict, by_v_allid


def lag_profile(by_v, v_lo, v_hi, label, rng, n_perm=1000):
    vids = list(range(v_lo, v_hi + 1))

    def calc_lags(seq_map):
        same = [0] * 6  # idx 1..5 within-vid, idx 0 = cross-vid pos6->pos1
        tot = [0] * 6
        for v in vids:
            arr = seq_map[v]
            for d in range(1, 6):
                for t in range(6 - d):
                    a, b = arr[t], arr[t + d]
                    if a is not None and b is not None:
                        tot[d] += 1
                        if a == b:
                            same[d] += 1
            if v + 1 <= v_hi:
                a, b = arr[5], seq_map[v + 1][0]
                if a is not None and b is not None:
                    tot[0] += 1
                    if a == b:
                        same[0] += 1
        return [same[d] / tot[d] if tot[d] else 0.0 for d in range(6)], same, tot

    obs_rates, obs_same, obs_tot = calc_lags(by_v)

    # Null 1: Global shuffle across all valid slots in vids (breaks within-vid multisets too)
    valid_slots = []
    valid_vals = []
    for v in vids:
        for p in range(6):
            if by_v[v][p] is not None:
                valid_slots.append((v, p))
                valid_vals.append(by_v[v][p])

    null_glob = [[] for _ in range(6)]
    perm_vals = list(valid_vals)
    seq_buf = {v: [None] * 6 for v in vids}
    for _ in range(n_perm):
        rng.shuffle(perm_vals)
        for (v, p), val in zip(valid_slots, perm_vals):
            seq_buf[v][p] = val
        rates, _, _ = calc_lags(seq_buf)
        for d in range(6):
            null_glob[d].append(rates[d])

    # Null 2: Within-video position shuffle (tests lag1 vs lag2..5 ordering conditional on multiset)
    null_wvid = [[] for _ in range(6)]
    for _ in range(n_perm):
        for v in vids:
            arr = list(by_v[v])
            rng.shuffle(arr)
            seq_buf[v] = arr
        rates, _, _ = calc_lags(seq_buf)
        for d in range(6):
            null_wvid[d].append(rates[d])

    res = {"label": label, "v_range": [v_lo, v_hi]}
    for d, nm in [(1, "lag1_within"), (2, "lag2_within"), (3, "lag3_within"),
                  (4, "lag4_within"), (5, "lag5_within"), (0, "cross_pos6_pos1")]:
        def stat(nulls):
            mu = sum(nulls) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
            o = obs_rates[d]
            return {"null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                    "p_low": (1 + sum(1 for x in nulls if x <= o)) / (n_perm + 1)}
        res[nm] = {
            "hits": obs_same[d], "tot": obs_tot[d], "rate": obs_rates[d],
            "vs_global": stat(null_glob[d]),
            "vs_within_vid": stat(null_wvid[d]),
        }
    return res


def transition_matrix_7x7(by_v, v_lo, v_hi, label, rng, n_perm=1000):
    vids = list(range(v_lo, v_hi + 1))

    def build_mat(seq_map):
        mat = [[0] * 7 for _ in range(7)]
        for v in vids:
            arr = seq_map[v]
            for k in range(5):
                a, b = arr[k], arr[k + 1]
                if a is not None and b is not None:
                    mat[a][b] += 1
        return mat

    obs_mat = build_mat(by_v)
    null_cells = [[[] for _ in range(7)] for _ in range(7)]
    null_diag_sum = []
    seq_buf = {v: None for v in vids}
    for _ in range(n_perm):
        for v in vids:
            arr = list(by_v[v])
            rng.shuffle(arr)
            seq_buf[v] = arr
        m = build_mat(seq_buf)
        ds = 0
        for a in range(7):
            ds += m[a][a]
            for b in range(7):
                null_cells[a][b].append(m[a][b])
        null_diag_sum.append(ds)

    diag_obs = sum(obs_mat[a][a] for a in range(7))
    mu_d = sum(null_diag_sum) / n_perm
    sd_d = math.sqrt(sum((x - mu_d) ** 2 for x in null_diag_sum) / n_perm)

    diag_rows = []
    off_rows = []
    for a in range(7):
        for b in range(7):
            arr = null_cells[a][b]
            mu = sum(arr) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
            o = obs_mat[a][b]
            z = (o - mu) / sd if sd > 1e-12 else 0.0
            entry = {"pair": f"{CLRS[a]}->{CLRS[b]}", "obs": o, "exp_within": mu, "z": z}
            if a == b:
                diag_rows.append(entry)
            else:
                off_rows.append(entry)
    off_rows.sort(key=lambda r: -abs(r["z"]))
    return {
        "label": label,
        "diag_sum_obs": diag_obs,
        "diag_sum_exp_within": mu_d,
        "diag_sum_z_within": (diag_obs - mu_d) / sd_d if sd_d > 1e-12 else 0.0,
        "diag_sum_p_low": (1 + sum(1 for x in null_diag_sum if x <= diag_obs)) / (n_perm + 1),
        "diagonals": diag_rows,
        "top8_off_diag_by_abs_z": off_rows[:8],
    }


def causal_mclr_benchmark(by_v, rng, n_boot=2000):
    """Strict causal prequential comparison C0..C4 on V13-96."""
    def nll(p):
        return -math.log2(max(p, 1e-15))

    def norm(w):
        s = sum(w)
        return [x / s for x in w]

    counts = [0.0] * 7
    tot = 0.0
    gammas = [0.0, 0.25, 0.45, 0.65, 0.85, 1.0]
    pb_grid = [1.0, 1.3, 1.6, 2.0, 2.6]

    cum_c1 = [0.0] * len(gammas)
    cum_c2 = [0.0] * len(gammas)
    cum_c3 = [[0.0] * len(pb_grid) for _ in gammas]
    cum_c4 = [[[0.0] * len(pb_grid) for _ in range(105)] for _ in gammas]

    per_vid = {}
    for v in range(1, 97):
        b1 = min(range(len(gammas)), key=lambda i: cum_c1[i]) if v >= 3 else 3
        b2 = min(range(len(gammas)), key=lambda i: cum_c2[i]) if v >= 3 else 4
        b3_g, b3_b = min(((gi, bi) for gi in range(len(gammas)) for bi in range(len(pb_grid))),
                         key=lambda x: cum_c3[x[0]][x[1]]) if v >= 3 else (3, 1)
        b4_g, b4_p, b4_b = min(((gi, pi, bi) for gi in range(len(gammas)) for pi in range(105) for bi in range(len(pb_grid))),
                               key=lambda x: cum_c4[x[0]][x[1]][x[2]]) if v >= 3 else (3, 0, 1)

        p_marg = [(counts[k] + 1.0) / (tot + 7.0) for k in range(7)]
        seen = [0] * 7
        vl = {"all_c0": [], "all_c1": [], "all_c2": [], "all_c3": [], "all_c4": [],
              "p26_c0": [], "p26_c1": [], "p26_c2": [], "p26_c3": [], "p26_c4": []}

        for p_idx in range(6):
            mc = by_v[v][p_idx]
            prev = by_v[v][p_idx - 1] if p_idx >= 1 else None
            if mc is not None:
                p0 = p_marg[mc]
                ch1 = ch2 = ch3 = ch4 = p0
                if p_idx >= 1 and prev is not None:
                    for gi, gm in enumerate(gammas):
                        # C1: lag1 penalty ONLY on prev
                        w1 = list(p_marg)
                        w1[prev] *= gm
                        d1 = norm(w1)
                        cum_c1[gi] += nll(d1[mc])
                        if gi == b1:
                            ch1 = d1[mc]

                        # C2: full within-video exclusion
                        w2 = [p_marg[k] * (gm if seen[k] > 0 else 1.0) for k in range(7)]
                        d2 = norm(w2)
                        cum_c2[gi] += nll(d2[mc])
                        if gi == b2:
                            ch2 = d2[mc]

                        # C3: lag1 + fixed RY/GB/IV
                        part_ry = RYGBIV_MAP[prev]
                        for bi, pb in enumerate(pb_grid):
                            w3 = list(w1)
                            if part_ry >= 0:
                                w3[part_ry] *= pb
                            d3 = norm(w3)
                            cum_c3[gi][bi] += nll(d3[mc])
                            if gi == b3_g and bi == b3_b:
                                ch3 = d3[mc]

                        # C4: lag1 + adaptive 105
                        for pi in range(105):
                            part_a = PAIRINGS_105[pi][prev]
                            for bi, pb in enumerate(pb_grid):
                                w4 = list(w1)
                                if part_a >= 0:
                                    w4[part_a] *= pb
                                d4 = norm(w4)
                                cum_c4[gi][pi][bi] += nll(d4[mc])
                                if gi == b4_g and pi == b4_p and bi == b4_b:
                                    ch4 = d4[mc]

                if v >= 13:
                    vl["all_c0"].append(nll(p0))
                    vl["all_c1"].append(nll(ch1))
                    vl["all_c2"].append(nll(ch2))
                    vl["all_c3"].append(nll(ch3))
                    vl["all_c4"].append(nll(ch4))
                    if p_idx >= 1 and prev is not None:
                        vl["p26_c0"].append(nll(p0))
                        vl["p26_c1"].append(nll(ch1))
                        vl["p26_c2"].append(nll(ch2))
                        vl["p26_c3"].append(nll(ch3))
                        vl["p26_c4"].append(nll(ch4))

            if mc is not None:
                seen[mc] += 1

        if v >= 13:
            per_vid[v] = vl
        for p_idx in range(6):
            mc = by_v[v][p_idx]
            if mc is not None:
                counts[mc] += 1.0
                tot += 1.0

    def boot(vids, kb, kc):
        vp = [(sum(per_vid[v][kb]), sum(per_vid[v][kc]), len(per_vid[v][kb])) for v in vids if len(per_vid[v][kb]) > 0]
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

    out = {}
    for nm, vs in [("V13-96", list(range(13, 97))), ("V13-36", list(range(13, 37))), ("V37-96", list(range(37, 97)))]:
        out[nm] = {
            "p26_C1_lag1_vs_C0": boot(vs, "p26_c0", "p26_c1"),
            "p26_C2_excl_vs_C0": boot(vs, "p26_c0", "p26_c2"),
            "p26_C3_lag1_RY_vs_C0": boot(vs, "p26_c0", "p26_c3"),
            "p26_C3_lag1_RY_vs_C1": boot(vs, "p26_c1", "p26_c3"),
            "p26_C4_lag1_ad_vs_C0": boot(vs, "p26_c0", "p26_c4"),
            "all6_C1_lag1_vs_C0": boot(vs, "all_c0", "all_c1"),
            "all6_C3_lag1_RY_vs_C0": boot(vs, "all_c0", "all_c3"),
        }
    return out


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v_strict, by_v_allid = load_mclr_seqs()

    lags = {
        "strict_V01-96": lag_profile(by_v_strict, 1, 96, "strict_V01-96", rng, 1000),
        "strict_V01-36": lag_profile(by_v_strict, 1, 36, "strict_V01-36", rng, 1000),
        "strict_V37-96": lag_profile(by_v_strict, 37, 96, "strict_V37-96", rng, 1000),
        "allid570_V01-96": lag_profile(by_v_allid, 1, 96, "allid570_V01-96", rng, 1000),
    }

    trans = {
        "strict_V01-96": transition_matrix_7x7(by_v_strict, 1, 96, "strict_V01-96", rng, 1000),
        "strict_V37-96": transition_matrix_7x7(by_v_strict, 37, 96, "strict_V37-96", rng, 1000),
    }

    causal = causal_mclr_benchmark(by_v_strict, rng, n_boot=2000)

    elapsed = time.time() - t0
    out = {
        "meta": {
            "seed": SEED,
            "n_strict_mclr": sum(1 for v in range(1, 97) for x in by_v_strict[v] if x is not None),
            "n_allid_mclr": sum(1 for v in range(1, 97) for x in by_v_allid[v] if x is not None),
            "elapsed_s": elapsed,
        },
        "lag_profiles": lags,
        "transition_matrices": trans,
        "causal_benchmark": causal,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 2 done in {elapsed:.2f}s (n_strict={out['meta']['n_strict_mclr']}, n_allid={out['meta']['n_allid_mclr']})")
    for k, lp in lags.items():
        print(f"  LagProfile {k}:")
        for nm in ["lag1_within", "lag2_within", "lag3_within", "lag4_within", "lag5_within", "cross_pos6_pos1"]:
            r = lp[nm]
            print(f"    {nm:16s}: {r['hits']:3d}/{r['tot']:3d} ({r['rate']:.3f}) | vs_glob z={r['vs_global']['z']:+.2f} p={r['vs_global']['p_low']:.3f} | vs_wvid z={r['vs_within_vid']['z']:+.2f} p={r['vs_within_vid']['p_low']:.3f}")
    for k, tm in trans.items():
        print(f"  7x7 {k}: diag_sum={tm['diag_sum_obs']} vs within_exp={tm['diag_sum_exp_within']:.1f} z={tm['diag_sum_z_within']:+.2f} p_low={tm['diag_sum_p_low']:.3f}")
        print("    diags:", [(d["pair"], d["obs"], round(d["exp_within"], 1), round(d["z"], 2)) for d in tm["diagonals"]])
        print("    top_off:", [(d["pair"], d["obs"], round(d["exp_within"], 1), round(d["z"], 2)) for d in tm["top8_off_diag_by_abs_z"][:5]])
    print("Causal Mclr benchmark:")
    for era, d in causal.items():
        print(f"  {era}:")
        for k, v in d.items():
            print(f"    {k:24s} (n={v['n']}): gain={v['gain']:+.5f} z={v['z']:+.2f}")


if __name__ == "__main__":
    main()

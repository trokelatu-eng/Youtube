#!/usr/bin/env python3
"""
Arcus Grid Round 13 - Track 2: Mclr Exhaustive 105-Pairing Search & Strict Causal Benchmark
Seed: 20261231
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round13/arcus_r13_track2_results.json")
SEED = 20261231

CLRS = list("ROYGBIV")
CLR_TO_I = {c: i for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def generate_105_pairings():
    pairings = []
    def pair_6(elems):
        if not elems:
            return [[]]
        first = elems[0]
        res = []
        for idx in range(1, len(elems)):
            partner = elems[idx]
            rest = elems[1:idx] + elems[idx + 1:]
            for sub in pair_6(rest):
                res.append([(first, partner)] + sub)
        return res

    for single in range(7):
        rem = [i for i in range(7) if i != single]
        for pairs in pair_6(rem):
            pmap = [-1] * 7
            p_edges = []
            for a, b in pairs:
                pmap[a] = b
                pmap[b] = a
                p_edges.append((min(a, b), max(a, b)))
            label = "/".join(CLRS[a] + CLRS[b] for a, b in sorted(pairs))
            pairings.append((label, tuple(pmap), tuple(p_edges)))
    assert len(pairings) == 105
    return pairings


ALL_105 = generate_105_pairings()


def exhaustive_105_and_21_pairs_mclr(recs, rng, n_perms=2000):
    """Test all 105 3-pairings and 21 individual pairs on n=474 within-video Mclr transitions."""
    by_v = [[None if r["morse"][2] == "?" else CLR_TO_I[r["morse"][2]] for r in recs[v * 6 : (v + 1) * 6]] for v in range(96)]

    def count_21_pairs(grid):
        c21 = [0] * 49  # a*7 + b with a<=b
        for v in range(96):
            row = grid[v]
            for p in range(5):
                a, b = row[p], row[p + 1]
                if a is not None and b is not None:
                    if a <= b:
                        c21[a * 7 + b] += 1
                    else:
                        c21[b * 7 + a] += 1
        return c21

    obs_c21 = count_21_pairs(by_v)
    n_within = sum(obs_c21)
    assert n_within == 474

    # Score all 105 pairings cleanly
    edge_lists = [[a * 7 + b for a, b in p_edges] for _, _, p_edges in ALL_105]
    def score_all_105(c21):
        return [c21[e[0]] + c21[e[1]] + c21[e[2]] for e in edge_lists]

    obs_105 = score_all_105(obs_c21)
    ranked_obs = sorted([(obs_105[i], ALL_105[i][0]) for i in range(105)], reverse=True)
    rygibv_idx = next(i for i, (lbl, _, _) in enumerate(ALL_105) if lbl == "RY/GI/BV")
    oygbiv_idx = next(i for i, (lbl, _, _) in enumerate(ALL_105) if lbl == "OY/GB/IV")
    obs_rygibv = obs_105[rygibv_idx]
    obs_oygbiv = obs_105[oygbiv_idx]

    # 2000 within-video position shuffles keeping '?' fixed
    null_max_105 = []
    null_rygibv = []
    null_c21 = [[] for _ in range(49)]
    gw = [list(row) for row in by_v]
    valid_slots = [[p for p in range(6) if by_v[v][p] is not None] for v in range(96)]

    for _ in range(n_perms):
        for v in range(96):
            slots = valid_slots[v]
            vals = [by_v[v][p] for p in slots]
            rng.shuffle(vals)
            for p, val in zip(slots, vals):
                gw[v][p] = val
        c21 = count_21_pairs(gw)
        s105 = score_all_105(c21)
        null_max_105.append(max(s105))
        null_rygibv.append(s105[rygibv_idx])
        for a in range(7):
            for b in range(a, 7):
                idx = a * 7 + b
                null_c21[idx].append(c21[idx])

    p_max105 = (sum(1 for x in null_max_105 if x >= ranked_obs[0][0]) + 1) / (n_perms + 1)
    p_ry_max = (sum(1 for x in null_max_105 if x >= obs_rygibv) + 1) / (n_perms + 1)
    p_ry_single = (sum(1 for x in null_rygibv if x >= obs_rygibv) + 1) / (n_perms + 1)
    mu_ry = sum(null_rygibv) / n_perms
    sd_ry = math.sqrt(sum((x - mu_ry) ** 2 for x in null_rygibv) / n_perms)

    pairs_21 = []
    for a in range(7):
        for b in range(a + 1, 7):
            idx = a * 7 + b
            nl = null_c21[idx]
            mu = sum(nl) / n_perms
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
            pairs_21.append({
                "pair": CLRS[a] + CLRS[b],
                "xor": (a + 1) ^ (b + 1),
                "obs": obs_c21[idx],
                "null_mean": round(mu, 2),
                "z": round((obs_c21[idx] - mu) / sd, 3) if sd > 0 else 0.0,
            })
    pairs_21.sort(key=lambda d: -abs(d["z"]))

    return {
        "n_within_pairs": n_within,
        "top5_pairings": [{"pairing": lbl, "count": cnt} for cnt, lbl in ranked_obs[:5]],
        "RYGIBV_xor2": {"obs": obs_rygibv, "rank_of_105": [lbl for _, lbl in ranked_obs].index("RY/GI/BV") + 1, "null_mean": round(mu_ry, 2), "z_single": round((obs_rygibv - mu_ry) / sd_ry, 3), "p_single": round(p_ry_single, 4), "p_max105": round(p_ry_max, 4)},
        "OYGBIV_xor1": {"obs": obs_oygbiv, "rank_of_105": [lbl for _, lbl in ranked_obs].index("OY/GB/IV") + 1},
        "best_pairing_max105_p": round(p_max105, 4),
        "best_pairing_null_max_mean": round(sum(null_max_105) / n_perms, 2),
        "top_pairs_21": pairs_21,
    }


def causal_mclr_benchmark(recs, laplace_alpha=0.5):
    """Strict past-only within-video V13-96 Mclr benchmark (pos 2..6 without '?')."""
    # Build transitions (bk, vid, pos, prev_c, cur_c, emask, enonprev) skipping any '?' in prev or cur
    mclr_all = [None if r["morse"][2] == "?" else CLR_TO_I[r["morse"][2]] for r in recs]
    trans = []
    for i, r in enumerate(recs):
        p = r["position"]
        if p == 1 or mclr_all[i] is None or mclr_all[i - 1] is None:
            continue
        v = r["video"]
        cur = mclr_all[i]
        prev = mclr_all[i - 1]
        emask = 0
        enonprev = 0
        for d in range(1, p):
            ce = mclr_all[i - d]
            if ce is not None:
                emask |= (1 << ce)
                if d >= 2:
                    enonprev |= (1 << ce)
        trans.append(((v - 1) // 12, v, p, prev, cur, emask, enonprev))

    rygibv_pmap = next(pm for lbl, pm, _ in ALL_105 if lbl == "RY/GI/BV")

    def get_pm(bk):
        tr_toks = [c for c in mclr_all[: bk * 72] if c is not None]
        cnt = Counter(tr_toks)
        denom = len(tr_toks) + 7.0 * laplace_alpha
        return [(cnt[c] + laplace_alpha) / denom for c in range(7)]

    def fast_fit(tr_trans, pm, pcands, p1_grid, p2_grid, boost_grid, tie_p1_p2=True):
        grouped = defaultdict(lambda: [0] * 7)
        for _, _, _, pr, cur, em, enp in tr_trans:
            grouped[(pr, em, enp)][cur] += 1
        ctx_items = list(grouped.items())
        pen_pairs = [(p1, p1) for p1 in p1_grid] if tie_p1_p2 else [(p1, p2) for p1 in p1_grid for p2 in p2_grid]
        best_loss = 1e18
        best_cfg = None
        for p1, p2 in pen_pairs:
            ctx_base = []
            for (pr, em, enp), tcnts in ctx_items:
                wb = [0.0] * 7
                bsum = 0.0
                for c in range(7):
                    w = pm[c]
                    if c == pr:
                        w *= p1
                    elif (enp >> c) & 1:
                        w *= p2
                    wb[c] = w
                    bsum += w
                tot_n = sum(tcnts)
                base_num = sum(tcnts[c] * math.log2(wb[c]) for c in range(7) if tcnts[c] > 0)
                ctx_base.append((pr, wb, bsum, tot_n, tcnts, base_num))
            for boost in boost_grid:
                lb = math.log2(boost)
                db = boost - 1.0
                for plbl, pmap in pcands:
                    if boost == 1.0 and pmap is not None and plbl != pcands[0][0]:
                        continue
                    tl = 0.0
                    for pr, wb, bsum, tot_n, tcnts, base_num in ctx_base:
                        partner = -1 if pmap is None else pmap[pr]
                        if partner < 0 or boost == 1.0:
                            tl += tot_n * math.log2(bsum) - base_num
                        else:
                            tl += tot_n * math.log2(bsum + db * wb[partner]) - (base_num + tcnts[partner] * lb)
                    if tl < best_loss - 1e-12:
                        best_loss = tl
                        best_cfg = (plbl, pmap, p1, p2, boost)
        return best_cfg

    pcands_105 = [(lbl, pm) for lbl, pm, _ in ALL_105]
    events_by_m = defaultdict(list)
    choices = defaultdict(list)

    for bk in range(1, 8):
        pm = get_pm(bk)
        tr = [t for t in trans if t[0] < bk]
        te = [t for t in trans if t[0] == bk]
        c0 = ("NONE", None, 1.0, 1.0, 1.0)
        c1 = fast_fit(tr, pm, [("NONE", None)], [0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [1.0], [1.0], True)
        c2 = fast_fit(tr, pm, [("RY/GI/BV", rygibv_pmap)], [0.3, 0.5, 0.7, 0.85, 1.0], [1.0], [1.0, 1.25, 1.5, 1.75, 2.0], True)
        c3 = fast_fit(tr, pm, pcands_105, [0.3, 0.5, 0.7, 0.85, 1.0], [1.0], [1.0, 1.25, 1.5, 1.75, 2.0], True)
        c4 = fast_fit(tr, pm, [("NONE", None)], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0], [1.0], [1.0], False)

        for mname, cfg in [
            ("M0_marginal", c0),
            ("M1_excl_only", c1),
            ("M2_excl_plus_fixed_RYGIBV", c2),
            ("M3_excl_plus_adaptive_105", c3),
            ("M4_lag1_antirepeat_only", c4),
        ]:
            plbl, pmap, p1, p2, boost = cfg
            choices[mname].append({"block": bk + 1, "pairing": plbl, "p1": p1, "p2": p2, "boost": boost})
            for _, v, p, pr, cur, em, enp in te:
                partner = -1 if pmap is None else pmap[pr]
                ps = []
                for c in range(7):
                    w = pm[c]
                    if c == pr:
                        w *= p1
                    elif (enp >> c) & 1:
                        w *= p2
                    if c == partner:
                        w *= boost
                    ps.append(w)
                s = sum(ps)
                ps = [x / s for x in ps]
                pred = max(range(7), key=lambda c: (ps[c], -c))
                events_by_m[mname].append({"video": v, "hit": 1 if pred == cur else 0, "ll": -math.log2(ps[cur])})

    base = events_by_m["M0_marginal"]
    n = len(base)
    bh = sum(e["hit"] for e in base)
    bll = sum(e["ll"] for e in base) / n
    out = {}
    for mname, ev in events_by_m.items():
        ch = sum(e["hit"] for e in ev)
        cll = sum(e["ll"] for e in ev) / n
        vd = defaultdict(float)
        vn = defaultdict(int)
        for b, c in zip(base, ev):
            vd[b["video"]] += b["ll"] - c["ll"]
            vn[b["video"]] += 1
        vals = [vd[v] / vn[v] for v in sorted(vd)]
        mv = sum(vals) / len(vals)
        var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1)
        se = math.sqrt(var / len(vals))
        z = mv / se if se > 0 else 0.0
        out[mname] = {
            "n": n,
            "hits": ch,
            "acc": round(ch / n, 4),
            "delta_hits": ch - bh,
            "ll": round(cll, 6),
            "gain_bits": round(bll - cll, 6),
            "cluster_z": round(z, 3),
            "choices": choices[mname],
        }
    return out


def main():
    rng = random.Random(SEED)
    recs = load_records()
    p_res = exhaustive_105_and_21_pairs_mclr(recs, rng, n_perms=2000)
    c_res = causal_mclr_benchmark(recs, laplace_alpha=0.5)

    out = {"seed": SEED, "mclr_105_pairings_and_21_pairs": p_res, "causal_mclr_benchmark_v13_96": c_res}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 13 Track 2 Summary ===")
    print("Top-5 Mclr pairings (of 105):", p_res["top5_pairings"])
    print("RY/GI/BV (XOR==2):", p_res["RYGIBV_xor2"], "| best_max105_p=", p_res["best_pairing_max105_p"])
    print("Top-5 individual pairs:", p_res["top_pairs_21"][:5])
    print("\nCausal Mclr Benchmark (V13-96 pos 2..6):")
    for mname, d in c_res.items():
        print(f"  {mname:26s}: hits={d['hits']}/{d['n']} ({d['acc']:.4f}, dh={d['delta_hits']:+d}) ll={d['ll']:.6f} gain={d['gain_bits']:+.6f} z={d['cluster_z']:+.2f}")


if __name__ == "__main__":
    main()

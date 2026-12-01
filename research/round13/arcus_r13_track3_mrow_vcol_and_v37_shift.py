#!/usr/bin/env python3
"""
Arcus Grid Round 13 - Track 3: Mrow<->Vcol Early-Era Dissection & Synchronized 7-Channel Changepoint Scan
Seed: 20261232
"""

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round13/arcus_r13_track3_results.json")
SEED = 20261232

COLS = list("ABCDEF")
ROWS = list("123456")


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def mi_and_cmi_perm(xs, ys, strata, rng, n_perms=1000):
    n = len(xs)
    def mi_val(xl):
        cx = Counter(xl)
        cy = Counter(ys)
        cxy = Counter(zip(xl, ys))
        return sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())

    def cmi_val(xl):
        by_s = defaultdict(list)
        for x, y, s in zip(xl, ys, strata):
            by_s[s].append((x, y))
        cmi = 0.0
        for pairs in by_s.values():
            ns = len(pairs)
            if ns <= 1:
                continue
            cx = Counter(x for x, _ in pairs)
            cy = Counter(y for _, y in pairs)
            cxy = Counter(pairs)
            cmi += (ns / n) * sum((c / ns) * math.log2((c / ns) / ((cx[x] / ns) * (cy[y] / ns))) for (x, y), c in cxy.items())
        return cmi

    obs_mi = mi_val(xs)
    obs_cmi = cmi_val(xs)

    xw = list(xs)
    nl_mi = []
    for _ in range(n_perms):
        rng.shuffle(xw)
        nl_mi.append(mi_val(xw))

    by_s_idx = defaultdict(list)
    for i, s in enumerate(strata):
        by_s_idx[s].append(i)
    xw2 = list(xs)
    nl_cmi = []
    for _ in range(n_perms):
        for idxs in by_s_idx.values():
            vals = [xs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                xw2[i] = val
        nl_cmi.append(cmi_val(xw2))

    def sm(obs, nl):
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        p = (sum(1 for x in nl if x >= obs) + 1) / (len(nl) + 1)
        return {"n": n, "obs_bits": round(obs, 4), "null_bits": round(mu, 4), "excess_bits": round(obs - mu, 4), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round(p, 4)}

    return {"I_uncond": sm(obs_mi, nl_mi), "I_cond_Mcol": sm(obs_cmi, nl_cmi)}


def dissect_mrow_vcol(recs, rng):
    def dedup(sub):
        seen = set()
        out = []
        for r in sub:
            k = (r["morse"], r["visual"])
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    v01_36 = [r for r in recs if r["video"] <= 36]
    v13_36 = [r for r in recs if 13 <= r["video"] <= 36]
    v37_96 = [r for r in recs if r["video"] >= 37 and not (r["video"] == 95 and r["position"] == 6)]

    def table_6x6(sub):
        mat = [[0] * 6 for _ in range(6)]
        for r in sub:
            mat[ROWS.index(r["morse"][1])][COLS.index(r["visual"][0])] += 1
        return mat

    subsets = {
        "V01_36_all216": v01_36,
        "V01_36_dedup_unique_MV": dedup(v01_36),
        "V13_36_all144": v13_36,
        "V37_96_strict359": v37_96,
    }
    mi_tests = {}
    for name, sub in subsets.items():
        mi_tests[name] = mi_and_cmi_perm(
            [r["visual"][0] for r in sub],
            [r["morse"][1] for r in sub],
            [r["morse"][0] for r in sub],
            rng,
            1000,
        )

    # Test Vcol == pi(Mrow), (Vcol - Mrow) mod 6, (Vcol + Mrow) mod 6 in V01-36 vs 500 within-Mcol nulls
    perms = list(itertools.permutations(range(6)))
    mr = [ROWS.index(r["morse"][1]) for r in v01_36]
    vc = [COLS.index(r["visual"][0]) for r in v01_36]
    mc = [r["morse"][0] for r in v01_36]

    def eval_rules(vc_list):
        mat = [[0] * 6 for _ in range(6)]
        d_sub = [0] * 6
        d_add = [0] * 6
        for i in range(len(mr)):
            mat[mr[i]][vc_list[i]] += 1
            d_sub[(vc_list[i] - mr[i]) % 6] += 1
            d_add[(vc_list[i] + mr[i]) % 6] += 1
        b720 = max(sum(mat[r][pi[r]] for r in range(6)) for pi in perms)
        return b720, max(d_sub), max(d_add)

    obs_720, obs_sub, obs_add = eval_rules(vc)
    by_mc = defaultdict(list)
    for i, m in enumerate(mc):
        by_mc[m].append(i)
    vw = list(vc)
    nl_720, nl_sub, nl_add = [], [], []
    for _ in range(500):
        for idxs in by_mc.values():
            vals = [vc[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw[i] = val
        a, b, c = eval_rules(vw)
        nl_720.append(a)
        nl_sub.append(b)
        nl_add.append(c)

    def sm500(obs, nl):
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        return {"obs": obs, "null_withinMcol": round(mu, 2), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (len(nl) + 1), 4)}

    return {
        "tables_6x6": {"V01_36": table_6x6(v01_36), "V37_96": table_6x6(v37_96)},
        "mi_and_cmi_tests": mi_tests,
        "v01_36_rules_500withinMcol": {
            "Vcol_eq_pi_Mrow_720": sm500(obs_720, nl_720),
            "Vcol_minus_Mrow_mod6_max": sm500(obs_sub, nl_sub),
            "Vcol_plus_Mrow_mod6_max": sm500(obs_add, nl_add),
        },
    }


def synchronized_changepoint_scan(recs, rng, n_perms=1000):
    """Scan cutoff t=6..90 across all 7 signals simultaneously using precomputed per-video symbol counts."""
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)

    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    mv_strict_cnt = Counter((r["morse"], r["visual"]) for r in strict)

    channels = {
        "Mrow": (lambda r: None if (r["video"] == 95 and r["position"] == 6) else r["morse"][1], ROWS),
        "Vcol": (lambda r: r["visual"][0], COLS),
        "Mcol": (lambda r: r["morse"][0], COLS),
        "Vrow": (lambda r: r["visual"][1], ROWS),
        "Mclr": (lambda r: None if r["morse"][2] == "?" else r["morse"][2], list("ROYGBIV")),
        "Vclr": (lambda r: r["visual"][2], list("ROYGBIV")),
        "ExactMV_rep_strict563": (lambda r: None if not r["strictly_supported_for_constraint_tests"] else ("1" if mv_strict_cnt[(r["morse"], r["visual"])] >= 2 else "0"), ["0", "1"]),
    }

    res = {}
    vid_order = list(range(96))
    for cname, (fn, vocab) in channels.items():
        k = len(vocab)
        vmap = {sym: i for i, sym in enumerate(vocab)}
        vid_vecs = [[0] * k for _ in range(96)]
        vid_ns = [0] * 96
        tot_vec = [0] * k
        tot_n = 0
        for v in range(96):
            for r in by_v[v + 1]:
                val = fn(r)
                if val is not None:
                    idx = vmap[val]
                    vid_vecs[v][idx] += 1
                    vid_ns[v] += 1
                    tot_vec[idx] += 1
                    tot_n += 1

        tot_ll = sum(c * math.log(c / tot_n) for c in tot_vec if c > 0)

        def scan_order(order):
            pref = [0] * k
            pn = 0
            vals = []
            for pos_v in range(90):
                vi = order[pos_v]
                vv = vid_vecs[vi]
                for c_i in range(k):
                    pref[c_i] += vv[c_i]
                pn += vid_ns[vi]
                t = pos_v + 1
                if t >= 6:
                    ln = tot_n - pn
                    ell = sum(c * math.log(c / pn) for c in pref if c > 0)
                    lll = sum((tot_vec[c_i] - pref[c_i]) * math.log((tot_vec[c_i] - pref[c_i]) / ln) for c_i in range(k) if tot_vec[c_i] - pref[c_i] > 0)
                    vals.append((t, 2.0 * (ell + lll - tot_ll)))
            return vals

        obs_curve = scan_order(list(range(96)))
        best_t, best_val = max(obs_curve, key=lambda x: x[1])
        v36_val = next(val for t, val in obs_curve if t == 36)

        # Top 3 well-separated peaks (min gap >= 6 videos)
        peaks = []
        for t, val in sorted(obs_curve, key=lambda x: -x[1]):
            if all(abs(t - pt) >= 6 for pt, _ in peaks):
                peaks.append((t, round(val, 3)))
                if len(peaks) == 3:
                    break

        nl_max = []
        nl_36 = []
        for _ in range(n_perms):
            rng.shuffle(vid_order)
            c = scan_order(vid_order)
            nl_max.append(max(val for _, val in c))
            nl_36.append(next(val for t, val in c if t == 36))

        res[cname] = {
            "n_events": tot_n,
            "peak_after_video": best_t,
            "peak_2dLL": round(best_val, 3),
            "max_scan_perm1000_p": round((sum(1 for x in nl_max if x >= best_val) + 1) / (n_perms + 1), 4),
            "v36_2dLL": round(v36_val, 3),
            "v36_perm1000_p": round((sum(1 for x in nl_36 if x >= v36_val) + 1) / (n_perms + 1), 4),
            "top3_separated_peaks": peaks,
        }
    return res


def main():
    rng = random.Random(SEED)
    recs = load_records()
    mv_res = dissect_mrow_vcol(recs, rng)
    cp_res = synchronized_changepoint_scan(recs, rng, n_perms=1000)

    out = {"seed": SEED, "mrow_vcol_dissection": mv_res, "synchronized_changepoint_scan": cp_res}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 13 Track 3 Summary ===")
    print("Mrow <-> Vcol tests:")
    for k, d in mv_res["mi_and_cmi_tests"].items():
        print(f"  {k:24s} (n={d['I_uncond']['n']:3d}): uncond={d['I_uncond']['excess_bits']:+.4f}(z={d['I_uncond']['z']:+.2f},p={d['I_uncond']['p']}) | cond_Mcol={d['I_cond_Mcol']['excess_bits']:+.4f}(z={d['I_cond_Mcol']['z']:+.2f},p={d['I_cond_Mcol']['p']})")
    print("V01-36 Mrow-Vcol rules:", mv_res["v01_36_rules_500withinMcol"])
    print("\nSynchronized 7-channel changepoint scan (t=6..90):")
    for ch, d in cp_res.items():
        print(f"  {ch:22s}: peak=V{d['peak_after_video']:02d} (2dLL={d['peak_2dLL']}, max_p={d['max_scan_perm1000_p']}) | V36={d['v36_2dLL']} (p={d['v36_perm1000_p']}) | top3={d['top3_separated_peaks']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Arcus Grid Round 14 - Track 3: Lag-Window / Echo Spectrum in V25-96 & V37-96 + Causal Memorization Gain
Seed: 20261237
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round14/arcus_r14_track3_results.json")
SEED = 20261237

MCOLS = list("ABCDEF")
ROWS = list("123456")
CLRS = list("ROYGBIV")
ALL_252_V = [c + r + cl for c in MCOLS for r in ROWS for cl in CLRS]
ALL_36_VXY = [c + r for c in MCOLS for r in ROWS]


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def lag_spectrum_within_era(recs, rng, n_perms=2000):
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    bins = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 25), (26, 30), (31, 40), (41, 100)]

    def eval_window(lo, hi, cat_specs):
        sub = [r for r in strict if lo <= r["video"] <= hi]
        n_v = hi - lo + 1
        res = {}
        for cname, pred_fn in cat_specs:
            pairs = []
            for i in range(len(sub)):
                ri = sub[i]
                for j in range(i + 1, len(sub)):
                    rj = sub[j]
                    if ri["video"] != rj["video"] and pred_fn(ri, rj):
                        pairs.append((ri["video"] - lo, rj["video"] - lo))

            if not pairs:
                res[cname] = {"n_pairs": 0}
                continue

            def stats_for(perm=None):
                b_cnt = [0] * len(bins)
                win20_30 = 0
                min_l = 999
                hist_exact = [0] * n_v
                for u1, u2 in pairs:
                    v1 = u1 if perm is None else perm[u1]
                    v2 = u2 if perm is None else perm[u2]
                    l = abs(v2 - v1)
                    hist_exact[l] += 1
                    if l < min_l:
                        min_l = l
                    if 20 <= l <= 30:
                        win20_30 += 1
                    for bi, (blo, bhi) in enumerate(bins):
                        if blo <= l <= bhi:
                            b_cnt[bi] += 1
                            break
                # Best sliding 5-video window [L-2..L+2] for L=3..min(55, n_v-3)
                best5_L = 3
                best5_cnt = -1
                for L in range(3, min(56, n_v - 2)):
                    c5 = sum(hist_exact[max(1, L - 2) : min(n_v, L + 3)])
                    if c5 > best5_cnt:
                        best5_cnt = c5
                        best5_L = L
                return b_cnt, win20_30, min_l, best5_cnt, best5_L

            ob_bins, ob_w, ob_min, ob_b5, ob_b5L = stats_for(None)
            vids = list(range(n_v))
            nl_bins = [[] for _ in range(len(bins))]
            nl_w, nl_min, nl_b5 = [], [], []
            for _ in range(n_perms):
                rng.shuffle(vids)
                sb, sw, smin, sb5, _ = stats_for(vids)
                for bi in range(len(bins)):
                    nl_bins[bi].append(sb[bi])
                nl_w.append(sw)
                nl_min.append(smin)
                nl_b5.append(sb5)

            def sm(o, nl):
                mu = sum(nl) / len(nl)
                sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
                return {"obs": o, "null": round(mu, 2), "z": round((o - mu) / sd, 3) if sd > 0 else 0.0, "p_high": round((sum(1 for x in nl if x >= o) + 1) / (len(nl) + 1), 4)}

            res[cname] = {
                "n_pairs": len(pairs),
                "bins": {f"{blo}-{bhi}": sm(ob_bins[bi], nl_bins[bi]) for bi, (blo, bhi) in enumerate(bins)},
                "echo_20_30": sm(ob_w, nl_w),
                "min_lag": sm(ob_min, nl_min),
                "max_slide5_window": {"best_L": ob_b5L, **sm(ob_b5, nl_b5)},
            }
        return res

    cats_late = [
        ("exact_MV", lambda a, b: a["morse"] == b["morse"] and a["visual"] == b["visual"]),
        ("same_M", lambda a, b: a["morse"] == b["morse"]),
        ("same_V", lambda a, b: a["visual"] == b["visual"]),
        ("same_Mxy_Vxy", lambda a, b: a["morse"][:2] == b["morse"][:2] and a["visual"][:2] == b["visual"][:2]),
    ]
    return {
        "V01_24_exact_MV": eval_window(1, 24, [cats_late[0]]),
        "V25_96_exact_MV": eval_window(25, 96, [cats_late[0]]),
        "V37_96_all4": eval_window(37, 96, cats_late),
    }


def causal_memorization_gain(recs):
    """Test strict past-only memorization M_seen -> V_seen in V13-96, V13-36, V37-96."""
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)

    def eval_config(w, lag_win=None):
        events = []
        # Maintain cumulative / windowed past counts up to tv-1
        for tv in range(13, 97):
            # Training records strictly from earlier videos
            if lag_win is None:
                train_recs = [r for v in range(1, tv) for r in by_v[v]]
            else:
                lo_v = max(1, tv - lag_win[1])
                hi_v = tv - lag_win[0]
                train_recs = [r for v in range(lo_v, hi_v + 1) for r in by_v[v]] if hi_v >= lo_v else []

            # Base P(Vxy | Mcol) * P(Vclr) always uses all < tv so base doesn't lose data in window mode
            all_prev = [r for v in range(1, tv) for r in by_v[v]]
            vxy_marg = Counter(r["visual"][:2] for r in all_prev)
            tot_prev = len(all_prev)
            p_vxy_marg = {vx: (vxy_marg[vx] + 0.5) / (tot_prev + 18.0) for vx in ALL_36_VXY}

            mc_vxy = defaultdict(Counter)
            vc_cnt = Counter()
            for r in all_prev:
                mc_vxy[r["morse"][0]][r["visual"][:2]] += 1
                vc_cnt[r["visual"][2]] += 1
            p_vclr = {c: (vc_cnt[c] + 0.5) / (tot_prev + 3.5) for c in CLRS}

            p_base_by_mc = {}
            for mc in MCOLS:
                cnt_vx = mc_vxy[mc]
                tv_mc = sum(cnt_vx.values())
                conc = 6.0
                p_vx = {vx: (cnt_vx[vx] + conc * p_vxy_marg[vx]) / (tv_mc + conc) for vx in ALL_36_VXY}
                p_base_by_mc[mc] = {vx + cl: p_vx[vx] * p_vclr[cl] for vx in ALL_36_VXY for cl in CLRS}

            # Memory counts M -> V from train_recs
            mem_m_v = defaultdict(Counter)
            for r in train_recs:
                if r["strictly_supported_for_constraint_tests"]:
                    mem_m_v[r["morse"]][r["visual"]] += 1

            for r in by_v[tv]:
                if not r["strictly_supported_for_constraint_tests"]:
                    continue
                m_tok = r["morse"]
                v_tgt = r["visual"]
                pb = p_base_by_mc[m_tok[0]]
                mem = mem_m_v.get(m_tok)
                if not mem or w == 0.0:
                    ps = pb
                else:
                    tot_mem = sum(mem.values())
                    ps = {vtok: (1.0 - w) * pb[vtok] + w * (mem[vtok] / tot_mem) for vtok in ALL_252_V}
                pred = max(ALL_252_V, key=lambda vtok: (ps[vtok], vtok))
                events.append({"video": tv, "hit": int(pred == v_tgt), "ll": -math.log2(ps[v_tgt])})
        return events

    base_ev = eval_config(0.0, None)

    def summarize(ev, lo, hi, label):
        b_sub = [e for e in base_ev if lo <= e["video"] <= hi]
        c_sub = [e for e in ev if lo <= e["video"] <= hi]
        n = len(c_sub)
        bh = sum(e["hit"] for e in b_sub)
        ch = sum(e["hit"] for e in c_sub)
        bll = sum(e["ll"] for e in b_sub) / n
        cll = sum(e["ll"] for e in c_sub) / n
        vd = defaultdict(float)
        vn = defaultdict(int)
        for b, c in zip(b_sub, c_sub):
            vd[b["video"]] += b["ll"] - c["ll"]
            vn[b["video"]] += 1
        vals = [vd[v] / vn[v] for v in sorted(vd)]
        mv = sum(vals) / len(vals)
        var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        z = mv / math.sqrt(var / len(vals)) if var > 0 else 0.0
        return {"n": n, "hits": ch, "delta_hits": ch - bh, "ll": round(cll, 5), "gain_bits": round(bll - cll, 5), "cluster_z": round(z, 3)}

    res = {}
    for cfg_name, w, lwin in [
        ("base_w0.0", 0.0, None),
        ("full_w0.05", 0.05, None),
        ("full_w0.10", 0.10, None),
        ("full_w0.20", 0.20, None),
        ("full_w0.40", 0.40, None),
        ("win15_35_w0.10", 0.10, (15, 35)),
        ("win15_35_w0.20", 0.20, (15, 35)),
    ]:
        ev = eval_config(w, lwin)
        res[cfg_name] = {
            "V13_96": summarize(ev, 13, 96, "V13_96"),
            "V13_36": summarize(ev, 13, 36, "V13_36"),
            "V37_96": summarize(ev, 37, 96, "V37_96"),
        }
    return res


def main():
    rng = random.Random(SEED)
    recs = load_records()
    spec = lag_spectrum_within_era(recs, rng, n_perms=2000)
    mem = causal_memorization_gain(recs)

    out = {"seed": SEED, "within_era_lag_spectrum": spec, "causal_memorization_gain": mem}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 14 Track 3 Summary ===")
    print("V25-96 exact_MV echo 20-30 & best slide5:", spec["V25_96_exact_MV"]["exact_MV"]["echo_20_30"], spec["V25_96_exact_MV"]["exact_MV"]["max_slide5_window"], "min_lag:", spec["V25_96_exact_MV"]["exact_MV"]["min_lag"])
    print("V37-96 all 4 echo 20-30 & best slide5:")
    for c, d in spec["V37_96_all4"].items():
        print(f"  {c:14s} (n={d['n_pairs']:3d}): echo20_30={d['echo_20_30']} | slide5={d['max_slide5_window']} | min_lag={d['min_lag']}")
    print("\nCausal memorization M -> V:")
    for cfg, eras in mem.items():
        print(f"  {cfg:16s} | V13-96:{eras['V13_96']['gain_bits']:+.5f}(z={eras['V13_96']['cluster_z']:+.2f},h={eras['V13_96']['hits']}) | V13-36:{eras['V13_36']['gain_bits']:+.5f}(z={eras['V13_36']['cluster_z']:+.2f}) | V37-96:{eras['V37_96']['gain_bits']:+.5f}(z={eras['V37_96']['cluster_z']:+.2f})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Arcus Grid Round 11 - Track 1: Strict Causal Vclr Benchmark (Kai's 420-Transition Protocol)
Seed: 20261222

Reproduces Kai's 420-transition benchmark (V13-96, pos 2..6, frozen 12-video blocks) and all-504,
optimizing ALL parameters (pairing out of 105, seen_pen, pair_boost, lag1 vs lag2..5 split)
strictly on past training log2-loss with zero hardcoded test assumptions.
Also tests whether Vxy exhibits independent within-video self-avoidance beyond Vclr.
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round11/arcus_r11_track1_results.json")
SEED = 20261222

CLRS = list("ROYGBIV")
CLR_TO_I = {c: i for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def generate_105_pairings():
    """Enumerate all 105 partitions of 0..6 into 3 unordered pairs + 1 singleton."""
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
            for a, b in pairs:
                pmap[a] = b
                pmap[b] = a
            label = "/".join(CLRS[a] + CLRS[b] for a, b in sorted(pairs))
            pairings.append((label, tuple(pmap)))
    assert len(pairings) == 105
    return pairings


ALL_105_PAIRINGS = generate_105_pairings()
OYGBIV_LABEL = "OY/GB/IV"
OYGBIV_PMAP = dict(ALL_105_PAIRINGS)[OYGBIV_LABEL]


def build_transitions(recs, within_video_only=True):
    """Build per-event transition tuples: (block12, video, pos, prev_c, cur_c, earlier_mask, earlier_nonprev_mask)."""
    out = []
    for i, r in enumerate(recs):
        v = r["video"]
        p = r["position"]
        cur = CLR_TO_I[r["visual"][2]]
        bk = (v - 1) // 12
        if p == 1:
            if within_video_only:
                continue
            if i == 0:
                continue
            prev = CLR_TO_I[recs[i - 1]["visual"][2]]
            emask = 0
            enonprev = 0
        else:
            prev = CLR_TO_I[recs[i - 1]["visual"][2]]
            emask = 0
            enonprev = 0
            for d in range(1, p):
                c_e = CLR_TO_I[recs[i - d]["visual"][2]]
                emask |= (1 << c_e)
                if d >= 2:
                    enonprev |= (1 << c_e)
        out.append((bk, v, p, prev, cur, emask, enonprev))
    return out


def cluster_z(base_ev, cand_ev):
    vd = defaultdict(float)
    vn = defaultdict(int)
    for b, c in zip(base_ev, cand_ev):
        vd[b["video"]] += b["ll"] - c["ll"]
        vn[b["video"]] += 1
    vals = [vd[v] / vn[v] for v in sorted(vd)]
    mv = sum(vals) / len(vals)
    var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
    se = math.sqrt(var / len(vals)) if len(vals) else 0.0
    return mv / se if se > 0 else 0.0


def run_benchmark(recs, transitions, within_video_only=True, laplace_alpha=1.0):
    """Run strict past-only V1..12k -> block k (k=1..7) fitting all params only on training data."""
    vclr_all = [CLR_TO_I[r["visual"][2]] for r in recs]

    def get_train_pmarg(bk):
        tr_tokens = vclr_all[: bk * 72]
        cnt = Counter(tr_tokens)
        denom = len(tr_tokens) + 7.0 * laplace_alpha
        return [(cnt[c] + laplace_alpha) / denom for c in range(7)]

    def eval_single_event(pm, prev_c, emask, enonprev, pmap, pen_l1, pen_l25, boost):
        # Compute normalized 7-prob vector
        ps = [0.0] * 7
        partner = pmap[prev_c] if pmap is not None else -1
        for c in range(7):
            w = pm[c]
            if c == prev_c:
                w *= pen_l1
            elif (enonprev >> c) & 1:
                w *= pen_l25
            if c == partner:
                w *= boost
            ps[c] = w
        s = sum(ps)
        return [x / s for x in ps]

    def fast_fit_best(tr_trans, pm, pairing_candidates, pen_l1_grid, pen_l25_grid, boost_grid, tie_l1_l25=True):
        # Compress training transitions by (prev_c, emask, enonprev) -> [cnt_cur_0..6]
        grouped = defaultdict(lambda: [0] * 7)
        for _, _, _, pr, cur, em, enp in tr_trans:
            grouped[(pr, em, enp)][cur] += 1
        ctx_items = list(grouped.items())

        best_loss = 1e18
        best_cfg = None

        pen_pairs = [(p1, p1) for p1 in pen_l1_grid] if tie_l1_l25 else [(p1, p2) for p1 in pen_l1_grid for p2 in pen_l25_grid]

        for p1, p2 in pen_pairs:
            # Precompute base weights for each context under (p1, p2)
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
                # Constant log numerator before boost: sum_c tcnts[c] * log2(wb[c])
                tot_n = sum(tcnts)
                c_hits = [c for c in range(7) if tcnts[c] > 0]
                base_log_num = sum(tcnts[c] * math.log2(wb[c]) for c in c_hits)
                ctx_base.append((pr, wb, bsum, tot_n, tcnts, base_log_num))

            for b_idx, boost in enumerate(boost_grid):
                log_boost = math.log2(boost)
                db = boost - 1.0
                for plabel, pmap in pairing_candidates:
                    if boost == 1.0 and pmap is not None and plabel != pairing_candidates[0][0]:
                        continue
                    tot_loss = 0.0
                    for pr, wb, bsum, tot_n, tcnts, base_log_num in ctx_base:
                        partner = -1 if pmap is None else pmap[pr]
                        if partner < 0 or boost == 1.0:
                            tot_loss += tot_n * math.log2(bsum) - base_log_num
                        else:
                            new_sum = bsum + db * wb[partner]
                            num = base_log_num + tcnts[partner] * log_boost
                            tot_loss += tot_n * math.log2(new_sum) - num
                    if tot_loss < best_loss - 1e-12:
                        best_loss = tot_loss
                        best_cfg = (plabel, pmap, p1, p2, boost)
        return best_cfg

    models_events = defaultdict(list)
    chosen_history = defaultdict(list)

    for bk in range(1, 8):
        pm = get_train_pmarg(bk)
        tr_trans = [t for t in transitions if t[0] < bk]
        te_trans = [t for t in transitions if t[0] == bk]

        # Fit 4 models strictly on tr_trans
        cfg_m0 = ("NONE", None, 1.0, 1.0, 1.0)
        cfg_m1 = fast_fit_best(tr_trans, pm, [("NONE", None)], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [1.0], [1.0], tie_l1_l25=True)
        cfg_m2 = fast_fit_best(tr_trans, pm, [(OYGBIV_LABEL, OYGBIV_PMAP)], [0.2, 0.35, 0.5, 0.65, 0.8, 1.0], [1.0], [1.0, 1.25, 1.5, 1.75, 2.0, 2.5], tie_l1_l25=True)
        cfg_m3 = fast_fit_best(tr_trans, pm, ALL_105_PAIRINGS, [0.2, 0.35, 0.5, 0.65, 0.8, 1.0], [1.0], [1.0, 1.25, 1.5, 1.75, 2.0, 2.5], tie_l1_l25=True)
        cfg_m4 = fast_fit_best(tr_trans, pm, ALL_105_PAIRINGS, [0.1, 0.3, 0.5, 0.7, 1.0], [0.2, 0.4, 0.6, 0.8, 1.0], [1.0, 1.25, 1.5, 2.0], tie_l1_l25=False)

        for mname, cfg in [
            ("M0_marginal", cfg_m0),
            ("M1_excl_only", cfg_m1),
            ("M2_excl_plus_fixed_OYGBIV", cfg_m2),
            ("M3_excl_plus_adaptive_105pairings", cfg_m3),
            ("M4_excl_lag1_lag25_adaptive", cfg_m4),
        ]:
            plabel, pmap, p1, p2, boost = cfg
            chosen_history[mname].append({"block": bk + 1, "pairing": plabel, "pen_l1": p1, "pen_l25": p2, "boost": boost})
            for _, v, p, pr, cur, em, enp in te_trans:
                probs = eval_single_event(pm, pr, em, enp, pmap, p1, p2, boost)
                pred = max(range(7), key=lambda c: (probs[c], -c))
                models_events[mname].append({
                    "video": v,
                    "hit": 1 if pred == cur else 0,
                    "ll": -math.log2(probs[cur]),
                })

    base = models_events["M0_marginal"]
    n = len(base)
    b_hits = sum(e["hit"] for e in base)
    b_ll = sum(e["ll"] for e in base) / n
    summary = {}
    for mname, ev in models_events.items():
        hits = sum(e["hit"] for e in ev)
        ll = sum(e["ll"] for e in ev) / n
        z = 0.0 if mname == "M0_marginal" else cluster_z(base, ev)
        summary[mname] = {
            "n": n,
            "hits": hits,
            "acc": round(hits / n, 4),
            "delta_hits": hits - b_hits,
            "ll": round(ll, 6),
            "gain_bits": round(b_ll - ll, 6),
            "cluster_z": round(z, 3),
            "per_block_chosen": chosen_history[mname],
        }
    return summary


def vxy_self_avoidance_control(recs, rng, n_perms=2000):
    """Test whether Vxy within-video same-cell pairs (24/1440) remain depleted after conditioning on Vclr."""
    vxys = [r["visual"][:2] for r in recs]
    vclrs = [r["visual"][2] for r in recs]

    def count_same_vxy(vx_list):
        tot = 0
        for v in range(96):
            sub = vx_list[v * 6 : (v + 1) * 6]
            c = Counter(sub)
            tot += sum(k * (k - 1) // 2 for k in c.values())
        return tot

    obs = count_same_vxy(vxys)
    # 1. Global multiset shuffle
    vw = list(vxys)
    null_global = []
    for _ in range(n_perms):
        rng.shuffle(vw)
        null_global.append(count_same_vxy(vw))

    # 2. Within-Vclr stratum shuffle
    by_c = defaultdict(list)
    for i, c in enumerate(vclrs):
        by_c[c].append(i)
    null_cond_vclr = []
    vw2 = list(vxys)
    for _ in range(n_perms):
        for idxs in by_c.values():
            vals = [vxys[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw2[i] = val
        null_cond_vclr.append(count_same_vxy(vw2))

    # Also check same_vxy -> same_vclr inside vs across videos
    same_vxy_within_same_vclr = same_vxy_within_tot = 0
    same_vxy_across_same_vclr = same_vxy_across_tot = 0
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if vxys[i] == vxys[j]:
                same_c = (vclrs[i] == vclrs[j])
                if recs[i]["video"] == recs[j]["video"]:
                    same_vxy_within_tot += 1
                    same_vxy_within_same_vclr += int(same_c)
                else:
                    same_vxy_across_tot += 1
                    same_vxy_across_same_vclr += int(same_c)

    def sm(nl):
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        z = (obs - mu) / sd if sd > 0 else 0.0
        p_low = (sum(1 for x in nl if x <= obs) + 1) / (len(nl) + 1)
        return {"obs": obs, "null_mean": round(mu, 2), "z": round(z, 3), "p_low": round(p_low, 4)}

    return {
        "n_within_video_pairs": 96 * 15,
        "global_shuffle_2000": sm(null_global),
        "within_Vclr_shuffle_2000": sm(null_cond_vclr),
        "same_Vxy_within_same_Vclr": f"{same_vxy_within_same_vclr}/{same_vxy_within_tot}",
        "same_Vxy_across_same_Vclr": f"{same_vxy_across_same_vclr}/{same_vxy_across_tot}",
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()

    trans_420 = build_transitions(recs, within_video_only=True)
    # Check both alpha=0.5 and alpha=1.0 for baseline calibration against Kai's 62/420, 2.824850
    res_420_a05 = run_benchmark(recs, trans_420, within_video_only=True, laplace_alpha=0.5)
    res_420_a10 = run_benchmark(recs, trans_420, within_video_only=True, laplace_alpha=1.0)

    # All 504 continuous-prev benchmark (trans_all includes V01-12 for training bk=0; test is bk=1..7 = 504 events)
    trans_all = build_transitions(recs, within_video_only=False)
    res_504_a05 = run_benchmark(recs, trans_all, within_video_only=False, laplace_alpha=0.5)

    vxy_ctrl = vxy_self_avoidance_control(recs, rng, n_perms=2000)

    out = {
        "seed": SEED,
        "kai_420_within_video_alpha05": res_420_a05,
        "kai_420_within_video_alpha10": res_420_a10,
        "all_504_v13_96_alpha05": res_504_a05,
        "vxy_self_avoidance_control": vxy_ctrl,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 11 Track 1 Summary ===")
    for label, res in [
        ("420 transitions (alpha=0.5)", res_420_a05),
        ("420 transitions (alpha=1.0)", res_420_a10),
        ("504 events (alpha=0.5)", res_504_a05),
    ]:
        print(f"\n[{label}]")
        for mname, d in res.items():
            print(f"  {mname:34s}: hits={d['hits']}/{d['n']} ({d['acc']:.4f}, dh={d['delta_hits']:+d}) ll={d['ll']:.6f} gain={d['gain_bits']:+.6f} z={d['cluster_z']:+.2f}")
            if mname != "M0_marginal":
                print("    choices:", [(c["block"], c["pairing"], c["pen_l1"], c["pen_l25"], c["boost"]) for c in d["per_block_chosen"]])
    print("\nVxy self-avoidance control:", vxy_ctrl)


if __name__ == "__main__":
    main()

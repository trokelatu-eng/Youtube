#!/usr/bin/env python3
"""
Arcus Grid Round 14 - Track 2: V01-36 Vxy/Vcol->Mrow Predictive Model & -4 mod 6 Unshift Alignment
Seed: 20261236
"""

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round14/arcus_r14_track2_results.json")
SEED = 20261236

ROWS = list("123456")
COLS = list("ABCDEF")


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def all_15_pairings_of_cols():
    def helper(elems):
        if not elems:
            return [[]]
        a = elems[0]
        res = []
        for i in range(1, len(elems)):
            for sub in helper(elems[1:i] + elems[i + 1 :]):
                res.append([(a, elems[i])] + sub)
        return res
    res = helper([0, 1, 2, 3, 4, 5])
    assert len(res) == 15
    return res


def dirichlet_probs(cnt, prior, conc):
    tot = sum(cnt.get(r, 0) for r in ROWS)
    den = tot + conc
    return {r: (cnt.get(r, 0) + conc * prior[r]) / den for r in ROWS}


def eval_mrow_models(sub, train_test_splits, label, conc=4.0):
    models = ["P0_marginal", "P1_Vcol", "P2_Vxy", "P3_Vcol_Mcol", "P4_Vxy_Mcol"]
    events = {m: [] for m in models}

    for train, test in train_test_splits:
        mc = Counter(r["morse"][1] for r in train)
        pm = {row: (mc[row] + 0.5) / (len(train) + 3.0) for row in ROWS}
        by_vc = defaultdict(Counter)
        by_vx = defaultdict(Counter)
        by_vc_mc = defaultdict(Counter)
        by_vx_mc = defaultdict(Counter)
        for r in train:
            mr = r["morse"][1]
            vc = r["visual"][0]
            vx = r["visual"][:2]
            mcol = r["morse"][0]
            by_vc[vc][mr] += 1
            by_vx[vx][mr] += 1
            by_vc_mc[(vc, mcol)][mr] += 1
            by_vx_mc[(vx, mcol)][mr] += 1

        for r in test:
            tgt = r["morse"][1]
            vc = r["visual"][0]
            vx = r["visual"][:2]
            mcol = r["morse"][0]
            p0 = pm
            p1 = dirichlet_probs(by_vc[vc], p0, conc)
            p2 = dirichlet_probs(by_vx[vx], p0, conc)
            p3 = dirichlet_probs(by_vc_mc[(vc, mcol)], p1, conc)
            p4 = dirichlet_probs(by_vx_mc[(vx, mcol)], p2, conc)
            for mn, ps in zip(models, [p0, p1, p2, p3, p4]):
                pred = max(ROWS, key=lambda x: (ps[x], -ROWS.index(x)))
                events[mn].append({"video": r["video"], "hit": int(pred == tgt), "ll": -math.log2(ps[tgt])})

    base = events["P0_marginal"]
    n = len(base)
    bh = sum(e["hit"] for e in base)
    bll = sum(e["ll"] for e in base) / n
    res = {}
    for mn, ev in events.items():
        ch = sum(e["hit"] for e in ev)
        cll = sum(e["ll"] for e in ev) / n
        if mn == "P0_marginal":
            z = 0.0
        else:
            vd = defaultdict(float)
            vn = defaultdict(int)
            for b, c in zip(base, ev):
                vd[b["video"]] += b["ll"] - c["ll"]
                vn[b["video"]] += 1
            vals = [vd[v] / vn[v] for v in sorted(vd)]
            mv = sum(vals) / len(vals)
            var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
            se = math.sqrt(var / len(vals)) if len(vals) else 0.0
            z = mv / se if se > 0 else 0.0
        res[mn] = {"n": n, "hits": ch, "acc": round(ch / n, 4), "delta_hits": ch - bh, "ll": round(cll, 5), "gain_bits": round(bll - cll, 5), "cluster_z": round(z, 3)}
    return {"label": label, **res}


def cmi_perm(xs, ys, strata, rng, n_perms=1000):
    n = len(xs)
    def calc(xl):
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

    obs = calc(xs)
    by_s = defaultdict(list)
    for i, s in enumerate(strata):
        by_s[s].append(i)
    xw = list(xs)
    nl = []
    for _ in range(n_perms):
        for idxs in by_s.values():
            vals = [xs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                xw[i] = val
        nl.append(calc(xw))
    mu = sum(nl) / n_perms
    sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
    return {"n": n, "obs": round(obs, 4), "null": round(mu, 4), "excess": round(obs - mu, 4), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (n_perms + 1), 4)}


def cosine(v1, v2):
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    return None if (n1 == 0 or n2 == 0) else sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)


def early_coord_decomp_and_mirror(recs, rng):
    v01_36 = [r for r in recs if r["video"] <= 36]
    seen = set()
    v01_36_dedup = []
    for r in v01_36:
        k = (r["morse"], r["visual"])
        if k not in seen:
            seen.add(k)
            v01_36_dedup.append(r)

    decomp = {}
    for lbl, sub in [("V01_36_all216", v01_36), ("V01_36_dedup185", v01_36_dedup)]:
        mr = [r["morse"][1] for r in sub]
        mc = [r["morse"][0] for r in sub]
        decomp[lbl] = {
            "I_Mrow_Vcol_given_Mcol": cmi_perm([r["visual"][0] for r in sub], mr, mc, rng, 1000),
            "I_Mrow_Vrow_given_Mcol": cmi_perm([r["visual"][1] for r in sub], mr, mc, rng, 1000),
            "I_Mrow_Vxy_given_Mcol": cmi_perm([r["visual"][:2] for r in sub], mr, mc, rng, 1000),
        }

    # Check 15 Vcol pairings for Vcol -> Mrow mirror_X in V01-36
    vc_grid = [[0] * 6 for _ in range(6)]
    for r in v01_36:
        vc_grid[COLS.index(r["visual"][0])][ROWS.index(r["morse"][1])] += 1
    p15 = all_15_pairings_of_cols()
    mirx_target = [(0, 5), (1, 4), (2, 3)]
    rows_15 = []
    for ps in p15:
        cs = [cosine(vc_grid[a], vc_grid[b]) for a, b in ps]
        lbl = "/".join(COLS[a] + COLS[b] for a, b in sorted(ps))
        rows_15.append({"pairing": lbl, "is_mirror_X": (sorted(ps) == mirx_target), "mean_cos": round(sum(cs) / 3, 4)})
    rows_15.sort(key=lambda d: -d["mean_cos"])
    mir_rank = next(i + 1 for i, d in enumerate(rows_15) if d["is_mirror_X"])
    mir_cos = next(d["mean_cos"] for d in rows_15 if d["is_mirror_X"])
    return {"decomp": decomp, "vcol_to_mrow_15pairings_V01_36": {"mirror_X_rank": mir_rank, "mirror_X_cos": mir_cos, "top5": rows_15[:5]}}


def unshift_cross_era_test(recs, rng, n_perms=500):
    """Test all 6 cyclic shifts (Mrow + s) mod 6 and 720 perms aligning V01-36 P(Mrow|Vcol) to V37-96."""
    early = [r for r in recs if r["video"] <= 36]
    late = [r for r in recs if r["video"] >= 37 and not (r["video"] == 95 and r["position"] == 6)]

    def make_tables(er, lt):
        ec = [[0] * 6 for _ in range(6)]
        lc = [[0] * 6 for _ in range(6)]
        for r in er:
            ec[COLS.index(r["visual"][0])][ROWS.index(r["morse"][1])] += 1
        for r in lt:
            lc[COLS.index(r["visual"][0])][ROWS.index(r["morse"][1])] += 1
        e_lp = []
        for vc in range(6):
            tot = sum(ec[vc]) + 3.0
            e_lp.append([math.log2((c + 0.5) / tot) for c in ec[vc]])
        return e_lp, lc

    perms = list(itertools.permutations(range(6)))
    shifts = [tuple((r + s) % 6 for r in range(6)) for s in range(6)]

    e_lp, l_cnt = make_tables(early, late)
    n_l = len(late)

    def score_pi(elp, lc, pi):
        # pi maps early Mrow index r -> late Mrow index pi[r]
        ll = 0.0
        for vc in range(6):
            for mr in range(6):
                ll += lc[vc][pi[mr]] * elp[vc][mr]
        return ll / n_l

    obs_shifts = {f"shift_+{s}": round(score_pi(e_lp, l_cnt, shifts[s]), 5) for s in range(6)}
    obs_720 = [(score_pi(e_lp, l_cnt, pi), pi) for pi in perms]
    obs_720.sort(reverse=True)
    id_ll = obs_shifts["shift_+0"]
    best_720_ll, best_720_pi = obs_720[0]

    # 500 era perms shuffling video assignment 36 vs 60
    by_v = defaultdict(list)
    for r in recs:
        if not (r["video"] == 95 and r["position"] == 6):
            by_v[r["video"]].append(r)
    vids = list(range(1, 97))
    nl_best720_gain = []
    nl_s4_gain = []
    for _ in range(n_perms):
        rng.shuffle(vids)
        ev = [r for v in vids[:36] for r in by_v[v]]
        lv = [r for v in vids[36:] for r in by_v[v]]
        elp, lc = make_tables(ev, lv)
        n_lv = len(lv)
        def sp(pi):
            return sum(lc[vc][pi[mr]] * elp[vc][mr] for vc in range(6) for mr in range(6)) / n_lv
        b0 = sp(shifts[0])
        nl_s4_gain.append(sp(shifts[4]) - b0)
        nl_best720_gain.append(max(sp(pi) for pi in perms) - b0)

    s4_gain = obs_shifts["shift_+4"] - id_ll
    g720 = best_720_ll - id_ll
    return {
        "cyclic_shifts_log2": obs_shifts,
        "shift_plus4_gain_vs_id": round(s4_gain, 5),
        "shift_plus4_500eraperm_p": round((sum(1 for x in nl_s4_gain if x >= s4_gain) + 1) / (n_perms + 1), 4),
        "best_720_perm": [r + 1 for r in best_720_pi],
        "best_720_ll": round(best_720_ll, 5),
        "best_720_gain_vs_id": round(g720, 5),
        "best_720_500eraperm_p": round((sum(1 for x in nl_best720_gain if x >= g720) + 1) / (n_perms + 1), 4),
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()

    v01_36 = [r for r in recs if r["video"] <= 36]
    v37_96 = [r for r in recs if r["video"] >= 37 and not (r["video"] == 95 and r["position"] == 6)]

    lovo_early = [([r for r in v01_36 if r["video"] != tv], [r for r in v01_36 if r["video"] == tv]) for tv in range(1, 37)]
    lovo_late = [([r for r in v37_96 if r["video"] != tv], [r for r in v37_96 if r["video"] == tv]) for tv in range(37, 97)]
    fwd_early = [([r for r in v01_36 if r["video"] <= 12], [r for r in v01_36 if 13 <= r["video"] <= 24]), ([r for r in v01_36 if r["video"] <= 24], [r for r in v01_36 if 25 <= r["video"] <= 36])]
    fwd_late = [([r for r in v37_96 if r["video"] < 12 * bk + 1], [r for r in v37_96 if 12 * bk + 1 <= r["video"] <= 12 * (bk + 1)]) for bk in range(4, 8)]

    pred_eval = {
        "LOVO_V01_36": eval_mrow_models(v01_36, lovo_early, "LOVO_V01_36"),
        "LOVO_V37_96": eval_mrow_models(v37_96, lovo_late, "LOVO_V37_96"),
        "FWD_V13_36": eval_mrow_models(v01_36, fwd_early, "FWD_V13_36"),
        "FWD_V49_96": eval_mrow_models(v37_96, fwd_late, "FWD_V49_96"),
    }

    dec = early_coord_decomp_and_mirror(recs, rng)
    unsh = unshift_cross_era_test(recs, rng, n_perms=500)

    out = {"seed": SEED, "mrow_prediction_comparison": pred_eval, "early_coord_decomp_and_mirror": dec, "cross_era_unshift_test": unsh}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 14 Track 2 Summary ===")
    for k, d in pred_eval.items():
        print(f"\n[{k}]")
        for m in ["P0_marginal", "P1_Vcol", "P2_Vxy", "P3_Vcol_Mcol", "P4_Vxy_Mcol"]:
            r = d[m]
            print(f"  {m:14s}: hits={r['hits']}/{r['n']} ({r['acc']:.4f}, dh={r['delta_hits']:+d}) ll={r['ll']:.5f} gain={r['gain_bits']:+.5f} z={r['cluster_z']:+.2f}")
    print("\nEarly coord decomp:")
    for k, d in dec["decomp"].items():
        print(" ", k, {m: (v["excess"], v["z"], v["p"]) for m, v in d.items()})
    print("Vcol -> Mrow 15-pairing mirror_X in V01-36:", dec["vcol_to_mrow_15pairings_V01_36"])
    print("\nCross-era Mrow x Vcol unshift test:", unsh)


if __name__ == "__main__":
    main()

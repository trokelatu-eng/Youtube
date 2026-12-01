#!/usr/bin/env python3
"""
Arcus Grid Round 10 - Track 1: Deduplicated CMI, Differential Pair Tests & Drift-Aware Prediction
Seed: 20261217

Resolves whether I(Mcol; Vclr/Mrow/Mclr | Vxy) persists after deduplicating repeated (M,V) pairs,
runs controlled differential pair tests (fixing Vclr!=Vclr / Vxy!=Vxy / Mclr!=Mclr / Mxy!=Mxy),
quantifies V01-36 vs V37-96 per-cell Vxy->Mcol drift, and benchmarks recency/decay forward models.
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round10/arcus_r10_track1_results.json")
SEED = 20261217
N_PERMS = 1000

MCOLS = ["A", "B", "C", "D", "E", "F"]


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def dedup_unique_mv(recs):
    seen = set()
    out = []
    for r in recs:
        key = (r["morse"], r["visual"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def conditional_mi(xs, ys, strata):
    n = len(xs)
    if n == 0:
        return 0.0
    by_s = defaultdict(list)
    for x, y, s in zip(xs, ys, strata):
        by_s[s].append((x, y))
    cmi = 0.0
    for s, pairs in by_s.items():
        ns = len(pairs)
        if ns <= 1:
            continue
        cx = Counter(x for x, _ in pairs)
        cy = Counter(y for _, y in pairs)
        cxy = Counter(pairs)
        mi_s = 0.0
        for (x, y), c in cxy.items():
            p_xy = c / ns
            mi_s += p_xy * math.log2(p_xy / ((cx[x] / ns) * (cy[y] / ns)))
        cmi += (ns / n) * mi_s
    return cmi


def cmi_perm_test(xs, ys, strata, rng, n_perms=N_PERMS):
    obs = conditional_mi(xs, ys, strata)
    by_s_idx = defaultdict(list)
    for i, s in enumerate(strata):
        by_s_idx[s].append(i)
    nulls = []
    xs_w = list(xs)
    for _ in range(n_perms):
        for s, idxs in by_s_idx.items():
            if len(idxs) > 1:
                vals = [xs[i] for i in idxs]
                rng.shuffle(vals)
                for i, val in zip(idxs, vals):
                    xs_w[i] = val
        nulls.append(conditional_mi(xs_w, ys, strata))
    mu = sum(nulls) / n_perms
    sd = math.sqrt(sum((u - mu) ** 2 for u in nulls) / n_perms)
    z = (obs - mu) / sd if sd > 0 else 0.0
    p = (sum(1 for u in nulls if u >= obs) + 1) / (n_perms + 1)
    return {
        "n": len(xs),
        "obs_bits": round(obs, 5),
        "null_mean_bits": round(mu, 5),
        "excess_bits": round(obs - mu, 5),
        "z": round(z, 3),
        "p": round(p, 4),
    }


def run_cmi_suite(recs, rng):
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    v25_strict = [r for r in strict if r["video"] >= 25]
    subsets = {
        "strict_563": strict,
        "dedup_strict_unique_MV": dedup_unique_mv(strict),
        "V01_36_strict": [r for r in strict if r["video"] <= 36],
        "V37_96_strict": [r for r in strict if r["video"] >= 37],
        "V25_96_dedup_strict": dedup_unique_mv(v25_strict),
    }
    res = {}
    for sname, sub in subsets.items():
        vxy = [r["visual"][:2] for r in sub]
        mcol = [r["morse"][0] for r in sub]
        mrow = [r["morse"][1] for r in sub]
        feats = {
            "vclr": [r["visual"][2] for r in sub],
            "mrow": mrow,
            "mclr": [r["morse"][2] for r in sub],
            "pos": [str(r["position"]) for r in sub],
        }
        entry = {"n": len(sub), "Mcol_given_Vxy": {}}
        for fname, fvals in feats.items():
            entry["Mcol_given_Vxy"][fname] = cmi_perm_test(fvals, mcol, vxy, rng, N_PERMS)
        entry["Mrow_given_Vxy_vclr"] = cmi_perm_test(feats["vclr"], mrow, vxy, rng, N_PERMS)
        res[sname] = entry
    return res


def differential_pair_tests(sub, label, rng, n_perms=N_PERMS):
    """
    Controlled pair tests:
      A: M1==M2 & Vclr1!=Vclr2 -> same Vxy (vs shuffling V within Mcol)
      B: M1==M2 & Vxy1!=Vxy2   -> same Vclr (vs shuffling V within Mcol)
      C: V1==V2 & Mclr1!=Mclr2 -> same Mxy & same Mrow (vs shuffling M within Vxy)
      D: V1==V2 & Mxy1!=Mxy2   -> same Mclr (vs shuffling M within Vxy)
    """
    ms = [r["morse"] for r in sub]
    vs = [r["visual"] for r in sub]
    mcols = [m[0] for m in ms]
    vxys = [v[:2] for v in vs]

    # Index pairs sharing M, and index pairs sharing V
    by_m = defaultdict(list)
    for i, m in enumerate(ms):
        by_m[m].append(i)
    m_pairs = [(i, j) for idxs in by_m.values() for a, i in enumerate(idxs) for j in idxs[a + 1:]]

    by_v = defaultdict(list)
    for i, v in enumerate(vs):
        by_v[v].append(i)
    v_pairs = [(i, j) for idxs in by_v.values() for a, i in enumerate(idxs) for j in idxs[a + 1:]]

    def eval_m_conditioned(v_seq):
        den_a = hit_a = 0
        den_b = hit_b = 0
        for i, j in m_pairs:
            v1, v2 = v_seq[i], v_seq[j]
            if v1[2] != v2[2]:
                den_a += 1
                if v1[:2] == v2[:2]:
                    hit_a += 1
            if v1[:2] != v2[:2]:
                den_b += 1
                if v1[2] == v2[2]:
                    hit_b += 1
        return (hit_a, den_a, hit_a / den_a if den_a else 0.0), (hit_b, den_b, hit_b / den_b if den_b else 0.0)

    def eval_v_conditioned(m_seq):
        den_c = hit_c_mxy = hit_c_mrow = 0
        den_d = hit_d = 0
        for i, j in v_pairs:
            m1, m2 = m_seq[i], m_seq[j]
            if m1[2] != m2[2]:
                den_c += 1
                if m1[:2] == m2[:2]:
                    hit_c_mxy += 1
                if m1[1] == m2[1]:
                    hit_c_mrow += 1
            if m1[:2] != m2[:2]:
                den_d += 1
                if m1[2] == m2[2]:
                    hit_d += 1
        return (
            (hit_c_mxy, den_c, hit_c_mxy / den_c if den_c else 0.0),
            (hit_c_mrow, den_c, hit_c_mrow / den_c if den_c else 0.0),
            (hit_d, den_d, hit_d / den_d if den_d else 0.0),
        )

    obs_a, obs_b = eval_m_conditioned(vs)
    obs_c_mxy, obs_c_mrow, obs_d = eval_v_conditioned(ms)

    by_mcol_idx = defaultdict(list)
    for i, mc in enumerate(mcols):
        by_mcol_idx[mc].append(i)
    by_vxy_idx = defaultdict(list)
    for i, vx in enumerate(vxys):
        by_vxy_idx[vx].append(i)

    nulls_a, nulls_b = [], []
    nulls_c_mxy, nulls_c_mrow, nulls_d = [], [], []
    v_w = list(vs)
    m_w = list(ms)

    for _ in range(n_perms):
        for idxs in by_mcol_idx.values():
            vals = [vs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                v_w[i] = val
        na, nb = eval_m_conditioned(v_w)
        nulls_a.append(na[2])
        nulls_b.append(nb[2])

        for idxs in by_vxy_idx.values():
            vals = [ms[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                m_w[i] = val
        nc_mxy, nc_mrow, nd = eval_v_conditioned(m_w)
        nulls_c_mxy.append(nc_mxy[2])
        nulls_c_mrow.append(nc_mrow[2])
        nulls_d.append(nd[2])

    def summarize(obs_tuple, null_rates):
        hits, den, rate = obs_tuple
        mu = sum(null_rates) / n_perms
        sd = math.sqrt(sum((x - mu) ** 2 for x in null_rates) / n_perms)
        z = (rate - mu) / sd if sd > 0 else 0.0
        p = (sum(1 for x in null_rates if x >= rate) + 1) / (n_perms + 1)
        return {
            "hits": hits,
            "denom": den,
            "rate": round(rate, 4),
            "null_mean_rate": round(mu, 4),
            "z": round(z, 3),
            "p": round(p, 4),
        }

    return {
        "label": label,
        "n": len(sub),
        "A_sameM_diffVclr_to_sameVxy": summarize(obs_a, nulls_a),
        "B_sameM_diffVxy_to_sameVclr": summarize(obs_b, nulls_b),
        "C_sameV_diffMclr_to_sameMxy": summarize(obs_c_mxy, nulls_c_mxy),
        "C2_sameV_diffMclr_to_sameMrow": summarize(obs_c_mrow, nulls_c_mrow),
        "D_sameV_diffMxy_to_sameMclr": summarize(obs_d, nulls_d),
    }


def per_cell_v37_drift(recs, rng, n_perms=N_PERMS):
    by_vid = defaultdict(list)
    for r in recs:
        by_vid[r["video"]].append(r)

    def calc_cell_2dll(early_vids):
        cell_early = defaultdict(Counter)
        cell_late = defaultdict(Counter)
        for v, items in by_vid.items():
            tgt = cell_early if v in early_vids else cell_late
            for r in items:
                tgt[r["visual"][:2]][r["morse"][0]] += 1
        per_cell = {}
        tot_2dll = 0.0
        for col in "ABCDEF":
            for row in "123456":
                vxy = col + row
                ce = cell_early[vxy]
                cl = cell_late[vxy]
                ne = sum(ce.values())
                nl = sum(cl.values())
                nb = ne + nl
                if ne == 0 or nl == 0:
                    val = 0.0
                else:
                    def ll(cnt, n):
                        return sum(k * math.log(k / n) for k in cnt.values() if k > 0)
                    cb = ce + cl
                    val = 2.0 * (ll(ce, ne) + ll(cl, nl) - ll(cb, nb))
                tot_2dll += val
                per_cell[vxy] = {
                    "early_n": ne,
                    "late_n": nl,
                    "2dLL": round(val, 3),
                    "early_top": ce.most_common(1)[0] if ne else None,
                    "late_top": cl.most_common(1)[0] if nl else None,
                }
        return tot_2dll, per_cell

    obs_tot, per_cell = calc_cell_2dll(set(range(1, 37)))
    vids = list(range(1, 97))
    null_tots = []
    for _ in range(n_perms):
        rng.shuffle(vids)
        t, _ = calc_cell_2dll(set(vids[:36]))
        null_tots.append(t)
    mu = sum(null_tots) / n_perms
    sd = math.sqrt(sum((x - mu) ** 2 for x in null_tots) / n_perms)
    p = (sum(1 for x in null_tots if x >= obs_tot) + 1) / (n_perms + 1)
    top10 = sorted(per_cell.items(), key=lambda kv: -kv[1]["2dLL"])[:10]
    return {
        "obs_sum_36cells_2dLL": round(obs_tot, 3),
        "null1000_vidperm_mean": round(mu, 3),
        "z": round((obs_tot - mu) / sd, 3) if sd > 0 else 0.0,
        "p": round(p, 4),
        "top10_drifting_cells": [{"vxy": k, **v} for k, v in top10],
    }


def forward_eval_weighted(recs, weight_fn, block_mode=True, min_block=1, conc=1.0):
    """
    Evaluate weighted past-only Vxy -> Mcol prediction on V(12*min_block+1)..96.
    weight_fn(train_vid, train_pos, test_vid, test_block) -> float >= 0
    """
    events = []
    if block_mode:
        for bk in range(min_block, 8):
            test = [r for r in recs if (r["video"] - 1) // 12 == bk]
            train = [r for r in recs if (r["video"] - 1) // 12 < bk]
            marg = defaultdict(float)
            vxy_w = defaultdict(lambda: defaultdict(float))
            tot_m = 0.0
            for r in train:
                w = weight_fn(r["video"], r["position"], bk * 12 + 1, bk)
                if w <= 0:
                    continue
                marg[r["morse"][0]] += w
                vxy_w[r["visual"][:2]][r["morse"][0]] += w
                tot_m += w
            p_marg = {m: (marg[m] + 0.5) / (tot_m + 3.0) for m in MCOLS}
            for r in test:
                vc = vxy_w[r["visual"][:2]]
                tv = sum(vc.values())
                probs = {m: (vc[m] + conc * p_marg[m]) / (tv + conc) for m in MCOLS}
                pred = max(MCOLS, key=lambda m: (probs[m], -MCOLS.index(m)))
                events.append({
                    "video": r["video"],
                    "hit": 1 if pred == r["morse"][0] else 0,
                    "ll": -math.log2(probs[r["morse"][0]]),
                })
    else:
        for tv in range(12 * min_block + 1, 97):
            test = [r for r in recs if r["video"] == tv]
            train = [r for r in recs if r["video"] < tv]
            marg = defaultdict(float)
            vxy_w = defaultdict(lambda: defaultdict(float))
            tot_m = 0.0
            for r in train:
                w = weight_fn(r["video"], r["position"], tv, (tv - 1) // 12)
                if w <= 0:
                    continue
                marg[r["morse"][0]] += w
                vxy_w[r["visual"][:2]][r["morse"][0]] += w
                tot_m += w
            p_marg = {m: (marg[m] + 0.5) / (tot_m + 3.0) for m in MCOLS}
            for r in test:
                vc = vxy_w[r["visual"][:2]]
                tvw = sum(vc.values())
                probs = {m: (vc[m] + conc * p_marg[m]) / (tvw + conc) for m in MCOLS}
                pred = max(MCOLS, key=lambda m: (probs[m], -MCOLS.index(m)))
                events.append({
                    "video": r["video"],
                    "hit": 1 if pred == r["morse"][0] else 0,
                    "ll": -math.log2(probs[r["morse"][0]]),
                })
    return events


def compare_events(base_ev, cand_ev):
    n = len(base_ev)
    bh = sum(e["hit"] for e in base_ev)
    ch = sum(e["hit"] for e in cand_ev)
    bll = sum(e["ll"] for e in base_ev) / n
    cll = sum(e["ll"] for e in cand_ev) / n
    vd = defaultdict(float)
    vn = defaultdict(int)
    for b, c in zip(base_ev, cand_ev):
        vd[b["video"]] += (b["ll"] - c["ll"])
        vn[b["video"]] += 1
    vals = [vd[v] / vn[v] for v in sorted(vd)]
    mv = sum(vals) / len(vals)
    var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1)
    se = math.sqrt(var / len(vals))
    z = mv / se if se > 0 else 0.0
    return {
        "n": n,
        "hits": ch,
        "acc": round(ch / n, 4),
        "delta_hits": ch - bh,
        "ll": round(cll, 5),
        "gain_bits": round(bll - cll, 5),
        "cluster_z": round(z, 3),
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    v25_strict = [r for r in strict if r["video"] >= 25]

    cmi_res = run_cmi_suite(recs, rng)
    diff_res = {
        "strict_563": differential_pair_tests(strict, "strict_563", rng, N_PERMS),
        "V25_96_strict": differential_pair_tests(v25_strict, "V25_96_strict", rng, N_PERMS),
    }
    drift_res = per_cell_v37_drift(recs, rng, N_PERMS)

    # Regime-aware forward benchmark on V13..96 (all_504 and strict_492)
    forward_bench = {}
    for label, subset in [("all_504", recs), ("strict_492", strict)]:
        base_blk = forward_eval_weighted(subset, lambda tv, tp, tev, tb: 1.0, block_mode=True, min_block=1, conc=1.0)
        models = {"block_baseline_g1.0": compare_events(base_blk, base_blk)}
        for g in [0.25, 0.5, 0.7, 0.85]:
            ev = forward_eval_weighted(
                subset,
                lambda trv, trp, tev, tb, g=g: g ** (tb - 1 - ((trv - 1) // 12)),
                block_mode=True,
                min_block=1,
                conc=1.0,
            )
            models[f"block_decay_gamma_{g}"] = compare_events(base_blk, ev)
        for W in [12, 24, 36, 48]:
            ev = forward_eval_weighted(
                subset,
                lambda trv, trp, tev, tb, W=W: 1.0 if ((tb * 12) - trv < W) else 0.0,
                block_mode=True,
                min_block=1,
                conc=1.0,
            )
            models[f"block_window_W{W}"] = compare_events(base_blk, ev)

        # Online video-by-video updating
        for lam in [0.95, 0.98, 0.99, 1.0]:
            ev = forward_eval_weighted(
                subset,
                lambda trv, trp, tev, tb, lam=lam: lam ** (tev - trv - 1),
                block_mode=False,
                min_block=1,
                conc=1.0,
            )
            models[f"online_vid_lam_{lam}"] = compare_events(base_blk, ev)

        # Exploratory oracle reset-at-V37 on V49..96
        base_49 = forward_eval_weighted(subset, lambda tv, tp, tev, tb: 1.0, block_mode=True, min_block=4, conc=1.0)
        rst_49 = forward_eval_weighted(
            subset,
            lambda trv, trp, tev, tb: 1.0 if trv >= 37 else 0.0,
            block_mode=True,
            min_block=4,
            conc=1.0,
        )
        models["exploratory_oracle_reset_V37_on_V49_96"] = compare_events(base_49, rst_49)
        forward_bench[label] = models

    out = {
        "seed": SEED,
        "counts": {
            "all": len(recs),
            "strict": len(strict),
            "dedup_strict_unique_MV": cmi_res["dedup_strict_unique_MV"]["n"],
            "V01_36_strict": cmi_res["V01_36_strict"]["n"],
            "V37_96_strict": cmi_res["V37_96_strict"]["n"],
            "V25_96_strict": len(v25_strict),
            "V25_96_dedup_strict": cmi_res["V25_96_dedup_strict"]["n"],
        },
        "dedup_and_era_cmi": cmi_res,
        "differential_pair_tests": diff_res,
        "per_cell_v37_drift": drift_res,
        "forward_regime_benchmark": forward_bench,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 10 Track 1 Summary ===")
    print("Counts:", out["counts"])
    print("\nDeduplicated & Era CMI I(Mcol; F | Vxy):")
    for sname, sres in cmi_res.items():
        parts = [f"{fn}:exc={r['excess_bits']:+.4f}(z={r['z']:+.2f})" for fn, r in sres["Mcol_given_Vxy"].items()]
        mr = sres["Mrow_given_Vxy_vclr"]
        print(f"  {sname:22s} (n={sres['n']:3d}) | " + " | ".join(parts) + f" | Mrow~Vclr:z={mr['z']:+.2f}")
    print("\nDifferential pair tests:")
    for sname, dres in diff_res.items():
        print(f"  [{sname} n={dres['n']}]")
        for k in ["A_sameM_diffVclr_to_sameVxy", "B_sameM_diffVxy_to_sameVclr", "C_sameV_diffMclr_to_sameMxy", "C2_sameV_diffMclr_to_sameMrow", "D_sameV_diffMxy_to_sameMclr"]:
            r = dres[k]
            print(f"    {k:32s}: {r['hits']}/{r['denom']} ({r['rate']:.4f}) vs {r['null_mean_rate']:.4f} (z={r['z']:+.2f}, p={r['p']:.4f})")
    print(f"\nPer-cell V01-36 vs V37-96 drift: sum 2*dLL={drift_res['obs_sum_36cells_2dLL']} vs {drift_res['null1000_vidperm_mean']} (z={drift_res['z']:+.2f}, p={drift_res['p']:.4f})")
    print("Top-5 drifting cells:", drift_res["top10_drifting_cells"][:5])
    print("\nForward regime benchmark (all_504):")
    for mname, mr in forward_bench["all_504"].items():
        print(f"  {mname:40s}: hits={mr['hits']}/{mr['n']} ({mr['acc']:.4f}) ll={mr['ll']:.5f} gain={mr['gain_bits']:+.5f} z={mr['cluster_z']:+.2f}")


if __name__ == "__main__":
    main()

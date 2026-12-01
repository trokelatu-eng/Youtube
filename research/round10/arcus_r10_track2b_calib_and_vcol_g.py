#!/usr/bin/env python3
"""
Arcus Grid Round 10 - Track 2b: Matched-Conc Decay Audit, Pure Vclr Exclusion+XOR1 & Vcol<->Vclr_g
Seed: 20261221
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round10/arcus_r10_track2b_results.json")
SEED = 20261221

MCOLS = list("ABCDEF")
CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def cluster_z_delta(base_ev, cand_ev):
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


def eval_online_mcol(recs, conc, lam):
    events = []
    for tv in range(13, 97):
        train = [r for r in recs if r["video"] < tv]
        test = [r for r in recs if r["video"] == tv]
        marg = defaultdict(float)
        vxy_w = defaultdict(lambda: defaultdict(float))
        tm = 0.0
        for r in train:
            w = lam ** (tv - r["video"] - 1)
            marg[r["morse"][0]] += w
            vxy_w[r["visual"][:2]][r["morse"][0]] += w
            tm += w
        pm = {m: (marg[m] + 0.5) / (tm + 3.0) for m in MCOLS}
        for r in test:
            vc = vxy_w[r["visual"][:2]]
            tot = sum(vc.values())
            ps = {m: (vc[m] + conc * pm[m]) / (tot + conc) for m in MCOLS}
            pred = max(MCOLS, key=lambda m: (ps[m], -MCOLS.index(m)))
            events.append({
                "video": r["video"],
                "hit": 1 if pred == r["morse"][0] else 0,
                "ll": -math.log2(ps[r["morse"][0]]),
            })
    return events


def matched_conc_audit(recs):
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    res = {}
    for label, sub in [("all_504", recs), ("strict_492", strict)]:
        res[label] = {}
        for conc in [1.0, 2.0, 3.0, 4.0, 6.0]:
            base_10 = eval_online_mcol(sub, conc, 1.0)
            b_ll = sum(e["ll"] for e in base_10) / len(base_10)
            b_hits = sum(e["hit"] for e in base_10)
            c_dict = {}
            for lam in [1.00, 0.99, 0.98, 0.95]:
                ev = base_10 if lam == 1.00 else eval_online_mcol(sub, conc, lam)
                n = len(ev)
                hits = sum(e["hit"] for e in ev)
                ll = sum(e["ll"] for e in ev) / n
                z = 0.0 if lam == 1.00 else cluster_z_delta(base_10, ev)
                c_dict[f"lam_{lam:.2f}"] = {
                    "n": n,
                    "hits": hits,
                    "acc": round(hits / n, 4),
                    "delta_hits_vs_lam1": hits - b_hits,
                    "ll": round(ll, 5),
                    "gain_vs_lam1": round(b_ll - ll, 5),
                    "cluster_z_vs_lam1": round(z, 3),
                }
            res[label][f"conc_{conc:.1f}"] = c_dict
    return res


def pure_vclr_excl_xor_forward(recs):
    """Test strict past-only V13-96 Vclr prediction using ONLY marginal * seen_pen * xor1_boost."""
    vclr = [r["visual"][2] for r in recs]
    vids = [r["video"] for r in recs]
    poss = [r["position"] for r in recs]

    def run(seen_pen=1.0, boost_xor1=1.0, within_vid_only_xor=False):
        events = []
        for bk in range(1, 8):
            tr_end = bk * 12 * 6
            te_end = (bk + 1) * 12 * 6
            mc = Counter(vclr[:tr_end])
            pm = {c: (mc[c] + 0.5) / (tr_end + 3.5) for c in CLRS}
            for i in range(tr_end, te_end):
                pos = poss[i]
                earlier = {vclr[i - d] for d in range(1, pos)}
                prev_c = vclr[i - 1]
                raw = {}
                for c in CLRS:
                    w = pm[c]
                    if c in earlier:
                        w *= seen_pen
                    if boost_xor1 != 1.0 and (not within_vid_only_xor or pos > 1):
                        if (CLR_INT[c] ^ CLR_INT[prev_c]) == 1:
                            w *= boost_xor1
                    raw[c] = w
                s = sum(raw.values())
                ps = {c: raw[c] / s for c in CLRS}
                pred = max(CLRS, key=lambda c: (ps[c], -CLRS.index(c)))
                events.append({
                    "video": vids[i],
                    "hit": 1 if pred == vclr[i] else 0,
                    "ll": -math.log2(ps[vclr[i]]),
                })
        return events

    base = run(seen_pen=1.0, boost_xor1=1.0)
    b_ll = sum(e["ll"] for e in base) / len(base)
    b_hits = sum(e["hit"] for e in base)
    out = {}
    for seen_pen in [1.0, 0.7, 0.5, 0.25]:
        for boost in [1.0, 1.5, 2.0]:
            for wv_only in ([False] if boost == 1.0 else [False, True]):
                ev = run(seen_pen=seen_pen, boost_xor1=boost, within_vid_only_xor=wv_only)
                n = len(ev)
                hits = sum(e["hit"] for e in ev)
                ll = sum(e["ll"] for e in ev) / n
                z = 0.0 if (seen_pen == 1.0 and boost == 1.0) else cluster_z_delta(base, ev)
                key = f"pen{seen_pen}_xor{boost}_{'withinVid' if wv_only else 'cont'}"
                out[key] = {
                    "n": n,
                    "hits": hits,
                    "acc": round(hits / n, 4),
                    "delta_hits": hits - b_hits,
                    "ll": round(ll, 5),
                    "gain_bits": round(b_ll - ll, 5),
                    "cluster_z": round(z, 3),
                }
    return out


def mi_perm(xs, ys, rng, n_perms=1000):
    n = len(xs)
    def mi(a, b):
        ca = Counter(a)
        cb = Counter(b)
        cab = Counter(zip(a, b))
        return sum((c / n) * math.log2((c / n) / ((ca[x] / n) * (cb[y] / n))) for (x, y), c in cab.items())

    obs = mi(xs, ys)
    xw = list(xs)
    nulls = []
    for _ in range(n_perms):
        rng.shuffle(xw)
        nulls.append(mi(xw, ys))
    mu = sum(nulls) / n_perms
    sd = math.sqrt(sum((u - mu) ** 2 for u in nulls) / n_perms)
    z = (obs - mu) / sd if sd > 0 else 0.0
    p = (sum(1 for u in nulls if u >= obs) + 1) / (n_perms + 1)
    return {"n": n, "obs_bits": round(obs, 5), "excess_bits": round(obs - mu, 5), "z": round(z, 3), "p": round(p, 4)}


def dedup_unique_mv(recs):
    seen = set()
    out = []
    for r in recs:
        k = (r["morse"], r["visual"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def vcol_vclr_g_audit(recs, rng):
    subsets = {
        "all_576": recs,
        "dedup_unique_MV": dedup_unique_mv(recs),
        "V01_36_all": [r for r in recs if r["video"] <= 36],
        "V37_96_all": [r for r in recs if r["video"] >= 37],
        "V25_96_dedup": dedup_unique_mv([r for r in recs if r["video"] >= 25]),
    }
    res = {}
    for sname, sub in subsets.items():
        vcol = [r["visual"][0] for r in sub]
        vxy = [r["visual"][:2] for r in sub]
        vg = [str(CLR_INT[r["visual"][2]] >> 1) for r in sub]
        res[sname] = {
            "n": len(sub),
            "I_Vcol_Vclr_g": mi_perm(vcol, vg, rng, 1000),
            "I_Vxy_Vclr_g": mi_perm(vxy, vg, rng, 1000),
        }
    return res


def main():
    rng = random.Random(SEED)
    recs = load_records()
    calib = matched_conc_audit(recs)
    fwd_vclr = pure_vclr_excl_xor_forward(recs)
    vg_res = vcol_vclr_g_audit(recs, rng)

    out = {
        "seed": SEED,
        "matched_conc_decay_audit": calib,
        "pure_vclr_excl_xor1_forward_v13_96": fwd_vclr,
        "vcol_vxy_vs_vclr_g_audit": vg_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 10 Track 2b Summary ===")
    print("Matched-conc decay audit (all_504):")
    for cname, ldict in calib["all_504"].items():
        line = " | ".join(f"{ln}:{d['hits']}({d['ll']:.5f},g={d['gain_vs_lam1']:+.5f},z={d['cluster_z_vs_lam1']:+.2f})" for ln, d in ldict.items())
        print(f"  {cname}: {line}")
    print("\nPure Vclr exclusion + XOR1 forward (V13-96, n=504), top by gain_bits:")
    for k, v in sorted(fwd_vclr.items(), key=lambda kv: -kv[1]["gain_bits"])[:8]:
        print(f"  {k:28s}: hits={v['hits']}/504 ({v['acc']:.4f}, dh={v['delta_hits']:+d}) ll={v['ll']:.5f} gain={v['gain_bits']:+.5f} z={v['cluster_z']:+.2f}")
    print("\nVcol/Vxy <-> Vclr_g across subsets:")
    for sname, sres in vg_res.items():
        c1 = sres["I_Vcol_Vclr_g"]
        c2 = sres["I_Vxy_Vclr_g"]
        print(f"  {sname:16s} (n={sres['n']:3d}): Vcol~Vg exc={c1['excess_bits']:+.5f} z={c1['z']:+.2f} p={c1['p']:.4f} | Vxy~Vg z={c2['z']:+.2f} p={c2['p']:.4f}")


if __name__ == "__main__":
    main()

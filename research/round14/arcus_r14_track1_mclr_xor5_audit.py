#!/usr/bin/env python3
"""
Arcus Grid Round 14 - Track 1: Multi-Level Conditioning Audit of Mclr1^Mclr2==5 (R-G, O-V, Y-I)
Seed: 20261235
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round14/arcus_r14_track1_results.json")
SEED = 20261235

CLRS = list("ROYGBIV")
CLR_TO_I = {c: i for i, c in enumerate(CLRS)}
CLR_INT = [1, 2, 3, 4, 5, 6, 7]


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def generate_105_pairings():
    pairings = []
    def p6(elems):
        if not elems:
            return [[]]
        a = elems[0]
        res = []
        for idx in range(1, len(elems)):
            for sub in p6(elems[1:idx] + elems[idx + 1 :]):
                res.append([(a, elems[idx])] + sub)
        return res
    for single in range(7):
        for pairs in p6([i for i in range(7) if i != single]):
            edges = tuple((min(a, b), max(a, b)) for a, b in sorted(pairs))
            lbl = "/".join(CLRS[a] + CLRS[b] for a, b in edges)
            pairings.append((lbl, edges))
    assert len(pairings) == 105
    return pairings


ALL_105 = generate_105_pairings()


def stratum_21_pairs(strata_ids, color_ints):
    """Exact O(N) computation of unordered differing color pair counts (21 pairs) within strata."""
    # strata_ids: list of int stratum id 0..S-1
    n_s = max(strata_ids) + 1
    sc = [[0] * 7 for _ in range(n_s)]
    for s, c in zip(strata_ids, color_ints):
        sc[s][c] += 1
    c21 = [[0] * 7 for _ in range(7)]
    tot_diff = 0
    for row in sc:
        for a in range(7):
            ca = row[a]
            if ca == 0:
                continue
            for b in range(a + 1, 7):
                cb = row[b]
                if cb:
                    prod = ca * cb
                    c21[a][b] += prod
                    tot_diff += prod
    return c21, tot_diff


def xor_props_from_c21(c21, tot_diff):
    xor_cnt = [0] * 8
    for a in range(7):
        for b in range(a + 1, 7):
            xor_cnt[CLR_INT[a] ^ CLR_INT[b]] += c21[a][b]
    return {k: xor_cnt[k] / tot_diff if tot_diff else 0.0 for k in range(1, 8)}, xor_cnt


def audit_level(sub, stratum_fn, label, rng, n_perms=1000, run_105=False):
    raw_s = [stratum_fn(r) for r in sub]
    s_vocab = {s: i for i, s in enumerate(sorted(set(raw_s)))}
    sids = [s_vocab[s] for s in raw_s]
    clrs = [CLR_TO_I[r["morse"][2]] for r in sub]

    obs_c21, obs_tot = stratum_21_pairs(sids, clrs)
    obs_xp, obs_xc = xor_props_from_c21(obs_c21, obs_tot)

    # Target individual pairs R-G (0,3), O-V (1,6), Y-I (2,5)
    rg_p = obs_c21[0][3] / obs_tot if obs_tot else 0.0
    ov_p = obs_c21[1][6] / obs_tot if obs_tot else 0.0
    yi_p = obs_c21[2][5] / obs_tot if obs_tot else 0.0

    # 105-pairing scores
    def score_105(c21, tot):
        return [sum(c21[a][b] for a, b in edges) / tot for _, edges in ALL_105] if tot else [0.0] * 105

    obs_105 = score_105(obs_c21, obs_tot) if run_105 else None

    cw = list(clrs)
    nl_xp = {k: [] for k in range(1, 8)}
    nl_rg, nl_ov, nl_yi = [], [], []
    nl_min105 = []
    for _ in range(n_perms):
        rng.shuffle(cw)
        c21, tot = stratum_21_pairs(sids, cw)
        xp, _ = xor_props_from_c21(c21, tot)
        for k in range(1, 8):
            nl_xp[k].append(xp[k])
        nl_rg.append(c21[0][3] / tot)
        nl_ov.append(c21[1][6] / tot)
        nl_yi.append(c21[2][5] / tot)
        if run_105:
            nl_min105.append(min(score_105(c21, tot)))

    def sm(obs_v, nl):
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        return {"obs_prop": round(obs_v, 4), "null_prop": round(mu, 4), "z": round((obs_v - mu) / sd, 3) if sd > 0 else 0.0}

    xor_summary = {}
    for k in range(1, 8):
        d = sm(obs_xp[k], nl_xp[k])
        d["cnt"] = obs_xc[k]
        xor_summary[f"xor={k}"] = d

    res = {
        "label": label,
        "n_events": len(sub),
        "n_diff_pairs": obs_tot,
        "xor_props": xor_summary,
        "target_xor5_pairs": {
            "R-G": {"cnt": obs_c21[0][3], **sm(rg_p, nl_rg)},
            "O-V": {"cnt": obs_c21[1][6], **sm(ov_p, nl_ov)},
            "Y-I": {"cnt": obs_c21[2][5], **sm(yi_p, nl_yi)},
        },
    }
    if run_105:
        ranked_low = sorted((obs_105[i], ALL_105[i][0]) for i in range(105))
        xor5_lbl = "RG/OV/YI"
        xor5_rank = [lbl for _, lbl in ranked_low].index(xor5_lbl) + 1
        p_min105_obs = (sum(1 for x in nl_min105 if x <= obs_xp[5]) + 1) / (n_perms + 1)
        p_min105_best = (sum(1 for x in nl_min105 if x <= ranked_low[0][0]) + 1) / (n_perms + 1)
        res["anti_pairing_105"] = {
            "lowest5": [{"pairing": lbl, "prop": round(p, 4)} for p, lbl in ranked_low[:5]],
            "RG_OV_YI_rank_lowest": xor5_rank,
            "RG_OV_YI_p_min105": round(p_min105_obs, 4),
            "best_lowest_p_min105": round(p_min105_best, 4),
        }
    return res


def mi_perm(xs, ys, rng, n_perms=1000):
    n = len(xs)
    def calc(xl):
        cx = Counter(xl)
        cy = Counter(ys)
        cxy = Counter(zip(xl, ys))
        return sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())

    obs = calc(xs)
    xw = list(xs)
    nl = []
    for _ in range(n_perms):
        rng.shuffle(xw)
        nl.append(calc(xw))
    mu = sum(nl) / n_perms
    sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
    return {"n": n, "obs": round(obs, 4), "null": round(mu, 4), "excess": round(obs - mu, 4), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (n_perms + 1), 4)}


def main():
    rng = random.Random(SEED)
    recs = load_records()
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    seen = set()
    dedup = []
    for r in strict:
        k = (r["morse"], r["visual"])
        if k not in seen:
            seen.add(k)
            dedup.append(r)

    levels = {
        "L1_same_Mxy_Vxy_strict563": audit_level(strict, lambda r: (r["morse"][:2], r["visual"][:2]), "L1_same_Mxy_Vxy", rng, 1000, run_105=True),
        "L2_same_Mxy_only_strict563": audit_level(strict, lambda r: r["morse"][:2], "L2_same_Mxy_only", rng, 1000),
        "L3_same_Vxy_only_strict563": audit_level(strict, lambda r: r["visual"][:2], "L3_same_Vxy_only", rng, 1000),
        "L4_same_Mcol_only_strict563": audit_level(strict, lambda r: r["morse"][0], "L4_same_Mcol_only", rng, 1000),
        "L5_same_Mxy_Vxy_dedup506": audit_level(dedup, lambda r: (r["morse"][:2], r["visual"][:2]), "L5_dedup506", rng, 1000, run_105=True),
        "L5e_same_Mxy_Vxy_V01_36": audit_level([r for r in strict if r["video"] <= 36], lambda r: (r["morse"][:2], r["visual"][:2]), "L5_V01_36", rng, 1000),
        "L5l_same_Mxy_Vxy_V37_96": audit_level([r for r in strict if r["video"] >= 37], lambda r: (r["morse"][:2], r["visual"][:2]), "L5_V37_96", rng, 1000),
    }

    coupling = {}
    for sname, sub in [("strict_563", strict), ("dedup_506", dedup)]:
        mclr = [r["morse"][2] for r in sub]
        coupling[sname] = {
            f: mi_perm(mclr, [fn(r) for r in sub], rng, 1000)
            for f, fn in [
                ("Mcol", lambda r: r["morse"][0]),
                ("Mrow", lambda r: r["morse"][1]),
                ("Mxy", lambda r: r["morse"][:2]),
                ("Vcol", lambda r: r["visual"][0]),
                ("Vrow", lambda r: r["visual"][1]),
                ("Vxy", lambda r: r["visual"][:2]),
            ]
        }

    out = {"seed": SEED, "multi_level_xor5_audit": levels, "mclr_coupling_budget": coupling}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 14 Track 1 Summary ===")
    for lname, d in levels.items():
        x5 = d["xor_props"]["xor=5"]
        pinfo = {k: (v["cnt"], v["z"]) for k, v in d["target_xor5_pairs"].items()}
        extra = f" | min105_rank={d['anti_pairing_105']['RG_OV_YI_rank_lowest']}(p={d['anti_pairing_105']['RG_OV_YI_p_min105']})" if "anti_pairing_105" in d else ""
        print(f"  {lname:28s}: diff={d['n_diff_pairs']:4d} xor5={x5['obs_prop']:.4f} vs {x5['null_prop']:.4f} (z={x5['z']:+.2f}) | {pinfo}{extra}")
    print("\nMclr coupling budget:")
    for sname, d in coupling.items():
        print(f"  [{sname}]", {k: (v["excess"], v["z"], v["p"]) for k, v in d.items()})


if __name__ == "__main__":
    main()

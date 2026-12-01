#!/usr/bin/env python3
"""
Arcus Grid Round 13 - Track 1: Partial-Tuple Color-Mutation Repeats, 8x8 Decay & V61-96 Tail Audit
Seed: 20261230
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round13/arcus_r13_track1_results.json")
SEED = 20261230

CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def block_matrices_and_era_rates(strict, rng, n_perms=1000):
    """8x8 block matrices and within/cross V36/37 & V61-96 rates vs 1000 video-order perms."""
    n = len(strict)
    cats = {"exact_MV": [], "partial_A": [], "partial_C": [], "partial_C2": [], "same_Mxy_Vxy": []}
    for i in range(n):
        ri = strict[i]
        mi, vi = ri["morse"], ri["visual"]
        for j in range(i + 1, n):
            rj = strict[j]
            mj, vj = rj["morse"], rj["visual"]
            pair = (ri["video"] - 1, rj["video"] - 1, ri["position"], rj["position"])
            if mi == mj and vi == vj:
                cats["exact_MV"].append(pair)
            if mi == mj and vi[:2] == vj[:2] and vi[2] != vj[2]:
                cats["partial_A"].append(pair)
            if vi == vj and mi[:2] == mj[:2] and mi[2] != mj[2]:
                cats["partial_C"].append(pair)
            if vi == vj and mi[2] != mj[2] and mi[1] == mj[1]:
                cats["partial_C2"].append(pair)
            if mi[:2] == mj[:2] and vi[:2] == vj[:2]:
                cats["same_Mxy_Vxy"].append(pair)

    # Video sample sizes per 12-video block and era (in strict_563)
    vid_n = Counter(r["video"] - 1 for r in strict)

    def count_splits(pairs, vid_perm=None):
        mat = [[0] * 8 for _ in range(8)]
        in_e = in_l = cross = in_tail = 0
        for v1, v2, _, _ in pairs:
            pv1 = v1 if vid_perm is None else vid_perm[v1]
            pv2 = v2 if vid_perm is None else vid_perm[v2]
            if pv1 > pv2:
                pv1, pv2 = pv2, pv1
            b1, b2 = pv1 // 12, pv2 // 12
            mat[b1][b2] += 1
            if pv2 < 36:
                in_e += 1
            elif pv1 >= 36:
                in_l += 1
                if pv1 >= 60:
                    in_tail += 1
            else:
                cross += 1
        return mat, in_e, in_l, cross, in_tail

    # Denominators (total distinct strict pairs per region) under observed video assignment
    all_vid_pairs = [(r1["video"] - 1, r2["video"] - 1) for idx, r1 in enumerate(strict) for r2 in strict[idx + 1 :]]
    def denom_splits(vid_perm=None):
        de = dl = dc = dt = 0
        # Fast formula using per-video counts
        ne = sum(vid_n[v] for v in range(36)) if vid_perm is None else sum(vid_n[i] for i in range(96) if vid_perm[i] < 36)
        nl = n - ne
        nt = sum(vid_n[v] for v in range(60, 96)) if vid_perm is None else sum(vid_n[i] for i in range(96) if vid_perm[i] >= 60)
        de = ne * (ne - 1) // 2
        dl = nl * (nl - 1) // 2
        dc = ne * nl
        dt = nt * (nt - 1) // 2
        return de, dl, dc, dt

    de0, dl0, dc0, dt0 = denom_splits()
    vids = list(range(96))
    out = {}
    for cname, plist in cats.items():
        mat, oe, ol, oc, ot = count_splits(plist)
        nl_e, nl_l, nl_c, nl_t = [], [], [], []
        for _ in range(n_perms):
            rng.shuffle(vids)
            de, dl, dc, dt = denom_splits(vids)
            _, se, sl, sc, st = count_splits(plist, vids)
            nl_e.append(se / de)
            nl_l.append(sl / dl)
            nl_c.append(sc / dc)
            nl_t.append(st / dt)

        def sm(num, den, nl):
            rate = num / den
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {
                "count": num,
                "denom": den,
                "rate": round(rate, 6),
                "null_vidperm_rate": round(mu, 6),
                "z": round((rate - mu) / sd, 3) if sd > 0 else 0.0,
            }

        out[cname] = {
            "total": len(plist),
            "block_8x8": mat,
            "V01_36": sm(oe, de0, nl_e),
            "V37_96": sm(ol, dl0, nl_l),
            "cross_36_37": sm(oc, dc0, nl_c),
            "V61_96": sm(ot, dt0, nl_t),
        }

    # Also Mxy1==Mxy2 & Vxy1==Vxy2 2x2 table of same_Mclr x same_Vclr
    t2x2 = Counter()
    for i in range(n):
        mi, vi = strict[i]["morse"], strict[i]["visual"]
        for j in range(i + 1, n):
            mj, vj = strict[j]["morse"], strict[j]["visual"]
            if mi[:2] == mj[:2] and vi[:2] == vj[:2]:
                t2x2[f"sameMclr={int(mi[2]==mj[2])}_sameVclr={int(vi[2]==vj[2])}"] += 1
    out["same_Mxy_Vxy_2x2_table"] = dict(t2x2)
    return out


def color_delta_among_same_mxy_vxy(strict, rng, n_perms=1000):
    """Among same (Mxy, Vxy) pairs, test XOR and mod-7 diffs of Mclr & Vclr + era non-exact excess."""
    n = len(strict)
    same_mv_xy_pairs = []
    for i in range(n):
        ri = strict[i]
        for j in range(i + 1, n):
            rj = strict[j]
            if ri["morse"][:2] == rj["morse"][:2] and ri["visual"][:2] == rj["visual"][:2]:
                same_mv_xy_pairs.append((i, j))

    def eval_deltas(mclrs, vclrs):
        mxor = Counter()
        mmod = Counter()
        vxor = Counter()
        vmod = Counter()
        for i, j in same_mv_xy_pairs:
            if mclrs[i] != mclrs[j]:
                a, b = CLR_INT[mclrs[i]], CLR_INT[mclrs[j]]
                mxor[a ^ b] += 1
                mmod[(b - a) % 7] += 1
            if vclrs[i] != vclrs[j]:
                a, b = CLR_INT[vclrs[i]], CLR_INT[vclrs[j]]
                vxor[a ^ b] += 1
                vmod[(b - a) % 7] += 1
        return mxor, mmod, vxor, vmod

    mc_obs = [r["morse"][2] for r in strict]
    vc_obs = [r["visual"][2] for r in strict]
    o_mx, o_mm, o_vx, o_vm = eval_deltas(mc_obs, vc_obs)

    # Null: shuffle Mclr within Mxy strata and Vclr within Vxy strata (1000 perms)
    by_mxy = defaultdict(list)
    by_vxy = defaultdict(list)
    for i, r in enumerate(strict):
        by_mxy[r["morse"][:2]].append(i)
        by_vxy[r["visual"][:2]].append(i)

    mw = list(mc_obs)
    vw = list(vc_obs)
    nl_mx = {k: [] for k in range(1, 8)}
    nl_mm = {k: [] for k in range(1, 7)}
    nl_vx = {k: [] for k in range(1, 8)}
    nl_vm = {k: [] for k in range(1, 7)}
    for _ in range(n_perms):
        for idxs in by_mxy.values():
            vals = [mc_obs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                mw[i] = val
        for idxs in by_vxy.values():
            vals = [vc_obs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw[i] = val
        smx, smm, svx, svm = eval_deltas(mw, vw)
        for k in range(1, 8):
            nl_mx[k].append(smx[k])
            nl_vx[k].append(svx[k])
        for k in range(1, 7):
            nl_mm[k].append(smm[k])
            nl_vm[k].append(svm[k])

    def fmt(obs_c, nl_d):
        out = {}
        for k, nl in nl_d.items():
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            out[str(k)] = {"obs": obs_c[k], "null": round(mu, 2), "z": round((obs_c[k] - mu) / sd, 3) if sd > 0 else 0.0}
        return out

    # Also test NON-EXACT same (Mxy, Vxy) repeat excess in V01-24, V25-60, V61-96 vs within-Mcol shuffle
    nonexact_eras = {}
    for ename, lo, hi in [("V01_24", 1, 24), ("V25_60", 25, 60), ("V61_96", 61, 96)]:
        sub = [r for r in strict if lo <= r["video"] <= hi]
        ms = [r["morse"] for r in sub]
        vs = [r["visual"] for r in sub]
        def count_nonexact(m_l, v_l):
            c = 0
            by_mxy_s = defaultdict(list)
            for i, m in enumerate(m_l):
                by_mxy_s[m[:2]].append(i)
            for idxs in by_mxy_s.values():
                for a in range(len(idxs)):
                    for b in range(a + 1, len(idxs)):
                        i, j = idxs[a], idxs[b]
                        if v_l[i][:2] == v_l[j][:2] and not (m_l[i] == m_l[j] and v_l[i] == v_l[j]):
                            c += 1
            return c
        obs_c = count_nonexact(ms, vs)
        by_mc = defaultdict(list)
        for i, m in enumerate(ms):
            by_mc[m[0]].append(i)
        vw_s = list(vs)
        nl = []
        for _ in range(n_perms):
            for idxs in by_mc.values():
                vals = [vs[i] for i in idxs]
                rng.shuffle(vals)
                for i, val in zip(idxs, vals):
                    vw_s[i] = val
            nl.append(count_nonexact(ms, vw_s))
        mu = sum(nl) / n_perms
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
        nonexact_eras[ename] = {"n": len(sub), "obs": obs_c, "withinMcol_null": round(mu, 2), "z": round((obs_c - mu) / sd, 3) if sd > 0 else 0.0}

    return {
        "n_same_Mxy_Vxy_pairs": len(same_mv_xy_pairs),
        "Mclr_xor_diff": fmt(o_mx, nl_mx),
        "Mclr_mod7_diff": fmt(o_mm, nl_mm),
        "Vclr_xor_diff": fmt(o_vx, nl_vx),
        "Vclr_mod7_diff": fmt(o_vm, nl_vm),
        "nonexact_same_Mxy_Vxy_excess_by_era": nonexact_eras,
    }


def pos_lock_significance(strict, rng, n_perms=2000):
    """Formal pos1==pos2 test in V01-24, V25-96, V37-96 for exact_MV, partial_A, partial_C."""
    n = len(strict)
    buckets = {"exact_MV": [], "partial_A": [], "partial_C": []}
    for i in range(n):
        ri = strict[i]
        for j in range(i + 1, n):
            rj = strict[j]
            item = (ri["video"], rj["video"], ri["position"], rj["position"])
            if ri["morse"] == rj["morse"] and ri["visual"] == rj["visual"]:
                buckets["exact_MV"].append(item)
            elif ri["morse"] == rj["morse"] and ri["visual"][:2] == rj["visual"][:2] and ri["visual"][2] != rj["visual"][2]:
                buckets["partial_A"].append(item)
            elif ri["visual"] == rj["visual"] and ri["morse"][:2] == rj["morse"][:2] and ri["morse"][2] != rj["morse"][2]:
                buckets["partial_C"].append(item)

    windows = {
        "all": lambda v1, v2: True,
        "both_V01_24": lambda v1, v2: v1 <= 24 and v2 <= 24,
        "both_V25_96": lambda v1, v2: v1 >= 25 and v2 >= 25,
        "both_V37_96": lambda v1, v2: v1 >= 37 and v2 >= 37,
    }

    res = {}
    for bname, plist in buckets.items():
        res[bname] = {}
        for wname, wfn in windows.items():
            sub_p = [(v1, v2, p1, p2) for v1, v2, p1, p2 in plist if wfn(v1, v2)]
            if not sub_p:
                res[bname][wname] = {"n": 0}
                continue
            obs = sum(1 for _, _, p1, p2 in sub_p if p1 == p2)
            # 2000 within-video position perms
            nls = []
            for _ in range(n_perms):
                vperm = {}
                for v in range(1, 97):
                    arr = [1, 2, 3, 4, 5, 6]
                    rng.shuffle(arr)
                    vperm[v] = arr
                nls.append(sum(1 for v1, v2, p1, p2 in sub_p if vperm[v1][p1 - 1] == vperm[v2][p2 - 1]))
            mu = sum(nls) / n_perms
            sd = math.sqrt(sum((x - mu) ** 2 for x in nls) / n_perms)
            p_hi = (sum(1 for x in nls if x >= obs) + 1) / (n_perms + 1)
            res[bname][wname] = {
                "n": len(sub_p),
                "pos_eq": obs,
                "rate": round(obs / len(sub_p), 4),
                "null_mean": round(mu, 2),
                "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0,
                "p_high": round(p_hi, 4),
            }
    return res


def tail_end_repeat_audit(strict, rng, n_perms=1000):
    """Explicit same M -> same V test inside V61-96 and cross V37-60 <-> V61-96 vs within-Mcol null."""
    v37_60 = [r for r in strict if 37 <= r["video"] <= 60]
    v61_96 = [r for r in strict if r["video"] >= 61]

    def test_within(sub, label):
        ms = [r["morse"] for r in sub]
        vs = [r["visual"] for r in sub]
        def count_exact(vl):
            c = Counter(zip(ms, vl))
            return sum(k * (k - 1) // 2 for k in c.values())
        obs = count_exact(vs)
        by_mc = defaultdict(list)
        for i, m in enumerate(ms):
            by_mc[m[0]].append(i)
        vw = list(vs)
        nl = []
        for _ in range(n_perms):
            for idxs in by_mc.values():
                vals = [vs[i] for i in idxs]
                rng.shuffle(vals)
                for i, val in zip(idxs, vals):
                    vw[i] = val
            nl.append(count_exact(vw))
        mu = sum(nl) / n_perms
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
        return {"label": label, "n": len(sub), "obs_exact_MV": obs, "withinMcol_null": round(mu, 3), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (n_perms + 1), 4)}

    # Cross V37-60 <-> V61-96
    c1 = Counter((r["morse"], r["visual"]) for r in v37_60)
    ms2 = [r["morse"] for r in v61_96]
    vs2 = [r["visual"] for r in v61_96]
    obs_cross = sum(c1[(m, v)] for m, v in zip(ms2, vs2))
    by_mc2 = defaultdict(list)
    for i, m in enumerate(ms2):
        by_mc2[m[0]].append(i)
    vw2 = list(vs2)
    nl_c = []
    for _ in range(n_perms):
        for idxs in by_mc2.values():
            vals = [vs2[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw2[i] = val
        nl_c.append(sum(c1[(m, v)] for m, v in zip(ms2, vw2)))
    mu_c = sum(nl_c) / n_perms
    sd_c = math.sqrt(sum((x - mu_c) ** 2 for x in nl_c) / n_perms)

    return {
        "within_V61_96": test_within(v61_96, "V61_96"),
        "within_V37_60": test_within(v37_60, "V37_60"),
        "cross_V37_60_vs_V61_96": {
            "n_early": len(v37_60),
            "n_late": len(v61_96),
            "obs_pairs": obs_cross,
            "withinMcol_null": round(mu_c, 3),
            "z": round((obs_cross - mu_c) / sd_c, 3) if sd_c > 0 else 0.0,
            "p": round((sum(1 for x in nl_c if x >= obs_cross) + 1) / (n_perms + 1), 4),
        },
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    assert len(strict) == 563

    bm = block_matrices_and_era_rates(strict, rng, 1000)
    cd = color_delta_among_same_mxy_vxy(strict, rng, 1000)
    pl = pos_lock_significance(strict, rng, 2000)
    te = tail_end_repeat_audit(strict, rng, 1000)

    out = {
        "seed": SEED,
        "block_matrices_and_era_rates": bm,
        "color_deltas_and_nonexact_repeats": cd,
        "pos_lock_significance": pl,
        "tail_end_v61_96_audit": te,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 13 Track 1 Summary ===")
    print("2x2 table among same (Mxy, Vxy):", bm["same_Mxy_Vxy_2x2_table"])
    for c in ["exact_MV", "partial_A", "partial_C", "partial_C2", "same_Mxy_Vxy"]:
        d = bm[c]
        print(f"  {c:14s} (tot={d['total']:3d}): V01_36 z={d['V01_36']['z']:+.2f} | V37_96 z={d['V37_96']['z']:+.2f} | cross z={d['cross_36_37']['z']:+.2f} | V61_96 z={d['V61_96']['z']:+.2f}")
    print("\nColor delta max |z| among same (Mxy, Vxy):")
    print("  Mclr xor :", {k: v["z"] for k, v in cd["Mclr_xor_diff"].items()})
    print("  Mclr mod7:", {k: v["z"] for k, v in cd["Mclr_mod7_diff"].items()})
    print("  Vclr xor :", {k: v["z"] for k, v in cd["Vclr_xor_diff"].items()})
    print("  Vclr mod7:", {k: v["z"] for k, v in cd["Vclr_mod7_diff"].items()})
    print("Non-exact same (Mxy, Vxy) excess by era:", cd["nonexact_same_Mxy_Vxy_excess_by_era"])
    print("\nPos lock significance (exact_MV V25_96 & V37_96):", pl["exact_MV"]["both_V25_96"], pl["exact_MV"]["both_V37_96"])
    print("Tail-end V61-96 audit:", te)


if __name__ == "__main__":
    main()

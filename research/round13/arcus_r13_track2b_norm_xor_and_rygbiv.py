#!/usr/bin/env python3
"""
Arcus Grid Round 13 - Track 2b: Normalized Color-Delta Proportions & RY/GB/IV Coupling Audit
Seed: 20261234
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round13/arcus_r13_track2b_results.json")
SEED = 20261234

CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}
CLR_TO_I = {c: i for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def normalized_color_deltas_same_mxy_vxy(recs, rng, n_perms=1000):
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    n = len(strict)
    same_mv_xy = []
    for i in range(n):
        for j in range(i + 1, n):
            if strict[i]["morse"][:2] == strict[j]["morse"][:2] and strict[i]["visual"][:2] == strict[j]["visual"][:2]:
                same_mv_xy.append((i, j))

    def eval_props(mclrs, vclrs):
        mx_c = Counter()
        vx_c = Counter()
        m_den = v_den = 0
        for i, j in same_mv_xy:
            if mclrs[i] != mclrs[j]:
                m_den += 1
                mx_c[CLR_INT[mclrs[i]] ^ CLR_INT[mclrs[j]]] += 1
            if vclrs[i] != vclrs[j]:
                v_den += 1
                vx_c[CLR_INT[vclrs[i]] ^ CLR_INT[vclrs[j]]] += 1
        return ({k: mx_c[k] / m_den for k in range(1, 8)}, mx_c, m_den, {k: vx_c[k] / v_den for k in range(1, 8)}, vx_c, v_den)

    mc0 = [r["morse"][2] for r in strict]
    vc0 = [r["visual"][2] for r in strict]
    omp, omc, omd, ovp, ovc, ovd = eval_props(mc0, vc0)

    by_mxy = defaultdict(list)
    by_vxy = defaultdict(list)
    for i, r in enumerate(strict):
        by_mxy[r["morse"][:2]].append(i)
        by_vxy[r["visual"][:2]].append(i)

    mw, vw = list(mc0), list(vc0)
    nl_m = {k: [] for k in range(1, 8)}
    nl_v = {k: [] for k in range(1, 8)}
    for _ in range(n_perms):
        for idxs in by_mxy.values():
            vals = [mc0[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                mw[i] = val
        for idxs in by_vxy.values():
            vals = [vc0[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw[i] = val
        mp, _, _, vp, _, _ = eval_props(mw, vw)
        for k in range(1, 8):
            nl_m[k].append(mp[k])
            nl_v[k].append(vp[k])

    def fmt(op, oc, od, nl_d):
        out = {"denom_diff": od}
        for k in range(1, 8):
            nl = nl_d[k]
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            out[str(k)] = {"cnt": oc[k], "prop": round(op[k], 4), "null_prop": round(mu, 4), "z": round((op[k] - mu) / sd, 3) if sd > 0 else 0.0}
        return out

    return {"Mclr_xor_norm_props": fmt(omp, omc, omd, nl_m), "Vclr_xor_norm_props": fmt(ovp, ovc, ovd, nl_v)}


def mclr_rygbiv_and_vclr_coincidence(recs, rng, n_perms=1000):
    by_v = [[None if r["morse"][2] == "?" else r["morse"][2] for r in recs[v * 6 : (v + 1) * 6]] for v in range(96)]
    v_grid = [[r["visual"][2] for r in recs[v * 6 : (v + 1) * 6]] for v in range(96)]
    valid_slots = [[p for p in range(6) if by_v[v][p] is not None] for v in range(96)]

    # 1. Individual pair counts {RY, GB, IV} in V01-36, V37-96, all within-video, and across-video
    target_pairs = {frozenset(["R", "Y"]): "RY", frozenset(["G", "B"]): "GB", frozenset(["I", "V"]): "IV"}
    oygbiv = {frozenset(["O", "Y"]), frozenset(["G", "B"]), frozenset(["I", "V"])}

    def eval_era_pairs(grid, vlo, vhi):
        c = Counter()
        tot = 0
        for v in range(vlo, vhi):
            for p in range(5):
                a, b = grid[v][p], grid[v][p + 1]
                if a is not None and b is not None:
                    tot += 1
                    fs = frozenset([a, b])
                    if fs in target_pairs:
                        c[target_pairs[fs]] += 1
                        c["ALL3"] += 1
        return c, tot

    era_out = {}
    gw = [list(r) for r in by_v]
    for elbl, vlo, vhi in [("all_474", 0, 96), ("V01_36", 0, 36), ("V37_96", 36, 96)]:
        oc, tot = eval_era_pairs(by_v, vlo, vhi)
        nl = {k: [] for k in ["RY", "GB", "IV", "ALL3"]}
        for _ in range(n_perms):
            for v in range(vlo, vhi):
                slots = valid_slots[v]
                vals = [by_v[v][p] for p in slots]
                rng.shuffle(vals)
                for p, val in zip(slots, vals):
                    gw[v][p] = val
            sc, _ = eval_era_pairs(gw, vlo, vhi)
            for k in nl:
                nl[k].append(sc[k])
        era_out[elbl] = {"n_pairs": tot}
        for k in nl:
            mu = sum(nl[k]) / n_perms
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl[k]) / n_perms)
            era_out[elbl][k] = {"obs": oc[k], "null": round(mu, 2), "z": round((oc[k] - mu) / sd, 3) if sd > 0 else 0.0}

    # Across-video (89 valid boundaries)
    ac_pairs = [(by_v[v][5], by_v[v + 1][0]) for v in range(95) if by_v[v][5] is not None and by_v[v + 1][0] is not None]
    ac_c = Counter(target_pairs[frozenset([a, b])] for a, b in ac_pairs if frozenset([a, b]) in target_pairs)
    era_out["across_89"] = {"n_pairs": len(ac_pairs), "RY": ac_c["RY"], "GB": ac_c["GB"], "IV": ac_c["IV"], "ALL3": sum(ac_c.values())}

    # 2. Same-step coincidence: Vclr OY/GB/IV vs Mclr RY/GB/IV (n=474)
    steps = []
    for v in range(96):
        for p in range(5):
            ma, mb = by_v[v][p], by_v[v][p + 1]
            va, vb = v_grid[v][p], v_grid[v][p + 1]
            if ma is not None and mb is not None:
                steps.append((1 if frozenset([va, vb]) in oygbiv else 0, 1 if frozenset([ma, mb]) in target_pairs else 0))

    c2x2 = Counter(steps)
    obs_both = c2x2[(1, 1)]
    # Within-video Mclr shuffles preserving marginals
    nl_both = []
    for _ in range(n_perms):
        for v in range(96):
            slots = valid_slots[v]
            vals = [by_v[v][p] for p in slots]
            rng.shuffle(vals)
            for p, val in zip(slots, vals):
                gw[v][p] = val
        b = 0
        for v in range(96):
            for p in range(5):
                ma, mb = gw[v][p], gw[v][p + 1]
                va, vb = v_grid[v][p], v_grid[v][p + 1]
                if ma is not None and mb is not None:
                    if frozenset([va, vb]) in oygbiv and frozenset([ma, mb]) in target_pairs:
                        b += 1
        nl_both.append(b)
    mu_b = sum(nl_both) / n_perms
    sd_b = math.sqrt(sum((x - mu_b) ** 2 for x in nl_both) / n_perms)

    return {
        "mclr_rygbiv_by_era": era_out,
        "coincidence_VclrOYGBIV_vs_MclrRYGBIV_n474": {
            "table_V1_M1": {"00": c2x2[(0, 0)], "01": c2x2[(0, 1)], "10": c2x2[(1, 0)], "11": obs_both},
            "obs_both": obs_both,
            "null_both": round(mu_b, 2),
            "z": round((obs_both - mu_b) / sd_b, 3) if sd_b > 0 else 0.0,
        },
    }


def causal_mclr_lag1_only(recs):
    """Strict V13-96 (n=415) causal Mclr benchmark fixing pen_l25=1.0 (only lag-1 anti-repeat)."""
    def gen_105():
        res = []
        def p6(elems):
            if not elems: return [[]]
            a = elems[0]
            out = []
            for i in range(1, len(elems)):
                for s in p6(elems[1:i] + elems[i+1:]): out.append([(a, elems[i])] + s)
            return out
        for s in range(7):
            for ps in p6([i for i in range(7) if i != s]):
                pm = [-1] * 7
                for a, b in ps: pm[a], pm[b] = b, a
                res.append(("/".join(CLRS[a] + CLRS[b] for a, b in sorted(ps)), tuple(pm)))
        return res

    all_105 = gen_105()
    rygbiv_pm = next(pm for lbl, pm in all_105 if lbl == "RY/GB/IV")
    mclr_all = [None if r["morse"][2] == "?" else CLR_TO_I[r["morse"][2]] for r in recs]
    trans = [((r["video"] - 1) // 12, r["video"], mclr_all[i - 1], mclr_all[i]) for i, r in enumerate(recs) if r["position"] > 1 and mclr_all[i] is not None and mclr_all[i - 1] is not None]

    models = {"M0_marg": [], "M1_lag1_only": [], "M2_lag1_plus_RYGBIV": [], "M3_lag1_plus_105": []}
    for bk in range(1, 8):
        tr_tok = [c for c in mclr_all[: bk * 72] if c is not None]
        cnt = Counter(tr_tok)
        pm = [(cnt[c] + 0.5) / (len(tr_tok) + 3.5) for c in range(7)]
        tr = [t for t in trans if t[0] < bk]
        te = [t for t in trans if t[0] == bk]
        grp = defaultdict(lambda: [0] * 7)
        for _, _, pr, cur in tr:
            grp[pr][cur] += 1

        def fit(pcands, p1_grid, b_grid):
            best = (1e18, None)
            for p1 in p1_grid:
                for b in b_grid:
                    for lbl, pmap in pcands:
                        if b == 1.0 and pmap is not None and lbl != pcands[0][0]:
                            continue
                        loss = 0.0
                        for pr, tcnts in grp.items():
                            part = -1 if pmap is None else pmap[pr]
                            ws = [pm[c] * (p1 if c == pr else 1.0) * (b if c == part else 1.0) for c in range(7)]
                            sw = sum(ws)
                            loss += sum(tcnts[c] * math.log2(sw / ws[c]) for c in range(7) if tcnts[c] > 0)
                        if loss < best[0] - 1e-12:
                            best = (loss, (lbl, pmap, p1, b))
            return best[1]

        cfgs = {
            "M0_marg": ("NONE", None, 1.0, 1.0),
            "M1_lag1_only": fit([("NONE", None)], [0.3, 0.5, 0.7, 0.85, 1.0], [1.0]),
            "M2_lag1_plus_RYGBIV": fit([("RY/GB/IV", rygbiv_pm)], [0.3, 0.5, 0.7, 0.85, 1.0], [1.0, 1.25, 1.5, 1.75]),
            "M3_lag1_plus_105": fit(all_105, [0.3, 0.5, 0.7, 0.85, 1.0], [1.0, 1.25, 1.5, 1.75]),
        }
        for mn, (lbl, pmap, p1, b) in cfgs.items():
            for _, v, pr, cur in te:
                part = -1 if pmap is None else pmap[pr]
                ws = [pm[c] * (p1 if c == pr else 1.0) * (b if c == part else 1.0) for c in range(7)]
                sw = sum(ws)
                ps = [w / sw for w in ws]
                pred = max(range(7), key=lambda c: (ps[c], -c))
                models[mn].append({"video": v, "hit": int(pred == cur), "ll": -math.log2(ps[cur])})

    base = models["M0_marg"]
    n = len(base)
    bll = sum(e["ll"] for e in base) / n
    bh = sum(e["hit"] for e in base)
    out = {}
    for mn, ev in models.items():
        cll = sum(e["ll"] for e in ev) / n
        ch = sum(e["hit"] for e in ev)
        vd = defaultdict(float)
        vn = defaultdict(int)
        for b_e, c_e in zip(base, ev):
            vd[b_e["video"]] += b_e["ll"] - c_e["ll"]
            vn[b_e["video"]] += 1
        vals = [vd[v] / vn[v] for v in sorted(vd)]
        mv = sum(vals) / len(vals)
        var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1)
        z = mv / math.sqrt(var / len(vals)) if var > 0 else 0.0
        out[mn] = {"n": n, "hits": ch, "delta_hits": ch - bh, "ll": round(cll, 6), "gain_bits": round(bll - cll, 6), "cluster_z": round(z, 3)}
    return out


def main():
    rng = random.Random(SEED)
    recs = load_records()
    d1 = normalized_color_deltas_same_mxy_vxy(recs, rng, 1000)
    d2 = mclr_rygbiv_and_vclr_coincidence(recs, rng, 1000)
    d3 = causal_mclr_lag1_only(recs)

    out = {"seed": SEED, "normalized_color_deltas": d1, "rygbiv_and_vclr_coincidence": d2, "causal_mclr_lag1_only": d3}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 13 Track 2b Summary ===")
    print("Normalized Mclr_xor proportions:", {k: (v["prop"], v["null_prop"], v["z"]) for k, v in d1["Mclr_xor_norm_props"].items() if k != "denom_diff"})
    print("Normalized Vclr_xor proportions:", {k: (v["prop"], v["null_prop"], v["z"]) for k, v in d1["Vclr_xor_norm_props"].items() if k != "denom_diff"})
    print("Mclr RY/GB/IV by era:", d2["mclr_rygbiv_by_era"])
    print("Vclr OY/GB/IV vs Mclr RY/GB/IV coincidence:", d2["coincidence_VclrOYGBIV_vs_MclrRYGBIV_n474"])
    print("Causal Mclr lag1-only V13-96:", d3)


if __name__ == "__main__":
    main()

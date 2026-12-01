#!/usr/bin/env python3
"""
Arcus Grid Round 12 - Track 4: V01-12 Anatomy & Color-Keyed / Per-Video D4/Shift Grid Ciphers
Seed: 20261229
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round12/arcus_r12_track4_results.json")
SEED = 20261229

MCOLS = list("ABCDEF")
ROWS = list("123456")
CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}
COL_I = {c: i for i, c in enumerate(MCOLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}

D4_OPS = [
    ("id", lambda x, y: (x, y)),
    ("rot90", lambda x, y: (5 - y, x)),
    ("rot180", lambda x, y: (5 - x, 5 - y)),
    ("rot270", lambda x, y: (y, 5 - x)),
    ("flipX", lambda x, y: (5 - x, y)),
    ("flipY", lambda x, y: (x, 5 - y)),
    ("diag", lambda x, y: (y, x)),
    ("antidiag", lambda x, y: (5 - y, 5 - x)),
]


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def v01_12_deep_anatomy(recs):
    eras = {}
    for bk in range(8):
        lo, hi = bk * 12 + 1, (bk + 1) * 12
        sub = [r for r in recs if lo <= r["video"] <= hi]
        strict_sub = [r for r in sub if r["strictly_supported_for_constraint_tests"]]
        # Use strict_sub for full MV/M/V where appropriate, and all 72 for Vxy->Mcol & Vclr
        mv_pairs = Counter((r["morse"], r["visual"]) for r in strict_sub)
        m_cnt = Counter(r["morse"] for r in strict_sub)
        v_cnt = Counter(r["visual"] for r in strict_sub)
        exact_mv_pairs = sum(k * (k - 1) // 2 for k in mv_pairs.values())
        same_m_tot = sum(k * (k - 1) // 2 for k in m_cnt.values())

        vxy_mcol = defaultdict(Counter)
        for r in sub:
            vxy_mcol[r["visual"][:2]][r["morse"][0]] += 1
        top1_vxy_mcol = sum(c.most_common(1)[0][1] for c in vxy_mcol.values())

        vclr_xor1 = sum(
            1 for v in range(lo, hi + 1) for p in range(5)
            if (CLR_INT[sub[(v - lo) * 6 + p]["visual"][2]] ^ CLR_INT[sub[(v - lo) * 6 + p + 1]["visual"][2]]) == 1
        )
        u_vclr = sum(len({sub[(v - lo) * 6 + p]["visual"][2] for p in range(6)}) for v in range(lo, hi + 1)) / 12.0
        eras[f"V{lo:02d}_{hi:02d}"] = {
            "n_all": len(sub),
            "n_strict": len(strict_sub),
            "unique_M_strict": len(m_cnt),
            "unique_V_strict": len(v_cnt),
            "unique_MV_strict": len(mv_pairs),
            "exact_MV_repeat_pairs_in_block": exact_mv_pairs,
            "same_M_pairs_in_block": same_m_tot,
            "P_sameV_given_sameM_in_block": round(exact_mv_pairs / same_m_tot, 4) if same_m_tot else None,
            "in_block_Vxy_Mcol_top1": f"{top1_vxy_mcol}/{len(sub)} ({top1_vxy_mcol/len(sub):.4f})",
            "Vclr_XOR1_rate": round(vclr_xor1 / 60.0, 4),
            "Vclr_unique_per_vid": round(u_vclr, 4),
        }

    # Detailed V01-12 inspection
    v12 = [r for r in recs if r["video"] <= 12]
    v12_mv = defaultdict(list)
    v12_m_to_v = defaultdict(Counter)
    v12_v_to_m = defaultdict(Counter)
    for r in v12:
        v12_mv[(r["morse"], r["visual"])].append((r["video"], r["position"]))
        v12_m_to_v[r["morse"]][r["visual"]] += 1
        v12_v_to_m[r["visual"]][r["morse"]] += 1
    rep_v12 = [{"M": k[0], "V": k[1], "count": len(v), "occ": v} for k, v in v12_mv.items() if len(v) >= 2]
    rep_v12.sort(key=lambda x: (-x["count"], x["occ"][0]))

    m_top1_v12 = sum(c.most_common(1)[0][1] for c in v12_m_to_v.values())
    v_top1_v12 = sum(c.most_common(1)[0][1] for c in v12_v_to_m.values())

    # Check V01-06 contradictions
    v6 = [r for r in recs if r["video"] <= 6]
    v6_m_to_v = defaultdict(list)
    v6_v_to_m = defaultdict(list)
    for r in v6:
        v6_m_to_v[r["morse"]].append((r["video"], r["position"], r["visual"]))
        v6_v_to_m[r["visual"]].append((r["video"], r["position"], r["morse"]))
    v6_m_contrad = {m: lst for m, lst in v6_m_to_v.items() if len({x[2] for x in lst}) > 1}
    v6_v_contrad = {v: lst for v, lst in v6_v_to_m.items() if len({x[2] for x in lst}) > 1}

    return {
        "per_12_video_block": eras,
        "v01_12_determinism": {
            "unique_M": len(v12_m_to_v),
            "unique_V": len(v12_v_to_m),
            "M_to_V_top1": f"{m_top1_v12}/72 ({m_top1_v12/72:.4f})",
            "V_to_M_top1": f"{v_top1_v12}/72 ({v_top1_v12/72:.4f})",
            "repeated_MV_list": rep_v12,
        },
        "v01_06_contradictions": {
            "M_to_multiple_V_count": len(v6_m_contrad),
            "M_contrad_sample": dict(list(v6_m_contrad.items())[:5]),
            "V_to_multiple_M_count": len(v6_v_contrad),
            "V_contrad_sample": dict(list(v6_v_contrad.items())[:5]),
        },
    }


def color_keyed_grid_tests(recs, rng, n_perms=500):
    """Test color-keyed D4 and cyclic shift transforms for Vclr (575 strict XY) and Mclr (570 strict)."""
    # Strict XY + identified color
    vclr_sub = [r for r in recs if not (r["video"] == 95 and r["position"] == 6)]
    mclr_sub = [r for r in recs if not (r["video"] == 95 and r["position"] == 6) and r["morse"][2] != "?"]

    def run_for_subset(sub, clr_fn, label):
        vx = [COL_I[r["visual"][0]] for r in sub]
        vy = [ROW_I[r["visual"][1]] for r in sub]
        mx = [COL_I[r["morse"][0]] for r in sub]
        my = [ROW_I[r["morse"][1]] for r in sub]
        clrs = [clr_fn(r) for r in sub]
        n = len(sub)

        by_mc = defaultdict(list)
        for i, m in enumerate(mx):
            by_mc[m].append(i)

        def eval_all(c_seq):
            by_c = defaultdict(list)
            for i, c in enumerate(c_seq):
                by_c[c].append(i)
            # Test A: D4 per color
            d4_mxy = d4_mcol = 0
            best_d4_map = {}
            for c, idxs in by_c.items():
                best_h_xy = -1
                best_h_col = -1
                best_op = None
                for op_name, op_fn in D4_OPS:
                    h_xy = h_col = 0
                    for i in idxs:
                        nx, ny = op_fn(vx[i], vy[i])
                        if nx == mx[i]:
                            h_col += 1
                            if ny == my[i]:
                                h_xy += 1
                    if h_xy > best_h_xy:
                        best_h_xy = h_xy
                        best_op = op_name
                    if h_col > best_h_col:
                        best_h_col = h_col
                d4_mxy += best_h_xy
                d4_mcol += best_h_col
                best_d4_map[c] = best_op

            # Test B: Cyclic shift (dx, dy) per color
            sh_mxy = sh_mrow = 0
            best_sh_map = {}
            for c, idxs in by_c.items():
                cnt_dxy = Counter(((mx[i] - vx[i]) % 6, (my[i] - vy[i]) % 6) for i in idxs)
                cnt_dy = Counter((my[i] - vy[i]) % 6 for i in idxs)
                top_dxy, h_xy = cnt_dxy.most_common(1)[0]
                _, h_row = cnt_dy.most_common(1)[0]
                sh_mxy += h_xy
                sh_mrow += h_row
                best_sh_map[c] = top_dxy
            return d4_mxy, d4_mcol, sh_mxy, sh_mrow, best_d4_map, best_sh_map

        o_d4xy, o_d4col, o_shxy, o_shrow, d4_map, sh_map = eval_all(clrs)

        # 500 nulls shuffling color strictly within Mcol strata
        cw = list(clrs)
        nl_d4xy, nl_d4col, nl_shxy, nl_shrow = [], [], [], []
        for _ in range(n_perms):
            for idxs in by_mc.values():
                vals = [clrs[i] for i in idxs]
                rng.shuffle(vals)
                for i, val in zip(idxs, vals):
                    cw[i] = val
            a, b, c, d, _, _ = eval_all(cw)
            nl_d4xy.append(a)
            nl_d4col.append(b)
            nl_shxy.append(c)
            nl_shrow.append(d)

        def sm(obs, nl):
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {"obs": obs, "n": n, "null_mean": round(mu, 2), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (len(nl) + 1), 4)}

        return {
            "label": label,
            "D4_Mxy": {**sm(o_d4xy, nl_d4xy), "best_map": d4_map},
            "D4_Mcol": sm(o_d4col, nl_d4col),
            "Shift_Mxy": {**sm(o_shxy, nl_shxy), "best_map": {k: list(v) for k, v in sh_map.items()}},
            "Shift_Mrow": sm(o_shrow, nl_shrow),
        }

    return {
        "Vclr_keyed_575": run_for_subset(vclr_sub, lambda r: r["visual"][2], "Vclr_keyed_575"),
        "Mclr_keyed_569": run_for_subset(mclr_sub, lambda r: r["morse"][2], "Mclr_keyed_569"),
    }


def per_video_key_search(recs, rng, n_perms=500):
    """Per-video optimal D4 (Test C) and cyclic shift (dx,dy) (Test D) on strict XY (n=575)."""
    sub = [r for r in recs if not (r["video"] == 95 and r["position"] == 6)]
    vids = [r["video"] for r in sub]
    vx = [COL_I[r["visual"][0]] for r in sub]
    vy = [ROW_I[r["visual"][1]] for r in sub]
    mx = [COL_I[r["morse"][0]] for r in sub]
    my = [ROW_I[r["morse"][1]] for r in sub]

    by_vid_idx = defaultdict(list)
    for i, v in enumerate(vids):
        by_vid_idx[v].append(i)
    by_mc_idx = defaultdict(list)
    for i, m in enumerate(mx):
        by_mc_idx[m].append(i)

    def eval_per_vid(vx_l, vy_l):
        d4_xy = d4_col = d4_row = sh_xy = sh_row = 0
        for v in range(1, 97):
            idxs = by_vid_idx[v]
            b_xy = b_c = b_r = 0
            for _, fn in D4_OPS:
                hx = hc = hr = 0
                for i in idxs:
                    nx, ny = fn(vx_l[i], vy_l[i])
                    if nx == mx[i] and ny == my[i]:
                        hx += 1
                    if nx == mx[i]:
                        hc += 1
                    if ny == my[i]:
                        hr += 1
                if hx > b_xy: b_xy = hx
                if hc > b_c: b_c = hc
                if hr > b_r: b_r = hr
            d4_xy += b_xy
            d4_col += b_c
            d4_row += b_r

            cdxy = Counter(((mx[i] - vx_l[i]) % 6, (my[i] - vy_l[i]) % 6) for i in idxs)
            cdy = Counter((my[i] - vy_l[i]) % 6 for i in idxs)
            sh_xy += cdxy.most_common(1)[0][1]
            sh_row += cdy.most_common(1)[0][1]
        return d4_xy, d4_col, d4_row, sh_xy, sh_row

    obs = eval_per_vid(vx, vy)
    names = ["D4_Mxy", "D4_Mcol", "D4_Mrow", "Shift_Mxy", "Shift_Mrow"]

    # Null 1: within-Mcol shuffle of (vx, vy)
    # Null 2: global shuffle of (vx, vy)
    nl_mcol = [[] for _ in range(5)]
    nl_glob = [[] for _ in range(5)]
    coords = list(zip(vx, vy))
    cw1 = list(coords)
    cw2 = list(coords)
    for _ in range(n_perms):
        for idxs in by_mc_idx.values():
            vals = [coords[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                cw1[i] = val
        r1 = eval_per_vid([x[0] for x in cw1], [x[1] for x in cw1])
        for k in range(5):
            nl_mcol[k].append(r1[k])

        rng.shuffle(cw2)
        r2 = eval_per_vid([x[0] for x in cw2], [x[1] for x in cw2])
        for k in range(5):
            nl_glob[k].append(r2[k])

    out = {"n": len(sub)}
    for k, name in enumerate(names):
        o = obs[k]
        def sm(nl):
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {"null": round(mu, 2), "z": round((o - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= o) + 1) / (len(nl) + 1), 4)}
        out[name] = {"obs": o, "within_Mcol_null": sm(nl_mcol[k]), "global_null": sm(nl_glob[k])}
    return out


def main():
    rng = random.Random(SEED)
    recs = load_records()
    ana = v01_12_deep_anatomy(recs)
    ck = color_keyed_grid_tests(recs, rng, n_perms=500)
    pv = per_video_key_search(recs, rng, n_perms=500)

    out = {
        "seed": SEED,
        "v01_12_deep_anatomy": ana,
        "color_keyed_grid_tests": ck,
        "per_video_key_search": pv,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 12 Track 4 Summary ===")
    print("Per-12-video blocks:")
    for bk, d in ana["per_12_video_block"].items():
        print(f"  {bk}: uM={d['unique_M_strict']} uV={d['unique_V_strict']} repPairs={d['exact_MV_repeat_pairs_in_block']}/{d['same_M_pairs_in_block']} (P={d['P_sameV_given_sameM_in_block']}) top1={d['in_block_Vxy_Mcol_top1']} xor1={d['Vclr_XOR1_rate']}")
    print("V01-12 determinism:", {k: ana["v01_12_determinism"][k] for k in ["unique_M", "unique_V", "M_to_V_top1", "V_to_M_top1"]})
    print("V01-06 contradictions: M->multV:", ana["v01_06_contradictions"]["M_to_multiple_V_count"], "| V->multM:", ana["v01_06_contradictions"]["V_to_multiple_M_count"])
    print("\nColor-keyed grid tests:")
    for k, sub in ck.items():
        print(f"  [{k}] D4_Mxy={sub['D4_Mxy']['obs']} (z={sub['D4_Mxy']['z']}) | Shift_Mxy={sub['Shift_Mxy']['obs']} (z={sub['Shift_Mxy']['z']}) | Shift_Mrow={sub['Shift_Mrow']['obs']} (z={sub['Shift_Mrow']['z']})")
    print("\nPer-video key search (within_Mcol_null vs global_null):")
    for k, d in pv.items():
        if k != "n":
            print(f"  {k:12s}: obs={d['obs']} | withinMcol z={d['within_Mcol_null']['z']} (p={d['within_Mcol_null']['p']}) | global z={d['global_null']['z']}")


if __name__ == "__main__":
    main()

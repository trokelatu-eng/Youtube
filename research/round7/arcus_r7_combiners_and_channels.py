"""Round 7 Phase 3: Alphabet-agnostic combiner sweep, deduplicated 3D color tests,
single-channel & audio/timing side-channel audit, and homophonic K_eff diagnostic.

Reads research/recording_all_validation.json and research/recording_all_audio_video_summary.tsv
without modifying any validated source files.
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path

SEED = 20261203
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
AUDIO_TSV = ROOT.parent / "recording_all_audio_video_summary.tsv"
OUT_JSON = ROOT / "arcus_r7_phase3_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_7_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}
CLR_I = {k: i for i, k in enumerate(CLRS)}

# Standard English letter frequencies (A-Z, normalized) for Monte Carlo K_eff comparison
ENG_FREQS = [
    0.08167, 0.01492, 0.02782, 0.04253, 0.12702, 0.02228, 0.02015, 0.06094,
    0.06966, 0.00153, 0.00772, 0.04025, 0.02406, 0.06749, 0.07507, 0.01929,
    0.00095, 0.05987, 0.06327, 0.09056, 0.02758, 0.00978, 0.02360, 0.00150,
    0.01974, 0.00074,
]


def shannon_entropy(seq: list) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    c = Counter(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def ioc(seq: list) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    c = Counter(seq)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1))


def fast_mi(xs: list, ys: list) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((v / n) * math.log2((v * n) / (cx[x] * cy[y])) for (x, y), v in cxy.items())


def within_vxy_vclr_test(rows: list[dict], target_fn, n_perm: int, rng: random.Random) -> dict:
    vxys = [r["visual"][:2] for r in rows]
    vclrs = [r["visual"][2] for r in rows]
    targets = [target_fn(r) for r in rows]
    ux_v = {v: i for i, v in enumerate(dict.fromkeys(vxys))}
    ux_j = {v: i for i, v in enumerate(dict.fromkeys(zip(vxys, vclrs)))}
    ut = {v: i for i, v in enumerate(dict.fromkeys(targets))}

    vi = [ux_v[v] for v in vxys]
    ti = [ut[t] for t in targets]
    n = len(rows)
    kt = len(ut)
    ct = [0] * kt
    for t in ti:
        ct[t] += 1

    def mi_from_groups(g_ids: list[int], kg: int) -> float:
        cg = [0] * kg
        cgt = [0] * (kg * kt)
        for g, t in zip(g_ids, ti):
            cg[g] += 1
            cgt[g * kt + t] += 1
        inv_n = 1.0 / n
        log2 = math.log2
        tot = 0.0
        for g in range(kg):
            if cg[g] == 0:
                continue
            lg = log2(n / cg[g])
            base = g * kt
            for t in range(kt):
                v = cgt[base + t]
                if v:
                    tot += v * (log2(v) + lg - log2(ct[t]))
        return tot * inv_n

    mi_vxy = mi_from_groups(vi, len(ux_v))
    ji_obs = [ux_j[(vxys[i], vclrs[i])] for i in range(n)]
    obs_gain = mi_from_groups(ji_obs, len(ux_j)) - mi_vxy

    by_vxy = defaultdict(list)
    for idx, v in enumerate(vxys):
        by_vxy[v].append(idx)

    null_gains = []
    vclr_p = list(vclrs)
    for _ in range(n_perm):
        for idxs in by_vxy.values():
            if len(idxs) > 1:
                sub = [vclrs[i] for i in idxs]
                rng.shuffle(sub)
                for i, cval in zip(idxs, sub):
                    vclr_p[i] = cval
        # Build joint group ids quickly via tuple hashing -> int
        jmap = {}
        j_ids = []
        for i in range(n):
            key = (vi[i], vclr_p[i])
            gid = jmap.get(key)
            if gid is None:
                gid = len(jmap)
                jmap[key] = gid
            j_ids.append(gid)
        null_gains.append(mi_from_groups(j_ids, len(jmap)) - mi_vxy)

    m = sum(null_gains) / len(null_gains)
    sd = math.sqrt(sum((v - m) ** 2 for v in null_gains) / len(null_gains))
    z = (obs_gain - m) / sd if sd > 0 else 0.0
    p_ge = (sum(1 for v in null_gains if v >= obs_gain) + 1) / (len(null_gains) + 1)
    return {
        "n": n,
        "mi_vxy": round(mi_vxy, 5),
        "obs_gain": round(obs_gain, 5),
        "null_gain_mean": round(m, 5),
        "null_gain_sd": round(sd, 5),
        "z": round(z, 3),
        "p_ge": round(p_ge, 5),
    }


def module1_conditional_vclr(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # (b) Deduplicated distinct (M, V) edges (first occurrence in strict)
    seen_mv = set()
    dedup_mv = []
    for r in strict:
        key = (r["morse"], r["visual"])
        if key not in seen_mv:
            seen_mv.add(key)
            dedup_mv.append(r)

    # (c) Deduplicated distinct V triples (first occurrence in all 576)
    seen_v = set()
    dedup_v = []
    for r in records:
        if r["visual"] not in seen_v:
            seen_v.add(r["visual"])
            dedup_v.append(r)

    subsets = {
        "all_576": records,
        "dedup_MV_506": dedup_mv,
        "dedup_V_205": dedup_v,
        "V25_96_432": [r for r in records if r["video"] >= 25],
        "V49_96_288": [r for r in records if r["video"] >= 49],
    }

    tests = {}
    for name, sub in subsets.items():
        tests[name] = {
            "to_Mcol": within_vxy_vclr_test(sub, lambda r: r["morse"][0], 1000, rng),
            "to_Mrow": within_vxy_vclr_test(sub, lambda r: r["morse"][1], 500, rng),
        }

    # Top 10 Vxy cells where Vclr splits Mcol most sharply (by MI(Vclr; Mcol | Vxy))
    cell_splits = []
    for c in COLS:
        for rw in ROWS:
            xy = c + rw
            sub = [r for r in records if r["visual"][:2] == xy]
            mi_c = fast_mi([r["visual"][2] for r in sub], [r["morse"][0] for r in sub])
            by_vc = defaultdict(Counter)
            for r in sub:
                by_vc[r["visual"][2]][r["morse"][0]] += 1
            cell_splits.append({
                "Vxy": xy,
                "n": len(sub),
                "mi_Vclr_Mcol": round(mi_c, 4),
                "weighted_info": round(len(sub) * mi_c, 3),
                "breakdown": {k: dict(v) for k, v in sorted(by_vc.items())},
            })
    cell_splits.sort(key=lambda x: -x["weighted_info"])
    return {"tests": tests, "top10_vxy_vclr_splits": cell_splits[:10]}


def module2_combiners(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # Build integer arrays for fast evaluation
    # 2D combiners on all 576
    mc_all = [COL_I[r["morse"][0]] for r in records]
    mr_all = [ROW_I[r["morse"][1]] for r in records]
    vc_all = [COL_I[r["visual"][0]] for r in records]
    vr_all = [ROW_I[r["visual"][1]] for r in records]
    vids_all = [r["video"] for r in records]
    idx_early_all = [i for i, v in enumerate(vids_all) if v <= 12]
    idx_late_all = [i for i, v in enumerate(vids_all) if v >= 25]

    def eval_stream(seq: list, early_idx: list[int], late_idx: list[int]) -> dict:
        e_seq = [seq[i] for i in early_idx]
        l_seq = [seq[i] for i in late_idx]
        return {
            "n": len(seq),
            "unique": len(set(seq)),
            "H": round(shannon_entropy(seq), 4),
            "IoC": round(ioc(seq), 5),
            "H_early": round(shannon_entropy(e_seq), 4),
            "IoC_early": round(ioc(e_seq), 5),
            "H_late": round(shannon_entropy(l_seq), 4),
            "IoC_late": round(ioc(l_seq), 5),
        }

    # Family 1: 2D XY combiners (n = 576)
    comb_2d = []
    # (vc - mc, vr - mr) signed and mod 6, + mod 6, xor
    specs_2d = {
        "signed_diff_xy": [((vc_all[i] - mc_all[i]), (vr_all[i] - mr_all[i])) for i in range(576)],
        "mod6_diff_xy": [(((vc_all[i] - mc_all[i]) % 6), ((vr_all[i] - mr_all[i]) % 6)) for i in range(576)],
        "mod6_sum_xy": [(((vc_all[i] + mc_all[i]) % 6), ((vr_all[i] + mr_all[i]) % 6)) for i in range(576)],
        "xor_xy": [((vc_all[i] ^ mc_all[i]), (vr_all[i] ^ mr_all[i])) for i in range(576)],
        "swapped_mod6_diff_vc_mr": [(((vc_all[i] - mr_all[i]) % 6), ((vr_all[i] - mc_all[i]) % 6)) for i in range(576)],
    }
    for maj in ("row_major", "col_major"):
        for flip_x in (0, 1):
            for flip_y in (0, 1):
                def idx36(c: int, r: int) -> int:
                    cc = 5 - c if flip_x else c
                    rr = 5 - r if flip_y else r
                    return rr * 6 + cc if maj == "row_major" else cc * 6 + rr
                v36 = [idx36(vc_all[i], vr_all[i]) for i in range(576)]
                m36 = [idx36(mc_all[i], mr_all[i]) for i in range(576)]
                specs_2d[f"idx36_diff_{maj}_fx{flip_x}_fy{flip_y}"] = [(v36[i] - m36[i]) % 36 for i in range(576)]
                specs_2d[f"idx36_sum_{maj}_fx{flip_x}_fy{flip_y}"] = [(v36[i] + m36[i]) % 36 for i in range(576)]
                specs_2d[f"idx36_xor_{maj}_fx{flip_x}_fy{flip_y}"] = [v36[i] ^ m36[i] for i in range(576)]

    for name, seq in specs_2d.items():
        st = eval_stream(seq, idx_early_all, idx_late_all)
        st["name"] = name
        comb_2d.append(st)
    comb_2d.sort(key=lambda x: (-x["IoC"], x["H"]))

    # Within-Mcol permutation null for top 5 2D combiners!
    by_mc_all = defaultdict(list)
    for i, mc in enumerate(mc_all):
        by_mc_all[mc].append(i)

    def within_mcol_null_2d(name: str, seq_fn) -> dict:
        obs_seq = seq_fn(vc_all, vr_all, mc_all, mr_all)
        obs_ioc = ioc(obs_seq)
        obs_h = shannon_entropy(obs_seq)
        null_iocs, null_hs = [], []
        for _ in range(300):
            vcp, vrp = list(vc_all), list(vr_all)
            for idxs in by_mc_all.values():
                sub = [(vc_all[i], vr_all[i]) for i in idxs]
                rng.shuffle(sub)
                for i, (cv, rv) in zip(idxs, sub):
                    vcp[i], vrp[i] = cv, rv
            s = seq_fn(vcp, vrp, mc_all, mr_all)
            null_iocs.append(ioc(s))
            null_hs.append(shannon_entropy(s))
        mi, mh = sum(null_iocs) / len(null_iocs), sum(null_hs) / len(null_hs)
        sdi = math.sqrt(sum((v - mi) ** 2 for v in null_iocs) / len(null_iocs))
        sdh = math.sqrt(sum((v - mh) ** 2 for v in null_hs) / len(null_hs))
        return {
            "name": name,
            "obs_IoC": round(obs_ioc, 5),
            "null_IoC_mean": round(mi, 5),
            "z_IoC": round((obs_ioc - mi) / sdi if sdi else 0.0, 2),
            "obs_H": round(obs_h, 4),
            "null_H_mean": round(mh, 4),
            "z_H": round((obs_h - mh) / sdh if sdh else 0.0, 2),
        }

    top_2d_nulls = []
    fn_map_2d = {
        "signed_diff_xy": lambda vc, vr, mc, mr: [((vc[i] - mc[i]), (vr[i] - mr[i])) for i in range(576)],
        "mod6_diff_xy": lambda vc, vr, mc, mr: [((vc[i] - mc[i]) % 6, (vr[i] - mr[i]) % 6) for i in range(576)],
        "mod6_sum_xy": lambda vc, vr, mc, mr: [((vc[i] + mc[i]) % 6, (vr[i] + mr[i]) % 6) for i in range(576)],
        "xor_xy": lambda vc, vr, mc, mr: [(vc[i] ^ mc[i], vr[i] ^ mr[i]) for i in range(576)],
        "swapped_mod6_diff_vc_mr": lambda vc, vr, mc, mr: [((vc[i] - mr[i]) % 6, (vr[i] - mc[i]) % 6) for i in range(576)],
    }
    for item in comb_2d[:5]:
        nm = item["name"]
        if nm in fn_map_2d:
            top_2d_nulls.append(within_mcol_null_2d(nm, fn_map_2d[nm]))
        elif nm.startswith("idx36_"):
            parts = nm.split("_")
            op, maj = parts[1], parts[2] + "_" + parts[3]
            fx, fy = int(parts[4][2:]), int(parts[5][2:])
            def make_fn(op_=op, maj_=maj, fx_=fx, fy_=fy):
                def _fn(vc, vr, mc, mr):
                    def ix(c, r):
                        cc = 5 - c if fx_ else c
                        rr = 5 - r if fy_ else r
                        return rr * 6 + cc if maj_ == "row_major" else cc * 6 + rr
                    if op_ == "diff":
                        return [(ix(vc[i], vr[i]) - ix(mc[i], mr[i])) % 36 for i in range(576)]
                    if op_ == "sum":
                        return [(ix(vc[i], vr[i]) + ix(mc[i], mr[i])) % 36 for i in range(576)]
                    return [ix(vc[i], vr[i]) ^ ix(mc[i], mr[i]) for i in range(576)]
                return _fn
            top_2d_nulls.append(within_mcol_null_2d(nm, make_fn()))

    # Family 2 & 3: Strict 563 3D combiners
    n_s = len(strict)
    mc_s = [COL_I[r["morse"][0]] for r in strict]
    mr_s = [ROW_I[r["morse"][1]] for r in strict]
    mk_s = [CLR_I[r["morse"][2]] for r in strict]
    vc_s = [COL_I[r["visual"][0]] for r in strict]
    vr_s = [ROW_I[r["visual"][1]] for r in strict]
    vk_s = [CLR_I[r["visual"][2]] for r in strict]
    early_s = [i for i, r in enumerate(strict) if r["video"] <= 12]
    late_s = [i for i, r in enumerate(strict) if r["video"] >= 25]

    comp_3d = []
    for name, seq in [
        ("comp_diff_mod", [((vc_s[i] - mc_s[i]) % 6, (vr_s[i] - mr_s[i]) % 6, (vk_s[i] - mk_s[i]) % 7) for i in range(n_s)]),
        ("comp_sum_mod", [((vc_s[i] + mc_s[i]) % 6, (vr_s[i] + mr_s[i]) % 6, (vk_s[i] + mk_s[i]) % 7) for i in range(n_s)]),
        ("comp_xor_0", [(vc_s[i] ^ mc_s[i], vr_s[i] ^ mr_s[i], vk_s[i] ^ mk_s[i]) for i in range(n_s)]),
        ("comp_xor_1", [((vc_s[i] + 1) ^ (mc_s[i] + 1), (vr_s[i] + 1) ^ (mr_s[i] + 1), (vk_s[i] + 1) ^ (mk_s[i] + 1)) for i in range(n_s)]),
        ("Vclr_minus_Mclr_mod7", [(vk_s[i] - mk_s[i]) % 7 for i in range(n_s)]),
        ("Vclr_plus_Mclr_mod7", [(vk_s[i] + mk_s[i]) % 7 for i in range(n_s)]),
        ("Vclr_xor_Mclr_0", [vk_s[i] ^ mk_s[i] for i in range(n_s)]),
        ("Vclr_xor_Mclr_1", [(vk_s[i] + 1) ^ (mk_s[i] + 1) for i in range(n_s)]),
    ]:
        st = eval_stream(seq, early_s, late_s)
        st["name"] = name
        comp_3d.append(st)

    # 252-state mixed-radix combiners (6 axis orders x 4 axis flips x 5 ops = 120, plus FBDCAE col remap)
    radices = {"c": 6, "r": 6, "k": 7}
    comb_252 = []
    # Also test Mcol remapped by peak Vrow order: F->0, B->1, D->2, C->3, A->4, E->5
    peak_remap = {COL_I[c]: idx for idx, c in enumerate("FBDCAE")}
    for mcol_mode in ("canonical", "peak_vrow_FBDCAE"):
        mc_use = mc_s if mcol_mode == "canonical" else [peak_remap[x] for x in mc_s]
        for order in permutations(["c", "r", "k"]):
            r0, r1, r2 = radices[order[0]], radices[order[1]], radices[order[2]]
            for flip_xy in range(4):
                fx, fy = flip_xy & 1, (flip_xy >> 1) & 1
                if mcol_mode == "peak_vrow_FBDCAE" and flip_xy != 0:
                    continue
                def encode_252(c_arr, r_arr, k_arr) -> list[int]:
                    out = []
                    for i in range(n_s):
                        vals = {
                            "c": 5 - c_arr[i] if fx else c_arr[i],
                            "r": 5 - r_arr[i] if fy else r_arr[i],
                            "k": k_arr[i],
                        }
                        out.append((vals[order[0]] * r1 + vals[order[1]]) * r2 + vals[order[2]])
                    return out

                v252 = encode_252(vc_s, vr_s, vk_s)
                m252 = encode_252(mc_use, mr_s, mk_s)
                for op in ("diff252", "sum252", "diff256", "sum256", "xor"):
                    if op == "diff252":
                        seq = [(v252[i] - m252[i]) % 252 for i in range(n_s)]
                    elif op == "sum252":
                        seq = [(v252[i] + m252[i]) % 252 for i in range(n_s)]
                    elif op == "diff256":
                        seq = [(v252[i] - m252[i]) % 256 for i in range(n_s)]
                    elif op == "sum256":
                        seq = [(v252[i] + m252[i]) % 256 for i in range(n_s)]
                    else:
                        seq = [v252[i] ^ m252[i] for i in range(n_s)]
                    st = eval_stream(seq, early_s, late_s)
                    st["name"] = f"{mcol_mode}_{''.join(order)}_fx{fx}_fy{fy}_{op}"
                    st["meta"] = (mcol_mode, order, fx, fy, op)
                    comb_252.append(st)

    comb_252.sort(key=lambda x: (-x["IoC"], x["H"]))

    # Within-Mcol permutation null for top 5 252-state combiners!
    by_mc_s = defaultdict(list)
    for i, mc in enumerate(mc_s):
        by_mc_s[mc].append(i)

    top_252_nulls = []
    for item in comb_252[:5]:
        mcol_mode, order, fx, fy, op = item["meta"]
        mc_use = mc_s if mcol_mode == "canonical" else [peak_remap[x] for x in mc_s]
        r1, r2 = radices[order[1]], radices[order[2]]
        def make_252(vc_a, vr_a, vk_a):
            out = []
            for i in range(n_s):
                v_vals = {"c": 5 - vc_a[i] if fx else vc_a[i], "r": 5 - vr_a[i] if fy else vr_a[i], "k": vk_a[i]}
                m_vals = {"c": 5 - mc_use[i] if fx else mc_use[i], "r": 5 - mr_s[i] if fy else mr_s[i], "k": mk_s[i]}
                vv = (v_vals[order[0]] * r1 + v_vals[order[1]]) * r2 + v_vals[order[2]]
                mv = (m_vals[order[0]] * r1 + m_vals[order[1]]) * r2 + m_vals[order[2]]
                if op == "diff252": out.append((vv - mv) % 252)
                elif op == "sum252": out.append((vv + mv) % 252)
                elif op == "diff256": out.append((vv - mv) % 256)
                elif op == "sum256": out.append((vv + mv) % 256)
                else: out.append(vv ^ mv)
            return out

        obs_ioc, obs_h = item["IoC"], item["H"]
        ni, nh = [], []
        for _ in range(300):
            vcp, vrp, vkp = list(vc_s), list(vr_s), list(vk_s)
            for idxs in by_mc_s.values():
                sub = [(vc_s[i], vr_s[i], vk_s[i]) for i in idxs]
                rng.shuffle(sub)
                for i, (cv, rv, kv) in zip(idxs, sub):
                    vcp[i], vrp[i], vkp[i] = cv, rv, kv
            s = make_252(vcp, vrp, vkp)
            ni.append(ioc(s))
            nh.append(shannon_entropy(s))
        mi, mh = sum(ni) / len(ni), sum(nh) / len(nh)
        sdi = math.sqrt(sum((v - mi) ** 2 for v in ni) / len(ni))
        sdh = math.sqrt(sum((v - mh) ** 2 for v in nh) / len(nh))
        top_252_nulls.append({
            "name": item["name"],
            "obs_IoC": obs_ioc,
            "null_IoC_mean": round(mi, 5),
            "z_IoC": round((obs_ioc - mi) / sdi if sdi else 0.0, 2),
            "obs_H": obs_h,
            "null_H_mean": round(mh, 4),
            "z_H": round((obs_h - mh) / sdh if sdh else 0.0, 2),
            "IoC_early": item["IoC_early"],
            "IoC_late": item["IoC_late"],
        })

    # Clean meta before JSON dump
    for item in comb_252:
        item.pop("meta", None)

    return {
        "top10_2D_combiners": comb_2d[:10],
        "top5_2D_within_Mcol_nulls": top_2d_nulls,
        "component_3D_combiners": comp_3d,
        "top10_252_combiners": comb_252[:10],
        "top5_252_within_Mcol_nulls": top_252_nulls,
    }


def module3_channels_and_audio(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # 3a: Single-channel entropy & IoC by block
    blocks = [("V01_12", 1, 12), ("V13_24", 13, 24), ("V25_48", 25, 48), ("V49_72", 49, 72), ("V73_96", 73, 96)]
    single_channel = {}
    for bname, lo, hi in blocks:
        sub_a = [r for r in records if lo <= r["video"] <= hi]
        sub_s = [r for r in strict if lo <= r["video"] <= hi]
        single_channel[bname] = {
            "Mfull": {"uniq": len({r["morse"] for r in sub_s}), "H": round(shannon_entropy([r["morse"] for r in sub_s]), 4), "IoC": round(ioc([r["morse"] for r in sub_s]), 5)},
            "Vfull": {"uniq": len({r["visual"] for r in sub_a}), "H": round(shannon_entropy([r["visual"] for r in sub_a]), 4), "IoC": round(ioc([r["visual"] for r in sub_a]), 5)},
            "Mxy": {"uniq": len({r["morse"][:2] for r in sub_a}), "H": round(shannon_entropy([r["morse"][:2] for r in sub_a]), 4), "IoC": round(ioc([r["morse"][:2] for r in sub_a]), 5)},
            "Vxy": {"uniq": len({r["visual"][:2] for r in sub_a}), "H": round(shannon_entropy([r["visual"][:2] for r in sub_a]), 4), "IoC": round(ioc([r["visual"][:2] for r in sub_a]), 5)},
        }

    # 3b: 7x7 within-video transition matrices for Vclr and Mclr (exact multiset null)
    def transition_7x7(getter, valid_fn) -> dict:
        obs = Counter()
        exp = defaultdict(float)
        by_v = defaultdict(list)
        for r in records:
            by_v[r["video"]].append(r)
        for v, vr in by_v.items():
            for i in range(5):
                if valid_fn(vr[i]) and valid_fn(vr[i + 1]):
                    obs[(getter(vr[i]), getter(vr[i + 1]))] += 1
            # Exact expected under random permutation of this video's 6 colors (among valid adjacent slots)
            vals = [getter(x) for x in vr if valid_fn(x)]
            if len(vals) == 6:
                c = Counter(vals)
                for a in CLRS:
                    for b in CLRS:
                        if a == b:
                            exp[(a, b)] += 5 * (c[a] * (c[a] - 1)) / 30.0
                        else:
                            exp[(a, b)] += 5 * (c[a] * c[b]) / 30.0
        anomalies = []
        for a in CLRS:
            for b in CLRS:
                o = obs[(a, b)]
                e = exp[(a, b)]
                z = (o - e) / math.sqrt(e) if e > 0 else 0.0
                if abs(z) >= 2.0:
                    anomalies.append({"from": a, "to": b, "obs": o, "exp": round(e, 2), "z": round(z, 2)})
        anomalies.sort(key=lambda x: -abs(x["z"]))
        return {
            "matrix": {a: {b: obs[(a, b)] for b in CLRS} for a in CLRS},
            "top_residuals": anomalies[:12],
        }

    vclr_trans = transition_7x7(lambda r: r["visual"][2], lambda r: True)
    mclr_trans = transition_7x7(lambda r: r["morse"][2], lambda r: r["morse"][2] != "?")

    # 3c: Mrow 4-video profile & multinomial change-point scan
    mrow_4vid = []
    for lo in range(1, 97, 4):
        sub = [r for r in records if lo <= r["video"] <= lo + 3]
        mrow_4vid.append({"start": lo, "end": lo + 3, "counts": [sum(1 for r in sub if r["morse"][1] == k) for k in ROWS]})

    # Multinomial log-likelihood of 2-segment split at video k (k = 2..96) for Mrow
    def log_lik(counts: list[int]) -> float:
        tot = sum(counts)
        if tot == 0:
            return 0.0
        return sum(c * math.log(c / tot) for c in counts if c > 0)

    full_mrow = [sum(1 for r in records if r["morse"][1] == k) for k in ROWS]
    ll_full = log_lik(full_mrow)
    cp_scores = []
    for split_v in range(2, 97):
        c1 = [sum(1 for r in records if r["video"] < split_v and r["morse"][1] == k) for k in ROWS]
        c2 = [sum(1 for r in records if r["video"] >= split_v and r["morse"][1] == k) for k in ROWS]
        delta_ll = (log_lik(c1) + log_lik(c2)) - ll_full
        cp_scores.append((round(delta_ll, 3), split_v))
    cp_scores.sort(reverse=True)

    # 3d: Within-video repeats of Mfull and Vfull
    same_vid_m = []
    same_vid_v = []
    for v in range(1, 97):
        vr = [r for r in records if r["video"] == v]
        ms = [r["morse"] for r in vr]
        vs = [r["visual"] for r in vr]
        if len(set(ms)) < 6:
            same_vid_m.append({"video": v, "morse": ms, "visual": vs})
        if len(set(vs)) < 6:
            same_vid_v.append({"video": v, "morse": ms, "visual": vs})

    # 3e: Audio/timing side-channel correlations
    # Build dom24 reference
    dom24 = {}
    for c in COLS:
        for rw in ROWS:
            xy = c + rw
            cnt = Counter(r["morse"][0] for r in records if r["video"] <= 24 and r["visual"][:2] == xy)
            if not cnt:
                cnt = Counter(r["morse"][0] for r in records if r["visual"][:2] == xy)
            dom24[xy] = cnt.most_common(1)[0][0]

    strict_rep_vids = set()
    m_v_groups = defaultdict(list)
    for r in strict:
        m_v_groups[(r["morse"], r["visual"])].append(r["video"])
    for g in m_v_groups.values():
        if len(g) > 1:
            strict_rep_vids.update(g)

    audio_rows = {}
    with AUDIO_TSV.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            v = int(row["video"])
            audio_rows[v] = {
                "file_index": int(row["file_index"]),
                "unit_ms": float(row["unit_ms"]),
                "fit_rms_ms": float(row["fit_rms_ms"]),
                "audio_dur": float(row["audio_end_s"]) - float(row["audio_start_s"]),
            }

    vid_metrics = []
    for v in range(1, 97):
        vr = [r for r in records if r["video"] == v]
        acc24 = sum(1 for r in vr if dom24[r["visual"][:2]] == r["morse"][0]) / 6.0
        mrow_mean = sum(ROW_I[r["morse"][1]] + 1 for r in vr) / 6.0
        m_img_off = sum(r["morse_start_s"] - r["image_sample_s"] for r in vr) / 6.0
        ar = audio_rows[v]
        vid_metrics.append({
            "video": v,
            "file_index": ar["file_index"],
            "unit_ms": ar["unit_ms"],
            "fit_rms_ms": ar["fit_rms_ms"],
            "audio_dur": ar["audio_dur"],
            "img_morse_offset": m_img_off,
            "acc24": acc24,
            "mrow_mean": mrow_mean,
            "has_repeat": 1.0 if v in strict_rep_vids else 0.0,
        })

    def pearson(xs: list[float], ys: list[float]) -> float:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den if den > 0 else 0.0

    corrs = {}
    a_keys = ["unit_ms", "fit_rms_ms", "audio_dur", "img_morse_offset", "file_index"]
    t_keys = ["video", "acc24", "mrow_mean", "has_repeat"]
    for ak in a_keys:
        corrs[ak] = {}
        for tk in t_keys:
            corrs[ak][tk] = round(pearson([m[ak] for m in vid_metrics], [m[tk] for m in vid_metrics]), 4)

    # Also compute per-recording-file (file_index 1..6) means of unit_ms, audio_dur, acc24
    by_file = defaultdict(list)
    for m in vid_metrics:
        by_file[m["file_index"]].append(m)
    file_summary = {}
    for fi, lst in sorted(by_file.items()):
        file_summary[str(fi)] = {
            "videos": f"{lst[0]['video']}-{lst[-1]['video']}",
            "mean_unit_ms": round(sum(x["unit_ms"] for x in lst) / len(lst), 3),
            "mean_audio_dur": round(sum(x["audio_dur"] for x in lst) / len(lst), 3),
            "mean_acc24": round(sum(x["acc24"] for x in lst) / len(lst), 3),
        }

    return {
        "single_channel_by_block": single_channel,
        "Vclr_7x7_within_video_transitions": vclr_trans,
        "Mclr_7x7_within_video_transitions": mclr_trans,
        "Mrow_4vid_counts": mrow_4vid,
        "Mrow_changepoint_top5_splits": [{"split_at_video": v, "delta_ll": dl} for dl, v in cp_scores[:5]],
        "within_video_Mfull_repeats": same_vid_m,
        "within_video_Vfull_repeats": same_vid_v,
        "audio_timing_correlations": corrs,
        "audio_by_recording_file": file_summary,
    }


def module4_homophonic_keff(strict: list[dict], rng: random.Random) -> dict:
    def analyze_regime(label: str, sub: list[dict]) -> dict:
        by_m = defaultdict(list)
        for r in sub:
            by_m[r["morse"]].append(r["visual"])
        counts = [len(vs) for vs in by_m.values()]
        uniqs = [len(set(vs)) for vs in by_m.values()]
        # Observed collision rate among repeated M
        tot_pairs = sum(n * (n - 1) // 2 for n in counts)
        same_v = sum(sum(c * (c - 1) // 2 for c in Counter(vs).values()) for vs in by_m.values())
        obs_rate = same_v / tot_pairs if tot_pairs else 0.0
        max_deg = max(uniqs)
        mean_uniq_ge2 = sum(u for n, u in zip(counts, uniqs) if n >= 2) / sum(1 for n in counts if n >= 2)

        # Simulate under candidate hidden-state distributions preserving exact M counts!
        mult_counts = [n for n in counts if n >= 2]
        candidates = {
            "English_26": ENG_FREQS,
            **{f"Uniform_K{k}": [1.0 / k] * k for k in (4, 8, 12, 16, 20, 26, 36)},
        }
        sims = {}
        for cname, probs in candidates.items():
            # Cumulative distribution
            cdf = []
            acc = 0.0
            for p in probs:
                acc += p
                cdf.append(acc)
            cdf[-1] = 1.0
            rates, maxds, munqs = [], [], []
            for _ in range(400):
                sv_sim = 0
                mx_sim = 1
                uq_sum = 0
                for n in mult_counts:
                    draws = []
                    for _ in range(n):
                        u = rng.random()
                        # binary / linear scan
                        idx = 0
                        while cdf[idx] < u:
                            idx += 1
                        draws.append(idx)
                    c = Counter(draws)
                    sv_sim += sum(v * (v - 1) // 2 for v in c.values())
                    if len(c) > mx_sim:
                        mx_sim = len(c)
                    uq_sum += len(c)
                rates.append(sv_sim / tot_pairs)
                maxds.append(mx_sim)
                munqs.append(uq_sum / len(mult_counts))
            mr = sum(rates) / len(rates)
            sdr = math.sqrt(sum((x - mr) ** 2 for x in rates) / len(rates))
            sims[cname] = {
                "sim_sameV_rate": round(mr, 4),
                "z_obs_vs_sim": round((obs_rate - mr) / sdr if sdr else 0.0, 2),
                "sim_max_deg": round(sum(maxds) / len(maxds), 2),
                "sim_mean_uniq_ge2": round(sum(munqs) / len(munqs), 3),
            }

        return {
            "label": label,
            "n_events": len(sub),
            "distinct_M": len(by_m),
            "tot_sameM_pairs": tot_pairs,
            "obs_sameV": same_v,
            "obs_sameV_rate": round(obs_rate, 4),
            "obs_max_distinct_V_per_M": max_deg,
            "obs_mean_distinct_V_for_M_ge2": round(mean_uniq_ge2, 3),
            "simulations": sims,
        }

    # Also test 2-way bijectivity of V = F(M, P) via Union-Find:
    # Two events share P if (M_i==M_j and V_i==V_j); they CANNOT share P if (M_i==M_j and V_i!=V_j) or (V_i==V_j and M_i!=M_j).
    parent = list(range(len(strict)))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_mv = defaultdict(list)
    for i, r in enumerate(strict):
        by_mv[(r["morse"], r["visual"])].append(i)
    for idxs in by_mv.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    # Check if any merged P-class hits two different V for same M (impossible by construction)
    # or two different M for same V (impossible by construction);
    # actually check transitive conflicts on (V_i==V_j and M_i!=M_j) if F were also injective in M:
    conflicts_v = 0
    for i in range(len(strict)):
        for j in range(i + 1, len(strict)):
            if find(i) == find(j) and strict[i]["visual"] == strict[j]["visual"] and strict[i]["morse"] != strict[j]["morse"]:
                conflicts_v += 1

    return {
        "V01_24": analyze_regime("V01_24", [r for r in strict if r["video"] <= 24]),
        "V25_96": analyze_regime("V25_96", [r for r in strict if r["video"] >= 25]),
        "ALL_563": analyze_regime("ALL_563", strict),
        "p_equivalence_classes": len({find(i) for i in range(len(strict))}),
        "bijective_conflicts": conflicts_v,
    }


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]

    res = {
        "seed": SEED,
        "module1_conditional_vclr": module1_conditional_vclr(records, strict, rng),
        "module2_combiners": module2_combiners(records, strict, rng),
        "module3_channels_and_audio": module3_channels_and_audio(records, strict, rng),
        "module4_homophonic_keff": module4_homophonic_keff(strict, rng),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    m1 = res["module1_conditional_vclr"]
    m2 = res["module2_combiners"]
    m3 = res["module3_channels_and_audio"]
    m4 = res["module4_homophonic_keff"]

    lines = [
        "",
        "======================================================================",
        "PHASE 3: KOMBINATOREN, DEDUPLIZIERUNG, AUDIO-TIMING & K_EFF-DIAGNOSE",
        "======================================================================",
        "",
        "--- MODUL 1: DEDUPLIZIERTES (Vxy, Vclr) -> Mcol / Mrow ---",
    ]
    for name, d in m1["tests"].items():
        lines.append(f"  {name:14s}: to_Mcol z={d['to_Mcol']['z']:+6.2f} (p={d['to_Mcol']['p_ge']:.5f}) | to_Mrow z={d['to_Mrow']['z']:+6.2f}")

    lines += ["", "--- MODUL 2: ENTROPIE-/IoC-KOMBINATOREN (gegen Null innerhalb Mcol!) ---"]
    for item in m2["top5_2D_within_Mcol_nulls"]:
        lines.append(f"  [2D]  {item['name']:36s}: IoC={item['obs_IoC']:.5f} (null={item['null_IoC_mean']:.5f}, z={item['z_IoC']:+5.2f}) | H={item['obs_H']:.4f} (z={item['z_H']:+5.2f})")
    for item in m2["top5_252_within_Mcol_nulls"]:
        lines.append(f"  [252] {item['name']:36s}: IoC={item['obs_IoC']:.5f} (null={item['null_IoC_mean']:.5f}, z={item['z_IoC']:+5.2f}) | early={item['IoC_early']:.5f} late={item['IoC_late']:.5f}")

    lines += ["", "--- MODUL 3: EINZELKANAL, Mrow-CHANGEPOINT & AUDIO/TIMING ---"]
    lines.append(f"  Mrow Changepoint Top 3 Splits: {m3['Mrow_changepoint_top5_splits'][:3]}")
    lines.append(f"  Within-video Mfull repeats: {[x['video'] for x in m3['within_video_Mfull_repeats']]} | Vfull repeats: {[x['video'] for x in m3['within_video_Vfull_repeats']]}")
    lines.append(f"  Vclr 7x7 Top Residuen: {m3['Vclr_7x7_within_video_transitions']['top_residuals'][:6]}")
    lines.append(f"  Mclr 7x7 Top Residuen: {m3['Mclr_7x7_within_video_transitions']['top_residuals'][:6]}")
    lines.append(f"  Audio-Timing Korrelationen: {m3['audio_timing_correlations']}")
    lines.append(f"  Audio nach Aufnahmedatei: {m3['audio_by_recording_file']}")

    lines += ["", "--- MODUL 4: HOMOPHONES / HIDDEN-STATE K_EFF (V = F(M, P)) ---"]
    for reg in ("V01_24", "V25_96", "ALL_563"):
        d = m4[reg]
        lines.append(
            f"  {reg:7s}: sameV={d['obs_sameV']}/{d['tot_sameM_pairs']} ({d['obs_sameV_rate']:.4f}), "
            f"max_deg={d['obs_max_distinct_V_per_M']}, mean_uniq(n>=2)={d['obs_mean_distinct_V_for_M_ge2']:.3f}"
        )
        for cname in ("English_26", "Uniform_K8", "Uniform_K16", "Uniform_K20", "Uniform_K26", "Uniform_K36"):
            s = d["simulations"][cname]
            lines.append(f"    vs {cname:11s}: sim_rate={s['sim_sameV_rate']:.4f} (z={s['z_obs_vs_sim']:+6.2f}), sim_max_deg={s['sim_max_deg']}")

    prev = OUT_REPORT.read_text(encoding="utf-8")
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Phase 3 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

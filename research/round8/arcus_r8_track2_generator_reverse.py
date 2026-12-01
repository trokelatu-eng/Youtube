"""Round 8 Track 2: 2x2 Hill/Affine mod 6, Digraph Playfair-like relations,
and Stateful Autokey / Lag-k (k=1..12) + Cumulative Running-Sum State tests.

Reads research/recording_all_validation.json without modifying any validated files.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261209
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r8_track2_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_8_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}
CLR_I = {k: i for i, k in enumerate(CLRS)}


def mutual_info(xs: list, ys: list) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    cx, cy = Counter(xs), Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((v / n) * math.log2((v * n) / (cx[x] * cy[y])) for (x, y), v in cxy.items())


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]
    n = len(records)

    mc = [COL_I[r["morse"][0]] for r in records]
    mr = [ROW_I[r["morse"][1]] for r in records]
    vc = [COL_I[r["visual"][0]] for r in records]
    vr = [ROW_I[r["visual"][1]] for r in records]

    # 1. Exhaustive 2x2 Hill / Affine mod 6: (vc, vr) = A*(mc, mr) + b mod 6
    # Test both global best b and per-video best b(v), plus transposed V / axis flips
    best_global_hill = {"hits": -1}
    best_pervid_hill = {"hits": -1}
    for flip_v in (0, 1):  # 0=(vc,vr), 1=(vr,vc)
        v0 = vr if flip_v else vc
        v1 = vc if flip_v else vr
        for a in range(6):
            for b in range(6):
                for c in range(6):
                    for d in range(6):
                        # Precompute residual pairs (v0 - (a*mc+b*mr))%6, (v1 - (c*mc+d*mr))%6
                        res = [((v0[i] - (a * mc[i] + b * mr[i])) % 6, (v1[i] - (c * mc[i] + d * mr[i])) % 6) for i in range(n)]
                        g_max = Counter(res).most_common(1)[0][1]
                        if g_max > best_global_hill["hits"]:
                            best_global_hill = {"hits": g_max, "out_of": n, "A": [[a, b], [c, d]], "flip_v": flip_v}
                        pv_sum = 0
                        for v in range(96):
                            pv_sum += Counter(res[v * 6:(v + 1) * 6]).most_common(1)[0][1]
                        if pv_sum > best_pervid_hill["hits"]:
                            best_pervid_hill = {"hits": pv_sum, "out_of": n, "A": [[a, b], [c, d]], "flip_v": flip_v}

    # Null control for best global and per-video Hill (shuffle Vxy globally 200 times)
    null_g, null_pv = [], []
    vx_pairs = list(zip(vc, vr))
    # Just test fixed A_best on shuffled Vxy vs full random-A overfitting on 30 shuffles (full 1296x2x96 takes ~0.15s per trial -> 30 trials ~4s)
    for _ in range(30):
        sh = list(vx_pairs)
        rng.shuffle(sh)
        svc = [p[0] for p in sh]
        svr = [p[1] for p in sh]
        bg = bp = 0
        for a in range(6):
            for b in range(6):
                for c in range(6):
                    for d in range(6):
                        res = [((svc[i] - (a * mc[i] + b * mr[i])) % 6, (svr[i] - (c * mc[i] + d * mr[i])) % 6) for i in range(n)]
                        gm = Counter(res).most_common(1)[0][1]
                        if gm > bg:
                            bg = gm
                        pvs = sum(Counter(res[v * 6:(v + 1) * 6]).most_common(1)[0][1] for v in range(96))
                        if pvs > bp:
                            bp = pvs
        null_g.append(bg)
        null_pv.append(bp)
    mg, mpv = sum(null_g) / len(null_g), sum(null_pv) / len(null_pv)
    sdg = math.sqrt(sum((x - mg) ** 2 for x in null_g) / len(null_g))
    sdpv = math.sqrt(sum((x - mpv) ** 2 for x in null_pv) / len(null_pv))

    # 1b. Digraph Playfair-like relations on pairs (2k, 2k+1) within each video (288 pairs)
    digraph_stats = Counter()
    for v in range(96):
        vr_recs = records[v * 6:(v + 1) * 6]
        for k in range(3):
            a, b = vr_recs[2 * k], vr_recs[2 * k + 1]
            digraph_stats["n"] += 1
            if (a["morse"][0] == b["morse"][0]) and (a["visual"][0] == b["visual"][0]):
                digraph_stats["both_same_col"] += 1
            if (a["morse"][1] == b["morse"][1]) and (a["visual"][1] == b["visual"][1]):
                digraph_stats["both_same_row"] += 1
            if a["morse"][0] == b["visual"][0] and a["morse"][1] == b["visual"][1]:
                digraph_stats["first_exact_xy"] += 1
            if (a["morse"][0] == b["visual"][1] or True) and (a["morse"][0] == a["visual"][0]):
                digraph_stats["a_same_col"] += 1
            # Playfair rectangle rule: if M1,M2 in diff rows/cols, do V1,V2 share M1.row/M2.col or M2.row/M1.col?
            if a["visual"][0] == b["morse"][0] and b["visual"][0] == a["morse"][0]:
                digraph_stats["swapped_cols"] += 1
            if a["visual"][1] == b["morse"][1] and b["visual"][1] == a["morse"][1]:
                digraph_stats["swapped_rows"] += 1

    # 2. Stateful Autokey / Lag-k (k = 1..12) conditional tests
    # 2a: For same-M pairs (i, j) in all 563 strict (and in V25-96), check P(V[i]==V[j] | feature[i-k]==feature[j-k])
    strict_idx_map = {(r["video"], r["position"]): (r["video"] - 1) * 6 + (r["position"] - 1) for r in strict}
    strict_gidx = [((r["video"] - 1) * 6 + (r["position"] - 1), r) for r in strict]
    # Build lookup by global 0..575 index
    rec_by_g = {i: r for i, r in enumerate(records)}

    lag_same_m_checks = {}
    for subset_name, min_v in [("ALL_strict", 1), ("V25_96_strict", 25)]:
        sub = [(gi, r) for gi, r in strict_gidx if r["video"] >= min_v]
        # Group by M
        by_m = defaultdict(list)
        for gi, r in sub:
            by_m[r["morse"]].append((gi, r))
        pairs = [(a, b) for lst in by_m.values() for a, b in [(lst[i], lst[j]) for i in range(len(lst)) for j in range(i + 1, len(lst))]]
        lag_rows = {}
        for k in range(1, 13):
            feats = {
                "V_prev": lambda g: rec_by_g[g]["visual"],
                "Vxy_prev": lambda g: rec_by_g[g]["visual"][:2],
                "Vclr_prev": lambda g: rec_by_g[g]["visual"][2],
                "M_prev": lambda g: rec_by_g[g]["morse"],
                "Mcol_prev": lambda g: rec_by_g[g]["morse"][0],
                "Mclr_prev": lambda g: rec_by_g[g]["morse"][2],
            }
            res_k = {}
            for fn_name, fn in feats.items():
                match_same = match_tot = nomatch_same = nomatch_tot = 0
                for (g1, r1), (g2, r2) in pairs:
                    if g1 - k < 0 or g2 - k < 0:
                        continue
                    same_v = 1 if r1["visual"] == r2["visual"] else 0
                    if fn(g1 - k) == fn(g2 - k):
                        match_tot += 1
                        match_same += same_v
                    else:
                        nomatch_tot += 1
                        nomatch_same += same_v
                r_m = match_same / match_tot if match_tot else 0.0
                r_nm = nomatch_same / nomatch_tot if nomatch_tot else 0.0
                res_k[fn_name] = {"same_prev": f"{match_same}/{match_tot} ({r_m:.3f})", "diff_prev": f"{nomatch_same}/{nomatch_tot} ({r_nm:.3f})", "diff": round(r_m - r_nm, 4)}
            lag_rows[str(k)] = res_k
        lag_same_m_checks[subset_name] = lag_rows

    # 2b: MI((Mcol[i], state[i-k]); Vxy[i]) - MI(Mcol[i]; Vxy[i]) vs within-Mcol[i] null (300 perms)
    mcol_all = [r["morse"][0] for r in records]
    vxy_all = [r["visual"][:2] for r in records]
    lag_mi_gains = []
    for k in (1, 2, 3, 6, 12):
        sub_idx = list(range(k, n))
        mc_sub = [mcol_all[i] for i in sub_idx]
        vy_sub = [vxy_all[i] for i in sub_idx]
        base_mi = mutual_info(mc_sub, vy_sub)
        by_mc = defaultdict(list)
        for pos_i, mval in enumerate(mc_sub):
            by_mc[mval].append(pos_i)
        for sname, sgetter in [
            ("Mcol_prev", lambda i: records[i]["morse"][0]),
            ("Mrow_prev", lambda i: records[i]["morse"][1]),
            ("Mclr_prev", lambda i: records[i]["morse"][2]),
            ("Vcol_prev", lambda i: records[i]["visual"][0]),
            ("Vrow_prev", lambda i: records[i]["visual"][1]),
            ("Vclr_prev", lambda i: records[i]["visual"][2]),
        ]:
            st_sub = [sgetter(i - k) for i in sub_idx]
            obs_gain = mutual_info(list(zip(mc_sub, st_sub)), vy_sub) - base_mi
            nulls = []
            st_p = list(st_sub)
            for _ in range(200):
                for idxs in by_mc.values():
                    vals = [st_sub[j] for j in idxs]
                    rng.shuffle(vals)
                    for j, val in zip(idxs, vals):
                        st_p[j] = val
                nulls.append(mutual_info(list(zip(mc_sub, st_p)), vy_sub) - base_mi)
            mn = sum(nulls) / len(nulls)
            sd = math.sqrt(sum((x - mn) ** 2 for x in nulls) / len(nulls))
            lag_mi_gains.append({
                "lag": k,
                "state": sname,
                "obs_gain": round(obs_gain, 5),
                "null_mean": round(mn, 5),
                "z": round((obs_gain - mn) / sd if sd else 0.0, 2),
            })

    # 2c: Cumulative running-sum state predictors (per-video reset and global)
    cum_results = []
    by_mc_all = defaultdict(list)
    for i, mval in enumerate(mcol_all):
        by_mc_all[mval].append(i)
    base_mi_all = mutual_info(mcol_all, vxy_all)

    for reset_vid in (True, False):
        sc = sr = sk = svc = svr = 0
        s_states = {"cum_Mcol": [], "cum_Mrow": [], "cum_Mclr": [], "cum_Vcol": [], "cum_Vrow": []}
        for i, r in enumerate(records):
            if reset_vid and r["position"] == 1:
                sc = sr = sk = svc = svr = 0
            s_states["cum_Mcol"].append(sc)
            s_states["cum_Mrow"].append(sr)
            s_states["cum_Mclr"].append(sk)
            s_states["cum_Vcol"].append(svc)
            s_states["cum_Vrow"].append(svr)
            sc = (sc + COL_I[r["morse"][0]]) % 6
            sr = (sr + ROW_I[r["morse"][1]]) % 6
            sk = (sk + (CLR_I[r["morse"][2]] if r["morse"][2] != "?" else 0)) % 7
            svc = (svc + COL_I[r["visual"][0]]) % 6
            svr = (svr + ROW_I[r["visual"][1]]) % 6
        for sname, st_seq in s_states.items():
            obs_gain = mutual_info(list(zip(mcol_all, st_seq)), vxy_all) - base_mi_all
            nulls = []
            st_p = list(st_seq)
            for _ in range(200):
                for idxs in by_mc_all.values():
                    vals = [st_seq[j] for j in idxs]
                    rng.shuffle(vals)
                    for j, val in zip(idxs, vals):
                        st_p[j] = val
                nulls.append(mutual_info(list(zip(mcol_all, st_p)), vxy_all) - base_mi_all)
            mn = sum(nulls) / len(nulls)
            sd = math.sqrt(sum((x - mn) ** 2 for x in nulls) / len(nulls))
            cum_results.append({
                "reset_per_video": reset_vid,
                "state": sname,
                "obs_gain": round(obs_gain, 5),
                "null_mean": round(mn, 5),
                "z": round((obs_gain - mn) / sd if sd else 0.0, 2),
            })

    res = {
        "seed": SEED,
        "hill_mod6": {
            "best_global": best_global_hill,
            "null_global_mean": round(mg, 2),
            "null_global_z": round((best_global_hill["hits"] - mg) / sdg if sdg else 0.0, 2),
            "best_per_video": best_pervid_hill,
            "null_per_video_mean": round(mpv, 2),
            "null_per_video_z": round((best_pervid_hill["hits"] - mpv) / sdpv if sdpv else 0.0, 2),
        },
        "digraph_playfair_stats": dict(digraph_stats),
        "lag_k_same_M_checks": lag_same_m_checks,
        "lag_k_mi_gains_sorted": sorted(lag_mi_gains, key=lambda x: -abs(x["z"])),
        "cumulative_sum_states": sorted(cum_results, key=lambda x: -abs(x["z"])),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    lines = [
        "",
        "======================================================================",
        "TRACK 2: 2x2 HILL mod 6, DIGRAPH & ZUSTANDS-AUTOKEY (LAG 1..12)",
        "======================================================================",
        f"1. Hill mod 6 (global): {best_global_hill} vs Null={mg:.2f} (z={res['hill_mod6']['null_global_z']:+.2f})",
        f"   Hill mod 6 (pro Video): {best_pervid_hill} vs Null={mpv:.2f} (z={res['hill_mod6']['null_per_video_z']:+.2f})",
        f"   Digraph stats (288 Paare): {dict(digraph_stats)}",
        f"2. Lag-k MI-Gewinne Top 8: {res['lag_k_mi_gains_sorted'][:8]}",
        f"3. Kumulative Summen-Zustände Top 6: {res['cumulative_sum_states'][:6]}",
    ]
    prev = OUT_REPORT.read_text(encoding="utf-8") if OUT_REPORT.exists() else ""
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Track 2 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

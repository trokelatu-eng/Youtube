#!/usr/bin/env python3
"""
Round 19 Track 3: Color-Keyed Coordinate Shifts, 2D Vector-Field (M-V) Invariants
vs G_R15 Null, Per-Video Vector Sums, and 3D Color Difference Uniformity.
Deterministic seed 20261257; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261257
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round19/arcus_r19_track3_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_records():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = []
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = CLR_IDX[r["visual"][2]]
        mc_char = r["morse"][2]
        st_mc = r["morse_character_statuses"][2]
        mclr = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        recs.append({
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "vclr": vclr,
            "mx": mx, "my": my if strict_xy else None,
            "mxy": (mx * 6 + my) if strict_xy else None,
            "mclr": mclr,
            "strict_xy": strict_xy, "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
            "vis": r["visual"], "mrs": r["morse"],
        })
    return recs


def calc_mi(xs, ys, Kx, Ky):
    n = len(xs)
    cx = [0] * Kx; cy = [0] * Ky
    cxy = [[0] * Ky for _ in range(Kx)]
    for x, y in zip(xs, ys):
        cx[x] += 1; cy[y] += 1; cxy[x][y] += 1
    mi = 0.0
    for x in range(Kx):
        if cx[x] == 0: continue
        for y in range(Ky):
            if cxy[x][y] > 0:
                mi += (cxy[x][y] / n) * math.log2((cxy[x][y] * n) / (cx[x] * cy[y]))
    return mi


def color_shift_scan(items, label, rng, n_perm=500):
    shifts = [
        ("dcol_sub", [(r["mx"] - r["vx"]) % 6 for r in items], 6),
        ("dcol_add", [(r["mx"] + r["vx"]) % 6 for r in items], 6),
        ("drow_sub", [(r["my"] - r["vy"]) % 6 for r in items], 6),
        ("drow_add", [(r["my"] + r["vy"]) % 6 for r in items], 6),
    ]
    colors = [
        ("Vclr", [r["vclr"] for r in items], 7),
        ("Mclr", [r["mclr"] for r in items], 7),
        ("Mclr_sub_Vclr", [(r["mclr"] - r["vclr"]) % 7 for r in items], 7),
        ("Vclr_xor_Mclr", [((r["vclr"] + 1) ^ (r["mclr"] + 1)) for r in items], 8),
    ]
    rows = []
    all_null_zs = [[] for _ in range(n_perm)]
    obs_pairs = []
    for snm, s_arr, Ks in shifts:
        for cnm, c_arr, Kc in colors:
            obs = calc_mi(s_arr, c_arr, Ks, Kc)
            pc = list(c_arr)
            nulls = []
            for _ in range(n_perm):
                rng.shuffle(pc)
                nulls.append(calc_mi(s_arr, pc, Ks, Kc))
            mu = sum(nulls) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
            z = (obs - mu) / sd if sd > 1e-12 else 0.0
            p = (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)
            for pi in range(n_perm):
                zv = (nulls[pi] - mu) / sd if sd > 1e-12 else 0.0
                all_null_zs[pi].append(zv)
            rows.append({"shift": snm, "color": cnm, "n": len(items), "mi": obs, "z": z, "p": p})
    max_zs = [max(zs) for zs in all_null_zs]
    for r in rows:
        r["p_max16"] = (1 + sum(1 for mz in max_zs if mz >= r["z"])) / (n_perm + 1)
    rows.sort(key=lambda r: -r["z"])
    return {"label": label, "n": len(items), "top5": rows[:5], "min_p_max16": min(r["p_max16"] for r in rows)}


def vector_field_audit(recs, rng, n_sim=500):
    """Test 2D displacement vectors v=(mx-vx, my-vy) against 500 draws from G_R15."""
    # Fit empirical tables for G_R15
    vxy_cnt = Counter(r["vxy"] for r in recs)
    p_vxy = [vxy_cnt[k] / len(recs) for k in range(36)]
    mc_given_vxy = []
    for k in range(36):
        sub = [r["mx"] for r in recs if r["vxy"] == k]
        c = Counter(sub)
        mc_given_vxy.append([c[m] / len(sub) for m in range(6)])
    mr_e = Counter(r["my"] for r in recs if r["v"] <= 36 and r["strict_xy"])
    mr_l = Counter(r["my"] for r in recs if r["v"] >= 37 and r["strict_xy"])
    p_mr_e = [mr_e[k] / sum(mr_e.values()) for k in range(6)]
    p_mr_l = [mr_l[k] / sum(mr_l.values()) for k in range(6)]

    def sample(probs):
        u = rng.random(); s = 0.0
        for i, p in enumerate(probs):
            s += p
            if u <= s: return i
        return len(probs) - 1

    # Complete strict XY videos (all except V95)
    complete_vs = [v for v in range(1, 97) if v != 95]
    by_v = {v: [r for r in recs if r["v"] == v] for v in complete_vs}

    def calc_metrics(vmap, vs_list):
        dxs = []; dys = []; manhs = []; eucs = []; dots = []
        vsum_x = []; vsum_y = []; mod6_x = [0] * 6; mod6_y = [0] * 6
        for v in vs_list:
            sx = sy = 0
            vlist = vmap[v]
            prev = None
            for r in vlist:
                dx = r["mx"] - r["vx"]
                dy = r["my"] - r["vy"]
                dxs.append(dx); dys.append(dy)
                manhs.append(abs(dx) + abs(dy))
                eucs.append(math.sqrt(dx * dx + dy * dy))
                sx += dx; sy += dy
                if prev is not None:
                    dots.append(prev[0] * dx + prev[1] * dy)
                prev = (dx, dy)
            vsum_x.append(sx); vsum_y.append(sy)
            mod6_x[sx % 6] += 1; mod6_y[sy % 6] += 1
        nv = len(vs_list)
        mx_sum = sum(vsum_x) / nv; my_sum = sum(vsum_y) / nv
        var_vx = sum((x - mx_sum) ** 2 for x in vsum_x) / nv
        var_vy = sum((y - my_sum) ** 2 for y in vsum_y) / nv
        chi_m6x = sum((c - nv / 6.0) ** 2 / (nv / 6.0) for c in mod6_x)
        chi_m6y = sum((c - nv / 6.0) ** 2 / (nv / 6.0) for c in mod6_y)
        return {
            "mean_dx": sum(dxs) / len(dxs), "mean_dy": sum(dys) / len(dys),
            "mean_manh": sum(manhs) / len(manhs), "mean_euc": sum(eucs) / len(eucs),
            "mean_consec_dot": sum(dots) / len(dots),
            "var_vid_sum_dx": var_vx, "var_vid_sum_dy": var_vy,
            "chi2_mod6_sum_dx": chi_m6x, "chi2_mod6_sum_dy": chi_m6y,
        }

    obs_all = calc_metrics(by_v, complete_vs)
    late_vs = [v for v in complete_vs if v >= 37]
    obs_late = calc_metrics(by_v, late_vs)

    null_all = {k: [] for k in obs_all}
    null_late = {k: [] for k in obs_late}
    for _ in range(n_sim):
        sim = {}
        for v in complete_vs:
            seen_vxy = [0] * 36
            p_mr = p_mr_e if v <= 36 else p_mr_l
            lst = []
            for p_idx in range(6):
                wv = [p_vxy[k] * (0.55 if seen_vxy[k] else 1.0) for k in range(36)]
                sv = sum(wv)
                vxy = sample([x / sv for x in wv])
                seen_vxy[vxy] = 1
                mx = sample(mc_given_vxy[vxy])
                my = sample(p_mr)
                lst.append({"vx": vxy // 6, "vy": vxy % 6, "mx": mx, "my": my})
            sim[v] = lst
        ma = calc_metrics(sim, complete_vs)
        ml = calc_metrics(sim, late_vs)
        for k, val in ma.items(): null_all[k].append(val)
        for k, val in ml.items(): null_late[k].append(val)

    def summarize(obs, n_dict):
        res = {}
        for k, o in obs.items():
            arr = n_dict[k]
            mu = sum(arr) / n_sim
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_sim)
            res[k] = {
                "obs": o, "null_mean": mu,
                "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p_two": (1 + sum(1 for x in arr if abs(x - mu) >= abs(o - mu))) / (n_sim + 1),
            }
        return res

    return {"V01-96_noV95": summarize(obs_all, null_all), "V37-96_noV95": summarize(obs_late, null_late)}


def color_diff_audit(items, label, rng, n_perm=500):
    sub = [r for r in items if r["mclr"] is not None]
    n = len(sub)
    diffs_sub = [(r["mclr"] - r["vclr"]) % 7 for r in sub]
    diffs_add = [(r["mclr"] + r["vclr"]) % 7 for r in sub]
    diffs_xor = [((r["vclr"] + 1) ^ (r["mclr"] + 1)) for r in sub]
    same_clr = sum(1 for r in sub if r["vclr"] == r["mclr"])

    def chi2_7(arr):
        c = [0] * 7
        for x in arr: c[x] += 1
        exp = len(arr) / 7.0
        return sum((k - exp) ** 2 / exp for k in c), c

    c_sub, hist_sub = chi2_7(diffs_sub)
    c_add, hist_add = chi2_7(diffs_add)
    c_xor = sum((Counter(diffs_xor)[k] - n / 8.0) ** 2 / (n / 8.0) for k in range(8))

    vcs = [r["vclr"] for r in sub]
    mcs = [r["mclr"] for r in sub]
    pmc = list(mcs)
    null_sub, null_add, null_same = [], [], []
    for _ in range(n_perm):
        rng.shuffle(pmc)
        null_sub.append(chi2_7([(m - v) % 7 for v, m in zip(vcs, pmc)])[0])
        null_add.append(chi2_7([(m + v) % 7 for v, m in zip(vcs, pmc)])[0])
        null_same.append(sum(1 for v, m in zip(vcs, pmc) if v == m))

    def s(o, arr):
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        return {"obs": o, "null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1)}

    return {
        "label": label, "n": n,
        "hist_mclr_sub_vclr_mod7": hist_sub,
        "chi2_sub_vs_perm": s(c_sub, null_sub),
        "chi2_add_vs_perm": s(c_add, null_add),
        "same_clr_obs_vs_perm": s(same_clr, null_same),
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    strict_563 = [r for r in recs if r["strict_all"]]
    strict_early = [r for r in strict_563 if r["v"] <= 36]
    strict_late = [r for r in strict_563 if r["v"] >= 37]
    seen = set()
    v25_dedup = []
    for r in strict_563:
        if r["v"] >= 25:
            k = (r["vis"], r["mrs"])
            if k not in seen:
                seen.add(k)
                v25_dedup.append(r)

    cshifts = {
        "V01-96_563": color_shift_scan(strict_563, "V01-96_563", rng, 500),
        "V01-36_215": color_shift_scan(strict_early, "V01-36_215", rng, 500),
        "V37-96_348": color_shift_scan(strict_late, "V37-96_348", rng, 500),
        "V25-96_dedup396": color_shift_scan(v25_dedup, "V25-96_dedup396", rng, 500),
    }

    vf = vector_field_audit(recs, rng, 500)
    cdiff = {
        "V01-96_563": color_diff_audit(strict_563, "V01-96_563", rng, 500),
        "V37-96_348": color_diff_audit(strict_late, "V37-96_348", rng, 500),
    }

    elapsed = time.time() - t0
    out = {"meta": {"seed": SEED, "elapsed_s": elapsed}, "color_shift_scans": cshifts, "vector_field": vf, "color_diffs": cdiff}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 3 done in {elapsed:.2f}s")
    for k, d in cshifts.items():
        t = d["top5"][0]
        print(f"  ColorShift {k}: best={t['shift']}~{t['color']} z={t['z']:+.2f} p={t['p']:.3f} p_max16={d['min_p_max16']:.3f}")
    for k, d in vf.items():
        print(f"  VectorField {k}:")
        for m, v in d.items():
            print(f"    {m:18s}: obs={v['obs']:+.3f} vs {v['null_mean']:+.3f} z={v['z']:+.2f} p={v['p_two']:.3f}")
    for k, d in cdiff.items():
        print(f"  ColorDiff {k}: sub_chi2 z={d['chi2_sub_vs_perm']['z']:+.2f}(p={d['chi2_sub_vs_perm']['p']:.3f}) | same={d['same_clr_obs_vs_perm']['obs']} vs {d['same_clr_obs_vs_perm']['null_mean']:.1f}")


if __name__ == "__main__":
    main()

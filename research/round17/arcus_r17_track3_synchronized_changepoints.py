#!/usr/bin/env python3
"""
Round 17 Track 3: Synchronized 10-Observable Changepoint Atlas (V01..V96 & within V37-96)
and Anatomy of the V77 Vxy -> Mcol Break (Selection vs True Purity Drop).
Deterministic seed 20261249; strictly read-only on validation & audio summary data.
"""
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261249
VAL_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
TSV_PATH = "/root/Projekte/Youtube/research/recording_all_audio_video_summary.tsv"
OUT_PATH = "/root/Projekte/Youtube/research/round17/arcus_r17_track3_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}
OYGBIV_MAP = [-1, 2, 1, 4, 3, 6, 5]


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_data():
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    by_v = {v: [None] * 6 for v in range(1, 97)}
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = CLR_IDX[r["visual"][2]]
        mc_char = r["morse"][2]
        st_mc = r["morse_character_statuses"][2]
        mclr = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "vclr": vclr,
            "mx": mx, "my": my if strict_xy else None,
            "mclr": mclr,
            "strict_xy": strict_xy, "strict_mclr": (mclr is not None),
        }
    unit_ms = {}
    with open(TSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            unit_ms[int(row["video"])] = float(row["unit_ms"])
    return by_v, unit_ms


def cat_2dll(c_left, c_right):
    K = len(c_left)
    n1 = sum(c_left)
    n2 = sum(c_right)
    nt = n1 + n2
    if n1 == 0 or n2 == 0:
        return 0.0
    stat = 0.0
    for k in range(K):
        a = c_left[k]
        b = c_right[k]
        ab = a + b
        if ab > 0:
            p0 = ab / nt
            if a > 0:
                stat += a * math.log((a / n1) / p0)
            if b > 0:
                stat += b * math.log((b / n2) / p0)
    return 2.0 * stat


def scan_multinomial_cp(vid_hists, v_offset, s_min, s_max, rng, n_perm=1000):
    """vid_hists: list of K-element count vectors per video."""
    nv = len(vid_hists)
    K = len(vid_hists[0])
    tot = [sum(vid_hists[i][k] for i in range(nv)) for k in range(K)]

    def best_cp(hists):
        pref = [0] * K
        best_val = -1.0
        best_s = -1
        for i in range(nv - 1):
            hi = hists[i]
            for k in range(K):
                pref[k] += hi[k]
            s = i + 1
            if s_min <= s <= s_max:
                right = [tot[k] - pref[k] for k in range(K)]
                d = cat_2dll(pref, right)
                if d > best_val:
                    best_val = d
                    best_s = s
        return best_val, best_s

    obs_val, obs_s = best_cp(vid_hists)
    nulls = []
    arr = list(vid_hists)
    for _ in range(n_perm):
        rng.shuffle(arr)
        v, _ = best_cp(arr)
        nulls.append(v)
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "obs_stat": obs_val,
        "split_after_video": v_offset + obs_s - 1,
        "null_mean": mu,
        "z": (obs_val - mu) / sd if sd > 1e-12 else 0.0,
        "max_p": (1 + sum(1 for x in nulls if x >= obs_val)) / (n_perm + 1),
    }


def scan_float_cp(vals, v_offset, s_min, s_max, rng, n_perm=1000):
    """2-regime SSE reduction F-like statistic (n * dVar / var) for scalar per video."""
    nv = len(vals)
    tot_s = sum(vals)
    tot_ss = sum(x * x for x in vals)
    tot_var = tot_ss - (tot_s * tot_s) / nv

    def best_cp(arr):
        ps = 0.0
        best_val = -1.0
        best_s = -1
        for i in range(nv - 1):
            ps += arr[i]
            s = i + 1
            if s_min <= s <= s_max:
                rs = tot_s - ps
                # SSB = ps^2/s + rs^2/(nv-s) - tot_s^2/nv
                ssb = (ps * ps) / s + (rs * rs) / (nv - s) - (tot_s * tot_s) / nv
                sse = max(tot_var - ssb, 1e-12)
                f_stat = (nv - 2) * ssb / sse
                if f_stat > best_val:
                    best_val = f_stat
                    best_s = s
        return best_val, best_s

    obs_val, obs_s = best_cp(vals)
    nulls = []
    arr = list(vals)
    for _ in range(n_perm):
        rng.shuffle(arr)
        v, _ = best_cp(arr)
        nulls.append(v)
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "obs_stat": obs_val,
        "split_after_video": v_offset + obs_s - 1,
        "left_mean": sum(vals[:obs_s]) / obs_s,
        "right_mean": sum(vals[obs_s:]) / (nv - obs_s),
        "null_mean": mu,
        "z": (obs_val - mu) / sd if sd > 1e-12 else 0.0,
        "max_p": (1 + sum(1 for x in nulls if x >= obs_val)) / (n_perm + 1),
    }


def dissect_v77_break(by_v, rng, n_sim=1000):
    """Compare V01-77 (n=462) vs V78-96 (n=114): selection effect vs true drop in Mcol purity."""
    # Compute P(Mcol | Vxy) on V01-77 (conc=1.0 and conc=4.0)
    early = [by_v[v][p] for v in range(1, 78) for p in range(6)]
    late = [by_v[v][p] for v in range(78, 97) for p in range(6)]

    tab = [[0] * 6 for _ in range(36)]
    rt = [0] * 36
    mc_tot = [0] * 6
    for r in early:
        tab[r["vxy"]][r["mx"]] += 1
        rt[r["vxy"]] += 1
        mc_tot[r["mx"]] += 1
    marg = [(mc_tot[k] + 1.0) / (len(early) + 6.0) for k in range(6)]

    # Expected accuracy on V78-96 given the EXACT Vxy cells visited in V78-96
    # Under two calibrations: (1) conc=4.0 (smooth), (2) LOVO-adjusted purity inside V01-77
    p_modes_c4 = []
    modes_c4 = []
    for c in range(36):
        pv = [(tab[c][k] + 4.0 * marg[k]) / (rt[c] + 4.0) for k in range(6)]
        mk = max(range(6), key=lambda k: pv[k])
        modes_c4.append(mk)
        p_modes_c4.append(pv[mk])

    # Also compute LOVO in-sample accuracy of each cell inside V01-77 (unbiased out-of-video cell accuracy)
    lovo_cell_hits = Counter()
    lovo_cell_tot = Counter()
    for v in range(1, 78):
        vr = by_v[v]
        vsub = Counter((r["vxy"], r["mx"]) for r in vr)
        vrt = Counter(r["vxy"] for r in vr)
        for r in vr:
            c = r["vxy"]
            best = max(range(6), key=lambda k: tab[c][k] - vsub[(c, k)])
            lovo_cell_tot[c] += 1
            if best == r["mx"]:
                lovo_cell_hits[c] += 1

    obs_late_hits = sum(1 for r in late if r["mx"] == modes_c4[r["vxy"]])
    exp_late_c4 = [p_modes_c4[r["vxy"]] for r in late]
    exp_sum_c4 = sum(exp_late_c4)
    exp_var_c4 = sum(p * (1.0 - p) for p in exp_late_c4)
    z_c4 = (obs_late_hits - exp_sum_c4) / math.sqrt(exp_var_c4)

    # Using empirical cell hit rates from V01-77 LOVO
    exp_late_emp = [lovo_cell_hits[r["vxy"]] / lovo_cell_tot[r["vxy"]] for r in late]
    exp_sum_emp = sum(exp_late_emp)
    exp_var_emp = sum(p * (1.0 - p) for p in exp_late_emp)
    z_emp = (obs_late_hits - exp_sum_emp) / math.sqrt(exp_var_emp)

    # Outer ring vs inner 4x4 share in V01-77 vs V78-96
    inner_early = sum(1 for r in early if 1 <= r["vx"] <= 4 and 1 <= r["vy"] <= 4) / len(early)
    inner_late = sum(1 for r in late if 1 <= r["vx"] <= 4 and 1 <= r["vy"] <= 4) / len(late)

    def h_cat(seq, K):
        cnt = Counter(seq)
        n = len(seq)
        return -sum((c / n) * math.log2(c / n) for c in cnt.values())

    # Compare Mrow, Mclr, Mcol, Vxy marginals V01-77 vs V78-96
    def cat_compare(key, K, filter_fn=lambda r: True):
        c1 = [0] * K
        c2 = [0] * K
        for r in early:
            if filter_fn(r): c1[r[key]] += 1
        for r in late:
            if filter_fn(r): c2[r[key]] += 1
        return {"early": c1, "late": c2, "2dll": cat_2dll(c1, c2)}

    # Per-video hits V73..V96
    per_v_73_96 = []
    # Also compute full LOVO mode from 96 vids for continuity
    tot_all = [[0] * 6 for _ in range(36)]
    for v in range(1, 97):
        for r in by_v[v]:
            tot_all[r["vxy"]][r["mx"]] += 1
    for v in range(73, 97):
        vr = by_v[v]
        vsub = Counter((r["vxy"], r["mx"]) for r in vr)
        h_lovo = sum(1 for r in vr if r["mx"] == max(range(6), key=lambda k: tot_all[r["vxy"]][k] - vsub[(r["vxy"], k)]))
        h_v77 = sum(1 for r in vr if r["mx"] == modes_c4[r["vxy"]])
        per_v_73_96.append({"v": v, "hits_lovo96": h_lovo, "hits_v01_77_rule": h_v77})

    return {
        "n_early": len(early), "n_late": len(late),
        "early_lovo_acc": sum(lovo_cell_hits.values()) / sum(lovo_cell_tot.values()),
        "late_obs_hits_v77rule": obs_late_hits,
        "late_obs_acc": obs_late_hits / len(late),
        "selection_check_conc4": {"exp_hits": exp_sum_c4, "exp_acc": exp_sum_c4 / len(late), "z": z_c4},
        "selection_check_lovo_cell": {"exp_hits": exp_sum_emp, "exp_acc": exp_sum_emp / len(late), "z": z_emp},
        "inner_4x4_share": {"early": inner_early, "late": inner_late},
        "entropies": {
            "Vxy_early": h_cat([r["vxy"] for r in early], 36), "Vxy_late": h_cat([r["vxy"] for r in late], 36),
            "Mcol_early": h_cat([r["mx"] for r in early], 6), "Mcol_late": h_cat([r["mx"] for r in late], 6),
        },
        "marginal_shifts": {
            "Mcol": cat_compare("mx", 6),
            "Mrow": cat_compare("my", 6, lambda r: r["strict_xy"]),
            "Mclr": cat_compare("mclr", 7, lambda r: r["strict_mclr"]),
            "Vclr": cat_compare("vclr", 7),
        },
        "per_v_73_96": per_v_73_96,
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v, unit_ms = load_data()

    # Precompute LOVO Vxy -> Mcol hits per video
    tot_tab = [[0] * 6 for _ in range(36)]
    for v in range(1, 97):
        for r in by_v[v]:
            tot_tab[r["vxy"]][r["mx"]] += 1

    def make_hist_list(vids, key, K, filter_fn=lambda r: True):
        out = []
        for v in vids:
            h = [0] * K
            for r in by_v[v]:
                if filter_fn(r):
                    h[r[key]] += 1
            out.append(h)
        return out

    def make_bin_hist_mcol_lovo(vids):
        out = []
        for v in vids:
            vr = by_v[v]
            vsub = Counter((r["vxy"], r["mx"]) for r in vr)
            hits = sum(1 for r in vr if r["mx"] == max(range(6), key=lambda k: tot_tab[r["vxy"]][k] - vsub[(r["vxy"], k)]))
            out.append([hits, 6 - hits])
        return out

    def make_bin_xor1(vids):
        out = []
        for v in vids:
            vr = by_v[v]
            x1 = sum(1 for k in range(5) if OYGBIV_MAP[vr[k]["vclr"]] == vr[k + 1]["vclr"])
            out.append([x1, 5 - x1])
        return out

    def make_bin_mclr_lag1(vids):
        out = []
        for v in vids:
            vr = by_v[v]
            same = tot = 0
            for k in range(5):
                a, b = vr[k]["mclr"], vr[k + 1]["mclr"]
                if a is not None and b is not None:
                    tot += 1
                    if a == b:
                        same += 1
            out.append([same, tot - same])
        return out

    v_all = list(range(1, 97))
    v_late = list(range(37, 97))

    specs = [
        ("Vcol_marg", lambda vs: make_hist_list(vs, "vx", 6), "cat"),
        ("Vrow_marg", lambda vs: make_hist_list(vs, "vy", 6), "cat"),
        ("Vclr_marg", lambda vs: make_hist_list(vs, "vclr", 7), "cat"),
        ("Mcol_marg", lambda vs: make_hist_list(vs, "mx", 6), "cat"),
        ("Mrow_marg", lambda vs: make_hist_list(vs, "my", 6, lambda r: r["strict_xy"]), "cat"),
        ("Mclr_marg", lambda vs: make_hist_list(vs, "mclr", 7, lambda r: r["strict_mclr"]), "cat"),
        ("Vxy_Mcol_LOVO_acc", make_bin_hist_mcol_lovo, "cat"),
        ("Vclr_XOR1_rate", make_bin_xor1, "cat"),
        ("Mclr_lag1_same", make_bin_mclr_lag1, "cat"),
        ("unit_ms_tempo", lambda vs: [unit_ms[v] for v in vs], "float"),
    ]

    atlas = []
    for nm, builder, kind in specs:
        if kind == "cat":
            res_all = scan_multinomial_cp(builder(v_all), 1, 6, 90, rng, 1000)
            res_late = scan_multinomial_cp(builder(v_late), 37, 6, 54, rng, 1000)
        else:
            res_all = scan_float_cp(builder(v_all), 1, 6, 90, rng, 1000)
            res_late = scan_float_cp(builder(v_late), 37, 6, 54, rng, 1000)
        atlas.append({"observable": nm, "V01_96": res_all, "V37_96": res_late})

    v77_anat = dissect_v77_break(by_v, rng, 1000)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "elapsed_s": elapsed},
        "changepoint_atlas": atlas,
        "v77_break_anatomy": v77_anat,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 3 done in {elapsed:.2f}s")
    print("Synchronized 10-Observable Changepoint Atlas:")
    for row in atlas:
        a = row["V01_96"]
        l = row["V37_96"]
        print(f"  {row['observable']:20s}: ALL split=V{a['split_after_video']:02d} stat={a['obs_stat']:6.2f} z={a['z']:+.2f} p={a['max_p']:.3f} | "
              f"LATE(V37-96) split=V{l['split_after_video']:02d} z={l['z']:+.2f} p={l['max_p']:.3f}")
    print("\nV77 Break Anatomy:")
    print(f"  V01-77 LOVO acc={v77_anat['early_lovo_acc']:.3f} | V78-96 obs={v77_anat['late_obs_hits_v77rule']}/114 ({v77_anat['late_obs_acc']:.3f})")
    print(f"  Selection check conc4: exp={v77_anat['selection_check_conc4']['exp_hits']:.1f}/114 ({v77_anat['selection_check_conc4']['exp_acc']:.3f}) z={v77_anat['selection_check_conc4']['z']:+.2f}")
    print(f"  Selection check LOVO cell: exp={v77_anat['selection_check_lovo_cell']['exp_hits']:.1f}/114 ({v77_anat['selection_check_lovo_cell']['exp_acc']:.3f}) z={v77_anat['selection_check_lovo_cell']['z']:+.2f}")
    print("  Inner 4x4 share:", v77_anat["inner_4x4_share"])
    print("  Marginal 2*dLL (V01-77 vs V78-96):", {k: round(v["2dll"], 2) for k, v in v77_anat["marginal_shifts"].items()})


if __name__ == "__main__":
    main()

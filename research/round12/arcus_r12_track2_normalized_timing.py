#!/usr/bin/env python3
"""
Arcus Grid Round 12 - Track 2: Per-Video unit_ms-Normalized Timing & Centered Visual Offset Audit
Seed: 20261227
"""

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
TSV_PATH = Path("/root/Projekte/Youtube/research/recording_all_audio_video_summary.tsv")
OUT_PATH = Path("/root/Projekte/Youtube/research/round12/arcus_r12_track2_results.json")
SEED = 20261227

MCOLS = list("ABCDEF")
ITU_CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "R": ".-.", "O": "---", "Y": "-.--", "G": "--.", "I": "..", "V": "...-",
    "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....",
}
ITU_UNITS = {k: sum(1 if ch == "." else 3 for ch in v) + (len(v) - 1) for k, v in ITU_CODE.items()}


def load_data():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        recs = sorted(json.load(f)["records"], key=lambda r: (r["video"], r["position"]))
    unit_ms = {}
    with TSV_PATH.open("r", encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for row in rd:
            unit_ms[int(row["video"])] = float(row["unit_ms"])
    assert len(recs) == 576 and len(unit_ms) == 96
    return recs, unit_ms


def ols_fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
    intercept = my - slope * mx
    return slope, intercept


def anova_f(vals, groups):
    n = len(vals)
    by_g = defaultdict(list)
    for v, g in zip(vals, groups):
        by_g[g].append(v)
    k = len(by_g)
    if k < 2 or n <= k:
        return 0.0
    gm = sum(vals) / n
    ssb = sum(len(vs) * ((sum(vs) / len(vs)) - gm) ** 2 for vs in by_g.values())
    ssw = sum((x - (sum(vs) / len(vs))) ** 2 for vs in by_g.values() for x in vs)
    return 0.0 if ssw == 0 else (ssb / (k - 1)) / (ssw / (n - k))


def main():
    rng = random.Random(SEED)
    recs, unit_ms = load_data()

    # dom_all & repeat flags
    by_vxy = defaultdict(Counter)
    for r in recs:
        by_vxy[r["visual"][:2]][r["morse"][0]] += 1
    dom = {vx: max(MCOLS, key=lambda m: (c[m], -MCOLS.index(m))) for vx, c in by_vxy.items()}
    mv_cnt = Counter((r["morse"], r["visual"]) for r in recs)

    # n=570 complete Morse triples
    rows = []
    for r in recs:
        if "?" in r["morse"]:
            continue
        dots = sum(ITU_UNITS[ch] for ch in r["morse"]) + 6
        ms = float(r["morse_start_s"])
        me = float(r["morse_end_s"])
        im = float(r["image_sample_s"])
        dur = me - ms
        u_s = unit_ms[r["video"]] / 1000.0
        rows.append({
            "video": r["video"],
            "pos": str(r["position"]),
            "era": "E" if r["video"] <= 36 else "L",
            "hit_flag": "hit" if r["morse"][0] == dom[r["visual"][:2]] else "miss",
            "rep_flag": "rep" if mv_cnt[(r["morse"], r["visual"])] >= 2 else "sing",
            "Mcol": r["morse"][0],
            "Mrow": r["morse"][1],
            "Mclr": r["morse"][2],
            "Vcol": r["visual"][0],
            "Vrow": r["visual"][1],
            "Vclr": r["visual"][2],
            "dots": dots,
            "dur": dur,
            "norm_dur_units": (dur / u_s) - dots,
            "dur_units_tot": dur / u_s,
            "vis_start_off": im - ms,
            "vis_mid_off": im - 0.5 * (ms + me),
            "vis_end_off": im - me,
        })
    assert len(rows) == 570

    # Fit OLS for raw_dur ~ dots and dur_units_tot ~ dots
    sl_raw, int_raw = ols_fit([x["dots"] for x in rows], [x["dur"] for x in rows])
    sl_u, int_u = ols_fit([x["dots"] for x in rows], [x["dur_units_tot"] for x in rows])
    for x in rows:
        x["raw_res_dur"] = x["dur"] - (sl_raw * x["dots"] + int_raw)
        x["ols_norm_res_units"] = x["dur_units_tot"] - (sl_u * x["dots"] + int_u)

    # Video-demeaned quantities
    vid_mean_norm = defaultdict(list)
    vid_mean_vismid = defaultdict(list)
    for x in rows:
        vid_mean_norm[x["video"]].append(x["ols_norm_res_units"])
        vid_mean_vismid[x["video"]].append(x["vis_mid_off"])
    for x in rows:
        vm_n = sum(vid_mean_norm[x["video"]]) / len(vid_mean_norm[x["video"]])
        vm_m = sum(vid_mean_vismid[x["video"]]) / len(vid_mean_vismid[x["video"]])
        x["vid_demeaned_norm_res"] = x["ols_norm_res_units"] - vm_n
        x["vid_demeaned_vis_mid"] = x["vis_mid_off"] - vm_m

    # Inter-morse gap (n=480)
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)
    gap_rows = []
    for v in range(1, 97):
        items = by_v[v]
        v_gaps = [float(items[p + 1]["morse_start_s"]) - float(items[p]["morse_end_s"]) for p in range(5)]
        mg = sum(v_gaps) / 5.0
        for p in range(5):
            r = items[p + 1]
            gap_rows.append({
                "video": v,
                "pos": str(p + 1),
                "era": "E" if v <= 36 else "L",
                "hit_flag": "hit" if r["morse"][0] == dom[r["visual"][:2]] else "miss",
                "rep_flag": "rep" if mv_cnt[(r["morse"], r["visual"])] >= 2 else "sing",
                "Mcol": r["morse"][0],
                "Mrow": r["morse"][1],
                "Mclr": r["morse"][2],
                "Vcol": r["visual"][0],
                "Vrow": r["visual"][1],
                "Vclr": r["visual"][2],
                "raw_gap": v_gaps[p],
                "norm_gap_units": v_gaps[p] / (unit_ms[v] / 1000.0),
                "vid_demeaned_gap": v_gaps[p] - mg,
            })

    factors = ["era", "hit_flag", "rep_flag", "Mcol", "Mrow", "Mclr", "Vcol", "Vrow", "Vclr", "pos"]

    def run_suite(rlist, metrics):
        res = {}
        n_r = len(rlist)
        # Precompute integer group assignments & sizes for each factor
        fac_info = {}
        for fac in factors:
            grps = [x[fac] for x in rlist]
            uniq = sorted(set(grps))
            g2i = {g: idx for idx, g in enumerate(uniq)}
            gids = [g2i[g] for g in grps]
            counts = [0] * len(uniq)
            for gid in gids:
                counts[gid] += 1
            fac_info[fac] = (uniq, gids, counts)

        for m in metrics:
            vals = [x[m] for x in rlist]
            sum_v = sum(vals)
            grand_mean_sq = (sum_v * sum_v) / n_r
            sst = sum(v * v for v in vals) - grand_mean_sq
            res[m] = {}
            vw = list(vals)
            for fac in factors:
                uniq, gids, counts = fac_info[fac]
                k = len(uniq)
                df1 = k - 1
                df2 = n_r - k

                def fast_f(vlist):
                    if df1 < 1 or df2 < 1 or sst <= 0:
                        return 0.0
                    gsum = [0.0] * k
                    for v, gid in zip(vlist, gids):
                        gsum[gid] += v
                    ssb = sum((s * s) / c for s, c in zip(gsum, counts)) - grand_mean_sq
                    ssw = sst - ssb
                    return 0.0 if ssw <= 1e-18 else (ssb / df1) / (ssw / df2)

                obs_f = fast_f(vals)
                nfs = []
                for _ in range(1000):
                    rng.shuffle(vw)
                    nfs.append(fast_f(vw))
                mu = sum(nfs) / 1000
                sd = math.sqrt(sum((u - mu) ** 2 for u in nfs) / 1000)
                p = (sum(1 for u in nfs if u >= obs_f) + 1) / 1001
                z = (obs_f - mu) / sd if sd > 0 else 0.0
                gm = defaultdict(list)
                for v, xrow in zip(vals, rlist):
                    gm[xrow[fac]].append(v)
                res[m][fac] = {
                    "n": n_r,
                    "F": round(obs_f, 3),
                    "z": round(z, 3),
                    "p": round(p, 4),
                    "means": {g: round(sum(vs) / len(vs), 5) for g, vs in sorted(gm.items())},
                }
        return res

    dur_metrics = ["raw_res_dur", "norm_dur_units", "ols_norm_res_units", "vid_demeaned_norm_res", "vis_start_off", "vis_mid_off", "vis_end_off", "vid_demeaned_vis_mid"]
    gap_metrics = ["raw_gap", "norm_gap_units", "vid_demeaned_gap"]

    dur_suite = run_suite(rows, dur_metrics)
    gap_suite = run_suite(gap_rows, gap_metrics)

    out = {
        "seed": SEED,
        "ols_fits": {"raw_dur_vs_dots": {"slope": round(sl_raw, 6), "intercept": round(int_raw, 5)}, "unit_norm_vs_dots": {"slope": round(sl_u, 6), "intercept": round(int_u, 5)}},
        "dur_and_offset_anova": dur_suite,
        "gap_anova": gap_suite,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 12 Track 2 Summary ===")
    print("Raw vs unit_ms-normalized Era z:")
    for m in ["raw_res_dur", "norm_dur_units", "ols_norm_res_units", "vid_demeaned_norm_res"]:
        d = dur_suite[m]["era"]
        print(f"  {m:24s}: z={d['z']:+6.2f} p={d['p']:.4f} means={d['means']}")
    print("\nVisual offset ~ Mcol check:")
    for m in ["vis_start_off", "vis_mid_off", "vis_end_off", "vid_demeaned_vis_mid"]:
        d = dur_suite[m]["Mcol"]
        print(f"  {m:24s} ~ Mcol: z={d['z']:+6.2f} p={d['p']:.4f}")
    print("\nAny residual |z| >= 3.0 across normalized metrics:")
    for m in ["ols_norm_res_units", "vid_demeaned_norm_res", "vis_mid_off", "vid_demeaned_vis_mid"]:
        hits = {f: (d["z"], d["p"]) for f, d in dur_suite[m].items() if abs(d["z"]) >= 3.0}
        print(f"  {m:24s}: {hits}")
    for m in ["norm_gap_units", "vid_demeaned_gap"]:
        hits = {f: (d["z"], d["p"]) for f, d in gap_suite[m].items() if abs(d["z"]) >= 3.0}
        print(f"  {m:24s}: {hits}")


if __name__ == "__main__":
    main()

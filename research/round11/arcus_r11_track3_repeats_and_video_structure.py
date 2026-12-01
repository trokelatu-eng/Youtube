#!/usr/bin/env python3
"""
Arcus Grid Round 11 - Track 3: Temporal Anatomy of Exact (M,V) Repeats & Video-Lag Periodicity P=1..32
Seed: 20261224
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round11/arcus_r11_track3_results.json")
SEED = 20261224


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def repeat_temporal_changepoint(recs, rng, n_perms=1000):
    """Exact cutoff t=6..90 maximizing 2*dLL of event-level repeated (M,V) density."""
    results = {}
    for label, mask_fn in [
        ("strict_563", lambda r: r["strictly_supported_for_constraint_tests"]),
        ("all_576", lambda r: True),
    ]:
        sub = [r for r in recs if mask_fn(r)]
        mv_cnt = Counter((r["morse"], r["visual"]) for r in sub)
        by_v_flags = defaultdict(list)
        for r in sub:
            is_rep = 1 if mv_cnt[(r["morse"], r["visual"])] >= 2 else 0
            by_v_flags[r["video"]].append(is_rep)

        vid_k = [sum(by_v_flags[v]) for v in range(1, 97)]
        vid_n = [len(by_v_flags[v]) for v in range(1, 97)]
        tot_k = sum(vid_k)
        tot_n = sum(vid_n)

        def binom_ll(k, n):
            ll = 0.0
            if k > 0:
                ll += k * math.log(k / n)
            if n - k > 0:
                ll += (n - k) * math.log((n - k) / n)
            return ll

        tot_ll = binom_ll(tot_k, tot_n)

        def scan_series(ks, ns):
            pref_k = pref_n = 0
            best_t = None
            best_val = -1.0
            curve = []
            for idx in range(90):
                pref_k += ks[idx]
                pref_n += ns[idx]
                t = idx + 1
                if t >= 6:
                    lk = tot_k - pref_k
                    ln = tot_n - pref_n
                    val = 2.0 * (binom_ll(pref_k, pref_n) + binom_ll(lk, ln) - tot_ll)
                    curve.append((t, val, pref_k / pref_n, lk / ln))
                    if val > best_val:
                        best_val = val
                        best_t = t
            return best_t, best_val, curve

        best_t, best_val, curve = scan_series(vid_k, vid_n)
        best_row = next(c for c in curve if c[0] == best_t)

        # 6-video bins
        bins_6 = []
        for b in range(16):
            lo, hi = b * 6 + 1, (b + 1) * 6
            bk = sum(vid_k[lo - 1 : hi])
            bn = sum(vid_n[lo - 1 : hi])
            bins_6.append({"bin": f"V{lo:02d}-{hi:02d}", "repeated_tokens": bk, "n": bn, "rate": round(bk / bn, 4) if bn else 0.0})

        # 1000 video-order perms for max-scan p
        idxs = list(range(96))
        null_max = []
        for _ in range(n_perms):
            rng.shuffle(idxs)
            _, mx, _ = scan_series([vid_k[i] for i in idxs], [vid_n[i] for i in idxs])
            null_max.append(mx)
        p_max = (sum(1 for x in null_max if x >= best_val) + 1) / (n_perms + 1)

        # Within-window same M -> same V excess inside V1..t vs V(t+1)..96 at t=24 and best_t
        cut_stats = {}
        for t in sorted({24, 36, best_t}):
            s_early = [r for r in sub if r["video"] <= t]
            s_late = [r for r in sub if r["video"] > t]
            def same_mv_cnt(sr):
                c = Counter((r["morse"], r["visual"]) for r in sr)
                return sum(k * (k - 1) // 2 for k in c.values()), len(sr)
            ce, ne = same_mv_cnt(s_early)
            cl, nl = same_mv_cnt(s_late)
            cut_stats[f"t={t}"] = {"early_n": ne, "early_exactMV_pairs": ce, "late_n": nl, "late_exactMV_pairs": cl}

        results[label] = {
            "n": tot_n,
            "total_repeated_tokens": tot_k,
            "best_cutoff_after_video": best_t,
            "best_2dLL": round(best_val, 3),
            "early_rate": round(best_row[2], 4),
            "late_rate": round(best_row[3], 4),
            "max_scan_perm1000_p": round(p_max, 4),
            "bins_6vid": bins_6,
            "cutoff_pair_counts": cut_stats,
        }
    return results


def repeat_lag_and_position_anatomy(recs, rng, n_perms=2000):
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    out = {}
    for sname, sub in [("strict_563", strict), ("all_576", recs)]:
        n = len(sub)
        pairs_mv = []
        pairs_m_diffv = []
        pairs_v_diffm = []
        for i in range(n):
            ri = sub[i]
            for j in range(i + 1, n):
                rj = sub[j]
                same_m = (ri["morse"] == rj["morse"])
                same_v = (ri["visual"] == rj["visual"])
                if same_m and same_v:
                    pairs_mv.append((ri, rj))
                elif same_m and not same_v:
                    pairs_m_diffv.append((ri, rj))
                elif same_v and not same_m:
                    pairs_v_diffm.append((ri, rj))

        def summarize_pairs(plist):
            if not plist:
                return {"n": 0}
            lags = sorted(abs(b["video"] - a["video"]) for a, b in plist)
            pos_eq = sum(1 for a, b in plist if a["position"] == b["position"])
            le5 = sum(1 for l in lags if l <= 5)
            eq1 = sum(1 for l in lags if l == 1)
            return {
                "n": len(plist),
                "mean_lag": round(sum(lags) / len(lags), 3),
                "median_lag": lags[len(lags) // 2],
                "frac_lag_le_5": round(le5 / len(lags), 4),
                "frac_lag_eq_1": round(eq1 / len(lags), 4),
                "pos_match": pos_eq,
                "pos_match_rate": round(pos_eq / len(lags), 4),
            }

        cat_res = {}
        for pname, plist in [
            ("exact_MV", pairs_mv),
            ("sameM_diffV", pairs_m_diffv),
            ("sameV_diffM", pairs_v_diffm),
        ]:
            splits = {
                "all": plist,
                "both_V01_24": [(a, b) for a, b in plist if a["video"] <= 24 and b["video"] <= 24],
                "both_V25_96": [(a, b) for a, b in plist if a["video"] >= 25 and b["video"] >= 25],
                "cross_24": [(a, b) for a, b in plist if a["video"] <= 24 < b["video"]],
            }
            cat_res[pname] = {k: summarize_pairs(v) for k, v in splits.items()}

        # Permutation tests for exact_MV lag & pos_match on strict/all
        # 1. Position perm within each video (2000)
        obs_pm = cat_res["exact_MV"]["all"]["pos_match_rate"]
        # Group exact_MV records by video
        mv_by_vid = defaultdict(list)
        for idx, r in enumerate(sub):
            mv_by_vid[r["video"]].append((r["position"], (r["morse"], r["visual"])))
        # Null: shuffle positions 1..6 within each video
        null_pm = []
        mv_items = defaultdict(list)
        for a, b in pairs_mv:
            mv_items[(a["morse"], a["visual"])].append((a["video"], a["position"]))
        # Actually easier: assign random permutation of 1..6 per video to all 6 slots
        for _ in range(n_perms):
            v_perm = {}
            for v in range(1, 97):
                ps = [1, 2, 3, 4, 5, 6]
                rng.shuffle(ps)
                v_perm[v] = ps
            eq = sum(1 for a, b in pairs_mv if v_perm[a["video"]][a["position"] - 1] == v_perm[b["video"]][b["position"] - 1])
            null_pm.append(eq / len(pairs_mv))

        # 2. Video-order perm holding sets within videos fixed (2000) for mean_lag & frac_lag_le_5
        obs_ml = cat_res["exact_MV"]["all"]["mean_lag"]
        obs_le5 = cat_res["exact_MV"]["all"]["frac_lag_le_5"]
        vmap = list(range(1, 97))
        null_ml, null_le5 = [], []
        for _ in range(n_perms):
            rng.shuffle(vmap)
            ls = [abs(vmap[b["video"] - 1] - vmap[a["video"] - 1]) for a, b in pairs_mv]
            null_ml.append(sum(ls) / len(ls))
            null_le5.append(sum(1 for l in ls if l <= 5) / len(ls))

        def zstat(obs, nl):
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {"obs": round(obs, 4), "null": round(mu, 4), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0}

        cat_res["exact_MV_null_tests"] = {
            "pos_match_rate_vs_posperm": zstat(obs_pm, null_pm),
            "mean_lag_vs_vidperm": zstat(obs_ml, null_ml),
            "frac_lag_le_5_vs_vidperm": zstat(obs_le5, null_le5),
        }
        out[sname] = cat_res
    return out


def video_lag_periodicity_scan(recs, rng, n_perms=1000):
    """Scan video lag P=1..32 across all 8 channels (aligned & multiset intersection) vs 1000 vidperms."""
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)

    channels = {
        "Mcol": lambda r: r["morse"][0],
        "Mrow": lambda r: None if (r["video"] == 95 and r["position"] == 6) else r["morse"][1],
        "Mclr": lambda r: None if r["morse"][2] == "?" else r["morse"][2],
        "Vcol": lambda r: r["visual"][0],
        "Vrow": lambda r: r["visual"][1],
        "Vclr": lambda r: r["visual"][2],
        "Vxy": lambda r: r["visual"][:2],
        "Mxy": lambda r: None if (r["video"] == 95 and r["position"] == 6) else r["morse"][:2],
    }

    res = {}
    vid_order = list(range(96))
    for cname, fn in channels.items():
        vid_seqs = [[fn(r) for r in by_v[v]] for v in range(1, 97)]
        vid_cnts = [Counter(x for x in seq if x is not None) for seq in vid_seqs]
        vid_sums = [sum(c.values()) for c in vid_cnts]

        # Precompute 96x96 symmetric matrices for instant 1000x faster permutation scan
        al_h_mat = [[0] * 96 for _ in range(96)]
        al_t_mat = [[0] * 96 for _ in range(96)]
        ms_h_mat = [[0] * 96 for _ in range(96)]
        ms_t_mat = [[0] * 96 for _ in range(96)]
        for i in range(96):
            si, ci, ni = vid_seqs[i], vid_cnts[i], vid_sums[i]
            for j in range(i + 1, 96):
                sj, cj, nj = vid_seqs[j], vid_cnts[j], vid_sums[j]
                ah = at = 0
                for a, b in zip(si, sj):
                    if a is not None and b is not None:
                        at += 1
                        if a == b:
                            ah += 1
                mh = sum((ci & cj).values())
                mt = ni if ni < nj else nj
                al_h_mat[i][j] = al_h_mat[j][i] = ah
                al_t_mat[i][j] = al_t_mat[j][i] = at
                ms_h_mat[i][j] = ms_h_mat[j][i] = mh
                ms_t_mat[i][j] = ms_t_mat[j][i] = mt

        def compute_p_curves(order):
            al_curve = []
            ms_curve = []
            for P in range(1, 33):
                al_hits = al_tot = ms_hits = ms_tot = 0
                for idx in range(96 - P):
                    v1 = order[idx]
                    v2 = order[idx + P]
                    al_hits += al_h_mat[v1][v2]
                    al_tot += al_t_mat[v1][v2]
                    ms_hits += ms_h_mat[v1][v2]
                    ms_tot += ms_t_mat[v1][v2]
                al_curve.append(al_hits / al_tot)
                ms_curve.append(ms_hits / ms_tot)
            return al_curve, ms_curve

        obs_al, obs_ms = compute_p_curves(list(range(96)))
        nl_al = [[] for _ in range(32)]
        nl_ms = [[] for _ in range(32)]
        for _ in range(n_perms):
            rng.shuffle(vid_order)
            ca, cm = compute_p_curves(vid_order)
            for p_i in range(32):
                nl_al[p_i].append(ca[p_i])
                nl_ms[p_i].append(cm[p_i])

        def summarize_curve(obs_c, nl_c):
            best = None
            for p_i in range(32):
                nl = nl_c[p_i]
                mu = sum(nl) / len(nl)
                sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
                z = (obs_c[p_i] - mu) / sd if sd > 0 else 0.0
                p_two = (sum(1 for x in nl if abs(x - mu) >= abs(obs_c[p_i] - mu)) + 1) / (len(nl) + 1)
                row = {"P": p_i + 1, "obs": round(obs_c[p_i], 4), "null": round(mu, 4), "z": round(z, 3), "p_bonf32": round(min(1.0, p_two * 32), 4)}
                if best is None or abs(z) > abs(best["z"]):
                    best = row
            return best

        res[cname] = {
            "aligned_best_P": summarize_curve(obs_al, nl_al),
            "multiset_best_P": summarize_curve(obs_ms, nl_ms),
        }

    # Top-10 overlapping video pairs for Mxy, Vxy, M, V, Vclr
    top_overlaps = {}
    for pname, fn in [
        ("Mxy", channels["Mxy"]),
        ("Vxy", channels["Vxy"]),
        ("M", lambda r: None if r["morse"][2] == "?" or (r["video"] == 95 and r["position"] == 6) else r["morse"]),
        ("V", lambda r: r["visual"]),
        ("Vclr", channels["Vclr"]),
    ]:
        vcnts = [Counter(fn(r) for r in by_v[v] if fn(r) is not None) for v in range(1, 97)]
        pairs = []
        for i in range(96):
            for j in range(i + 1, 96):
                ov = sum((vcnts[i] & vcnts[j]).values())
                if ov > 0:
                    pairs.append((ov, i + 1, j + 1))
        pairs.sort(key=lambda x: (-x[0], x[2] - x[1], x[1]))
        top_overlaps[pname] = [{"overlap": ov, "v1": v1, "v2": v2} for ov, v1, v2 in pairs[:10]]

    return {"periodicity_P1_32": res, "top10_video_overlaps": top_overlaps}


def main():
    rng = random.Random(SEED)
    recs = load_records()
    cp = repeat_temporal_changepoint(recs, rng, n_perms=1000)
    lag_ana = repeat_lag_and_position_anatomy(recs, rng, n_perms=2000)
    vid_per = video_lag_periodicity_scan(recs, rng, n_perms=1000)

    out = {
        "seed": SEED,
        "repeat_temporal_changepoint": cp,
        "repeat_lag_and_pos_anatomy": lag_ana,
        "video_pair_and_periodicity": vid_per,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 11 Track 3 Summary ===")
    for lbl in ["strict_563", "all_576"]:
        c = cp[lbl]
        print(f"Changepoint [{lbl}]: best after V{c['best_cutoff_after_video']} (2dLL={c['best_2dLL']}, early={c['early_rate']} vs late={c['late_rate']}, max_p={c['max_scan_perm1000_p']})")
    print("Exact (M,V) anatomy [strict_563]:", lag_ana["strict_563"]["exact_MV"])
    print("Exact (M,V) nulls [strict_563]:", lag_ana["strict_563"]["exact_MV_null_tests"])
    print("\nVideo-lag periodicity P=1..32 best |z|:")
    for cname, d in vid_per["periodicity_P1_32"].items():
        print(f"  {cname:5s}: aligned={d['aligned_best_P']} | multiset={d['multiset_best_P']}")
    print("\nTop overlaps V & M:", vid_per["top10_video_overlaps"]["V"][:5], vid_per["top10_video_overlaps"]["M"][:5])


if __name__ == "__main__":
    main()

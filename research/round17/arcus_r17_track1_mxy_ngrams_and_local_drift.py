#!/usr/bin/env python3
"""
Round 17 Track 1: Exact Nested-Null Decomposition of Mxy 2/3/4-Gram & A-B-A Anomaly,
Within-Video A-B-A Lag-2 Check Across Channels, I(Mcol; Mrow), and 36-Cell Uniformity Tests.
Deterministic seed 20261247; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261247
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round17/arcus_r17_track1_results.json"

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
            "strict_xy": strict_xy, "strict_mclr": (mclr is not None),
            "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
            "vis_str": r["visual"], "mrs_str": r["morse"],
        })
    return recs


def ngram_metrics(seq, start_v=1):
    """
    seq: list of length 6*K with int or None (at V95P6).
    Never joins across None gaps!
    """
    n = len(seq)
    g2 = []
    g3_within = []
    g3_cross = []
    g3_all = []
    g4_all = []
    aba = 0
    aba_tot = 0
    for i in range(n - 1):
        a, b = seq[i], seq[i + 1]
        if a is not None and b is not None:
            g2.append((a << 6) | b)
    for i in range(n - 2):
        a, b, c = seq[i], seq[i + 1], seq[i + 2]
        if a is not None and b is not None and c is not None:
            code = (a << 12) | (b << 6) | c
            g3_all.append(code)
            p0 = i % 6
            if p0 <= 3:
                g3_within.append(code)
                aba_tot += 1
                if a == c:
                    aba += 1
            else:
                g3_cross.append(code)
    for i in range(n - 3):
        a, b, c, d = seq[i], seq[i + 1], seq[i + 2], seq[i + 3]
        if a is not None and b is not None and c is not None and d is not None:
            g4_all.append((a << 18) | (b << 12) | (c << 6) | d)

    rep2 = len(g2) - len(set(g2))
    rep3 = len(g3_all) - len(set(g3_all))
    rep3_w = len(g3_within) - len(set(g3_within))
    rep3_c = len(g3_cross) - len(set(g3_cross))
    rep4 = len(g4_all) - len(set(g4_all))
    return (rep2, rep3, rep4, rep3_w, rep3_c, aba)


def nested_null_audit(recs, v_lo, v_hi, label, rng, n_perm=1000):
    sub = [r for r in recs if v_lo <= r["v"] <= v_hi]
    seq = [r["mxy"] for r in sub]
    n = len(seq)
    obs = ngram_metrics(seq, v_lo)
    names = ["rep2", "rep3", "rep4", "rep3_within_vid", "rep3_cross_vid", "within_vid_ABA"]

    # Precompute permutation index buckets for Null A (era), Null B (12-vid block), Null C (within-vid)
    def build_buckets(key_fn):
        groups = {}
        for i, r in enumerate(sub):
            if r["mxy"] is not None:
                groups.setdefault(key_fn(r), []).append(i)
        return list(groups.values())

    buckets_A = build_buckets(lambda r: 0 if r["v"] <= 36 else 1)
    buckets_B = build_buckets(lambda r: (r["v"] - 1) // 12)
    buckets_C = build_buckets(lambda r: r["v"])

    def run_null(buckets):
        arrs = [[] for _ in names]
        s_perm = list(seq)
        for _ in range(n_perm):
            for idxs in buckets:
                vals = [seq[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals):
                    s_perm[i] = v
            res = ngram_metrics(s_perm, v_lo)
            for k, val in enumerate(res):
                arrs[k].append(val)
        out = {}
        for k, nm in enumerate(names):
            arr = arrs[k]
            mu = sum(arr) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
            o = obs[k]
            out[nm] = {
                "obs": o, "null_mean": mu, "null_std": sd,
                "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1),
            }
        return out

    return {
        "label": label,
        "v_range": [v_lo, v_hi],
        "n_slots": n,
        "n_valid": sum(1 for x in seq if x is not None),
        "observed": dict(zip(names, obs)),
        "NullA_era_shuffle": run_null(buckets_A),
        "NullB_12block_shuffle": run_null(buckets_B),
        "NullC_within_vid_shuffle": run_null(buckets_C),
    }


def channel_aba_check(recs, v_lo, v_hi, label, rng, n_perm=1000):
    """Check within-video x[t]==x[t+2] across channels vs within-video position shuffles."""
    sub = [r for r in recs if v_lo <= r["v"] <= v_hi]
    n_vid = (v_hi - v_lo + 1)
    channels = [("Vxy", "vxy"), ("Vcol", "vx"), ("Vrow", "vy"), ("Vclr", "vclr"),
                ("Mxy", "mxy"), ("Mcol", "mx"), ("Mrow", "my"), ("Mclr", "mclr")]
    out = {"label": label, "n_videos": n_vid}
    # Organize by video
    by_v = [[sub[vi * 6 + p] for p in range(6)] for vi in range(n_vid)]

    for nm, key in channels:
        # Collect valid indices per video (exclude None slots e.g. V95P6 or '?')
        v_seqs = []
        for vr in by_v:
            if all(r[key] is not None for r in vr):
                v_seqs.append([r[key] for r in vr])
        nv = len(v_seqs)
        obs = sum(1 for s in v_seqs for t in range(4) if s[t] == s[t + 2])
        tot = 4 * nv
        nulls = []
        for _ in range(n_perm):
            cnt = 0
            for s in v_seqs:
                arr = list(s)
                rng.shuffle(arr)
                if arr[0] == arr[2]: cnt += 1
                if arr[1] == arr[3]: cnt += 1
                if arr[2] == arr[4]: cnt += 1
                if arr[3] == arr[5]: cnt += 1
            nulls.append(cnt)
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        out[nm] = {
            "nv": nv, "obs": obs, "tot": tot, "rate": obs / tot,
            "null_mean": mu, "z": (obs - mu) / sd if sd > 1e-12 else 0.0,
            "p_high": (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1),
        }
    return out


def mi_6x6_perm(items, label, rng, n_perm=1000):
    mc = [r["mx"] for r in items]
    mr = [r["my"] for r in items]
    n = len(items)
    def calc_mi(mr_arr):
        cx = [0] * 6
        cy = [0] * 6
        cxy = [[0] * 6 for _ in range(6)]
        for a, b in zip(mc, mr_arr):
            cx[a] += 1; cy[b] += 1; cxy[a][b] += 1
        mi = 0.0
        for a in range(6):
            if cx[a] == 0: continue
            for b in range(6):
                if cxy[a][b] > 0:
                    mi += (cxy[a][b] / n) * math.log2((cxy[a][b] * n) / (cx[a] * cy[b]))
        return mi
    obs = calc_mi(mr)
    pmr = list(mr)
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(pmr)
        nulls.append(calc_mi(pmr))
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "label": label, "n": n, "obs_bits": obs, "null_mean": mu,
        "z": (obs - mu) / sd if sd > 1e-12 else 0.0,
        "p": (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1),
    }


def chi2_36_uniform(seq, label, rng, n_sim=1000):
    n = len(seq)
    cnt = [0] * 36
    for x in seq:
        cnt[x] += 1
    exp = n / 36.0
    obs_chi2 = sum((c - exp) ** 2 / exp for c in cnt)
    sims = []
    for _ in range(n_sim):
        sc = [0] * 36
        for _j in range(n):
            sc[rng.randrange(36)] += 1
        sims.append(sum((c - exp) ** 2 / exp for c in sc))
    mu = sum(sims) / n_sim
    sd = math.sqrt(sum((x - mu) ** 2 for x in sims) / n_sim)
    return {
        "label": label, "n": n, "obs_chi2": obs_chi2, "df": 35,
        "null_mean": mu, "z": (obs_chi2 - mu) / sd if sd > 1e-12 else 0.0,
        "p": (1 + sum(1 for x in sims if x >= obs_chi2)) / (n_sim + 1),
        "min_cell": min(cnt), "max_cell": max(cnt),
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    # Nested-null n-gram audits
    audits = {
        "V01-96_strict_masked": nested_null_audit(recs, 1, 96, "V01-96_strict_masked", rng, 1000),
        "V37-96_strict_masked": nested_null_audit(recs, 37, 96, "V37-96_strict_masked", rng, 1000),
        "V37-94_gapless": nested_null_audit(recs, 37, 94, "V37-94_gapless", rng, 1000),
        "V01-36_gapless": nested_null_audit(recs, 1, 36, "V01-36_gapless", rng, 1000),
    }

    # A-B-A lag-2 check across channels
    aba_checks = {
        "V01-96": channel_aba_check(recs, 1, 96, "V01-96", rng, 1000),
        "V01-36": channel_aba_check(recs, 1, 36, "V01-36", rng, 1000),
        "V37-96": channel_aba_check(recs, 37, 96, "V37-96", rng, 1000),
    }

    # I(Mcol; Mrow)
    v01_36_sxy = [r for r in recs if r["v"] <= 36 and r["strict_xy"]]
    v37_96_sxy = [r for r in recs if r["v"] >= 37 and r["strict_xy"]]
    seen_mv = set()
    v25_96_dedup = []
    for r in recs:
        if r["v"] >= 25 and r["strict_all"]:
            k = (r["vis_str"], r["mrs_str"])
            if k not in seen_mv:
                seen_mv.add(k)
                v25_96_dedup.append(r)

    mc_mr_mi = {
        "V01-96_sxy": mi_6x6_perm([r for r in recs if r["strict_xy"]], "V01-96_sxy", rng),
        "V01-36_sxy": mi_6x6_perm(v01_36_sxy, "V01-36_sxy", rng),
        "V37-96_sxy": mi_6x6_perm(v37_96_sxy, "V37-96_sxy", rng),
        "V25-96_dedup": mi_6x6_perm(v25_96_dedup, "V25-96_dedup", rng),
    }

    # 36-cell uniformity
    unif = {
        "Mxy_V01-96": chi2_36_uniform([r["mxy"] for r in recs if r["strict_xy"]], "Mxy_V01-96", rng),
        "Mxy_V37-96": chi2_36_uniform([r["mxy"] for r in v37_96_sxy], "Mxy_V37-96", rng),
        "Vxy_V01-96": chi2_36_uniform([r["vxy"] for r in recs], "Vxy_V01-96", rng),
        "Vxy_V37-96": chi2_36_uniform([r["vxy"] for r in recs if r["v"] >= 37], "Vxy_V37-96", rng),
    }

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": len(recs), "n_strict_xy": sum(1 for r in recs if r["strict_xy"]), "elapsed_s": elapsed},
        "nested_ngram_audits": audits,
        "within_vid_ABA_channels": aba_checks,
        "mi_mcol_mrow": mc_mr_mi,
        "uniformity_36_cells": unif,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 1 done in {elapsed:.2f}s")
    for k, a in audits.items():
        print(f"  {k} (valid={a['n_valid']}): obs={a['observed']}")
        for nl in ["NullA_era_shuffle", "NullB_12block_shuffle", "NullC_within_vid_shuffle"]:
            d = a[nl]
            print(f"    {nl:24s}: rep2 z={d['rep2']['z']:+.2f}(p={d['rep2']['p']:.3f}) | "
                  f"rep3 z={d['rep3']['z']:+.2f}(p={d['rep3']['p']:.3f}, mu={d['rep3']['null_mean']:.2f}) | "
                  f"rep4 z={d['rep4']['z']:+.2f}(p={d['rep4']['p']:.3f}) | ABA z={d['within_vid_ABA']['z']:+.2f}(p={d['within_vid_ABA']['p']:.3f})")
    print("Within-vid ABA across channels (V01-96 / V37-96):")
    for nm in ["Vxy", "Vcol", "Vrow", "Vclr", "Mxy", "Mcol", "Mrow", "Mclr"]:
        a1 = aba_checks["V01-96"][nm]
        a2 = aba_checks["V37-96"][nm]
        print(f"  {nm:5s}: V01-96={a1['obs']}/{a1['tot']} ({a1['rate']:.3f}, z={a1['z']:+.2f}, p={a1['p_high']:.3f}) | "
              f"V37-96={a2['obs']}/{a2['tot']} ({a2['rate']:.3f}, z={a2['z']:+.2f}, p={a2['p_high']:.3f})")
    print("I(Mcol; Mrow):", {k: (round(v["obs_bits"], 4), round(v["z"], 2), round(v["p"], 3)) for k, v in mc_mr_mi.items()})
    print("36-cell Uniformity:", {k: (round(v["obs_chi2"], 1), round(v["z"], 2), round(v["p"], 3), v["min_cell"], v["max_cell"]) for k, v in unif.items()})


if __name__ == "__main__":
    main()

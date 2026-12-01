#!/usr/bin/env python3
"""
Round 18 Track 1: Forensic Audit of V37-96 Mxy 3-/4-Gram Repeats (Maximal Substrings,
LCS, Reversals, Co-Alignment of Vxy/Vclr/Mclr, Stride-2, and Aligned Video Pairs).
Deterministic seed 20261251; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import defaultdict

SEED = 20261251
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round18/arcus_r18_track1_results.json"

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
            "mclr": mclr, "strict_xy": strict_xy,
            "vis": r["visual"], "mrs": r["morse"],
        })
    return recs


def find_maximal_repeats(seq):
    """Find all maximal repeated non-overlapping/shifted pairs (i < j, len L >= 3) without crossing None."""
    n = len(seq)
    buckets = defaultdict(list)
    rev_buckets = defaultdict(list)
    for i in range(n - 2):
        a, b, c = seq[i], seq[i + 1], seq[i + 2]
        if a is not None and b is not None and c is not None:
            buckets[(a << 12) | (b << 6) | c].append(i)
            if a != c:
                rev_buckets[(c << 12) | (b << 6) | a].append(i)

    max_pairs = []
    for code, idxs in buckets.items():
        if len(idxs) < 2:
            continue
        k = len(idxs)
        for p1 in range(k):
            i = idxs[p1]
            for p2 in range(p1 + 1, k):
                j = idxs[p2]
                if j < i + 3:  # skip self-overlapping offsets
                    pass
                # Maximal on left?
                if i > 0 and j > 0 and seq[i - 1] is not None and seq[i - 1] == seq[j - 1]:
                    continue
                L = 3
                while j + L < n and seq[i + L] is not None and seq[j + L] is not None and seq[i + L] == seq[j + L]:
                    L += 1
                max_pairs.append((i, j, L))

    n_max = len(max_pairs)
    max_lcs = max((p[2] for p in max_pairs), default=0)
    sum_excess = sum(p[2] - 2 for p in max_pairs)
    # Count non-palindromic reversed 3-gram pairs
    n_rev = 0
    for code, idxs in buckets.items():
        if code in rev_buckets:
            ridxs = rev_buckets[code]
            n_rev += sum(1 for i in idxs for j in ridxs if i < j)
    return max_pairs, (n_max, max_lcs, sum_excess, n_rev)


def substring_null_audit(recs, v_lo, v_hi, key, label, rng, n_perm=1000):
    sub = [r for r in recs if v_lo <= r["v"] <= v_hi]
    seq = [r[key] for r in sub]
    obs_pairs, obs_stats = find_maximal_repeats(seq)
    names = ["n_maximal_ge3", "max_LCS", "sum_excess_Lminus2", "n_reversed_3grams"]

    def make_buckets(fn):
        g = defaultdict(list)
        for i, r in enumerate(sub):
            if r[key] is not None:
                g[fn(r)].append(i)
        return list(g.values())

    bA = make_buckets(lambda r: 0 if r["v"] <= 36 else 1)
    bB = make_buckets(lambda r: (r["v"] - 1) // 12)
    bC = make_buckets(lambda r: r["v"])

    def run_null(buckets):
        arrs = [[] for _ in names]
        s_p = list(seq)
        for _ in range(n_perm):
            for idxs in buckets:
                vals = [seq[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals):
                    s_p[i] = v
            _, st = find_maximal_repeats(s_p)
            for k, val in enumerate(st):
                arrs[k].append(val)
        res = {}
        for k, nm in enumerate(names):
            arr = arrs[k]
            mu = sum(arr) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
            o = obs_stats[k]
            res[nm] = {
                "obs": o, "null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1),
            }
        return res

    return {
        "label": label, "key": key, "n_valid": sum(1 for x in seq if x is not None),
        "observed": dict(zip(names, obs_stats)),
        "pairs": obs_pairs,
        "NullA_era": run_null(bA),
        "NullB_12block": run_null(bB),
        "NullC_within_vid": run_null(bC),
    }


def coalignment_audit(recs, max_pairs, rng, n_perm=1000):
    """Inspect Vxy, Vcol, Vrow, Vclr, Mclr matches along the exact Mxy maximal pairs."""
    details = []
    tot_pos = 0
    vc_m = vr_m = vxy_m = vclr_m = mclr_m = 0
    for i, j, L in max_pairs:
        seg1 = recs[i:i + L]
        seg2 = recs[j:j + L]
        d = {
            "start1": f"V{seg1[0]['v']:02d}P{seg1[0]['p']}",
            "start2": f"V{seg2[0]['v']:02d}P{seg2[0]['p']}",
            "L": L,
            "morse": [r["mrs"] for r in seg1],
            "morse_other": [r["mrs"] for r in seg2],
            "vis1": [r["vis"] for r in seg1],
            "vis2": [r["vis"] for r in seg2],
            "vcol_hits": sum(1 for a, b in zip(seg1, seg2) if a["vx"] == b["vx"]),
            "vrow_hits": sum(1 for a, b in zip(seg1, seg2) if a["vy"] == b["vy"]),
            "vxy_hits": sum(1 for a, b in zip(seg1, seg2) if a["vxy"] == b["vxy"]),
            "vclr_hits": sum(1 for a, b in zip(seg1, seg2) if a["vclr"] == b["vclr"]),
            "mclr_hits": sum(1 for a, b in zip(seg1, seg2) if a["mclr"] is not None and a["mclr"] == b["mclr"]),
        }
        details.append(d)
        tot_pos += L
        vc_m += d["vcol_hits"]; vr_m += d["vrow_hits"]; vxy_m += d["vxy_hits"]
        vclr_m += d["vclr_hits"]; mclr_m += d["mclr_hits"]

    # Null: sample tot_pos random pairs of indices conditioned on matching Mcol (and separately unconditional)
    by_mc = defaultdict(list)
    for r in recs:
        by_mc[r["mx"]].append(r)
    obs_mxs = [recs[i + k]["mx"] for i, _, L in max_pairs for k in range(L)]

    n_vc, n_vr, n_vxy, n_vclr, n_mclr = [], [], [], [], []
    for _ in range(n_perm):
        c1 = c2 = c3 = c4 = c5 = 0
        for mx in obs_mxs:
            pool = by_mc[mx]
            a = pool[rng.randrange(len(pool))]
            b = pool[rng.randrange(len(pool))]
            if a["vx"] == b["vx"]: c1 += 1
            if a["vy"] == b["vy"]: c2 += 1
            if a["vxy"] == b["vxy"]: c3 += 1
            if a["vclr"] == b["vclr"]: c4 += 1
            if a["mclr"] is not None and a["mclr"] == b["mclr"]: c5 += 1
        n_vc.append(c1); n_vr.append(c2); n_vxy.append(c3); n_vclr.append(c4); n_mclr.append(c5)

    def summ(obs, arr):
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        return {"obs": obs, "tot": tot_pos, "exp_cond_mcol": mu, "z": (obs - mu) / sd if sd > 1e-12 else 0.0,
                "p_high": (1 + sum(1 for x in arr if x >= obs)) / (n_perm + 1)}

    return {
        "pairs_detail": details,
        "summary_cond_mcol": {
            "vcol": summ(vc_m, n_vc), "vrow": summ(vr_m, n_vr), "vxy": summ(vxy_m, n_vxy),
            "vclr": summ(vclr_m, n_vclr), "mclr": summ(mclr_m, n_mclr),
        },
    }


def aligned_video_pairs_scan(recs, v_lo, v_hi, key, label, rng, n_perm=500):
    by_v = {}
    for v in range(v_lo, v_hi + 1):
        by_v[v] = [r[key] for r in recs if r["v"] == v]
    vids = list(range(v_lo, v_hi + 1))
    nv = len(vids)

    def calc_dist(vmap):
        hist = [0] * 7
        max_h = 0
        ge2 = 0
        ge3 = 0
        for i in range(nv):
            a = vmap[vids[i]]
            for j in range(i + 1, nv):
                b = vmap[vids[j]]
                h = 0
                for p in range(6):
                    if a[p] is not None and b[p] is not None and a[p] == b[p]:
                        h += 1
                hist[h] += 1
                if h > max_h: max_h = h
                if h >= 2: ge2 += 1
                if h >= 3: ge3 += 1
        return hist, max_h, ge2, ge3

    obs_hist, obs_max, obs_ge2, obs_ge3 = calc_dist(by_v)

    # Null: shuffle positions within each video (or shuffle across videos)
    # Shuffle all valid elements within v_lo..v_hi preserving None at V95P6
    slots = [(v, p) for v in vids for p in range(6) if by_v[v][p] is not None]
    vals = [by_v[v][p] for v, p in slots]
    null_ge2, null_ge3 = [], []
    vbuf = {v: [None] * 6 for v in vids}
    for _ in range(n_perm):
        rng.shuffle(vals)
        for (v, p), val in zip(slots, vals):
            vbuf[v][p] = val
        _, _, g2, g3 = calc_dist(vbuf)
        null_ge2.append(g2); null_ge3.append(g3)

    mu2 = sum(null_ge2) / n_perm
    sd2 = math.sqrt(sum((x - mu2) ** 2 for x in null_ge2) / n_perm)
    mu3 = sum(null_ge3) / n_perm
    sd3 = math.sqrt(sum((x - mu3) ** 2 for x in null_ge3) / n_perm)
    return {
        "label": label, "key": key, "hist_0to6": obs_hist,
        "ge2": {"obs": obs_ge2, "null": mu2, "z": (obs_ge2 - mu2) / sd2 if sd2 > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in null_ge2 if x >= obs_ge2)) / (n_perm + 1)},
        "ge3": {"obs": obs_ge3, "null": mu3, "z": (obs_ge3 - mu3) / sd3 if sd3 > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in null_ge3 if x >= obs_ge3)) / (n_perm + 1)},
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    sub_audits = {
        "Mxy_V01-96": substring_null_audit(recs, 1, 96, "mxy", "Mxy_V01-96", rng, 1000),
        "Mxy_V37-96": substring_null_audit(recs, 37, 96, "mxy", "Mxy_V37-96", rng, 1000),
        "Mxy_V37-94": substring_null_audit(recs, 37, 94, "mxy", "Mxy_V37-94", rng, 1000),
        "Vxy_V01-96": substring_null_audit(recs, 1, 96, "vxy", "Vxy_V01-96", rng, 1000),
        "Vxy_V37-96": substring_null_audit(recs, 37, 96, "vxy", "Vxy_V37-96", rng, 1000),
    }

    # Inspect co-alignment of all maximal Mxy pairs in V01-96 (adjust indices to full recs!)
    coalign_all = coalignment_audit(recs, sub_audits["Mxy_V01-96"]["pairs"], rng, 1000)

    # Stride-2 (even positions P1,P3,P5 and odd positions P2,P4,P6 within each video)
    stride2_mxy_v37 = []
    stride2_vxy_v37 = []
    for v in range(37, 97):
        vr = [r for r in recs if r["v"] == v]
        for start in (0, 1):
            t_m = (vr[start]["mxy"], vr[start + 2]["mxy"], vr[start + 4]["mxy"])
            if None not in t_m:
                stride2_mxy_v37.append((v, start + 1, t_m))
            t_v = (vr[start]["vxy"], vr[start + 2]["vxy"], vr[start + 4]["vxy"])
            stride2_vxy_v37.append((v, start + 1, t_v))
    rep_s2_m = len(stride2_mxy_v37) - len({x[2] for x in stride2_mxy_v37})
    rep_s2_v = len(stride2_vxy_v37) - len({x[2] for x in stride2_vxy_v37})

    aligned_scans = {
        "Mxy_V37-96": aligned_video_pairs_scan(recs, 37, 96, "mxy", "Mxy_V37-96", rng, 500),
        "Vxy_V37-96": aligned_video_pairs_scan(recs, 37, 96, "vxy", "Vxy_V37-96", rng, 500),
        "Mxy_V01-96": aligned_video_pairs_scan(recs, 1, 96, "mxy", "Mxy_V01-96", rng, 500),
    }

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "elapsed_s": elapsed},
        "substring_audits": sub_audits,
        "coalignment_V01-96": coalign_all,
        "stride2_V37-96": {"mxy_repeats": rep_s2_m, "n_mxy": len(stride2_mxy_v37), "vxy_repeats": rep_s2_v},
        "aligned_video_pairs": aligned_scans,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 1 done in {elapsed:.2f}s")
    for k, a in sub_audits.items():
        print(f"  {k}: obs={a['observed']}")
        for nl in ["NullA_era", "NullB_12block", "NullC_within_vid"]:
            d = a[nl]
            print(f"    {nl:16s}: n_max={d['n_maximal_ge3']['z']:+.2f}(p={d['n_maximal_ge3']['p']:.3f}) | "
                  f"LCS={d['max_LCS']['z']:+.2f}(p={d['max_LCS']['p']:.3f}) | "
                  f"excess={d['sum_excess_Lminus2']['z']:+.2f}(p={d['sum_excess_Lminus2']['p']:.3f}) | "
                  f"rev3={d['n_reversed_3grams']['z']:+.2f}")
    print("Co-alignment cond Mcol:", coalign_all["summary_cond_mcol"])
    for pd in coalign_all["pairs_detail"]:
        print(f"  L={pd['L']} {pd['start1']}<->{pd['start2']}: mrs={pd['morse']} | vis1={pd['vis1']} vs vis2={pd['vis2']} | vc={pd['vcol_hits']} vr={pd['vrow_hits']} mclr={pd['mclr_hits']}")
    print("Stride-2 V37-96:", out["stride2_V37-96"])
    print("Aligned video pairs:")
    for k, v in aligned_scans.items():
        print(f"  {k}: hist={v['hist_0to6']} | ge2 z={v['ge2']['z']:+.2f}(p={v['ge2']['p']:.3f}) | ge3 z={v['ge3']['z']:+.2f}(p={v['ge3']['p']:.3f})")


if __name__ == "__main__":
    main()

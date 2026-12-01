#!/usr/bin/env python3
"""
Arcus Grid Round 12 - Track 1: Mrow Lag P=2 Within-Era Audit, Step Mod 6 & Causal Forecast
Seed: 20261226
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round12/arcus_r12_track1_results.json")
SEED = 20261226

ROWS = list("123456")


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def within_era_lag_audit(recs, rng, n_perms=2000):
    """Test P=1..12 with 2000 within-era (V01-36 and V37-96 separately) video-order perms."""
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
    }

    early_idxs = list(range(36))
    late_idxs = list(range(36, 96))
    res = {}

    for cname, fn in channels.items():
        vid_seqs = [[fn(r) for r in by_v[v]] for v in range(1, 97)]
        vid_cnts = [Counter(x for x in seq if x is not None) for seq in vid_seqs]
        vid_sums = [sum(c.values()) for c in vid_cnts]

        al_h = [[0] * 96 for _ in range(96)]
        al_t = [[0] * 96 for _ in range(96)]
        ms_h = [[0] * 96 for _ in range(96)]
        ms_t = [[0] * 96 for _ in range(96)]
        for i in range(96):
            for j in range(i + 1, 96):
                ah = at = 0
                for a, b in zip(vid_seqs[i], vid_seqs[j]):
                    if a is not None and b is not None:
                        at += 1
                        if a == b:
                            ah += 1
                mh = sum((vid_cnts[i] & vid_cnts[j]).values())
                mt = min(vid_sums[i], vid_sums[j])
                al_h[i][j] = al_h[j][i] = ah
                al_t[i][j] = al_t[j][i] = at
                ms_h[i][j] = ms_h[j][i] = mh
                ms_t[i][j] = ms_t[j][i] = mt

        def eval_era_curves(e_ord, l_ord, max_p=12):
            curves = {"early_al": [], "early_ms": [], "late_al": [], "late_ms": [], "pooled_al": [], "pooled_ms": []}
            for P in range(1, max_p + 1):
                eah = eat = emh = emt = 0
                for k in range(len(e_ord) - P):
                    v1, v2 = e_ord[k], e_ord[k + P]
                    eah += al_h[v1][v2]
                    eat += al_t[v1][v2]
                    emh += ms_h[v1][v2]
                    emt += ms_t[v1][v2]
                lah = lat = lmh = lmt = 0
                for k in range(len(l_ord) - P):
                    v1, v2 = l_ord[k], l_ord[k + P]
                    lah += al_h[v1][v2]
                    lat += al_t[v1][v2]
                    lmh += ms_h[v1][v2]
                    lmt += ms_t[v1][v2]
                curves["early_al"].append(eah / eat)
                curves["early_ms"].append(emh / emt)
                curves["late_al"].append(lah / lat)
                curves["late_ms"].append(lmh / lmt)
                curves["pooled_al"].append((eah + lah) / (eat + lat))
                curves["pooled_ms"].append((emh + lmh) / (emt + lmt))
            return curves

        obs = eval_era_curves(early_idxs, late_idxs, 12)
        ew = list(early_idxs)
        lw = list(late_idxs)
        nls = {k: [[] for _ in range(12)] for k in obs}
        for _ in range(n_perms):
            rng.shuffle(ew)
            rng.shuffle(lw)
            c = eval_era_curves(ew, lw, 12)
            for k, arr in c.items():
                for p_i in range(12):
                    nls[k][p_i].append(arr[p_i])

        chan_out = {}
        max_p = 12 if cname == "Mrow" else 6
        for k in obs:
            chan_out[k] = {}
            for p_i in range(max_p):
                o = obs[k][p_i]
                nl = nls[k][p_i]
                mu = sum(nl) / len(nl)
                sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
                z = (o - mu) / sd if sd > 0 else 0.0
                p2 = (sum(1 for x in nl if abs(x - mu) >= abs(o - mu)) + 1) / (len(nl) + 1)
                chan_out[k][f"P={p_i + 1}"] = {
                    "obs": round(o, 4),
                    "null": round(mu, 4),
                    "z": round(z, 3),
                    "p_two": round(p2, 4),
                }
        res[cname] = chan_out
    return res


def mrow_event_autocorr_and_mod6(recs, rng, n_perms=2000):
    """Event-level autocorrelation d=1..24 + (Mrow(v+P,p)-Mrow(v,p)) mod 6 + pos breakdown."""
    seq = [None if (r["video"] == 95 and r["position"] == 6) else ROWS.index(r["morse"][1]) for r in recs]
    by_v = [seq[v * 6 : (v + 1) * 6] for v in range(96)]

    # Precompute within-era pairs for d=1..24
    def autocorr(s, lo_vid, hi_vid, max_d=24):
        lo_i = lo_vid * 6
        hi_i = hi_vid * 6
        out = []
        for d in range(1, max_d + 1):
            hits = tot = 0
            for i in range(lo_i, hi_i - d):
                a, b = s[i], s[i + d]
                if a is not None and b is not None:
                    tot += 1
                    if a == b:
                        hits += 1
            out.append(hits / tot)
        return out

    obs_all = autocorr(seq, 0, 96, 24)
    obs_e = autocorr(seq, 0, 36, 24)
    obs_l = autocorr(seq, 36, 96, 24)

    nl_all = [[] for _ in range(24)]
    nl_e = [[] for _ in range(24)]
    nl_l = [[] for _ in range(24)]
    early_v = list(range(36))
    late_v = list(range(36, 96))
    for _ in range(n_perms):
        rng.shuffle(early_v)
        rng.shuffle(late_v)
        s_sh = []
        for v in early_v + late_v:
            blk = list(by_v[v])
            rng.shuffle(blk)
            s_sh.extend(blk)
        ca = autocorr(s_sh, 0, 96, 24)
        ce = autocorr(s_sh, 0, 36, 24)
        cl = autocorr(s_sh, 36, 96, 24)
        for d in range(24):
            nl_all[d].append(ca[d])
            nl_e[d].append(ce[d])
            nl_l[d].append(cl[d])

    def fmt_curve(obs_c, nl_c):
        out = {}
        for d in range(24):
            nl = nl_c[d]
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            out[f"d={d + 1}"] = {"obs": round(obs_c[d], 4), "null": round(mu, 4), "z": round((obs_c[d] - mu) / sd, 3) if sd > 0 else 0.0}
        return out

    # Step diff mod 6 and 6x6 at P=1, P=2 (within-era pooled) + pos breakdown for P=2
    mod6_res = {}
    for P in [1, 2]:
        diffs = Counter()
        trans = [[0] * 6 for _ in range(6)]
        pos_hits = [0] * 6
        pos_tots = [0] * 6
        for lo, hi in [(0, 36), (36, 96)]:
            for v in range(lo, hi - P):
                for p in range(6):
                    a, b = by_v[v][p], by_v[v + P][p]
                    if a is not None and b is not None:
                        diffs[(b - a) % 6] += 1
                        trans[a][b] += 1
                        pos_tots[p] += 1
                        if a == b:
                            pos_hits[p] += 1
        # Expected under same-era permutation (shuffling videos within era)
        nl_diff = defaultdict(list)
        ew, lw = list(range(36)), list(range(36, 96))
        for _ in range(1000):
            rng.shuffle(ew)
            rng.shuffle(lw)
            dc = [0] * 6
            for seq_v in (ew, lw):
                for idx in range(len(seq_v) - P):
                    v1, v2 = seq_v[idx], seq_v[idx + P]
                    for p in range(6):
                        a, b = by_v[v1][p], by_v[v2][p]
                        if a is not None and b is not None:
                            dc[(b - a) % 6] += 1
            for k in range(6):
                nl_diff[k].append(dc[k])
        diff_stats = {}
        for k in range(6):
            nl = nl_diff[k]
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            diff_stats[f"mod6={k}"] = {"obs": diffs[k], "null": round(mu, 2), "z": round((diffs[k] - mu) / sd, 3) if sd > 0 else 0.0}
        mod6_res[f"P={P}"] = {
            "diff_mod6": diff_stats,
            "trans_6x6": trans,
            "pos_1_to_6_match": [f"{pos_hits[p]}/{pos_tots[p]} ({pos_hits[p]/pos_tots[p]:.3f})" for p in range(6)],
        }

    return {
        "event_autocorr_d1_24": {
            "all": fmt_curve(obs_all, nl_all),
            "V01_36": fmt_curve(obs_e, nl_e),
            "V37_96": fmt_curve(obs_l, nl_l),
        },
        "within_era_step_mod6": mod6_res,
    }


def forward_mrow_forecast(recs):
    """Strict past-only V13-96 forecast of Mrow(v, p) (n=503 strict) using marginal & Mrow(v-2,p)/(v-1,p)."""
    by_v = [[None if (r["video"] == 95 and r["position"] == 6) else ROWS.index(r["morse"][1]) for r in recs[v * 6 : (v + 1) * 6]] for v in range(96)]

    def run_cfg(online=False, lam=1.0, lag=2, boost=1.0, conc=0.5):
        events = []
        for tv in range(12, 96):  # V13..96 (0-based 12..95)
            bk = tv // 12
            train_end_vid = tv if online else bk * 12
            cnt = [0.0] * 6
            tot = 0.0
            for rv in range(train_end_vid):
                w = (lam ** (tv - rv - 1)) if online else 1.0
                for val in by_v[rv]:
                    if val is not None:
                        cnt[val] += w
                        tot += w
            pm = [(cnt[c] + conc) / (tot + 6.0 * conc) for c in range(6)]
            for p in range(6):
                tgt = by_v[tv][p]
                if tgt is None:
                    continue
                ref = by_v[tv - lag][p] if tv >= lag else None
                raw = [pm[c] * (boost if (ref is not None and c == ref) else 1.0) for c in range(6)]
                s = sum(raw)
                ps = [x / s for x in raw]
                pred = max(range(6), key=lambda c: (ps[c], -c))
                events.append({"video": tv + 1, "hit": 1 if pred == tgt else 0, "ll": -math.log2(ps[tgt])})
        return events

    def eval_pair(base, cand):
        n = len(base)
        bh = sum(e["hit"] for e in base)
        ch = sum(e["hit"] for e in cand)
        bll = sum(e["ll"] for e in base) / n
        cll = sum(e["ll"] for e in cand) / n
        vd = defaultdict(float)
        vn = defaultdict(int)
        for b, c in zip(base, cand):
            vd[b["video"]] += b["ll"] - c["ll"]
            vn[b["video"]] += 1
        vals = [vd[v] / vn[v] for v in sorted(vd)]
        mv = sum(vals) / len(vals)
        var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1)
        se = math.sqrt(var / len(vals))
        z = mv / se if se > 0 else 0.0
        return {"n": n, "hits": ch, "acc": round(ch / n, 4), "delta_hits": ch - bh, "ll": round(cll, 5), "gain_bits": round(bll - cll, 5), "cluster_z": round(z, 3)}

    blk_base = run_cfg(online=False, lam=1.0, lag=2, boost=1.0)
    onl_base = run_cfg(online=True, lam=0.95, lag=2, boost=1.0)
    res = {"block_marginal": eval_pair(blk_base, blk_base), "online_lam095_marginal": eval_pair(blk_base, onl_base)}
    for lag in [1, 2]:
        for b in [1.25, 1.5, 2.0]:
            ev_blk = run_cfg(online=False, lam=1.0, lag=lag, boost=b)
            ev_onl = run_cfg(online=True, lam=0.95, lag=lag, boost=b)
            res[f"blk_lag{lag}_b{b}_vs_blk"] = eval_pair(blk_base, ev_blk)
            res[f"onl095_lag{lag}_b{b}_vs_onl095"] = eval_pair(onl_base, ev_onl)
    return res


def main():
    rng = random.Random(SEED)
    recs = load_records()
    we = within_era_lag_audit(recs, rng, n_perms=2000)
    ac = mrow_event_autocorr_and_mod6(recs, rng, n_perms=2000)
    fw = forward_mrow_forecast(recs)

    out = {
        "seed": SEED,
        "within_era_video_lag_audit": we,
        "mrow_event_autocorr_and_mod6": ac,
        "forward_mrow_v13_96_strict503": fw,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 12 Track 1 Summary ===")
    print("Within-era Mrow P=1..6 (aligned):")
    for reg in ["early_al", "late_al", "pooled_al"]:
        print(f"  {reg:10s}:", {f"P={i}": (we['Mrow'][reg][f'P={i}']['obs'], we['Mrow'][reg][f'P={i}']['z']) for i in range(1, 7)})
    print("Within-era Mrow P=1..6 (multiset):")
    for reg in ["early_ms", "late_ms", "pooled_ms"]:
        print(f"  {reg:10s}:", {f"P={i}": (we['Mrow'][reg][f'P={i}']['obs'], we['Mrow'][reg][f'P={i}']['z']) for i in range(1, 7)})
    print("\nMrow step diff mod 6:")
    print("  P=1:", ac["within_era_step_mod6"]["P=1"]["diff_mod6"])
    print("  P=2:", ac["within_era_step_mod6"]["P=2"]["diff_mod6"])
    print("  P=2 pos breakdown:", ac["within_era_step_mod6"]["P=2"]["pos_1_to_6_match"])
    print("\nEvent autocorr top |z| in d=1..24 (all):", sorted(ac["event_autocorr_d1_24"]["all"].items(), key=lambda kv: -abs(kv[1]["z"]))[:5])
    print("\nForward Mrow V13-96 (strict 503):", fw)


if __name__ == "__main__":
    main()

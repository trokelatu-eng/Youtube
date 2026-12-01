#!/usr/bin/env python3
"""
Arcus Grid Round 10 - Track 2: Vclr & Mclr Self-Avoidance, 7x7 Transitions, 3-Bit Dynamics & Markov-1 Prediction
Seed: 20261218
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round10/arcus_r10_track2_results.json")
SEED = 20261218

CLRS = ["R", "O", "Y", "G", "B", "I", "V"]
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def self_avoidance_diagnostics(seq, vids, label, rng, n_perms=2000):
    """Split lag=1..6 same-color rate into same-video vs cross-video, plus per-video unique colors."""
    n = len(seq)
    lag_res = {}
    for lag in range(1, 7):
        same_v_idx = [(i, i + lag) for i in range(n - lag) if vids[i] == vids[i + lag] and seq[i] != "?" and seq[i + lag] != "?"]
        cross_v_idx = [(i, i + lag) for i in range(n - lag) if vids[i] != vids[i + lag] and seq[i] != "?" and seq[i + lag] != "?"]
        obs_sv = sum(1 for i, j in same_v_idx if seq[i] == seq[j])
        obs_cv = sum(1 for i, j in cross_v_idx if seq[i] == seq[j])
        obs_all = obs_sv + obs_cv
        lag_res[f"lag={lag}"] = {
            "same_vid": {"obs": obs_sv, "n": len(same_v_idx), "rate": round(obs_sv / len(same_v_idx), 4) if same_v_idx else None},
            "cross_vid": {"obs": obs_cv, "n": len(cross_v_idx), "rate": round(obs_cv / len(cross_v_idx), 4) if cross_v_idx else None},
            "all": {"obs": obs_all, "n": len(same_v_idx) + len(cross_v_idx)},
        }

    # Full-6 identified videos unique count
    by_vid = defaultdict(list)
    for v, c in zip(vids, seq):
        by_vid[v].append(c)
    full_vids = [v for v in sorted(by_vid) if "?" not in by_vid[v]]
    obs_uniq = sum(len(set(by_vid[v])) for v in full_vids) / len(full_vids)

    # 2000 global multiset permutations preserving exact '?' indices
    valid_pos = [i for i, c in enumerate(seq) if c != "?"]
    valid_vals = [seq[i] for i in valid_pos]
    s_work = list(seq)

    null_sv = {lag: [] for lag in range(1, 7)}
    null_cv = {lag: [] for lag in range(1, 7)}
    null_uniq = []
    # Precompute pair index lists
    sv_pairs = {lag: [(i, i + lag) for i in range(n - lag) if vids[i] == vids[i + lag] and seq[i] != "?" and seq[i + lag] != "?"] for lag in range(1, 7)}
    cv_pairs = {lag: [(i, i + lag) for i in range(n - lag) if vids[i] != vids[i + lag] and seq[i] != "?" and seq[i + lag] != "?"] for lag in range(1, 7)}

    for _ in range(n_perms):
        rng.shuffle(valid_vals)
        for idx, val in zip(valid_pos, valid_vals):
            s_work[idx] = val
        for lag in range(1, 7):
            null_sv[lag].append(sum(1 for i, j in sv_pairs[lag] if s_work[i] == s_work[j]))
            null_cv[lag].append(sum(1 for i, j in cv_pairs[lag] if s_work[i] == s_work[j]))
        u = 0
        for v in full_vids:
            base = (v - 1) * 6
            u += len(set(s_work[base:base + 6]))
        null_uniq.append(u / len(full_vids))

    def sum_nl(obs, nl):
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        z = (obs - mu) / sd if sd > 0 else 0.0
        return round(mu, 3), round(z, 3)

    for lag in range(1, 7):
        k = f"lag={lag}"
        mu_s, zs = sum_nl(lag_res[k]["same_vid"]["obs"], null_sv[lag])
        mu_c, zc = sum_nl(lag_res[k]["cross_vid"]["obs"], null_cv[lag])
        lag_res[k]["same_vid"]["null_mean"] = mu_s
        lag_res[k]["same_vid"]["z"] = zs
        lag_res[k]["cross_vid"]["null_mean"] = mu_c
        lag_res[k]["cross_vid"]["z"] = zc

    mu_u, zu = sum_nl(obs_uniq, null_uniq)
    return {
        "label": label,
        "n_full_videos_without_q": len(full_vids),
        "obs_mean_unique_per_video": round(obs_uniq, 4),
        "null_mean_unique_per_video": mu_u,
        "z_unique_per_video": zu,
        "lags": lag_res,
    }


def transition_residuals(pairs, name):
    """Compute 7x7 transition matrix and Pearson residuals."""
    n = len(pairs)
    row_c = Counter(a for a, _ in pairs)
    col_c = Counter(b for _, b in pairs)
    joint = Counter(pairs)
    mat = {}
    anomalies = []
    chi2 = 0.0
    for a in CLRS:
        mat[a] = {}
        ra = row_c[a]
        for b in CLRS:
            cb = col_c[b]
            obs = joint[(a, b)]
            exp = ra * cb / n if n else 0.0
            # Haberman adjusted residual
            denom = math.sqrt(exp * (1.0 - ra / n) * (1.0 - cb / n)) if exp > 0 and ra < n and cb < n else 0.0
            z = (obs - exp) / denom if denom > 0 else 0.0
            if exp > 0:
                chi2 += ((obs - exp) ** 2) / exp
            mat[a][b] = {"O": obs, "E": round(exp, 2), "z": round(z, 2)}
            if abs(z) >= 2.0:
                anomalies.append({"pair": f"{a}->{b}", "O": obs, "E": round(exp, 2), "z": round(z, 2), "xor": CLR_INT[a] ^ CLR_INT[b]})
    anomalies.sort(key=lambda x: -abs(x["z"]))
    return {"name": name, "n": n, "chi2_36df": round(chi2, 2), "anomalies_abs_z_ge_2": anomalies, "matrix": mat}


def three_bit_dynamics(seq, label, rng, n_perms=2000):
    """Autocorrelation / stay rates of b2, b1, b0, g=(c>>1), plus g-matrix & run lengths."""
    n = len(seq)
    valid_pos = [i for i, c in enumerate(seq) if c != "?"]
    vals = [CLR_INT[c] if c != "?" else None for c in seq]

    def bit_lag_stats(vlist):
        out = {}
        for bname, fn in [
            ("b2_ms", lambda x: (x >> 2) & 1),
            ("b1_mid", lambda x: (x >> 1) & 1),
            ("b0_lsb", lambda x: x & 1),
            ("g_upper2", lambda x: x >> 1),
        ]:
            out[bname] = {}
            for lag in range(1, 9):
                same = tot = 0
                for i in range(n - lag):
                    a, b = vlist[i], vlist[i + lag]
                    if a is not None and b is not None:
                        tot += 1
                        if fn(a) == fn(b):
                            same += 1
                out[bname][lag] = same / tot if tot else 0.0
        return out

    obs_lags = bit_lag_stats(vals)

    # Constant-g run lengths (breaking at '?')
    def g_runs(vlist):
        runs = Counter()
        cur = None
        rlen = 0
        for x in vlist:
            if x is None:
                if rlen > 0:
                    runs[min(rlen, 4)] += 1
                cur = None
                rlen = 0
            else:
                g = x >> 1
                if g == cur:
                    rlen += 1
                else:
                    if rlen > 0:
                        runs[min(rlen, 4)] += 1
                    cur = g
                    rlen = 1
        if rlen > 0:
            runs[min(rlen, 4)] += 1
        return runs

    obs_runs = g_runs(vals)
    # 4x4 transition of g
    g_pairs = [(vals[i] >> 1, vals[i + 1] >> 1) for i in range(n - 1) if vals[i] is not None and vals[i + 1] is not None]
    g_trans = defaultdict(Counter)
    for ga, gb in g_pairs:
        g_trans[str(ga)][str(gb)] += 1

    # 2000 global multiset perms
    v_work = list(vals)
    valid_ints = [vals[i] for i in valid_pos]
    null_lags = {bn: {lag: [] for lag in range(1, 9)} for bn in obs_lags}
    null_runs = {k: [] for k in [1, 2, 3, 4]}
    for _ in range(n_perms):
        rng.shuffle(valid_ints)
        for idx, iv in zip(valid_pos, valid_ints):
            v_work[idx] = iv
        nl = bit_lag_stats(v_work)
        for bn, d in nl.items():
            for lag, rate in d.items():
                null_lags[bn][lag].append(rate)
        nr = g_runs(v_work)
        for k in [1, 2, 3, 4]:
            null_runs[k].append(nr[k])

    lag_summary = {}
    for bn, d in obs_lags.items():
        lag_summary[bn] = {}
        for lag, obs_r in d.items():
            nl = null_lags[bn][lag]
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            z = (obs_r - mu) / sd if sd > 0 else 0.0
            lag_summary[bn][f"lag={lag}"] = {"obs_stay": round(obs_r, 4), "null_mean": round(mu, 4), "z": round(z, 3)}

    run_summary = {}
    for k in [1, 2, 3, 4]:
        nl = null_runs[k]
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        z = (obs_runs[k] - mu) / sd if sd > 0 else 0.0
        run_summary[f"len_{k}{'+' if k == 4 else ''}"] = {"obs": obs_runs[k], "null_mean": round(mu, 2), "z": round(z, 3)}

    return {
        "label": label,
        "stay_rates_by_lag": lag_summary,
        "g_4x4_transitions": {k: dict(v) for k, v in sorted(g_trans.items())},
        "g_run_lengths": run_summary,
    }


def mi_perm_test(xs, ys, rng, n_perms=1000):
    n = len(xs)
    def calc_mi(a, b):
        ca = Counter(a)
        cb = Counter(b)
        cab = Counter(zip(a, b))
        return sum((c / n) * math.log2((c / n) / ((ca[x] / n) * (cb[y] / n))) for (x, y), c in cab.items())

    obs = calc_mi(xs, ys)
    xw = list(xs)
    nulls = []
    for _ in range(n_perms):
        rng.shuffle(xw)
        nulls.append(calc_mi(xw, ys))
    mu = sum(nulls) / n_perms
    sd = math.sqrt(sum((u - mu) ** 2 for u in nulls) / n_perms)
    z = (obs - mu) / sd if sd > 0 else 0.0
    p = (sum(1 for u in nulls if u >= obs) + 1) / (n_perms + 1)
    return {"n": n, "obs_bits": round(obs, 5), "excess_bits": round(obs - mu, 5), "z": round(z, 3), "p": round(p, 4)}


def forward_color_markov(recs, is_vclr=True):
    """Strict past-only V1..12k -> V(12k+1)..12(k+1) forward prediction on V13..96."""
    seq = [r["visual"][2] if is_vclr else r["morse"][2] for r in recs]
    vids = [r["video"] for r in recs]
    poss = [r["position"] for r in recs]

    def run_cfg(mode="marg", conc=5.0, seen_pen=1.0):
        events = []
        for bk in range(1, 8):
            train_end = bk * 12 * 6
            test_start = train_end
            test_end = (bk + 1) * 12 * 6

            marg_c = Counter(c for c in seq[:train_end] if c != "?")
            tot_m = sum(marg_c.values())
            p_marg = {c: (marg_c[c] + 0.5) / (tot_m + 3.5) for c in CLRS}

            trans_c = defaultdict(Counter)
            for i in range(1, train_end):
                if seq[i - 1] != "?" and seq[i] != "?":
                    trans_c[seq[i - 1]][seq[i]] += 1

            for i in range(test_start, test_end):
                tgt = seq[i]
                if tgt == "?":
                    continue
                if mode == "marg":
                    p = dict(p_marg)
                else:
                    prev_c = seq[i - 1]
                    if prev_c == "?":
                        p = dict(p_marg)
                    else:
                        tc = trans_c[prev_c]
                        tot_t = sum(tc.values())
                        p = {c: (tc[c] + conc * p_marg[c]) / (tot_t + conc) for c in CLRS}
                    if seen_pen < 1.0:
                        pos = poss[i]
                        earlier = {seq[i - d] for d in range(1, pos) if seq[i - d] != "?"}
                        raw = {c: p[c] * (seen_pen if c in earlier else 1.0) for c in CLRS}
                        s = sum(raw.values())
                        p = {c: raw[c] / s for c in CLRS}
                pred = max(CLRS, key=lambda c: (p[c], -CLRS.index(c)))
                events.append({"video": vids[i], "hit": 1 if pred == tgt else 0, "ll": -math.log2(p[tgt])})
        return events

    base = run_cfg(mode="marg")
    out = {}
    for name, kw in [
        ("marginal", dict(mode="marg")),
        ("markov1_conc2", dict(mode="m1", conc=2.0, seen_pen=1.0)),
        ("markov1_conc5", dict(mode="m1", conc=5.0, seen_pen=1.0)),
        ("markov1_conc10", dict(mode="m1", conc=10.0, seen_pen=1.0)),
        ("markov1_conc5_excl05", dict(mode="m1", conc=5.0, seen_pen=0.5)),
        ("markov1_conc5_excl07", dict(mode="m1", conc=5.0, seen_pen=0.7)),
    ]:
        ev = run_cfg(**kw)
        n = len(ev)
        bh = sum(e["hit"] for e in base)
        ch = sum(e["hit"] for e in ev)
        bll = sum(e["ll"] for e in base) / n
        cll = sum(e["ll"] for e in ev) / n
        vd = defaultdict(float)
        vn = defaultdict(int)
        for b, c in zip(base, ev):
            vd[b["video"]] += b["ll"] - c["ll"]
            vn[b["video"]] += 1
        vals = [vd[v] / vn[v] for v in sorted(vd)]
        mv = sum(vals) / len(vals)
        var = sum((x - mv) ** 2 for x in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        se = math.sqrt(var / len(vals)) if len(vals) else 0.0
        z = mv / se if se > 0 else 0.0
        out[name] = {
            "n": n,
            "hits": ch,
            "acc": round(ch / n, 4),
            "delta_hits": ch - bh,
            "ll": round(cll, 5),
            "gain_bits": round(bll - cll, 5),
            "cluster_z": round(z, 3),
        }
    return out


def main():
    rng = random.Random(SEED)
    recs = load_records()
    vids = [r["video"] for r in recs]
    vclr = [r["visual"][2] for r in recs]
    mclr = [r["morse"][2] for r in recs]

    sa_vclr = self_avoidance_diagnostics(vclr, vids, "Vclr", rng, 2000)
    sa_mclr = self_avoidance_diagnostics(mclr, vids, "Mclr", rng, 2000)

    # 7x7 transition residuals
    v_all = [(vclr[i], vclr[i + 1]) for i in range(575)]
    v_within = [(vclr[i], vclr[i + 1]) for i in range(575) if vids[i] == vids[i + 1]]
    v_across = [(vclr[i], vclr[i + 1]) for i in range(575) if vids[i] != vids[i + 1]]
    v_early = [(vclr[i], vclr[i + 1]) for i in range(575) if vids[i] <= 36 and vids[i + 1] <= 36]
    v_late = [(vclr[i], vclr[i + 1]) for i in range(575) if vids[i] >= 37 and vids[i + 1] >= 37]

    m_all = [(mclr[i], mclr[i + 1]) for i in range(575) if mclr[i] != "?" and mclr[i + 1] != "?"]
    m_within = [(mclr[i], mclr[i + 1]) for i in range(575) if vids[i] == vids[i + 1] and mclr[i] != "?" and mclr[i + 1] != "?"]
    m_across = [(mclr[i], mclr[i + 1]) for i in range(575) if vids[i] != vids[i + 1] and mclr[i] != "?" and mclr[i + 1] != "?"]

    trans_res = {
        "Vclr_all575": transition_residuals(v_all, "Vclr_all575"),
        "Vclr_within480": transition_residuals(v_within, "Vclr_within480"),
        "Vclr_across95": transition_residuals(v_across, "Vclr_across95"),
        "Vclr_V01_36": transition_residuals(v_early, "Vclr_V01_36"),
        "Vclr_V37_96": transition_residuals(v_late, "Vclr_V37_96"),
        "Mclr_all": transition_residuals(m_all, "Mclr_all"),
        "Mclr_within": transition_residuals(m_within, "Mclr_within"),
        "Mclr_across": transition_residuals(m_across, "Mclr_across"),
    }

    bit_vclr = three_bit_dynamics(vclr, "Vclr", rng, 2000)
    bit_mclr = three_bit_dynamics(mclr, "Mclr", rng, 2000)

    # Cross-channel MI of Vclr_g and Vclr_b0 (using strict 563 for clean Mcol/Mrow/Mclr comparison)
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    vg = [str(CLR_INT[r["visual"][2]] >> 1) for r in strict]
    vb0 = [str(CLR_INT[r["visual"][2]] & 1) for r in strict]
    targets = {
        "Mcol": [r["morse"][0] for r in strict],
        "Mrow": [r["morse"][1] for r in strict],
        "Mclr": [r["morse"][2] for r in strict],
        "Mclr_g": [str(CLR_INT[r["morse"][2]] >> 1) for r in strict],
        "Mclr_b0": [str(CLR_INT[r["morse"][2]] & 1) for r in strict],
        "Vcol": [r["visual"][0] for r in strict],
        "Vrow": [r["visual"][1] for r in strict],
        "pos": [str(r["position"]) for r in strict],
        "era_V37": ["E" if r["video"] <= 36 else "L" for r in strict],
    }
    cross_mi = {"Vclr_g": {}, "Vclr_b0": {}}
    for tname, tvals in targets.items():
        cross_mi["Vclr_g"][tname] = mi_perm_test(vg, tvals, rng, 1000)
        cross_mi["Vclr_b0"][tname] = mi_perm_test(vb0, tvals, rng, 1000)

    fwd_vclr = forward_color_markov(recs, is_vclr=True)
    fwd_mclr = forward_color_markov(recs, is_vclr=False)

    out = {
        "seed": SEED,
        "self_avoidance": {"Vclr": sa_vclr, "Mclr": sa_mclr},
        "transition_residuals": trans_res,
        "three_bit_dynamics": {"Vclr": bit_vclr, "Mclr": bit_mclr},
        "cross_channel_mi_strict563": cross_mi,
        "forward_prediction_v13_96": {"Vclr": fwd_vclr, "Mclr": fwd_mclr},
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 10 Track 2 Summary ===")
    for name, sa in [("Vclr", sa_vclr), ("Mclr", sa_mclr)]:
        print(f"\n[{name}] unique/vid={sa['obs_mean_unique_per_video']} vs null {sa['null_mean_unique_per_video']} (z={sa['z_unique_per_video']})")
        for lag, d in sa["lags"].items():
            print(f"  {lag}: same_vid={d['same_vid']['obs']}/{d['same_vid']['n']} (z={d['same_vid']['z']:+.2f}) | cross_vid={d['cross_vid']['obs']}/{d['cross_vid']['n']} (z={d['cross_vid']['z']:+.2f})")
    print("\nVclr top anomalies (all575):", trans_res["Vclr_all575"]["anomalies_abs_z_ge_2"])
    print("Vclr across95 anomalies:", trans_res["Vclr_across95"]["anomalies_abs_z_ge_2"])
    print("Mclr top anomalies (all):", trans_res["Mclr_all"]["anomalies_abs_z_ge_2"])
    print("\nVclr 3-bit stay rates (lag=1..4):")
    for bn in ["b2_ms", "b1_mid", "b0_lsb", "g_upper2"]:
        print(" ", bn, {l: bit_vclr["stay_rates_by_lag"][bn][l] for l in ["lag=1", "lag=2", "lag=3", "lag=4"]})
    print("Vclr g_run_lengths:", bit_vclr["g_run_lengths"])
    print("Vclr forward V13-96:", fwd_vclr)
    print("Mclr forward V13-96:", fwd_mclr)


if __name__ == "__main__":
    main()

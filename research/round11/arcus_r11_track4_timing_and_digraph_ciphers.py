#!/usr/bin/env python3
"""
Arcus Grid Round 11 - Track 4: Timing Side-Channel Audit, Multi-Info Decomposition & Base-36/Playfair Checks
Seed: 20261225
"""

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round11/arcus_r11_track4_results.json")
SEED = 20261225

MCOLS = list("ABCDEF")
ROWS = list("123456")

# Standard ITU Morse dot-unit duration of each symbol (dit=1, dah=3, intra-char gap=1)
ITU_CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "R": ".-.", "O": "---", "Y": "-.--", "G": "--.", "I": "..", "V": "...-",
    "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....",
}
ITU_UNITS = {k: sum(1 if ch == "." else 3 for ch in v) + (len(v) - 1) for k, v in ITU_CODE.items()}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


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
    if ssw == 0:
        return 0.0
    return (ssb / (k - 1)) / (ssw / (n - k))


def timing_side_channel_audit(recs, rng, n_perms=1000):
    # dom_all flags for S_hit vs S_miss
    by_vxy = defaultdict(Counter)
    for r in recs:
        by_vxy[r["visual"][:2]][r["morse"][0]] += 1
    dom = {vx: max(MCOLS, key=lambda m: (c[m], -MCOLS.index(m))) for vx, c in by_vxy.items()}
    mv_cnt = Counter((r["morse"], r["visual"]) for r in recs)

    # Check missing timing fields
    n_missing_img = sum(1 for r in recs if r.get("image_sample_s") is None)
    n_missing_ms = sum(1 for r in recs if r.get("morse_start_s") is None)
    n_missing_me = sum(1 for r in recs if r.get("morse_end_s") is None)

    valid_dur_rows = []
    for r in recs:
        if r.get("morse_start_s") is not None and r.get("morse_end_s") is not None and "?" not in r["morse"]:
            dots = sum(ITU_UNITS[ch] for ch in r["morse"]) + 6  # 2 inter-char gaps of 3 units
            dur = float(r["morse_end_s"]) - float(r["morse_start_s"])
            off = (float(r["image_sample_s"]) - float(r["morse_start_s"])) if r.get("image_sample_s") is not None else None
            valid_dur_rows.append((r, dur, dots, off))

    # OLS fit dur ~ a * dots + b
    xs = [x[2] for x in valid_dur_rows]
    ys = [x[1] for x in valid_dur_rows]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    intercept = my - slope * mx

    dur_events = []
    for r, dur, dots, off in valid_dur_rows:
        res_dur = dur - (slope * dots + intercept)
        dur_events.append({
            "r": r,
            "res_dur": res_dur,
            "vis_morse_offset": off,
            "era": "E" if r["video"] <= 36 else "L",
            "hit_flag": "hit" if r["morse"][0] == dom[r["visual"][:2]] else "miss",
            "rep_flag": "rep" if mv_cnt[(r["morse"], r["visual"])] >= 2 else "sing",
            "Mcol": r["morse"][0],
            "Vcol": r["visual"][0],
            "Vclr": r["visual"][2],
            "Mclr": r["morse"][2],
        })

    # Adjacent within-video inter_morse_gap & vis_step
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)
    gap_events = []
    for v in range(1, 97):
        items = by_v[v]
        for a, b in zip(items[:-1], items[1:]):
            if a.get("morse_end_s") is not None and b.get("morse_start_s") is not None:
                gap = float(b["morse_start_s"]) - float(a["morse_end_s"])
                vstep = (float(b["image_sample_s"]) - float(a["image_sample_s"])) if (a.get("image_sample_s") is not None and b.get("image_sample_s") is not None) else None
                gap_events.append({
                    "gap": gap,
                    "vstep": vstep,
                    "era": "E" if v <= 36 else "L",
                    "hit_flag": "hit" if b["morse"][0] == dom[b["visual"][:2]] else "miss",
                    "rep_flag": "rep" if mv_cnt[(b["morse"], b["visual"])] >= 2 else "sing",
                    "Mcol": b["morse"][0],
                    "Vcol": b["visual"][0],
                    "Vclr": b["visual"][2],
                    "Mclr": b["morse"][2],
                })

    def test_assoc(vals, groups):
        obs_f = anova_f(vals, groups)
        gw = list(groups)
        null_fs = []
        for _ in range(n_perms):
            rng.shuffle(gw)
            null_fs.append(anova_f(vals, gw))
        mu = sum(null_fs) / len(null_fs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in null_fs) / len(null_fs))
        p = (sum(1 for x in null_fs if x >= obs_f) + 1) / (len(null_fs) + 1)
        z = (obs_f - mu) / sd if sd > 0 else 0.0
        # Also include group means for binary/small groups
        gmeans = {}
        for v, g in zip(vals, groups):
            gmeans.setdefault(g, []).append(v)
        gm_str = {g: round(sum(vs) / len(vs), 5) for g, vs in sorted(gmeans.items())}
        return {"n": len(vals), "F": round(obs_f, 3), "z": round(z, 3), "p": round(p, 4), "group_means": gm_str}

    factors = ["era", "hit_flag", "rep_flag", "Mcol", "Vcol", "Vclr", "Mclr"]
    assoc = {"residual_dur": {}, "vis_morse_offset": {}, "inter_morse_gap": {}, "vis_step": {}}

    res_durs = [e["res_dur"] for e in dur_events]
    off_rows = [e for e in dur_events if e["vis_morse_offset"] is not None]
    offs = [e["vis_morse_offset"] for e in off_rows]
    gaps = [e["gap"] for e in gap_events]
    vstep_rows = [e for e in gap_events if e["vstep"] is not None]
    vsteps = [e["vstep"] for e in vstep_rows]

    for fac in factors:
        assoc["residual_dur"][fac] = test_assoc(res_durs, [e[fac] for e in dur_events])
        assoc["vis_morse_offset"][fac] = test_assoc(offs, [e[fac] for e in off_rows])
        assoc["inter_morse_gap"][fac] = test_assoc(gaps, [e[fac] for e in gap_events])
        assoc["vis_step"][fac] = test_assoc(vsteps, [e[fac] for e in vstep_rows])

    return {
        "missing_counts": {"image_sample_s": n_missing_img, "morse_start_s": n_missing_ms, "morse_end_s": n_missing_me},
        "dur_ols_fit": {"n": len(valid_dur_rows), "slope_s_per_unit": round(slope, 6), "intercept_s": round(intercept, 5)},
        "associations_perm1000": assoc,
    }


def mi_bits(xs, ys):
    n = len(xs)
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())


def cmi_perm(xs, ys, strata, rng, n_perms=500):
    n = len(xs)
    def calc(xl):
        by_s = defaultdict(list)
        for x, y, s in zip(xl, ys, strata):
            by_s[s].append((x, y))
        cmi = 0.0
        for pairs in by_s.values():
            ns = len(pairs)
            if ns <= 1:
                continue
            cx = Counter(x for x, _ in pairs)
            cy = Counter(y for _, y in pairs)
            cxy = Counter(pairs)
            cmi += (ns / n) * sum((c / ns) * math.log2((c / ns) / ((cx[x] / ns) * (cy[y] / ns))) for (x, y), c in cxy.items())
        return cmi

    obs = calc(xs)
    by_s_idx = defaultdict(list)
    for i, s in enumerate(strata):
        by_s_idx[s].append(i)
    xw = list(xs)
    nulls = []
    for _ in range(n_perms):
        for idxs in by_s_idx.values():
            vals = [xs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                xw[i] = val
        nulls.append(calc(xw))
    mu = sum(nulls) / n_perms
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perms)
    return {
        "n": n,
        "obs_bits": round(obs, 4),
        "null_bits": round(mu, 4),
        "excess_bits": round(obs - mu, 4),
        "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0,
    }


def multi_info_decomposition(recs, rng):
    def dedup(sub):
        seen = set()
        out = []
        for r in sub:
            k = (r["morse"], r["visual"])
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    v25_dedup = dedup([r for r in strict if r["video"] >= 25])
    subsets = {
        "strict_563": strict,
        "dedup_strict_506": dedup(strict),
        "V25_96_dedup_396": v25_dedup,
    }
    res = {}
    for sname, sub in subsets.items():
        m = [r["morse"] for r in sub]
        v = [r["visual"] for r in sub]
        mcol = [x[0] for x in m]
        mrow = [x[1] for x in m]
        mclr = [x[2] for x in m]
        mxy = [x[:2] for x in m]
        vxy = [x[:2] for x in v]
        vclr = [x[2] for x in v]
        const = ["ALL"] * len(sub)
        res[sname] = {
            "n": len(sub),
            "I_Mcol_Vxy": cmi_perm(mcol, vxy, const, rng, 500),
            "I_Mrow_Vxy_given_Mcol": cmi_perm(mrow, vxy, mcol, rng, 500),
            "I_Mclr_Vxy_given_Mxy": cmi_perm(mclr, vxy, mxy, rng, 500),
            "I_Vclr_M_given_Vxy": cmi_perm(vclr, m, vxy, rng, 500),
            "I_M_V_total_obs_vs_perm": cmi_perm(m, v, const, rng, 500),
        }
    return res


def playfair_and_base36_checks(recs, rng, n_perms=500):
    sub = [r for r in recs if not (r["video"] == 95 and r["position"] == 6)]
    assert len(sub) == 575
    mc = [MCOLS.index(r["morse"][0]) for r in sub]
    mr = [ROWS.index(r["morse"][1]) for r in sub]
    vc = [MCOLS.index(r["visual"][0]) for r in sub]
    vr = [ROWS.index(r["visual"][1]) for r in sub]

    # 1. Playfair / Two-Square 720 perms for Vrow == pi(Mrow) and Vcol == pi(Mcol)
    perms = list(itertools.permutations(range(6)))
    cnt_mr_vr = [[0] * 6 for _ in range(6)]
    cnt_mc_vc = [[0] * 6 for _ in range(6)]
    for i in range(575):
        cnt_mr_vr[mr[i]][vr[i]] += 1
        cnt_mc_vc[mc[i]][vc[i]] += 1

    def best_720(mat):
        best_h = -1
        best_p = None
        for pi in perms:
            h = sum(mat[i][pi[i]] for i in range(6))
            if h > best_h:
                best_h = h
                best_p = list(pi)
        return best_h, best_p

    obs_row_h, obs_row_pi = best_720(cnt_mr_vr)
    obs_col_h, obs_col_pi = best_720(cnt_mc_vc)

    # Nulls: shuffle vr within mc strata (for row check) and shuffle vc globally (for col check)
    by_mc = defaultdict(list)
    for i, m in enumerate(mc):
        by_mc[m].append(i)
    vr_w = list(vr)
    vc_w = list(vc)
    nl_row, nl_col = [], []
    for _ in range(n_perms):
        for idxs in by_mc.values():
            vals = [vr[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vr_w[i] = val
        mat_r = [[0] * 6 for _ in range(6)]
        for i in range(575):
            mat_r[mr[i]][vr_w[i]] += 1
        nl_row.append(best_720(mat_r)[0])

        rng.shuffle(vc_w)
        mat_c = [[0] * 6 for _ in range(6)]
        for i in range(575):
            mat_c[mc[i]][vc_w[i]] += 1
        nl_col.append(best_720(mat_c)[0])

    # 2. Base-36 (0..35) stream checks
    def stream_stats(seq):
        n = len(seq)
        c = Counter(seq)
        ioc1 = sum(k * (k - 1) for k in c.values()) / (n * (n - 1))
        h1 = -sum((k / n) * math.log2(k / n) for k in c.values())
        bc = Counter(zip(seq[:-1], seq[1:]))
        m = n - 1
        bioc = sum(k * (k - 1) for k in bc.values()) / (m * (m - 1))
        return ioc1, bioc, h1

    b36_res = {}
    for enc_name, v_fn, m_fn in [
        ("col_major", lambda c, r: c * 6 + r, lambda c, r: c * 6 + r),
        ("row_major", lambda c, r: r * 6 + c, lambda c, r: r * 6 + c),
    ]:
        vs = [v_fn(vc[i], vr[i]) for i in range(575)]
        ms = [m_fn(mc[i], mr[i]) for i in range(575)]
        for op_name, op_fn in [
            ("V_minus_M_mod36", lambda a, b: (a - b) % 36),
            ("V_plus_M_mod36", lambda a, b: (a + b) % 36),
            ("V_xor_M", lambda a, b: a ^ b),
        ]:
            obs_seq = [op_fn(vs[i], ms[i]) for i in range(575)]
            o_i1, o_bi, o_h = stream_stats(obs_seq)
            nl_i1, nl_bi = [], []
            # Null: shuffle vs within each Mcol
            v_sh = list(vs)
            for _ in range(n_perms):
                for idxs in by_mc.values():
                    vals = [vs[i] for i in idxs]
                    rng.shuffle(vals)
                    for i, val in zip(idxs, vals):
                        v_sh[i] = val
                nseq = [op_fn(v_sh[i], ms[i]) for i in range(575)]
                i1, bi, _ = stream_stats(nseq)
                nl_i1.append(i1)
                nl_bi.append(bi)
            mu1 = sum(nl_i1) / n_perms
            sd1 = math.sqrt(sum((x - mu1) ** 2 for x in nl_i1) / n_perms)
            b36_res[f"{enc_name}_{op_name}"] = {
                "ioc": round(o_i1, 5),
                "null_ioc": round(mu1, 5),
                "z_ioc": round((o_i1 - mu1) / sd1, 3) if sd1 > 0 else 0.0,
                "bigram_ioc": round(o_bi, 5),
                "H1_bits": round(o_h, 4),
            }

    return {
        "playfair_720": {
            "Vrow_eq_pi_Mrow": {"obs_hits": obs_row_h, "perm": obs_row_pi, "null_within_Mcol_mean": round(sum(nl_row) / n_perms, 2), "p": round((sum(1 for x in nl_row if x >= obs_row_h) + 1) / (n_perms + 1), 4)},
            "Vcol_eq_pi_Mcol": {"obs_hits": obs_col_h, "perm": obs_col_pi, "null_global_mean": round(sum(nl_col) / n_perms, 2), "p": round((sum(1 for x in nl_col if x >= obs_col_h) + 1) / (n_perms + 1), 4)},
        },
        "base36_derived_streams": b36_res,
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    t_res = timing_side_channel_audit(recs, rng, n_perms=1000)
    mi_res = multi_info_decomposition(recs, rng)
    pf_res = playfair_and_base36_checks(recs, rng, n_perms=500)

    out = {
        "seed": SEED,
        "timing_side_channel_audit": t_res,
        "multi_info_decomposition": mi_res,
        "playfair_and_base36": pf_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 11 Track 4 Summary ===")
    print("Timing OLS:", t_res["dur_ols_fit"], "missing:", t_res["missing_counts"])
    for mname, sub in t_res["associations_perm1000"].items():
        sig = {f: (d["z"], d["p"]) for f, d in sub.items() if abs(d["z"]) >= 2.0 or d["p"] < 0.05}
        print(f"  Timing {mname:16s} sig (|z|>=2 or p<0.05): {sig}")
    print("\nMulti-info excess bits (z):")
    for sname, d in mi_res.items():
        print(f"  {sname:18s}: Mcol~Vxy={d['I_Mcol_Vxy']['excess_bits']}({d['I_Mcol_Vxy']['z']}) | Mrow|Mcol={d['I_Mrow_Vxy_given_Mcol']['excess_bits']}({d['I_Mrow_Vxy_given_Mcol']['z']}) | Mclr|Mxy={d['I_Mclr_Vxy_given_Mxy']['excess_bits']}({d['I_Mclr_Vxy_given_Mxy']['z']}) | Vclr|Vxy={d['I_Vclr_M_given_Vxy']['excess_bits']}({d['I_Vclr_M_given_Vxy']['z']}) | Total_MV={d['I_M_V_total_obs_vs_perm']['excess_bits']}({d['I_M_V_total_obs_vs_perm']['z']})")
    print("\nPlayfair 720:", pf_res["playfair_720"])
    print("Base-36 derived:", pf_res["base36_derived_streams"])


if __name__ == "__main__":
    main()

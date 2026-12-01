#!/usr/bin/env python3
"""
Arcus Grid Round 9 - Track 1: Strict Past-Only Joint Forward Prediction & Conditional MI
Seed: 20261213

Tests whether any coordinate, color, lag-1, modulo, or same-video context feature
improves strict past-only forward prediction of Mcol beyond Vxy alone, plus
within-stratum conditional MI permutation tests (holding Vxy fixed).
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round9/arcus_r9_track1_results.json")
SEED = 20261213
N_PERMS = 1000

MCOLS = ["A", "B", "C", "D", "E", "F"]
COLS_IDX = {c: i for i, c in enumerate(MCOLS)}
ROWS_IDX = {str(i + 1): i for i in range(6)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def build_feature_rows(recs):
    by_video = defaultdict(list)
    for r in recs:
        by_video[r["video"]].append(r)

    # Precompute video-level features
    vid_centroid_quad = {}
    vid_side = {}
    for v, items in by_video.items():
        xs = [COLS_IDX[it["visual"][0]] for it in items]
        ys = [ROWS_IDX[it["visual"][1]] for it in items]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        qx = "L" if mx < 2.5 else ("M" if mx == 2.5 else "R")
        qy = "T" if my < 2.5 else ("M" if my == 2.5 else "B")
        vid_centroid_quad[v] = qx + qy
        vid_side[v] = qx

    rows = []
    for idx, r in enumerate(recs):
        v = r["video"]
        pos = r["position"]
        vis = r["visual"]
        mrs = r["morse"]
        vcol, vrow, vclr = vis[0], vis[1], vis[2]
        mcol, mrow, mclr = mrs[0], mrs[1], mrs[2]
        vxy = vcol + vrow
        vc_i = COLS_IDX[vcol]
        vr_i = ROWS_IDX[vrow]
        vxy_mir = f"{min(vc_i, 5 - vc_i)}_{vr_i}"

        items = by_video[v]
        others = [it for it in items if it["position"] != pos]
        o_xs = [COLS_IDX[it["visual"][0]] for it in others]
        o_ys = [ROWS_IDX[it["visual"][1]] for it in others]
        omx = sum(o_xs) / len(o_xs)
        omy = sum(o_ys) / len(o_ys)
        oqx = "L" if omx < 2.5 else ("M" if omx == 2.5 else "R")
        oqy = "T" if omy < 2.5 else ("M" if omy == 2.5 else "B")

        other_vxys = {it["visual"][:2] for it in others}
        mirror_vcol = MCOLS[5 - vc_i]
        has_same_vxy = "1" if vxy in other_vxys else "0"
        has_mir_vxy = "1" if (mirror_vcol + vrow) in other_vxys else "0"
        other_vcol_uniq = str(len({it["visual"][0] for it in others}))

        if pos > 1:
            prev = recs[idx - 1]
            assert prev["video"] == v and prev["position"] == pos - 1
            prev_vcol = prev["visual"][0]
            prev_vrow = prev["visual"][1]
            prev_vclr = prev["visual"][2]
            prev_mcol = prev["morse"][0]
            prev_mrow = prev["morse"][1]
            prev_mclr = prev["morse"][2]
        else:
            prev_vcol = "START"
            prev_vrow = "START"
            prev_vclr = "START"
            prev_mcol = "START"
            prev_mrow = "START"
            prev_mclr = "START"

        block12 = (v - 1) // 12  # 0..7
        rows.append({
            "video": v,
            "pos": str(pos),
            "block12": block12,
            "strict": bool(r["strictly_supported_for_constraint_tests"]),
            "mcol": mcol,
            "mrow": mrow,
            "mclr": mclr,
            "vcol": vcol,
            "vrow": vrow,
            "vclr": vclr,
            "vxy": vxy,
            "vxy_mir": vxy_mir,
            "mxy": mcol + mrow,
            "vid_centroid_quad": vid_centroid_quad[v],
            "vid_side": vid_side[v],
            "other5_centroid_quad": oqx + oqy,
            "other5_side": oqx,
            "other5_has_same_vxy": has_same_vxy,
            "other5_has_mir_vxy": has_mir_vxy,
            "other5_vcol_uniq": other_vcol_uniq,
            "prev_vcol": prev_vcol,
            "prev_vrow": prev_vrow,
            "prev_vclr": prev_vclr,
            "prev_mcol": prev_mcol,
            "prev_mrow": prev_mrow,
            "prev_mclr": prev_mclr,
            "vid_mod2": str(v % 2),
            "vid_mod3": str(v % 3),
            "vid_mod4": str(v % 4),
            "vid_mod6": str(v % 6),
        })
    return rows


def dirichlet_probs(counts, alpha_prior_probs, concentration):
    tot = sum(counts.get(m, 0) for m in MCOLS)
    denom = tot + concentration
    return {
        m: (counts.get(m, 0) + concentration * alpha_prior_probs[m]) / denom
        for m in MCOLS
    }


def eval_forward_vxy_baseline(rows, strict_only=False, conc=1.0):
    """Strict past-only V1..12k -> V(12k+1)..12(k+1) for k=1..7 (V13..96)."""
    events = []
    for k in range(1, 8):
        train = [r for r in rows if r["block12"] < k and (not strict_only or r["strict"])]
        test = [r for r in rows if r["block12"] == k and (not strict_only or r["strict"])]

        marg_cnt = Counter(r["mcol"] for r in train)
        marg_tot = len(train)
        p_marg = {m: (marg_cnt[m] + 0.5) / (marg_tot + 3.0) for m in MCOLS}

        vxy_cnt = defaultdict(Counter)
        for r in train:
            vxy_cnt[r["vxy"]][r["mcol"]] += 1

        for r in test:
            p = dirichlet_probs(vxy_cnt[r["vxy"]], p_marg, conc)
            pred = max(MCOLS, key=lambda m: (p[m], -MCOLS.index(m)))
            pm = dirichlet_probs({}, p_marg, 0.0) if False else p_marg
            pred_marg = max(MCOLS, key=lambda m: (pm[m], -MCOLS.index(m)))
            events.append({
                "video": r["video"],
                "hit": 1 if pred == r["mcol"] else 0,
                "ll": -math.log2(p[r["mcol"]]),
                "marg_hit": 1 if pred_marg == r["mcol"] else 0,
                "marg_ll": -math.log2(pm[r["mcol"]]),
            })
    return events


def eval_forward_with_feature(rows, feat_name, mode="shrink", strict_only=False, base_conc=1.0, feat_conc=2.0, nb_w=0.5):
    """
    Strict past-only V1..12k -> V(12k+1)..12(k+1).
    Modes:
      - shrink: P(m | vxy, f) shrinks toward P(m | vxy) with concentration feat_conc
      - nb: log-linear P(m | vxy) * (P(m | f) / P(m))**nb_w normalized
      - mir_shrink: P(m | vxy_mir, f) shrunk toward P(m | vxy) with feat_conc
      - blend_other5_excl: adjusts P(m | vxy_i) by mean predicted P(m | vxy_j) for j != i
    """
    events = []
    for k in range(1, 8):
        train = [r for r in rows if r["block12"] < k and (not strict_only or r["strict"])]
        test = [r for r in rows if r["block12"] == k and (not strict_only or r["strict"])]

        marg_cnt = Counter(r["mcol"] for r in train)
        marg_tot = len(train)
        p_marg = {m: (marg_cnt[m] + 0.5) / (marg_tot + 3.0) for m in MCOLS}

        vxy_cnt = defaultdict(Counter)
        pair_cnt = defaultdict(Counter)
        mir_pair_cnt = defaultdict(Counter)
        feat_cnt = defaultdict(Counter)
        for r in train:
            vxy_cnt[r["vxy"]][r["mcol"]] += 1
            pair_cnt[(r["vxy"], r[feat_name])][r["mcol"]] += 1
            mir_pair_cnt[(r["vxy_mir"], r[feat_name])][r["mcol"]] += 1
            feat_cnt[r[feat_name]][r["mcol"]] += 1

        # Group test by video for other5 exclusion if needed
        test_by_vid = defaultdict(list)
        for r in test:
            test_by_vid[r["video"]].append(r)

        for r in test:
            p_vxy = dirichlet_probs(vxy_cnt[r["vxy"]], p_marg, base_conc)
            if mode == "shrink":
                p = dirichlet_probs(pair_cnt[(r["vxy"], r[feat_name])], p_vxy, feat_conc)
            elif mode == "mir_shrink":
                p = dirichlet_probs(mir_pair_cnt[(r["vxy_mir"], r[feat_name])], p_vxy, feat_conc)
            elif mode == "nb":
                p_f = dirichlet_probs(feat_cnt[r[feat_name]], p_marg, feat_conc)
                raw = {m: p_vxy[m] * ((p_f[m] / p_marg[m]) ** nb_w) for m in MCOLS}
                s = sum(raw.values())
                p = {m: raw[m] / s for m in MCOLS}
            elif mode == "other5_excl":
                others = [o for o in test_by_vid[r["video"]] if o["pos"] != r["pos"]]
                mean_other = {m: 0.0 for m in MCOLS}
                for o in others:
                    po = dirichlet_probs(vxy_cnt[o["vxy"]], p_marg, base_conc)
                    for m in MCOLS:
                        mean_other[m] += po[m] / len(others)
                # nb_w acts as repulsion/attraction coefficient in log space
                raw = {m: p_vxy[m] * math.exp(-nb_w * (mean_other[m] - p_marg[m])) for m in MCOLS}
                s = sum(raw.values())
                p = {m: raw[m] / s for m in MCOLS}
            else:
                raise ValueError(mode)

            pred = max(MCOLS, key=lambda m: (p[m], -MCOLS.index(m)))
            events.append({
                "video": r["video"],
                "hit": 1 if pred == r["mcol"] else 0,
                "ll": -math.log2(p[r["mcol"]]),
            })
    return events


def summarize_delta(base_events, cand_events):
    n = len(base_events)
    b_hits = sum(e["hit"] for e in base_events)
    c_hits = sum(e["hit"] for e in cand_events)
    b_ll = sum(e["ll"] for e in base_events) / n
    c_ll = sum(e["ll"] for e in cand_events) / n
    dll_gain = b_ll - c_ll  # positive = better log-loss

    # Cluster by video for SE of dll_gain
    vid_deltas = defaultdict(float)
    vid_n = defaultdict(int)
    for be, ce in zip(base_events, cand_events):
        vid_deltas[be["video"]] += (be["ll"] - ce["ll"])
        vid_n[be["video"]] += 1
    v_vals = [vid_deltas[v] / vid_n[v] for v in sorted(vid_deltas)]
    mv = sum(v_vals) / len(v_vals)
    var = sum((x - mv) ** 2 for x in v_vals) / (len(v_vals) - 1)
    se = math.sqrt(var / len(v_vals))
    z = mv / se if se > 0 else 0.0
    return {
        "n": n,
        "base_hits": b_hits,
        "cand_hits": c_hits,
        "delta_hits": c_hits - b_hits,
        "base_ll": round(b_ll, 5),
        "cand_ll": round(c_ll, 5),
        "gain_bits": round(dll_gain, 5),
        "cluster_z": round(z, 3),
    }


def conditional_mi(xs, ys, strata):
    """Compute I(X; Y | S) in bits."""
    n = len(xs)
    by_s = defaultdict(list)
    for x, y, s in zip(xs, ys, strata):
        by_s[s].append((x, y))
    cmi = 0.0
    for s, pairs in by_s.items():
        ns = len(pairs)
        if ns <= 1:
            continue
        cx = Counter(x for x, _ in pairs)
        cy = Counter(y for _, y in pairs)
        cxy = Counter(pairs)
        mi_s = 0.0
        for (x, y), c in cxy.items():
            p_xy = c / ns
            p_x = cx[x] / ns
            p_y = cy[y] / ns
            mi_s += p_xy * math.log2(p_xy / (p_x * p_y))
        cmi += (ns / n) * mi_s
    return cmi


def cmi_perm_test(xs, ys, strata, rng, n_perms=N_PERMS):
    obs = conditional_mi(xs, ys, strata)
    by_s_idx = defaultdict(list)
    for i, s in enumerate(strata):
        by_s_idx[s].append(i)
    nulls = []
    xs_work = list(xs)
    for _ in range(n_perms):
        for s, idxs in by_s_idx.items():
            if len(idxs) > 1:
                vals = [xs[i] for i in idxs]
                rng.shuffle(vals)
                for i, v in zip(idxs, vals):
                    xs_work[i] = v
        nulls.append(conditional_mi(xs_work, ys, strata))
    mean_null = sum(nulls) / n_perms
    sd_null = math.sqrt(sum((u - mean_null) ** 2 for u in nulls) / n_perms)
    z = (obs - mean_null) / sd_null if sd_null > 0 else 0.0
    p = (sum(1 for u in nulls if u >= obs) + 1) / (n_perms + 1)
    return {
        "n": len(xs),
        "obs_bits": round(obs, 5),
        "null_mean_bits": round(mean_null, 5),
        "excess_bits": round(obs - mean_null, 5),
        "z": round(z, 3),
        "p": round(p, 4),
    }


def eval_same_video_mcol_exclusion(rows):
    """Check whether Mcol values in the same video avoid or repeat compared to independence."""
    by_vid = defaultdict(list)
    for r in rows:
        by_vid[r["video"]].append(r["mcol"])
    obs_uniq = sum(len(set(vs)) for vs in by_vid.values()) / len(by_vid)
    obs_pairs_same = 0
    for vs in by_vid.values():
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                if vs[i] == vs[j]:
                    obs_pairs_same += 1

    # Permutation within each Vxy cell across videos!
    rng = random.Random(SEED + 77)
    by_vxy_idx = defaultdict(list)
    for i, r in enumerate(rows):
        by_vxy_idx[r["vxy"]].append(i)
    mcols = [r["mcol"] for r in rows]
    vids = [r["video"] for r in rows]
    null_uniq = []
    null_pairs = []
    m_work = list(mcols)
    for _ in range(N_PERMS):
        for vxy, idxs in by_vxy_idx.items():
            vals = [mcols[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                m_work[i] = val
        bv = defaultdict(list)
        for v, m in zip(vids, m_work):
            bv[v].append(m)
        null_uniq.append(sum(len(set(vs)) for vs in bv.values()) / len(bv))
        ps = 0
        for vs in bv.values():
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    if vs[i] == vs[j]:
                        ps += 1
        null_pairs.append(ps)
    mu_u = sum(null_uniq) / N_PERMS
    sd_u = math.sqrt(sum((x - mu_u) ** 2 for x in null_uniq) / N_PERMS)
    mu_p = sum(null_pairs) / N_PERMS
    sd_p = math.sqrt(sum((x - mu_p) ** 2 for x in null_pairs) / N_PERMS)
    return {
        "obs_mean_unique_mcol_per_video": round(obs_uniq, 4),
        "null_within_vxy_mean_unique": round(mu_u, 4),
        "z_unique": round((obs_uniq - mu_u) / sd_u, 3) if sd_u > 0 else 0.0,
        "obs_same_mcol_pairs_within_video": obs_pairs_same,
        "null_within_vxy_same_pairs": round(mu_p, 2),
        "z_same_pairs": round((obs_pairs_same - mu_p) / sd_p, 3) if sd_p > 0 else 0.0,
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    rows = build_feature_rows(recs)

    strict_v13_96 = sum(1 for r in rows if r["block12"] >= 1 and r["strict"])
    all_v13_96 = sum(1 for r in rows if r["block12"] >= 1)

    # Check baseline concentrations
    baselines = {}
    for conc in [0.5, 1.0, 2.0]:
        ev_all = eval_forward_vxy_baseline(rows, strict_only=False, conc=conc)
        ev_str = eval_forward_vxy_baseline(rows, strict_only=True, conc=conc)
        baselines[f"conc_{conc}"] = {
            "all_504": {
                "n": len(ev_all),
                "vxy_hits": sum(e["hit"] for e in ev_all),
                "vxy_acc": round(sum(e["hit"] for e in ev_all) / len(ev_all), 4),
                "vxy_ll": round(sum(e["ll"] for e in ev_all) / len(ev_all), 5),
                "marg_hits": sum(e["marg_hit"] for e in ev_all),
                "marg_ll": round(sum(e["marg_ll"] for e in ev_all) / len(ev_all), 5),
            },
            f"strict_{strict_v13_96}": {
                "n": len(ev_str),
                "vxy_hits": sum(e["hit"] for e in ev_str),
                "vxy_acc": round(sum(e["hit"] for e in ev_str) / len(ev_str), 4),
                "vxy_ll": round(sum(e["ll"] for e in ev_str) / len(ev_str), 5),
            },
        }

    base_all = eval_forward_vxy_baseline(rows, strict_only=False, conc=1.0)
    base_str = eval_forward_vxy_baseline(rows, strict_only=True, conc=1.0)

    cand_features = [
        "mrow",
        "mclr",
        "pos",
        "vid_centroid_quad",
        "vid_side",
        "other5_centroid_quad",
        "other5_has_same_vxy",
        "other5_has_mir_vxy",
        "other5_vcol_uniq",
        "prev_vcol",
        "prev_vrow",
        "prev_vclr",
        "prev_mcol",
        "prev_mrow",
        "vclr",
        "vid_mod2",
        "vid_mod3",
        "vid_mod4",
        "vid_mod6",
    ]

    forward_results = {}
    for feat in cand_features:
        res_entry = {}
        for mode, kw in [
            ("shrink_c2", dict(mode="shrink", feat_conc=2.0)),
            ("shrink_c4", dict(mode="shrink", feat_conc=4.0)),
            ("mir_shrink_c2", dict(mode="mir_shrink", feat_conc=2.0)),
            ("nb_w05", dict(mode="nb", feat_conc=2.0, nb_w=0.5)),
            ("nb_w10", dict(mode="nb", feat_conc=2.0, nb_w=1.0)),
        ]:
            ev_all = eval_forward_with_feature(rows, feat, strict_only=False, base_conc=1.0, **kw)
            ev_str = eval_forward_with_feature(rows, feat, strict_only=True, base_conc=1.0, **kw)
            res_entry[mode] = {
                "all_504": summarize_delta(base_all, ev_all),
                f"strict_{strict_v13_96}": summarize_delta(base_str, ev_str),
            }
        forward_results[feat] = res_entry

    # Also test other5 exclusion/attraction on same-video Mcol prediction
    other5_excl_res = {}
    for w in [-1.0, -0.5, 0.5, 1.0, 2.0]:
        ev_all = eval_forward_with_feature(rows, "pos", mode="other5_excl", strict_only=False, base_conc=1.0, nb_w=w)
        other5_excl_res[f"repulsion_w_{w}"] = summarize_delta(base_all, ev_all)

    # Conditional MI permutation tests holding Vxy fixed
    # All records (n=576) and strictly supported records (n=563)
    cmi_features = [
        "mrow", "mclr", "vclr", "pos",
        "vid_centroid_quad", "other5_centroid_quad", "other5_has_same_vxy", "other5_has_mir_vxy",
        "prev_vcol", "prev_vrow", "prev_vclr", "prev_mcol", "prev_mrow",
        "vid_mod2", "vid_mod3", "vid_mod4", "vid_mod6",
    ]
    cmi_results = {"all_576": {}, "strict_563": {}}
    strict_rows = [r for r in rows if r["strict"]]
    for feat in cmi_features:
        cmi_results["all_576"][feat] = cmi_perm_test(
            [r[feat] for r in rows],
            [r["mcol"] for r in rows],
            [r["vxy"] for r in rows],
            rng,
        )
        cmi_results["strict_563"][feat] = cmi_perm_test(
            [r[feat] for r in strict_rows],
            [r["mcol"] for r in strict_rows],
            [r["vxy"] for r in strict_rows],
            rng,
        )

    # All 6 leave-one-out within-stratum conditional MI tests among the 6 core attributes:
    # A = (mcol, mrow, mclr, vcol, vrow, vclr).
    # For each attribute c in A, condition on primary stratum (vxy if c is morse else mxy, or vcol/mcol)
    # AND test leave-one-out conditional MI: for predicting Mcol given (Vxy + extra), compare removing each of the 6!
    core_attrs = ["mcol", "mrow", "mclr", "vcol", "vrow", "vclr"]
    loo_cmi = {}
    # Test I(c; other_attr | anchor) for all pairs where anchor is vxy (for non-vcol/vrow) or mcol
    for target in core_attrs:
        stratum_key = "mcol" if target in ("vcol", "vrow", "vclr") else "vxy"
        loo_cmi[f"{target}_given_{stratum_key}"] = {}
        for feat in core_attrs:
            if feat == target:
                continue
            if stratum_key == "vxy" and feat in ("vcol", "vrow"):
                continue
            if stratum_key == "mcol" and feat == "mcol":
                continue
            loo_cmi[f"{target}_given_{stratum_key}"][feat] = cmi_perm_test(
                [r[feat] for r in strict_rows],
                [r[target] for r in strict_rows],
                [r[stratum_key] for r in strict_rows],
                rng,
            )

    # Same-video Mcol diversity / exclusion test
    same_vid_excl = eval_same_video_mcol_exclusion(rows)

    out = {
        "seed": SEED,
        "counts": {"all": len(rows), "strict": len(strict_rows), "all_v13_96": all_v13_96, "strict_v13_96": strict_v13_96},
        "baselines_v13_96": baselines,
        "forward_feature_results_v13_96": forward_results,
        "other5_mcol_exclusion_v13_96": other5_excl_res,
        "cmi_given_vxy_perm1000": cmi_results,
        "core6_within_stratum_cmi_strict563": loo_cmi,
        "same_video_mcol_exclusion": same_vid_excl,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Track 1 Summary ===")
    print("Counts:", out["counts"])
    print("Baseline conc=1.0 all_504:", baselines["conc_1.0"]["all_504"])
    print("Baseline conc=1.0 strict:", baselines["conc_1.0"][f"strict_{strict_v13_96}"])
    print("\nTop forward predictors (gain_bits on all_504):")
    flat = []
    for feat, modes in forward_results.items():
        for mname, res in modes.items():
            d = res["all_504"]
            flat.append((d["gain_bits"], d["cluster_z"], d["delta_hits"], feat, mname, d["cand_ll"]))
    flat.sort(reverse=True)
    for row in flat[:15]:
        print(f"  gain={row[0]:+.5f} bits  z={row[1]:+.3f}  dhits={row[2]:+d}  {row[3]} [{row[4]}]  ll={row[5]}")
    print("\nOther5 exclusion/attraction:")
    for k, v in other5_excl_res.items():
        print(" ", k, v)
    print("\nCMI I(Mcol; F | Vxy) [all_576, sorted by z]:")
    cmi_sorted = sorted(cmi_results["all_576"].items(), key=lambda kv: -kv[1]["z"])
    for feat, r in cmi_sorted:
        print(f"  {feat:22s} obs={r['obs_bits']:.5f} excess={r['excess_bits']:+.5f} z={r['z']:+.3f} p={r['p']:.4f}")
    print("\nCore6 within-stratum CMI [strict_563]:")
    for k, sub in loo_cmi.items():
        for f, r in sub.items():
            print(f"  {k} ~ {f:6s}: excess={r['excess_bits']:+.5f} z={r['z']:+.3f} p={r['p']:.4f}")
    print("\nSame-video Mcol exclusion:", same_vid_excl)


if __name__ == "__main__":
    main()

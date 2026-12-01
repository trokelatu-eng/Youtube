#!/usr/bin/env python3
"""
Arcus Grid Round 13 - Track 4: Joint (Mclr, Vclr), Video Checksums/Index Invariants & 6-Cell Constellations
Seed: 20261233
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round13/arcus_r13_track4_results.json")
SEED = 20261233

CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}
COLS = list("ABCDEF")
ROWS = list("123456")
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def mi_and_cmi_perm(xs, ys, strata, rng, n_perms=1000):
    n = len(xs)
    def calc_cmi(xl):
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

    obs = calc_cmi(xs)
    by_s = defaultdict(list)
    for i, s in enumerate(strata):
        by_s[s].append(i)
    xw = list(xs)
    nl = []
    for _ in range(n_perms):
        for idxs in by_s.values():
            vals = [xs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                xw[i] = val
        nl.append(calc_cmi(xw))
    mu = sum(nl) / n_perms
    sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
    return {"n": n, "obs": round(obs, 4), "null": round(mu, 4), "excess": round(obs - mu, 4), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (n_perms + 1), 4)}


def joint_mclr_vclr_audit(recs, rng, n_perms=1000):
    id_570 = [r for r in recs if r["morse"][2] != "?"]
    seen = set()
    dedup = []
    for r in id_570:
        if r["strictly_supported_for_constraint_tests"] and (r["morse"], r["visual"]) not in seen:
            seen.add((r["morse"], r["visual"]))
            dedup.append(r)

    mi_res = {}
    for sname, sub in [
        ("id_570", id_570),
        ("dedup_strict", dedup),
        ("V01_36", [r for r in id_570 if r["video"] <= 36]),
        ("V37_96", [r for r in id_570 if r["video"] >= 37]),
    ]:
        mc = [r["morse"][2] for r in sub]
        vc = [r["visual"][2] for r in sub]
        mi_res[sname] = {
            "I_uncond": mi_and_cmi_perm(mc, vc, ["ALL"] * len(sub), rng, n_perms),
            "I_cond_Mcol": mi_and_cmi_perm(mc, vc, [r["morse"][0] for r in sub], rng, n_perms),
            "I_cond_Vxy": mi_and_cmi_perm(mc, vc, [r["visual"][:2] for r in sub], rng, n_perms),
        }

    # (Mclr - Vclr) mod 7, (Mclr + Vclr) mod 7, Mclr ^ Vclr on id_570 vs 1000 global shuffles
    mc_i = [CLR_INT[r["morse"][2]] for r in id_570]
    vc_i = [CLR_INT[r["visual"][2]] for r in id_570]

    def eval_ops(m_l, v_l):
        sub7 = Counter((a - b) % 7 for a, b in zip(m_l, v_l))
        add7 = Counter((a + b) % 7 for a, b in zip(m_l, v_l))
        xorc = Counter(a ^ b for a, b in zip(m_l, v_l))
        return sub7, add7, xorc

    osub, oadd, oxor = eval_ops(mc_i, vc_i)
    mw = list(mc_i)
    nl_sub, nl_add, nl_xor = [defaultdict(list) for _ in range(3)]
    for _ in range(n_perms):
        rng.shuffle(mw)
        s7, a7, xr = eval_ops(mw, vc_i)
        for k in range(7):
            nl_sub[k].append(s7[k])
            nl_add[k].append(a7[k])
        for k in range(8):
            nl_xor[k].append(xr[k])

    def summarize_dist(obs_c, nl_d, ks):
        mx_z = 0.0
        detail = {}
        for k in ks:
            nl = nl_d[k]
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            z = (obs_c[k] - mu) / sd if sd > 0 else 0.0
            if abs(z) > abs(mx_z):
                mx_z = z
            detail[str(k)] = {"obs": obs_c[k], "null": round(mu, 2), "z": round(z, 3)}
        return {"max_abs_z": round(abs(mx_z), 3), "bins": detail}

    return {
        "mi_tests": mi_res,
        "op_distributions_570": {
            "Mclr_minus_Vclr_mod7": summarize_dist(osub, nl_sub, range(7)),
            "Mclr_plus_Vclr_mod7": summarize_dist(oadd, nl_add, range(7)),
            "Mclr_xor_Vclr": summarize_dist(oxor, nl_xor, range(8)),
        },
    }


def checksums_and_video_index_invariants(recs, rng, n_perms=1000):
    by_v = [recs[v * 6 : (v + 1) * 6] for v in range(96)]

    # Channels skipping incomplete videos cleanly
    specs = [
        ("Mcol_mod6", 6, [v for v in range(96)], lambda r: COL_I[r["morse"][0]]),
        ("Mrow_mod6", 6, [v for v in range(96) if v != 94], lambda r: ROW_I[r["morse"][1]]),
        ("Vcol_mod6", 6, [v for v in range(96)], lambda r: COL_I[r["visual"][0]]),
        ("Vrow_mod6", 6, [v for v in range(96)], lambda r: ROW_I[r["visual"][1]]),
        ("Mclr_1to7", 7, [v for v in range(96) if all(r["morse"][2] != "?" for r in by_v[v])], lambda r: CLR_INT[r["morse"][2]]),
        ("Mclr_0to6", 7, [v for v in range(96) if all(r["morse"][2] != "?" for r in by_v[v])], lambda r: CLR_INT[r["morse"][2]] - 1),
        ("Vclr_1to7", 7, [v for v in range(96)], lambda r: CLR_INT[r["visual"][2]]),
        ("Vclr_0to6", 7, [v for v in range(96)], lambda r: CLR_INT[r["visual"][2]] - 1),
    ]

    chk_res = {}
    vid_inv_res = {}
    for cname, mod_m, clean_vids, fn in specs:
        nv = len(clean_vids)
        rows = [[fn(r) for r in by_v[v]] for v in clean_vids]

        def eval_chk(rlist):
            h_neg = h_pos = h_xor = 0
            sums = Counter()
            xors = Counter()
            for row in rlist:
                s5 = sum(row[:5]) % mod_m
                x5 = 0
                for x in row[:5]:
                    x5 ^= x
                p6 = row[5]
                if p6 == (-s5) % mod_m:
                    h_neg += 1
                if p6 == s5:
                    h_pos += 1
                if p6 == x5:
                    h_xor += 1
                sums[(sum(row)) % mod_m] += 1
                xors[x5 ^ p6] += 1
            # Uniformity chi2 on sums
            exp = nv / mod_m
            chi2_s = sum(((sums[k] - exp) ** 2) / exp for k in range(mod_m))
            return h_neg, h_pos, h_xor, chi2_s

        oh_n, oh_p, oh_x, ochi = eval_chk(rows)

        # Within-video shuffle null (1000) for pos6 checksum & global shuffle for sum uniformity
        rw = [list(r) for r in rows]
        nl_n, nl_p, nl_x = [], [], []
        for _ in range(n_perms):
            for r in rw:
                rng.shuffle(r)
            a, b, c, _ = eval_chk(rw)
            nl_n.append(a)
            nl_p.append(b)
            nl_x.append(c)

        flat = [x for r in rows for x in r]
        nl_chi = []
        for _ in range(n_perms):
            rng.shuffle(flat)
            rr = [flat[i * 6 : (i + 1) * 6] for i in range(nv)]
            _, _, _, ch = eval_chk(rr)
            nl_chi.append(ch)

        def sm(obs, nl):
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {"obs": obs, "null": round(mu, 2), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0, "p": round((sum(1 for x in nl if x >= obs) + 1) / (len(nl) + 1), 4)}

        chk_res[cname] = {
            "n_videos": nv,
            "pos6_eq_neg_sum": sm(oh_n, nl_n),
            "pos6_eq_pos_sum": sm(oh_p, nl_p),
            "pos6_eq_xor5": sm(oh_x, nl_x),
            "vid_sum_chi2": sm(round(ochi, 2), nl_chi),
        }

        # Video-index v (1-based: clean_vids[i] + 1) MI vs vid_sum, vid_xor, pos1, pos6
        vid_sums = [sum(r) % mod_m for r in rows]
        vid_xors = [r[0] ^ r[1] ^ r[2] ^ r[3] ^ r[4] ^ r[5] for r in rows]
        pos1s = [r[0] for r in rows]
        pos6s = [r[5] for r in rows]
        v_nums = [v + 1 for v in clean_vids]
        v_feats = {
            "v_mod2": [v % 2 for v in v_nums],
            "v_mod3": [v % 3 for v in v_nums],
            "v_mod6": [v % 6 for v in v_nums],
            "v_mod7": [v % 7 for v in v_nums],
        }
        best_mi_z = 0.0
        best_mi_info = None
        for tname, tvals in [("vid_sum", vid_sums), ("vid_xor", vid_xors), ("pos1", pos1s), ("pos6", pos6s)]:
            for vf_name, vf_vals in v_feats.items():
                # 500 video perms for speed & sharp check
                res_m = mi_and_cmi_perm(vf_vals, tvals, ["ALL"] * nv, rng, 400)
                if abs(res_m["z"]) > abs(best_mi_z):
                    best_mi_z = res_m["z"]
                    best_mi_info = {"target": tname, "v_feat": vf_name, **res_m}
        vid_inv_res[cname] = best_mi_info

    return {"checksums": chk_res, "video_index_best_mi": vid_inv_res}


def spatial_constellation_geometry(recs, rng, n_perms=2000):
    """Unordered 6-cell geometry per video on Vxy (96 vids) and Mxy (95 clean vids) vs 2000 global shuffles."""
    by_v = [recs[v * 6 : (v + 1) * 6] for v in range(96)]

    def analyze_grid(vids_list, fn, label):
        nv = len(vids_list)
        vid_cells = [[fn(r) for r in by_v[v]] for v in vids_list]

        def metrics_on_cells(vc_list):
            p_dist = bbox = cen_dist = row_var = col_var = mirx = 0.0
            for pts in vc_list:
                # 15 pairs euclidean distance
                dsum = 0.0
                for a in range(6):
                    x1, y1 = pts[a]
                    for b in range(a + 1, 6):
                        x2, y2 = pts[b]
                        dsum += math.hypot(x2 - x1, y2 - y1)
                p_dist += dsum / 15.0
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bbox += (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)
                mx = sum(xs) / 6.0
                my = sum(ys) / 6.0
                cen_dist += math.hypot(mx - 2.5, my - 2.5)
                rc = [0] * 6
                cc = [0] * 6
                pset = set(pts)
                for x, y in pts:
                    cc[x] += 1
                    rc[y] += 1
                row_var += sum((c - 1) ** 2 for c in rc)
                col_var += sum((c - 1) ** 2 for c in cc)
                # Mirror-X pairs among distinct cells in video
                mxp = 0
                for x in range(3):
                    for y in range(6):
                        if (x, y) in pset and (5 - x, y) in pset:
                            mxp += 1
                mirx += mxp
            return [p_dist / nv, bbox / nv, cen_dist / nv, row_var / nv, col_var / nv, mirx / nv]

        m_names = ["mean_pair_euclid", "bbox_area", "centroid_dist_center", "row_balance_var", "col_balance_var", "within_vid_mirrorX_pairs"]
        obs = metrics_on_cells(vid_cells)
        flat = [pt for row in vid_cells for pt in row]
        nls = [[] for _ in range(6)]
        for _ in range(n_perms):
            rng.shuffle(flat)
            rr = [flat[i * 6 : (i + 1) * 6] for i in range(nv)]
            vals = metrics_on_cells(rr)
            for k in range(6):
                nls[k].append(vals[k])

        out = {"label": label, "n_videos": nv}
        for k, mname in enumerate(m_names):
            nl = nls[k]
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            p2 = (sum(1 for x in nl if abs(x - mu) >= abs(obs[k] - mu)) + 1) / (len(nl) + 1)
            out[mname] = {"obs": round(obs[k], 4), "null": round(mu, 4), "z": round((obs[k] - mu) / sd, 3) if sd > 0 else 0.0, "p_two": round(p2, 4)}
        return out

    return {
        "Vxy_96vids": analyze_grid(list(range(96)), lambda r: (COL_I[r["visual"][0]], ROW_I[r["visual"][1]]), "Vxy_96vids"),
        "Mxy_95vids": analyze_grid([v for v in range(96) if v != 94], lambda r: (COL_I[r["morse"][0]], ROW_I[r["morse"][1]]), "Mxy_95vids"),
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    j_res = joint_mclr_vclr_audit(recs, rng, 1000)
    c_res = checksums_and_video_index_invariants(recs, rng, 1000)
    s_res = spatial_constellation_geometry(recs, rng, 2000)

    out = {"seed": SEED, "joint_mclr_vclr": j_res, "checksums_and_video_index": c_res, "spatial_constellation_geometry": s_res}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 13 Track 4 Summary ===")
    print("Joint (Mclr, Vclr):")
    for k, d in j_res["mi_tests"].items():
        print(f"  {k:14s}: uncond z={d['I_uncond']['z']:+.2f} | cond_Mcol z={d['I_cond_Mcol']['z']:+.2f} | cond_Vxy z={d['I_cond_Vxy']['z']:+.2f}")
    print("  Op max |z|:", {k: v["max_abs_z"] for k, v in j_res["op_distributions_570"].items()})
    print("\nChecksums best |z| & Video-index best |z|:")
    for ch, d in c_res["checksums"].items():
        zs = {k: d[k]["z"] for k in ["pos6_eq_neg_sum", "pos6_eq_pos_sum", "pos6_eq_xor5", "vid_sum_chi2"]}
        print(f"  {ch:10s}: chk={zs} | v_idx={c_res['video_index_best_mi'][ch]}")
    print("\nSpatial constellation (2000 global shuffles):")
    for g in ["Vxy_96vids", "Mxy_95vids"]:
        print(f"  {g}:", {k: (v["obs"], v["null"], v["z"], v["p_two"]) for k, v in s_res[g].items() if k not in ("label", "n_videos")})


if __name__ == "__main__":
    main()

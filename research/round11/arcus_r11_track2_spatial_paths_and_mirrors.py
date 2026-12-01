#!/usr/bin/env python3
"""
Arcus Grid Round 11 - Track 2: Mrow 15-Pairing Mirror-Y Control, Uniqueness Audit & Spatial Walks
Seed: 20261223
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round11/arcus_r11_track2_results.json")
SEED = 20261223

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


def all_15_pairings_of_6():
    def helper(elems):
        if not elems:
            return [[]]
        a = elems[0]
        out = []
        for idx in range(1, len(elems)):
            b = elems[idx]
            rest = elems[1:idx] + elems[idx + 1:]
            for sub in helper(rest):
                out.append([(a, b)] + sub)
        return out
    res = helper([0, 1, 2, 3, 4, 5])
    assert len(res) == 15
    return res


def cosine(v1, v2):
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 == 0 or n2 == 0:
        return None
    return sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)


def mi_bits(xs, ys):
    n = len(xs)
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())


def mrow_15_pairing_control(recs):
    """Test all 15 pairings of Mrow {1..6} holding Mcol fixed for Mxy -> Vcol & Vrow."""
    pairings = all_15_pairings_of_6()
    mir_y_pairs = [(0, 5), (1, 4), (2, 3)]

    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    strict_xy = [r for r in recs if not (r["video"] == 95 and r["position"] == 6)]

    out = {}
    for sname, sub in [("strict_563", strict), ("strict_xy_575", strict_xy)]:
        out[sname] = {}
        for tname, tfn, tvocab in [("Vcol", lambda r: r["visual"][0], COLS), ("Vrow", lambda r: r["visual"][1], ROWS)]:
            t_idx = {v: i for i, v in enumerate(tvocab)}
            grid = defaultdict(lambda: [0] * len(tvocab))
            for r in sub:
                grid[(COL_I[r["morse"][0]], ROW_I[r["morse"][1]])][t_idx[tfn(r)]] += 1
            tgts = [tfn(r) for r in sub]

            rows_res = []
            for p_list in pairings:
                pmap = [0] * 6
                for a, b in p_list:
                    pmap[a] = b
                    pmap[b] = a
                cos_vals = []
                for mc in range(6):
                    for a, b in p_list:
                        c = cosine(grid[(mc, a)], grid[(mc, b)])
                        if c is not None:
                            cos_vals.append(c)
                mean_cos = sum(cos_vals) / len(cos_vals)
                folded_xs = [(COL_I[r["morse"][0]], min(ROW_I[r["morse"][1]], pmap[ROW_I[r["morse"][1]]])) for r in sub]
                f_mi = mi_bits(folded_xs, tgts)
                lbl = "/".join(f"{a+1}-{b+1}" for a, b in sorted(p_list))
                rows_res.append({
                    "pairing": lbl,
                    "is_mirror_Y": (sorted(p_list) == mir_y_pairs),
                    "mean_cosine": round(mean_cos, 4),
                    "folded_mi": round(f_mi, 4),
                })

            rows_res.sort(key=lambda d: -d["mean_cosine"])
            mir_row = next((idx + 1, d) for idx, d in enumerate(rows_res) if d["is_mirror_Y"])
            cvals = [d["mean_cosine"] for d in rows_res]
            mvals = [d["folded_mi"] for d in rows_res]
            out[sname][tname] = {
                "mirror_Y_rank_cos": mir_row[0],
                "mirror_Y_cos": mir_row[1]["mean_cosine"],
                "cos_min_mean_max": [round(min(cvals), 4), round(sum(cvals) / 15, 4), round(max(cvals), 4)],
                "top3_by_cos": rows_res[:3],
                "mirror_Y_mi": mir_row[1]["folded_mi"],
                "mi_min_mean_max": [round(min(mvals), 4), round(sum(mvals) / 15, 4), round(max(mvals), 4)],
                "rank_by_mi": sorted(rows_res, key=lambda d: -d["folded_mi"]).index(mir_row[1]) + 1,
            }
    return out


def uniqueness_audit(recs, rng, n_perms=2000):
    """Mean unique count per 6-slot video across all 11 projections vs 2000 global shuffles."""
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)
    all_vids = list(range(1, 97))
    full_m_vids = [v for v in all_vids if all(r["morse"][2] != "?" for r in by_v[v])]
    no95_vids = [v for v in all_vids if v != 95]

    specs = [
        ("Vcol", all_vids, lambda r: r["visual"][0]),
        ("Vrow", all_vids, lambda r: r["visual"][1]),
        ("Vclr", all_vids, lambda r: r["visual"][2]),
        ("Vxy", all_vids, lambda r: r["visual"][:2]),
        ("V", all_vids, lambda r: r["visual"]),
        ("Mcol", all_vids, lambda r: r["morse"][0]),
        ("Mrow_95clean", no95_vids, lambda r: r["morse"][1]),
        ("Mclr_90full", full_m_vids, lambda r: r["morse"][2]),
        ("Mxy_95clean", no95_vids, lambda r: r["morse"][:2]),
        ("M_90full", full_m_vids, lambda r: r["morse"]),
        ("MV_90full", full_m_vids, lambda r: (r["morse"], r["visual"])),
    ]

    res = {}
    for name, vids_sub, fn in specs:
        nv = len(vids_sub)
        flat = [fn(r) for v in vids_sub for r in by_v[v]]
        obs_cnts = [len(set(flat[i * 6 : (i + 1) * 6])) for i in range(nv)]
        obs_mean = sum(obs_cnts) / nv
        obs_eq6 = sum(1 for x in obs_cnts if x == 6)
        obs_le2 = sum(1 for x in obs_cnts if x <= 2)

        w = list(flat)
        null_means, null_eq6, null_le2 = [], [], []
        for _ in range(n_perms):
            rng.shuffle(w)
            cs = [len(set(w[i * 6 : (i + 1) * 6])) for i in range(nv)]
            null_means.append(sum(cs) / nv)
            null_eq6.append(sum(1 for x in cs if x == 6))
            null_le2.append(sum(1 for x in cs if x <= 2))

        mu = sum(null_means) / n_perms
        sd = math.sqrt(sum((x - mu) ** 2 for x in null_means) / n_perms)
        z = (obs_mean - mu) / sd if sd > 0 else 0.0
        p2 = (sum(1 for x in null_means if abs(x - mu) >= abs(obs_mean - mu)) + 1) / (n_perms + 1)
        entry = {
            "n_videos": nv,
            "obs_mean_unique": round(obs_mean, 4),
            "null_mean_unique": round(mu, 4),
            "z": round(z, 3),
            "p_twosided": round(p2, 4),
            "hist": dict(sorted(Counter(obs_cnts).items())),
        }
        if name == "Vrow":
            entry["Vrow_eq6_obs_vs_null"] = f"{obs_eq6} vs {round(sum(null_eq6)/n_perms, 2)} (p={(sum(1 for x in null_eq6 if x<=obs_eq6)+1)/(n_perms+1):.4f})"
            entry["Vrow_le2_obs_vs_null"] = f"{obs_le2} vs {round(sum(null_le2)/n_perms, 2)} (p={(sum(1 for x in null_le2 if x<=obs_le2)+1)/(n_perms+1):.4f})"
        res[name] = entry
    return res


def walk_metrics(pairs):
    n = len(pairs)
    man = cheb = euc = same = rook = bishop = king = knight = srow = scol = 0.0
    for (x1, y1), (x2, y2) in pairs:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        man += dx + dy
        cheb += max(dx, dy)
        euc += math.hypot(dx, dy)
        if dx == 0 and dy == 0:
            same += 1
        else:
            if dx == 0 or dy == 0:
                rook += 1
            if dx == dy:
                bishop += 1
            if max(dx, dy) <= 1:
                king += 1
            if (dx == 1 and dy == 2) or (dx == 2 and dy == 1):
                knight += 1
        if dy == 0:
            srow += 1
        if dx == 0:
            scol += 1
    return {
        "manhattan": man / n,
        "chebyshev": cheb / n,
        "euclidean": euc / n,
        "same_cell": same / n,
        "rook": rook / n,
        "bishop": bishop / n,
        "king": king / n,
        "knight": knight / n,
        "same_row": srow / n,
        "same_col": scol / n,
    }


def spatial_walks_audit(recs, rng, n_perms=2000):
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["video"]].append(r)

    def eval_stream(coord_fn, valid_fn, label):
        grid = [[coord_fn(by_v[v][p]) if valid_fn(by_v[v][p]) else None for p in range(6)] for v in range(1, 97)]
        within_pairs = [(grid[v][p], grid[v][p + 1]) for v in range(96) for p in range(5) if grid[v][p] is not None and grid[v][p + 1] is not None]
        across_pairs = [(grid[v][5], grid[v + 1][0]) for v in range(95) if grid[v][5] is not None and grid[v + 1][0] is not None]

        obs_w = walk_metrics(within_pairs)
        obs_a = walk_metrics(across_pairs)

        # Within-video position shuffle null (2000)
        nl_pos = defaultdict(list)
        gw = [list(row) for row in grid]
        for _ in range(n_perms):
            for v in range(96):
                rng.shuffle(gw[v])
            wp = [(gw[v][p], gw[v][p + 1]) for v in range(96) for p in range(5) if gw[v][p] is not None and gw[v][p + 1] is not None]
            mw = walk_metrics(wp)
            for k, val in mw.items():
                nl_pos[k].append(val)

        # Global multiset shuffle null (2000)
        flat_valid = [(v, p, grid[v][p]) for v in range(96) for p in range(6) if grid[v][p] is not None]
        flat_vals = [x[2] for x in flat_valid]
        nl_glob = defaultdict(list)
        gw2 = [list(row) for row in grid]
        for _ in range(n_perms):
            rng.shuffle(flat_vals)
            for (v, p, _), val in zip(flat_valid, flat_vals):
                gw2[v][p] = val
            wp = [(gw2[v][p], gw2[v][p + 1]) for v in range(96) for p in range(5) if gw2[v][p] is not None and gw2[v][p + 1] is not None]
            mw = walk_metrics(wp)
            for k, val in mw.items():
                nl_glob[k].append(val)

        comp = {}
        for k, oval in obs_w.items():
            for nl_name, nl_list in [("within_vid_shuf", nl_pos[k]), ("global_shuf", nl_glob[k])]:
                mu = sum(nl_list) / n_perms
                sd = math.sqrt(sum((x - mu) ** 2 for x in nl_list) / n_perms)
                z = (oval - mu) / sd if sd > 0 else 0.0
                comp.setdefault(k, {"obs_within": round(oval, 4), "obs_across": round(obs_a[k], 4)})[nl_name] = {
                    "null": round(mu, 4), "z": round(z, 3)
                }
        return {"label": label, "n_within": len(within_pairs), "n_across": len(across_pairs), "metrics": comp}

    return {
        "Vxy": eval_stream(lambda r: (COL_I[r["visual"][0]], ROW_I[r["visual"][1]]), lambda r: True, "Vxy"),
        "Mxy_strict575": eval_stream(lambda r: (COL_I[r["morse"][0]], ROW_I[r["morse"][1]]), lambda r: not (r["video"] == 95 and r["position"] == 6), "Mxy_strict575"),
    }


def same_pos_displacement_audit(recs, rng, n_perms=2000):
    """Test Vxy - Mxy displacement at the same event (575 strict XY) vs within-Mcol shuffle & global shuffle."""
    sub = [r for r in recs if not (r["video"] == 95 and r["position"] == 6)]
    assert len(sub) == 575
    m_coords = [(COL_I[r["morse"][0]], ROW_I[r["morse"][1]]) for r in sub]
    v_coords = [(COL_I[r["visual"][0]], ROW_I[r["visual"][1]]) for r in sub]
    mcols = [r["morse"][0] for r in sub]

    def calc_disp(mc, vc):
        wm = walk_metrics(list(zip(mc, vc)))
        signed = Counter((v[0] - m[0], v[1] - m[1]) for m, v in zip(mc, vc))
        cyclic = Counter(((v[0] - m[0]) % 6, (v[1] - m[1]) % 6) for m, v in zip(mc, vc))
        n = len(mc)
        def ent(cnt, k_max):
            return -sum((c / n) * math.log2(c / n) for c in cnt.values())
        wm["signed_disp_H_bits"] = ent(signed, 121)
        wm["cyclic_disp_H_bits"] = ent(cyclic, 36)
        return wm

    obs = calc_disp(m_coords, v_coords)

    by_mcol = defaultdict(list)
    for i, m in enumerate(mcols):
        by_mcol[m].append(i)

    nl_mcol = defaultdict(list)
    nl_glob = defaultdict(list)
    vw = list(v_coords)
    vw_g = list(v_coords)
    for _ in range(n_perms):
        for idxs in by_mcol.values():
            vals = [v_coords[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw[i] = val
        dm = calc_disp(m_coords, vw)
        for k, val in dm.items():
            nl_mcol[k].append(val)

        rng.shuffle(vw_g)
        dg = calc_disp(m_coords, vw_g)
        for k, val in dg.items():
            nl_glob[k].append(val)

    res = {}
    for k, oval in obs.items():
        res[k] = {"obs": round(oval, 4)}
        for nlabel, nl in [("within_Mcol_null", nl_mcol[k]), ("global_null", nl_glob[k])]:
            mu = sum(nl) / n_perms
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
            res[k][nlabel] = {"null": round(mu, 4), "z": round((oval - mu) / sd, 3) if sd > 0 else 0.0}
    return res


def main():
    rng = random.Random(SEED)
    recs = load_records()

    mir_ctrl = mrow_15_pairing_control(recs)
    uniq = uniqueness_audit(recs, rng, n_perms=2000)
    walks = spatial_walks_audit(recs, rng, n_perms=2000)
    disp = same_pos_displacement_audit(recs, rng, n_perms=2000)

    out = {
        "seed": SEED,
        "mrow_15_pairing_mirror_y_control": mir_ctrl,
        "within_video_uniqueness_audit": uniq,
        "spatial_walks_audit": walks,
        "same_pos_vxy_mxy_displacement": disp,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 11 Track 2 Summary ===")
    print("Mrow 15-pairing mirror_Y control (strict_563):")
    for t in ["Vcol", "Vrow"]:
        d = mir_ctrl["strict_563"][t]
        print(f"  {t}: mirror_Y rank={d['mirror_Y_rank_cos']}/15 cos={d['mirror_Y_cos']} (range {d['cos_min_mean_max']}) | mi={d['mirror_Y_mi']} rank_mi={d['rank_by_mi']}/15 (range {d['mi_min_mean_max']})")
    print("\nWithin-video uniqueness (z):")
    for k, u in uniq.items():
        print(f"  {k:15s}: obs={u['obs_mean_unique']:.4f} vs {u['null_mean_unique']:.4f} (z={u['z']:+.2f}, p={u['p_twosided']:.4f})")
    print("Vrow extremes:", uniq["Vrow"]["Vrow_eq6_obs_vs_null"], uniq["Vrow"]["Vrow_le2_obs_vs_null"])
    print("\nSpatial walks max |z| (within_vid_shuf):")
    for s in ["Vxy", "Mxy_strict575"]:
        zs = {k: v["within_vid_shuf"]["z"] for k, v in walks[s]["metrics"].items()}
        print(f"  {s}: {zs}")
    print("\nSame-pos displacement max |z| (within_Mcol_null):")
    print(" ", {k: v["within_Mcol_null"]["z"] for k, v in disp.items()})


if __name__ == "__main__":
    main()

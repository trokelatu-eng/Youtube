#!/usr/bin/env python3
"""
Round 18 Track 4: Video-Index Periodicity (v mod K, K=2..16 across 8 observables)
and Within-Era Aligned-Position Video-Lag Echo Scan (P=1..24 across all 8 components).
Deterministic seed 20261254; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261254
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round18/arcus_r18_track4_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}
OYGBIV_MAP = [-1, 2, 1, 4, 3, 6, 5]


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_by_v():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    by_v = {v: [None] * 6 for v in range(1, 97)}
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = CLR_IDX[r["visual"][2]]
        mc_char = r["morse"][2]
        st_mc = r["morse_character_statuses"][2]
        mclr = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "vclr": vclr,
            "mx": mx, "my": my if strict_xy else None,
            "mxy": (mx * 6 + my) if strict_xy else None,
            "mclr": mclr, "strict_xy": strict_xy,
        }
    return by_v


def k_group_2dll(group_hists):
    K_groups = len(group_hists)
    M_cats = len(group_hists[0])
    grp_tots = [sum(h) for h in group_hists]
    tot_cats = [sum(group_hists[g][c] for g in range(K_groups)) for c in range(M_cats)]
    N = sum(grp_tots)
    if N == 0:
        return 0.0
    stat = 0.0
    for g in range(K_groups):
        ng = grp_tots[g]
        if ng == 0:
            continue
        hg = group_hists[g]
        for c in range(M_cats):
            cnt = hg[c]
            if cnt > 0:
                p0 = tot_cats[c] / N
                stat += cnt * math.log((cnt / ng) / p0)
    return 2.0 * stat


def mod_k_scan(by_v, v_lo, v_hi, label, rng, n_perm=500):
    vids = list(range(v_lo, v_hi + 1))
    nv = len(vids)

    # Precompute LOVO Mcol hits per video globally
    tot_mc = [[0] * 6 for _ in range(36)]
    for v in range(1, 97):
        for r in by_v[v]:
            tot_mc[r["vxy"]][r["mx"]] += 1

    def build_hist_vec(key, M, filter_fn=lambda r: True):
        return [[sum(1 for r in by_v[v] if filter_fn(r) and r[key] == c) for c in range(M)] for v in vids]

    obs_vecs = {
        "Vcol": build_hist_vec("vx", 6),
        "Vrow": build_hist_vec("vy", 6),
        "Vclr": build_hist_vec("vclr", 7),
        "Mcol": build_hist_vec("mx", 6),
        "Mrow": build_hist_vec("my", 6, lambda r: r["strict_xy"]),
        "Mclr": build_hist_vec("mclr", 7, lambda r: r["mclr"] is not None),
        "Mcol_lovo_acc": [],
        "Vclr_xor1": [],
    }
    for v in vids:
        vr = by_v[v]
        vsub = Counter((r["vxy"], r["mx"]) for r in vr)
        h = sum(1 for r in vr if r["mx"] == max(range(6), key=lambda k: tot_mc[r["vxy"]][k] - vsub[(r["vxy"], k)]))
        obs_vecs["Mcol_lovo_acc"].append([h, 6 - h])
        x1 = sum(1 for k in range(5) if OYGBIV_MAP[vr[k]["vclr"]] == vr[k + 1]["vclr"])
        obs_vecs["Vclr_xor1"].append([x1, 5 - x1])

    # Permute video indices identically across all observables so max15 correction is exact
    perm_orders = [list(range(nv)) for _ in range(n_perm)]
    for po in perm_orders:
        rng.shuffle(po)

    results = {}
    Ks = list(range(2, 17))
    for nm, vecs in obs_vecs.items():
        M = len(vecs[0])
        def eval_all_k(order):
            stats = []
            for K in Ks:
                gh = [[0] * M for _ in range(K)]
                for pos_i, orig_i in enumerate(order):
                    g = vids[pos_i] % K
                    row = vecs[orig_i]
                    gg = gh[g]
                    for c in range(M):
                        gg[c] += row[c]
                stats.append(k_group_2dll(gh))
            return stats

        obs_stats = eval_all_k(list(range(nv)))
        null_by_k = [[] for _ in Ks]
        for po in perm_orders:
            st = eval_all_k(po)
            for ki, val in enumerate(st):
                null_by_k[ki].append(val)

        # Compute z and p per K, and p_max15 using standardized z across K=2..16
        k_rows = []
        means_stds = []
        for ki, K in enumerate(Ks):
            arr = null_by_k[ki]
            mu = sum(arr) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
            means_stds.append((mu, sd))
            z = (obs_stats[ki] - mu) / sd if sd > 1e-12 else 0.0
            p = (1 + sum(1 for x in arr if x >= obs_stats[ki])) / (n_perm + 1)
            k_rows.append({"K": K, "stat": obs_stats[ki], "z": z, "p": p})

        max_null_zs = []
        for pi in range(n_perm):
            mz = -1e9
            for ki in range(len(Ks)):
                mu, sd = means_stds[ki]
                if sd > 1e-12:
                    zv = (null_by_k[ki][pi] - mu) / sd
                    if zv > mz:
                        mz = zv
            max_null_zs.append(mz)
        for kr in k_rows:
            kr["p_max15"] = (1 + sum(1 for mz in max_null_zs if mz >= kr["z"])) / (n_perm + 1)

        k_rows_sorted = sorted(k_rows, key=lambda r: -r["z"])
        k2_row = [r for r in k_rows if r["K"] == 2][0]
        results[nm] = {"best": k_rows_sorted[0], "second": k_rows_sorted[1], "K2": k2_row}
    return {"label": label, "n_videos": nv, "observables": results}


def lag_p_scan(by_v, rng, n_perm=500):
    """Within-era aligned-position video lag scan P=1..24 across all 8 components."""
    comps = [("Vcol", "vx"), ("Vrow", "vy"), ("Vxy", "vxy"), ("Vclr", "vclr"),
             ("Mcol", "mx"), ("Mrow", "my"), ("Mxy", "mxy"), ("Mclr", "mclr")]
    Ps_early = list(range(1, 13))
    Ps_all = list(range(1, 25))

    # Build permutation shuffles separately within V01-36 and V37-96
    early_vs = list(range(1, 37))
    late_vs = list(range(37, 97))
    perm_maps = []
    for _ in range(n_perm):
        ep = list(early_vs); rng.shuffle(ep)
        lp = list(late_vs); rng.shuffle(lp)
        mp = {}
        for ov, sv in zip(early_vs, ep): mp[ov] = by_v[sv]
        for ov, sv in zip(late_vs, lp): mp[ov] = by_v[sv]
        perm_maps.append(mp)

    out = {}
    for nm, key in comps:
        def eval_lags(vmap):
            rates_late = []
            rates_pool = []
            tots_late = []
            tots_pool = []
            for P in Ps_all:
                hl = tl = he = te = 0
                for v in range(37 + P, 97):
                    a, b = vmap[v], vmap[v - P]
                    for p in range(6):
                        va, vb = a[p][key], b[p][key]
                        if va is not None and vb is not None:
                            tl += 1
                            if va == vb: hl += 1
                if P <= 12:
                    for v in range(1 + P, 37):
                        a, b = vmap[v], vmap[v - P]
                        for p in range(6):
                            va, vb = a[p][key], b[p][key]
                            if va is not None and vb is not None:
                                te += 1
                                if va == vb: he += 1
                rates_late.append(hl / tl if tl else 0.0)
                tots_late.append((hl, tl))
                tp = tl + te
                hp = hl + he
                rates_pool.append(hp / tp if tp else 0.0)
                tots_pool.append((hp, tp))
            return rates_late, tots_late, rates_pool, tots_pool

        obs_rl, obs_tl, obs_rp, obs_tp = eval_lags(by_v)
        null_rl = [[] for _ in Ps_all]
        null_rp = [[] for _ in Ps_all]
        for mp in perm_maps:
            rl, _, rp, _ = eval_lags(mp)
            for pi in range(len(Ps_all)):
                null_rl[pi].append(rl[pi])
                null_rp[pi].append(rp[pi])

        def summarize(obs_r, obs_t, null_r):
            rows = []
            ms = []
            for pi, P in enumerate(Ps_all):
                arr = null_r[pi]
                mu = sum(arr) / n_perm
                sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
                ms.append((mu, sd))
                z = (obs_r[pi] - mu) / sd if sd > 1e-12 else 0.0
                p = (1 + sum(1 for x in arr if x >= obs_r[pi])) / (n_perm + 1)
                rows.append({"P": P, "hits": obs_t[pi][0], "tot": obs_t[pi][1], "rate": obs_r[pi], "null_mean": mu, "z": z, "p": p})
            mzs = []
            for idx in range(n_perm):
                mz = -1e9
                for pi in range(len(Ps_all)):
                    mu, sd = ms[pi]
                    if sd > 1e-12:
                        zv = (null_r[pi][idx] - mu) / sd
                        if zv > mz: mz = zv
                mzs.append(mz)
            for row in rows:
                row["p_max24"] = (1 + sum(1 for mz in mzs if mz >= row["z"])) / (n_perm + 1)
            p2 = [r for r in rows if r["P"] == 2][0]
            rows.sort(key=lambda r: -r["z"])
            return {"best": rows[0], "second": rows[1], "P2": p2}

        out[nm] = {
            "within_era_pooled": summarize(obs_rp, obs_tp, null_rp),
            "V37_96_only": summarize(obs_rl, obs_tl, null_rl),
        }
    return out


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v = load_by_v()

    modk = {
        "V01-96": mod_k_scan(by_v, 1, 96, "V01-96", rng, 500),
        "V37-96": mod_k_scan(by_v, 37, 96, "V37-96", rng, 500),
    }

    lagp = lag_p_scan(by_v, rng, 500)

    elapsed = time.time() - t0
    out = {"meta": {"seed": SEED, "elapsed_s": elapsed}, "mod_k_scans": modk, "lag_p_scans": lagp}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 4 done in {elapsed:.2f}s")
    for era, d in modk.items():
        print(f"  Mod-K {era}:")
        for nm, v in d["observables"].items():
            b = v["best"]
            k2 = v["K2"]
            print(f"    {nm:14s}: best K={b['K']:2d} z={b['z']:+.2f} p={b['p']:.3f} p_max15={b['p_max15']:.3f} | K=2 z={k2['z']:+.2f}")
    print("  Lag-P pooled / V37-96:")
    for nm, v in lagp.items():
        bp = v["within_era_pooled"]["best"]
        p2 = v["within_era_pooled"]["P2"]
        bl = v["V37_96_only"]["best"]
        print(f"    {nm:5s}: pool best P={bp['P']:2d} ({bp['hits']}/{bp['tot']}) z={bp['z']:+.2f} p_max24={bp['p_max24']:.3f} | P=2 z={p2['z']:+.2f} | late best P={bl['P']:2d} z={bl['z']:+.2f} p_max24={bl['p_max24']:.3f}")


if __name__ == "__main__":
    main()

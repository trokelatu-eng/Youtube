#!/usr/bin/env python3
"""
Round 15 Track 2: Classical Cipher Families (Bifid/Fractionation p=2..12,
All 10,368 GL(2, Z_6) 2D Affine Bijections, Word-Delimiter Gap CV & Zipf Entropy).
Deterministic seed 20261240; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261240
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round15/arcus_r15_track2_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_records():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = []
    for idx, r in enumerate(raw["records"]):
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = r["visual"][2]
        mclr = r["morse"][2]
        recs.append({
            "idx": idx,
            "v": r["video"],
            "p": r["position"],
            "vx": vx,
            "vy": vy,
            "vxy": vx * 6 + vy,
            "mx": mx,
            "my": my,
            "mxy": mx * 6 + my,
            "vclr": vclr,
            "mclr": mclr,
            "strict_xy": (r["morse_character_statuses"][1] == "identified"),
            "strict_mclr": (r["morse_character_statuses"][2] == "identified" and mclr in CLRS),
            "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
        })
    return recs


def ioc_36(seq):
    n = len(seq)
    if n < 2:
        return 0.0
    cnt = [0] * 36
    for x in seq:
        cnt[x] += 1
    num = sum(c * (c - 1) for c in cnt)
    return num / (n * (n - 1))


def mi_36x36(a_seq, b_seq):
    n = len(a_seq)
    ca = [0] * 36
    cb = [0] * 36
    cab = [[0] * 36 for _ in range(36)]
    for a, b in zip(a_seq, b_seq):
        ca[a] += 1
        cb[b] += 1
        cab[a][b] += 1
    mi = 0.0
    inv_n = 1.0 / n
    for a in range(36):
        na = ca[a]
        if na == 0:
            continue
        row = cab[a]
        for b in range(36):
            nab = row[b]
            if nab > 0:
                mi += (nab * inv_n) * math.log2((nab * n) / (na * cb[b]))
    return mi


def bifid_transform(coords, p, mode):
    """
    coords: list of (x, y) truncated to multiple of p.
    mode:
      'un_xy': flatten [x0,y0,...], split into [0:p] and [p:2p] -> pair (S[k], S[k+p])
      'un_yx': flatten [y0,x0,...], split into [0:p] and [p:2p] -> pair (S[k], S[k+p])
      're_xy': concat [x0..x_{p-1}, y0..y_{p-1}] -> pair (S[2k], S[2k+1])
      're_yx': concat [y0..y_{p-1}, x0..x_{p-1}] -> pair (S[2k], S[2k+1])
    """
    m = (len(coords) // p) * p
    out = []
    for base in range(0, m, p):
        blk = coords[base:base + p]
        if mode == "un_xy":
            S = []
            for x, y in blk:
                S.append(x)
                S.append(y)
            for k in range(p):
                out.append(S[k] * 6 + S[k + p])
        elif mode == "un_yx":
            S = []
            for x, y in blk:
                S.append(y)
                S.append(x)
            for k in range(p):
                out.append(S[k] * 6 + S[k + p])
        elif mode == "re_xy":
            S = [x for x, _ in blk] + [y for _, y in blk]
            for k in range(p):
                out.append(S[2 * k] * 6 + S[2 * k + 1])
        elif mode == "re_yx":
            S = [y for _, y in blk] + [x for x, _ in blk]
            for k in range(p):
                out.append(S[2 * k] * 6 + S[2 * k + 1])
    return out


def bifid_scan(recs_sub, label, rng, n_perm=300):
    """Test Bifid period p=2..12 for M and V against within-video position shuffles."""
    n_vid = len(recs_sub) // 6
    m_coords = [(r["mx"], r["my"]) for r in recs_sub]
    v_coords = [(r["vx"], r["vy"]) for r in recs_sub]
    m_flat = [r["mxy"] for r in recs_sub]
    v_flat = [r["vxy"] for r in recs_sub]
    base_ioc_m = ioc_36(m_flat)
    base_ioc_v = ioc_36(v_flat)
    base_mi = mi_36x36(m_flat, v_flat)

    # Pre-generate 300 within-video shuffles of m_coords and v_coords (jointly & separately)
    shuf_m_list = []
    shuf_v_list = []
    for _ in range(n_perm):
        sm = list(m_coords)
        sv = list(v_coords)
        for vi in range(n_vid):
            b = vi * 6
            sub_m = sm[b:b + 6]
            rng.shuffle(sub_m)
            sm[b:b + 6] = sub_m
            sub_v = sv[b:b + 6]
            rng.shuffle(sub_v)
            sv[b:b + 6] = sub_v
        shuf_m_list.append(sm)
        shuf_v_list.append(sv)

    modes = ["un_xy", "un_yx", "re_xy", "re_yx"]
    results = []
    for side, coords, partner_flat, shuf_list in [
        ("M", m_coords, v_flat, shuf_m_list),
        ("V", v_coords, m_flat, shuf_v_list),
    ]:
        for p in range(2, 13):
            m_len = (len(coords) // p) * p
            p_sub = partner_flat[:m_len]
            for mode in modes:
                tr = bifid_transform(coords, p, mode)
                obs_ioc = ioc_36(tr)
                obs_mi = mi_36x36(tr, p_sub)
                # Fast p-value against 300 within-video position shuffles
                # Compute all 300 only for IoC and MI
                null_ioc = []
                null_mi = []
                for idx_s in range(n_perm):
                    st = bifid_transform(shuf_list[idx_s], p, mode)
                    null_ioc.append(ioc_36(st))
                    null_mi.append(mi_36x36(st, p_sub))
                mu_i = sum(null_ioc) / n_perm
                sd_i = math.sqrt(sum((x - mu_i) ** 2 for x in null_ioc) / n_perm)
                z_i = (obs_ioc - mu_i) / sd_i if sd_i > 1e-12 else 0.0
                p_i = (1 + sum(1 for x in null_ioc if x >= obs_ioc)) / (n_perm + 1)

                mu_m = sum(null_mi) / n_perm
                sd_m = math.sqrt(sum((x - mu_m) ** 2 for x in null_mi) / n_perm)
                z_m = (obs_mi - mu_m) / sd_m if sd_m > 1e-12 else 0.0
                p_m = (1 + sum(1 for x in null_mi if x >= obs_mi)) / (n_perm + 1)
                results.append({
                    "side": side,
                    "p": p,
                    "mode": mode,
                    "n_used": m_len,
                    "obs_ioc": obs_ioc,
                    "z_ioc": z_i,
                    "p_ioc": p_i,
                    "obs_mi": obs_mi,
                    "z_mi": z_m,
                    "p_mi": p_m,
                })

    p6_only = [r for r in results if r["p"] == 6]
    by_zioc = sorted(results, key=lambda r: -r["z_ioc"])
    by_zmi = sorted(results, key=lambda r: -r["z_mi"])
    return {
        "label": label,
        "n": len(recs_sub),
        "base_ioc_m": base_ioc_m,
        "base_ioc_v": base_ioc_v,
        "base_mi_mv": base_mi,
        "n_tests": len(results),
        "p6_results": p6_only,
        "top5_by_z_ioc": by_zioc[:5],
        "top5_by_z_mi": by_zmi[:5],
    }


def build_gl2_z6():
    """Return all 288 invertible 2x2 matrices over Z_6 with det in {1, 5} mod 6."""
    mats = []
    for a in range(6):
        for b in range(6):
            for c in range(6):
                for d in range(6):
                    det = (a * d - b * c) % 6
                    if det in (1, 5):
                        # Precompute Ax mod 6 for vxy in 0..35 -> (tx, ty)
                        tx_arr = []
                        ty_arr = []
                        for vx in range(6):
                            for vy in range(6):
                                tx_arr.append((a * vx + b * vy) % 6)
                                ty_arr.append((c * vx + d * vy) % 6)
                        mats.append(((a, b, c, d), tx_arr, ty_arr))
    return mats


def gl2_z6_scan(items, gl2_mats, rng, n_perm=200):
    """Exact scan over all 288 * 36 = 10,368 invertible 2D affine ciphers Mxy = (A*Vxy + s) mod 6."""
    n = len(items)
    vx = [it["vx"] for it in items]
    vy = [it["vy"] for it in items]
    vxy = [it["vxy"] for it in items]
    mc = [it["mx"] for it in items]
    mr = [it["my"] for it in items]
    mxy = [it["mxy"] for it in items]

    def eval_max(mr_vec, mc_vec):
        # Aggregate (vxy, mx, my) pairs for speed
        pair_cnt = Counter(zip(vxy, mc_vec, mr_vec))
        pairs = list(pair_cnt.items())
        best_mxy = -1
        best_mxy_params = None
        best_mcol = -1
        best_mcol_params = None
        for A, tx_arr, ty_arr in gl2_mats:
            bins_xy = [0] * 36
            bins_x = [0, 0, 0, 0, 0, 0]
            for (v, mx_v, my_v), cnt in pairs:
                sx = (mx_v - tx_arr[v]) % 6
                sy = (my_v - ty_arr[v]) % 6
                bins_xy[sx * 6 + sy] += cnt
                bins_x[sx] += cnt
            m1 = max(bins_xy)
            if m1 > best_mxy:
                idx1 = bins_xy.index(m1)
                best_mxy = m1
                best_mxy_params = (A, (idx1 // 6, idx1 % 6))
            m2 = max(bins_x)
            if m2 > best_mcol:
                best_mcol = m2
                best_mcol_params = (A, bins_x.index(m2))
        return best_mxy, best_mxy_params, best_mcol, best_mcol_params

    obs_mxy, obs_mxy_p, obs_mcol, obs_mcol_p = eval_max(mr, mc)

    # Null 1: within-Mcol shuffle of Mrow (preserves Vxy -> Mcol)
    by_mc = [[] for _ in range(6)]
    for i, c in enumerate(mc):
        by_mc[c].append(i)
    perm_mr = list(mr)
    null_wmc_mxy = []
    for _ in range(n_perm):
        for c in range(6):
            idxs = by_mc[c]
            vals = [mr[i] for i in idxs]
            rng.shuffle(vals)
            for idx, val in zip(idxs, vals):
                perm_mr[idx] = val
        bmxy, _, _, _ = eval_max(perm_mr, mc)
        null_wmc_mxy.append(bmxy)

    # Null 2: free shuffle of Mxy
    perm_mxy = list(mxy)
    null_free_mxy = []
    null_free_mcol = []
    for _ in range(n_perm):
        rng.shuffle(perm_mxy)
        pmc = [x // 6 for x in perm_mxy]
        pmr = [x % 6 for x in perm_mxy]
        bmxy, _, bmcol, _ = eval_max(pmr, pmc)
        null_free_mxy.append(bmxy)
        null_free_mcol.append(bmcol)

    def summ(obs, nulls):
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        z = (obs - mu) / sd if sd > 1e-12 else 0.0
        p = (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)
        return {"obs": obs, "rate": obs / n, "null_mean": mu, "null_std": sd, "z": z, "p": p}

    return {
        "n": n,
        "best_mxy_params": {"A": obs_mxy_p[0], "shift": obs_mxy_p[1]},
        "mxy_vs_within_mcol_null": summ(obs_mxy, null_wmc_mxy),
        "mxy_vs_free_null": summ(obs_mxy, null_free_mxy),
        "best_mcol_params": {"A_row0": obs_mcol_p[0][:2], "s0": obs_mcol_p[1]},
        "mcol_vs_free_null": summ(obs_mcol, null_free_mcol),
    }


def gap_stats(seq, target_syms, rng, n_perm=500):
    """Compute inter-arrival gap stats & CV vs 500 full permutations."""
    n = len(seq)
    out = {}
    # Precompute permutation index arrays once
    perms = []
    base = list(range(n))
    for _ in range(n_perm):
        p = list(base)
        rng.shuffle(p)
        perms.append(p)

    for sym in target_syms:
        positions = [i for i, x in enumerate(seq) if x == sym]
        k = len(positions)
        if k < 10:
            continue
        gaps = [positions[i + 1] - positions[i] for i in range(k - 1)]
        ng = len(gaps)
        mu = sum(gaps) / ng
        sd = math.sqrt(sum((g - mu) ** 2 for g in gaps) / ng)
        cv = sd / mu if mu > 1e-12 else 0.0
        max_gap = max(gaps)
        # Null CV distribution
        pos_set = set(positions)
        flags = [1 if i in pos_set else 0 for i in range(n)]
        null_cvs = []
        for perm in perms:
            ppos = [i for i, pi in enumerate(perm) if flags[pi]]
            pgaps = [ppos[i + 1] - ppos[i] for i in range(k - 1)]
            pmu = sum(pgaps) / ng
            psd = math.sqrt(sum((g - pmu) ** 2 for g in pgaps) / ng)
            null_cvs.append(psd / pmu)
        n_mu = sum(null_cvs) / n_perm
        n_sd = math.sqrt(sum((x - n_mu) ** 2 for x in null_cvs) / n_perm)
        z_cv = (cv - n_mu) / n_sd if n_sd > 1e-12 else 0.0
        p_low_cv = (1 + sum(1 for x in null_cvs if x <= cv)) / (n_perm + 1)
        out[str(sym)] = {
            "count": k,
            "freq": k / n,
            "mean_gap": mu,
            "std_gap": sd,
            "cv": cv,
            "max_gap": max_gap,
            "null_cv_mean": n_mu,
            "z_cv": z_cv,
            "p_low_cv": p_low_cv,
        }
    return out


def stream_entropies_and_zipf(recs):
    def h1(seq):
        c = Counter(seq)
        n = len(seq)
        return -sum((cnt / n) * math.log2(cnt / n) for cnt in c.values()), c

    def cond_h(pairs):
        if not pairs:
            return 0.0
        ca = Counter(a for a, _ in pairs)
        cab = Counter(pairs)
        n = len(pairs)
        return -sum((cnt / n) * math.log2(cnt / ca[a]) for (a, _), cnt in cab.items())

    res = {}
    for name, getter, valid_fn in [
        ("Vxy", lambda r: r["vxy"], lambda r: True),
        ("Mxy", lambda r: r["mxy"], lambda r: r["strict_xy"]),
        ("Vclr", lambda r: r["vclr"], lambda r: True),
        ("Mclr", lambda r: r["mclr"], lambda r: r["strict_mclr"]),
        ("Vcol", lambda r: COLS[r["vx"]], lambda r: True),
        ("Mcol", lambda r: COLS[r["mx"]], lambda r: True),
        ("Vrow", lambda r: r["vy"] + 1, lambda r: True),
        ("Mrow", lambda r: r["my"] + 1, lambda r: r["strict_xy"]),
    ]:
        valid_seq = [getter(r) for r in recs if valid_fn(r)]
        h_uni, counts = h1(valid_seq)
        within_pairs = []
        cross_pairs = []
        for i in range(1, len(recs)):
            r0, r1 = recs[i - 1], recs[i]
            if not (valid_fn(r0) and valid_fn(r1)):
                continue
            if r1["v"] == r0["v"] and r1["p"] == r0["p"] + 1:
                within_pairs.append((getter(r0), getter(r1)))
            elif r1["v"] == r0["v"] + 1 and r0["p"] == 6 and r1["p"] == 1:
                cross_pairs.append((getter(r0), getter(r1)))
        sorted_cnts = sorted(counts.values(), reverse=True)
        n_v = len(valid_seq)
        res[name] = {
            "n": n_v,
            "n_unique": len(counts),
            "H1_bits": h_uni,
            "H_within_cond_bits": cond_h(within_pairs),
            "n_within_pairs": len(within_pairs),
            "H_cross_cond_bits": cond_h(cross_pairs),
            "n_cross_pairs": len(cross_pairs),
            "top5_share": sum(sorted_cnts[:5]) / n_v,
            "top10_share": sum(sorted_cnts[:10]) / n_v,
            "min_count": sorted_cnts[-1],
            "max_count": sorted_cnts[0],
        }
    return res


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    # 1. Bifid scan on V01-94 (564 all-strict events), V01-36 (216), V37-94 (348)
    v01_94 = [r for r in recs if 1 <= r["v"] <= 94]
    v01_36 = [r for r in recs if 1 <= r["v"] <= 36]
    v37_94 = [r for r in recs if 37 <= r["v"] <= 94]
    bifid = {
        "V01-94": bifid_scan(v01_94, "V01-94", rng, n_perm=300),
        "V01-36": bifid_scan(v01_36, "V01-36", rng, n_perm=300),
        "V37-94": bifid_scan(v37_94, "V37-94", rng, n_perm=300),
    }

    # 2. All 10,368 GL(2, Z_6) invertible 2D affine maps
    gl2_mats = build_gl2_z6()
    strict_xy = [r for r in recs if r["strict_xy"]]
    gl2 = {
        "V01-12": gl2_z6_scan([r for r in strict_xy if r["v"] <= 12], gl2_mats, rng, n_perm=200),
        "V01-36": gl2_z6_scan([r for r in strict_xy if r["v"] <= 36], gl2_mats, rng, n_perm=200),
        "V37-96": gl2_z6_scan([r for r in strict_xy if r["v"] >= 37], gl2_mats, rng, n_perm=200),
        "V01-96": gl2_z6_scan(strict_xy, gl2_mats, rng, n_perm=200),
    }

    # 3. Gap CV & Entropy/Zipf
    vclr_seq = [r["vclr"] for r in recs]
    mclr_seq = [r["mclr"] if r["strict_mclr"] else None for r in recs]
    vxy_counts = Counter(r["vxy"] for r in recs)
    top12_vxy = [k for k, _ in vxy_counts.most_common(12)]
    mxy_counts = Counter(r["mxy"] for r in strict_xy)
    top12_mxy = [k for k, _ in mxy_counts.most_common(12)]

    gaps = {
        "Vclr": gap_stats(vclr_seq, list(CLRS), rng, n_perm=500),
        "Mclr": gap_stats(mclr_seq, list(CLRS), rng, n_perm=500),
        "Vcol": gap_stats([COLS[r["vx"]] for r in recs], list(COLS), rng, n_perm=500),
        "Mcol": gap_stats([COLS[r["mx"]] for r in recs], list(COLS), rng, n_perm=500),
        "Vrow": gap_stats([r["vy"] + 1 for r in recs], [1, 2, 3, 4, 5, 6], rng, n_perm=500),
        "Mrow": gap_stats([r["my"] + 1 if r["strict_xy"] else None for r in recs], [1, 2, 3, 4, 5, 6], rng, n_perm=500),
        "Vxy_top12": gap_stats([r["vxy"] for r in recs], top12_vxy, rng, n_perm=500),
        "Mxy_top12": gap_stats([r["mxy"] if r["strict_xy"] else None for r in recs], top12_mxy, rng, n_perm=500),
    }
    entropies = stream_entropies_and_zipf(recs)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": len(recs), "n_strict_xy": len(strict_xy), "n_gl2_mats": len(gl2_mats), "elapsed_s": elapsed},
        "bifid_scan": bifid,
        "gl2_z6_scan": gl2,
        "gap_cv_stats": gaps,
        "entropies_and_zipf": entropies,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 2 done in {elapsed:.2f}s")
    for k, b in bifid.items():
        top_i = b["top5_by_z_ioc"][0]
        top_m = b["top5_by_z_mi"][0]
        print(f"  Bifid {k}: base_ioc(M={b['base_ioc_m']:.4f}, V={b['base_ioc_v']:.4f}) base_mi={b['base_mi_mv']:.4f} | "
              f"best_ioc {top_i['side']} p={top_i['p']} {top_i['mode']} z={top_i['z_ioc']:+.2f} p={top_i['p_ioc']:.3f} | "
              f"best_mi {top_m['side']} p={top_m['p']} {top_m['mode']} z={top_m['z_mi']:+.2f} p={top_m['p_mi']:.3f}")
    for k, g in gl2.items():
        w = g["mxy_vs_within_mcol_null"]
        f = g["mxy_vs_free_null"]
        mc = g["mcol_vs_free_null"]
        print(f"  GL(2,Z6) {k} (n={g['n']}): best_Mxy={w['obs']} ({w['rate']:.3f}) A={g['best_mxy_params']['A']} s={g['best_mxy_params']['shift']} | "
              f"vs within_mc z={w['z']:+.2f} p={w['p']:.3f} | vs free z={f['z']:+.2f} | best_Mcol={mc['obs']} z={mc['z']:+.2f}")
    print("Lowest CV gaps:")
    all_gap_rows = []
    for fam, d in gaps.items():
        for sym, st in d.items():
            all_gap_rows.append((st["p_low_cv"], st["z_cv"], fam, sym, st["count"], st["mean_gap"], st["cv"]))
    all_gap_rows.sort()
    for row in all_gap_rows[:8]:
        print(f"  {row[2]}={row[3]} (k={row[4]}): mean_gap={row[5]:.2f} CV={row[6]:.3f} z_cv={row[1]:+.2f} p_low={row[0]:.3f}")
    print("Entropies:")
    for k, v in entropies.items():
        print(f"  {k} (n={v['n']}, uniq={v['n_unique']}): H1={v['H1_bits']:.4f} H_within={v['H_within_cond_bits']:.4f} H_cross={v['H_cross_cond_bits']:.4f}")


if __name__ == "__main__":
    main()

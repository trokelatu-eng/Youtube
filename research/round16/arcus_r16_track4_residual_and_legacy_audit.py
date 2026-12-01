#!/usr/bin/env python3
"""
Round 16 Track 4: Complete 6x6=36 Lag-1 Cross-Channel MI Matrix (CBC/Autokey Check),
8-Component Within-Video Self-Avoidance, and Global zlib / 2-gram / 3-gram Audit vs G_R15 Null.
Deterministic seed 20261246; strictly read-only on validation data.
"""
import json
import math
import random
import time
import zlib
from collections import Counter

SEED = 20261246
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round16/arcus_r16_track4_results.json"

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
        strict_all = bool(r["strictly_supported_for_constraint_tests"])
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "vclr": vclr,
            "mx": mx, "my": my if strict_xy else None,
            "mxy": (mx * 6 + my) if strict_xy else None,
            "mclr": mclr,
            "strict_xy": strict_xy, "strict_mclr": (mclr is not None), "strict_all": strict_all,
        }
    return by_v


def calc_mi_pairs(xs, ys, Kx, Ky):
    n = len(xs)
    if n == 0:
        return 0.0
    cx = [0] * Kx
    cy = [0] * Ky
    cxy = [[0] * Ky for _ in range(Kx)]
    for x, y in zip(xs, ys):
        cx[x] += 1
        cy[y] += 1
        cxy[x][y] += 1
    mi = 0.0
    inv_n = 1.0 / n
    for x in range(Kx):
        nx = cx[x]
        if nx == 0:
            continue
        row = cxy[x]
        for y in range(Ky):
            nxy = row[y]
            if nxy > 0:
                mi += (nxy * inv_n) * math.log2((nxy * n) / (nx * cy[y]))
    return mi


def lag1_36_matrix(by_v, vids, mode, rng, n_perm=500):
    """
    mode='within': pos k -> k+1 within each video in vids. Null shuffles positions within each video.
    mode='cross': pos 6 (v) -> pos 1 (v+1) for consecutive videos. Null shuffles pos 1 across vids.
    """
    comps = [("Vcol", "vx", 6), ("Vrow", "vy", 6), ("Vclr", "vclr", 7),
             ("Mcol", "mx", 6), ("Mrow", "my", 6), ("Mclr", "mclr", 7)]

    def extract_pairs(v_seq_map, kx_key, ky_key):
        xs = []
        ys = []
        if mode == "within":
            for v in vids:
                vr = v_seq_map[v]
                for k in range(5):
                    xv = vr[k][kx_key]
                    yv = vr[k + 1][ky_key]
                    if xv is not None and yv is not None:
                        xs.append(xv)
                        ys.append(yv)
        else:
            vset = set(vids)
            for v in vids:
                if (v + 1) in vset:
                    xv = v_seq_map[v][5][kx_key]
                    yv = v_seq_map[v + 1][0][ky_key]
                    if xv is not None and yv is not None:
                        xs.append(xv)
                        ys.append(yv)
        return xs, ys

    obs_mi = {}
    pair_ns = {}
    for nx, kx, Kx in comps:
        for ny, ky, Ky in comps:
            xs, ys = extract_pairs(by_v, kx, ky)
            obs_mi[(nx, ny)] = calc_mi_pairs(xs, ys, Kx, Ky)
            pair_ns[(nx, ny)] = len(xs)

    null_mis = {k: [] for k in obs_mi}
    for _ in range(n_perm):
        perm_map = {}
        if mode == "within":
            for v in vids:
                arr = list(by_v[v])
                rng.shuffle(arr)
                perm_map[v] = arr
        else:
            # Shuffle videos across vids list (preserving within-vid, breaking cross-vid alignment)
            shuffled_vs = list(vids)
            rng.shuffle(shuffled_vs)
            for orig_v, src_v in zip(vids, shuffled_vs):
                perm_map[orig_v] = by_v[src_v]
        for nx, kx, Kx in comps:
            for ny, ky, Ky in comps:
                xs, ys = extract_pairs(perm_map, kx, ky)
                null_mis[(nx, ny)].append(calc_mi_pairs(xs, ys, Kx, Ky))

    rows = []
    for (nx, ny), obs in obs_mi.items():
        arr = null_mis[(nx, ny)]
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        z = (obs - mu) / sd if sd > 1e-12 else 0.0
        p = (1 + sum(1 for x in arr if x >= obs)) / (n_perm + 1)
        rows.append({
            "src": nx, "dst": ny, "n": pair_ns[(nx, ny)],
            "obs_bits": obs, "null_mean": mu, "z": z, "p": p,
        })
    rows.sort(key=lambda r: -r["z"])
    # Multiple-testing max null across 36 pairs
    max_z_null = []
    # Approximate p_max36 cleanly from empirical max across the 500 perm draws using standardized z
    stats_lookup = {(r["src"], r["dst"]): (sum(null_mis[(r["src"], r["dst"])]) / n_perm,
                                            math.sqrt(sum((x - sum(null_mis[(r["src"], r["dst"])]) / n_perm) ** 2 for x in null_mis[(r["src"], r["dst"])]) / n_perm))
                    for r in rows}
    max_null_z_per_perm = []
    for pi in range(n_perm):
        mz = -1e9
        for k, (mu, sd) in stats_lookup.items():
            if sd > 1e-12:
                zv = (null_mis[k][pi] - mu) / sd
                if zv > mz:
                    mz = zv
        max_null_z_per_perm.append(mz)
    for r in rows:
        r["p_max36"] = (1 + sum(1 for mz in max_null_z_per_perm if mz >= r["z"])) / (n_perm + 1)
    return {"mode": mode, "n_videos": len(vids), "top8": rows[:8], "all_36": rows}


def self_avoidance_8(by_v, vids, label, rng, n_perm=500):
    """Test unique/video and lag-1 match for all 8 components vs 500 global shuffles."""
    comps = [("Vcol", "vx"), ("Vrow", "vy"), ("Vxy", "vxy"), ("Vclr", "vclr"),
             ("Mcol", "mx"), ("Mrow", "my"), ("Mxy", "mxy"), ("Mclr", "mclr")]
    out = {"label": label, "n_videos": len(vids)}
    # Build global lists per component
    for nm, key in comps:
        # Only use videos where ALL 6 positions are valid for this component
        valid_vs = [v for v in vids if all(r[key] is not None for r in by_v[v])]
        seqs = [[r[key] for r in by_v[v]] for v in valid_vs]
        nv = len(seqs)
        def eval_s(s_list):
            uq = sum(len(set(s)) for s in s_list) / nv
            l1 = sum(1 for s in s_list for k in range(5) if s[k] == s[k + 1]) / (5 * nv)
            return uq, l1

        obs_uq, obs_l1 = eval_s(seqs)
        flat = [x for s in seqs for x in s]
        null_uq, null_l1 = [], []
        for _ in range(n_perm):
            rng.shuffle(flat)
            s_perm = [flat[i * 6:(i + 1) * 6] for i in range(nv)]
            u, l = eval_s(s_perm)
            null_uq.append(u)
            null_l1.append(l)
        mu_u = sum(null_uq) / n_perm
        sd_u = math.sqrt(sum((x - mu_u) ** 2 for x in null_uq) / n_perm)
        mu_l = sum(null_l1) / n_perm
        sd_l = math.sqrt(sum((x - mu_l) ** 2 for x in null_l1) / n_perm)
        out[nm] = {
            "n_complete_videos": nv,
            "uniq_per_vid": obs_uq,
            "null_uniq": mu_u,
            "z_uniq": (obs_uq - mu_u) / sd_u if sd_u > 1e-12 else 0.0,
            "lag1_same": obs_l1,
            "null_lag1": mu_l,
            "z_lag1": (obs_l1 - mu_l) / sd_l if sd_l > 1e-12 else 0.0,
        }
    return out


def zlib_and_ngram_vs_gr15(by_v, rng, n_sim=500):
    """Compare zlib level-9 size and 2-gram/3-gram repeats against 500 synthetic draws from G_R15."""
    # Fit G_R15 empirical tables cleanly from all records
    all_recs = [r for v in range(1, 97) for r in by_v[v]]
    vxy_cnt = Counter(r["vxy"] for r in all_recs)
    p_vxy = [vxy_cnt[k] / len(all_recs) for k in range(36)]

    vc_cnt = Counter(r["vclr"] for r in all_recs)
    p_vc = [vc_cnt[k] / len(all_recs) for k in range(7)]

    # Mcol | Vxy empirical
    mc_given_vxy = []
    for k in range(36):
        sub = [r["mx"] for r in all_recs if r["vxy"] == k]
        c = Counter(sub)
        mc_given_vxy.append([c[m] / len(sub) for m in range(6)])

    # Era-matched Mrow
    mr_early = Counter(r["my"] for r in all_recs if r["v"] <= 36 and r["strict_xy"])
    mr_late = Counter(r["my"] for r in all_recs if r["v"] >= 37 and r["strict_xy"])
    p_mr_e = [mr_early[k] / sum(mr_early.values()) for k in range(6)]
    p_mr_l = [mr_late[k] / sum(mr_late.values()) for k in range(6)]

    # Empirical Mclr
    mcl_cnt = Counter(r["mclr"] for r in all_recs if r["strict_mclr"])
    p_mcl = [mcl_cnt[k] / sum(mcl_cnt.values()) for k in range(7)]

    # Fit within-video Vclr excl & OYGBIV from V37-96 (or overall) using empirical odds -> gamma~0.18, oy~2.2
    # Wait: estimate exact mean excl & OY/GB/IV ratio from observed uniq/vid (~4.94) & xor1 (101/480)
    # Using causal optimal ballpark: gamma_vc=0.18, boost_oy=2.2, gamma_vxy=0.55
    def sample_from_probs(probs):
        u = rng.random()
        s = 0.0
        for i, p in enumerate(probs):
            s += p
            if u <= s:
                return i
        return len(probs) - 1

    # Exact strict_xy / strict_mclr masks per position so byte lengths & gaps match 1:1
    mask_sxy = [r["strict_xy"] for r in all_recs]
    mask_all = [r["strict_all"] for r in all_recs]
    idx_late = 36 * 6

    def extract_streams(recs_list):
        # Full V01-96 and V37-96 streams (encoded into single bytes 0..251 or tuple strings)
        vxy_all = bytes(r["vxy"] for r in recs_list)
        vxy_late = bytes(r["vxy"] for r in recs_list[idx_late:])
        vc_all = bytes(r["vclr"] for r in recs_list)
        vc_late = bytes(r["vclr"] for r in recs_list[idx_late:])

        # Strict XY Mxy streams (preserving order)
        mxy_all = bytes(r["mxy"] for r, ok in zip(recs_list, mask_sxy) if ok)
        mxy_late = bytes(r["mxy"] for r, ok in zip(recs_list[idx_late:], mask_sxy[idx_late:]) if ok)

        # Joint MV as 2-byte pairs (v_id, m_id) on strict_all
        mv_all = bytes(x for r, ok in zip(recs_list, mask_all) if ok for x in (r["v_id"], r["m_id"]))
        mv_late = bytes(x for r, ok in zip(recs_list[idx_late:], mask_all[idx_late:]) if ok for x in (r["v_id"], r["m_id"]))
        return {
            "vxy_all": vxy_all, "vxy_late": vxy_late,
            "vc_all": vc_all, "vc_late": vc_late,
            "mxy_all": mxy_all, "mxy_late": mxy_late,
            "mv2_all": mv_all, "mv2_late": mv_late,
        }

    # Add v_id and m_id to real recs
    for r in all_recs:
        r["v_id"] = r["vxy"] * 7 + r["vclr"]
        r["m_id"] = (r["mxy"] * 7 + r["mclr"]) if r["strict_all"] else 0

    real_streams = extract_streams(all_recs)

    def stream_metrics(b, step=1):
        # step=1 for 1-byte symbols, step=2 for 2-byte MV tokens
        zlen = len(zlib.compress(b, 9))
        toks = [b[i:i + step] for i in range(0, len(b), step)]
        n = len(toks)
        g2 = [(toks[i], toks[i + 1]) for i in range(n - 1)]
        g3 = [(toks[i], toks[i + 1], toks[i + 2]) for i in range(n - 2)]
        rep2 = len(g2) - len(set(g2))
        rep3 = len(g3) - len(set(g3))
        return zlen, rep2, rep3

    obs_metrics = {}
    for k, b in real_streams.items():
        step = 2 if k.startswith("mv2") else 1
        obs_metrics[k] = stream_metrics(b, step)

    null_metrics = {k: [[], [], []] for k in real_streams}
    for _ in range(n_sim):
        sim_recs = []
        for v in range(1, 97):
            seen_vxy = [0] * 36
            seen_vc = [0] * 7
            prev_vc = None
            p_mr = p_mr_e if v <= 36 else p_mr_l
            for p_idx in range(6):
                # Vxy with soft self-avoidance
                wv = [p_vxy[k] * (0.55 if seen_vxy[k] else 1.0) for k in range(36)]
                sv = sum(wv)
                vxy = sample_from_probs([x / sv for x in wv])
                seen_vxy[vxy] = 1

                # Vclr with exclusion + OYGBIV
                wc = [p_vc[k] * (0.18 if seen_vc[k] else 1.0) for k in range(7)]
                if prev_vc is not None and OYGBIV_MAP[prev_vc] >= 0:
                    wc[OYGBIV_MAP[prev_vc]] *= 2.2
                sc = sum(wc)
                vc = sample_from_probs([x / sc for x in wc])
                seen_vc[vc] = 1
                prev_vc = vc

                mc = sample_from_probs(mc_given_vxy[vxy])
                mr = sample_from_probs(p_mr)
                mcl = sample_from_probs(p_mcl)
                mxy = mc * 6 + mr
                sim_recs.append({
                    "vxy": vxy, "vclr": vc, "mxy": mxy,
                    "v_id": vxy * 7 + vc, "m_id": mxy * 7 + mcl,
                })
        s_streams = extract_streams(sim_recs)
        for k, b in s_streams.items():
            step = 2 if k.startswith("mv2") else 1
            zl, r2, r3 = stream_metrics(b, step)
            null_metrics[k][0].append(zl)
            null_metrics[k][1].append(r2)
            null_metrics[k][2].append(r3)

    summary = {}
    for k, (oz, or2, or3) in obs_metrics.items():
        nz, nr2, nr3 = null_metrics[k]
        def stat(o, arr, lower_is_more_struct=False):
            mu = sum(arr) / n_sim
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_sim)
            z = (o - mu) / sd if sd > 1e-12 else 0.0
            p = ((1 + sum(1 for x in arr if x <= o)) / (n_sim + 1)) if lower_is_more_struct else ((1 + sum(1 for x in arr if x >= o)) / (n_sim + 1))
            return {"obs": o, "null_mean": mu, "null_std": sd, "z": z, "p": p}
        summary[k] = {
            "raw_bytes": len(real_streams[k]),
            "zlib_bytes": stat(oz, nz, lower_is_more_struct=True),
            "rep_2grams": stat(or2, nr2, lower_is_more_struct=False),
            "rep_3grams": stat(or3, nr3, lower_is_more_struct=False),
        }
    return summary


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v = load_by_v()

    v_all = list(range(1, 97))
    v_early = list(range(1, 37))
    v_late = list(range(37, 97))

    lag1 = {
        "within_V01_96": lag1_36_matrix(by_v, v_all, "within", rng, 500),
        "within_V01_36": lag1_36_matrix(by_v, v_early, "within", rng, 500),
        "within_V37_96": lag1_36_matrix(by_v, v_late, "within", rng, 500),
        "cross_V01_96": lag1_36_matrix(by_v, v_all, "cross", rng, 500),
    }

    self_av = {
        "V01-96": self_avoidance_8(by_v, v_all, "V01-96", rng, 500),
        "V01-36": self_avoidance_8(by_v, v_early, "V01-36", rng, 500),
        "V37-96": self_avoidance_8(by_v, v_late, "V37-96", rng, 500),
    }

    zlib_res = zlib_and_ngram_vs_gr15(by_v, rng, n_sim=500)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "elapsed_s": elapsed},
        "lag1_36_matrices": lag1,
        "self_avoidance_8": self_av,
        "zlib_and_ngram_vs_gr15": zlib_res,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 4 done in {elapsed:.2f}s")
    for k, d in lag1.items():
        print(f"  Lag1 {k} top4:")
        for r in d["top8"][:4]:
            print(f"    {r['src']}->{r['dst']} (n={r['n']}): mi={r['obs_bits']:.4f} z={r['z']:+.2f} p={r['p']:.3f} p_max36={r['p_max36']:.3f}")
    for k, s in self_av.items():
        print(f"  SelfAvoid {k}:")
        for nm in ["Vxy", "Vclr", "Mcol", "Mrow", "Mxy", "Mclr"]:
            v = s[nm]
            print(f"    {nm:5s} (nv={v['n_complete_videos']}): uniq={v['uniq_per_vid']:.3f} (null={v['null_uniq']:.3f}, z={v['z_uniq']:+.2f}) | lag1={v['lag1_same']:.3f} (z={v['z_lag1']:+.2f})")
    print("Zlib & N-gram vs G_R15:")
    for k, v in zlib_res.items():
        zb = v["zlib_bytes"]
        r2 = v["rep_2grams"]
        r3 = v["rep_3grams"]
        print(f"  {k:10s}: zlib={zb['obs']}/{v['raw_bytes']}B (null={zb['null_mean']:.1f}, z={zb['z']:+.2f}, p={zb['p']:.3f}) | "
              f"rep2={r2['obs']} (null={r2['null_mean']:.1f}, z={r2['z']:+.2f}) | rep3={r3['obs']} (null={r3['null_mean']:.1f}, z={r3['z']:+.2f})")


if __name__ == "__main__":
    main()

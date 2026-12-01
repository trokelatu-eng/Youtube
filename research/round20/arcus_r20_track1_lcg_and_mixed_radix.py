#!/usr/bin/env python3
"""
Round 20 Track 1: Exhaustive 1st-Order LCG (mod 6, 7, 36), 2nd-Order Modular Recurrence
(mod 6, 7), and Per-Video Packed Base-6 / Base-7 Integer Audit.
Deterministic seed 20261259; strictly read-only on validation data.
"""
import json
import math
import random
import time

SEED = 20261259
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round20/arcus_r20_track1_results.json"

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
            "mclr": mclr,
        })
    return recs


def lcg1_scan(seq_masked, M, label, rng, n_perm=500):
    """Exact scan over all M*M pairs (a, c) for x_{t+1} = (a*x_t + c) mod M without crossing None."""
    valid_idxs = [i for i, x in enumerate(seq_masked) if x is not None]
    adj_pairs = [(i, i + 1) for i in range(len(seq_masked) - 1)
                 if seq_masked[i] is not None and seq_masked[i + 1] is not None]
    n_p = len(adj_pairs)

    def eval_max(s):
        B = [[0] * M for _ in range(M)]
        for i, j in adj_pairs:
            B[s[i]][s[j]] += 1
        best_h = -1
        best_ac = None
        for a in range(M):
            cbins = [0] * M
            for x in range(M):
                ax = (a * x) % M
                row = B[x]
                for c in range(M):
                    cbins[c] += row[(ax + c) % M]
            mh = max(cbins)
            if mh > best_h:
                best_h = mh
                best_ac = (a, cbins.index(mh))
        return best_h, best_ac

    obs_h, obs_ac = eval_max(seq_masked)
    s_buf = list(seq_masked)
    vals = [seq_masked[i] for i in valid_idxs]
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(vals)
        for i, v in zip(valid_idxs, vals):
            s_buf[i] = v
        bh, _ = eval_max(s_buf)
        nulls.append(bh)
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "label": label, "M": M, "n_pairs": n_p, "obs_hits": obs_h, "acc": obs_h / n_p,
        "best_ac": obs_ac, "null_mean": mu,
        "z": (obs_h - mu) / sd if sd > 1e-12 else 0.0,
        "p": (1 + sum(1 for x in nulls if x >= obs_h)) / (n_perm + 1),
    }


def lcg2_scan(seq_masked, M, label, rng, n_perm=300):
    """Exact scan over all M^3 triples (a, b, c) for x_{t+1} = (a*x_t + b*x_{t-1} + c) mod M."""
    valid_idxs = [i for i, x in enumerate(seq_masked) if x is not None]
    triples = [(i, i + 1, i + 2) for i in range(len(seq_masked) - 2)
               if seq_masked[i] is not None and seq_masked[i + 1] is not None and seq_masked[i + 2] is not None]
    n_t = len(triples)

    def eval_max(s):
        # Flatten T[u*M + v][w]
        M2 = M * M
        T = [[0] * M for _ in range(M2)]
        for i, j, k in triples:
            T[s[i] * M + s[j]][s[k]] += 1
        # Keep only non-zero uv rows for speed
        nz = [(uv // M, uv % M, T[uv]) for uv in range(M2) if sum(T[uv]) > 0]
        best_h = -1
        best_abc = None
        for a in range(M):
            for b in range(M):
                cbins = [0] * M
                for u, v, row in nz:
                    sh = (a * v + b * u) % M
                    for c in range(M):
                        cbins[c] += row[(sh + c) % M]
                mh = max(cbins)
                if mh > best_h:
                    best_h = mh
                    best_abc = (a, b, cbins.index(mh))
        return best_h, best_abc

    obs_h, obs_abc = eval_max(seq_masked)
    s_buf = list(seq_masked)
    vals = [seq_masked[i] for i in valid_idxs]
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(vals)
        for i, v in zip(valid_idxs, vals):
            s_buf[i] = v
        bh, _ = eval_max(s_buf)
        nulls.append(bh)
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "label": label, "M": M, "n_triples": n_t, "obs_hits": obs_h, "acc": obs_h / n_t,
        "best_abc": obs_abc, "null_mean": mu,
        "z": (obs_h - mu) / sd if sd > 1e-12 else 0.0,
        "p": (1 + sum(1 for x in nulls if x >= obs_h)) / (n_perm + 1),
    }


def packed_integer_audit(recs, rng, n_perm=500):
    by_v = {v: [r for r in recs if r["v"] == v] for v in range(1, 97)}
    specs = [("Mcol", "mx", 6), ("Mrow", "my", 6), ("Vcol", "vx", 6), ("Vrow", "vy", 6), ("Vclr", "vclr", 7), ("Mclr", "mclr", 7)]
    out = {}

    def pearson(xs, ys):
        mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den if den > 0 else 0.0

    for nm, key, B in specs:
        # Use consecutive valid videos where all 6 positions exist
        vals_be = []
        vals_le = []
        vids = []
        for v in range(1, 97):
            arr = [r[key] for r in by_v[v]]
            if all(x is not None for x in arr):
                be = 0
                le = 0
                for k, d in enumerate(arr):
                    be = be * B + d
                    le += d * (B ** k)
                vals_be.append(be); vals_le.append(le); vids.append(v)

        # Evaluate only truly adjacent video pairs (v_i+1 == v_{i+1})
        adj_be = [(vals_be[i], vals_be[i + 1]) for i in range(len(vids) - 1) if vids[i + 1] == vids[i] + 1]
        adj_le = [(vals_le[i], vals_le[i + 1]) for i in range(len(vids) - 1) if vids[i + 1] == vids[i] + 1]
        r_be = pearson([x[0] for x in adj_be], [x[1] for x in adj_be])
        r_le = pearson([x[0] for x in adj_le], [x[1] for x in adj_le])

        # Mod p chi2 across packed integers
        primes = [2, 3, 5, 7, 11, 13]
        max_chi_p = 0.0
        best_prime = 2
        nv = len(vals_be)
        for pr in primes:
            cnt = [0] * pr
            for val in vals_be: cnt[val % pr] += 1
            exp = nv / pr
            chi2 = sum((c - exp) ** 2 / exp for c in cnt)
            # Standardized (chi2 - (pr-1)) / sqrt(2*(pr-1))
            z_p = (chi2 - (pr - 1)) / math.sqrt(2.0 * (pr - 1))
            if z_p > max_chi_p:
                max_chi_p = z_p; best_prime = pr

        # Perm test on lag-1 autocorrelation
        p_be = list(vals_be)
        null_r = []
        adj_idxs = [i for i in range(len(vids) - 1) if vids[i + 1] == vids[i] + 1]
        for _ in range(n_perm):
            rng.shuffle(p_be)
            null_r.append(pearson([p_be[i] for i in adj_idxs], [p_be[i + 1] for i in adj_idxs]))
        mu = sum(null_r) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in null_r) / n_perm)
        out[nm] = {
            "n_complete_videos": nv, "r_lag1_BE": r_be, "r_lag1_LE": r_le,
            "z_lag1_BE": (r_be - mu) / sd if sd > 1e-12 else 0.0,
            "max_prime_mod_z": max_chi_p, "best_prime": best_prime,
        }
    return out


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    # LCG1 scans
    lcg1 = {}
    for nm, key, M in [("Mcol", "mx", 6), ("Mrow", "my", 6), ("Vcol", "vx", 6), ("Vrow", "vy", 6),
                       ("Vclr", "vclr", 7), ("Mclr", "mclr", 7), ("Mxy", "mxy", 36), ("Vxy", "vxy", 36)]:
        s_all = [r[key] for r in recs]
        s_late = [r[key] for r in recs if r["v"] >= 37]
        lcg1[f"{nm}_all"] = lcg1_scan(s_all, M, f"{nm}_all", rng, 500)
        lcg1[f"{nm}_V37_96"] = lcg1_scan(s_late, M, f"{nm}_V37_96", rng, 500)

    # LCG2 scans
    lcg2 = {}
    for nm, key, M in [("Mcol", "mx", 6), ("Mrow", "my", 6), ("Vcol", "vx", 6), ("Vrow", "vy", 6),
                       ("Vclr", "vclr", 7), ("Mclr", "mclr", 7)]:
        s_all = [r[key] for r in recs]
        s_late = [r[key] for r in recs if r["v"] >= 37]
        lcg2[f"{nm}_all"] = lcg2_scan(s_all, M, f"{nm}_all", rng, 300)
        lcg2[f"{nm}_V37_96"] = lcg2_scan(s_late, M, f"{nm}_V37_96", rng, 300)

    packed = packed_integer_audit(recs, rng, 500)

    elapsed = time.time() - t0
    out = {"meta": {"seed": SEED, "elapsed_s": elapsed}, "lcg1": lcg1, "lcg2": lcg2, "packed_integers": packed}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 1 done in {elapsed:.2f}s")
    print("LCG1:")
    for k, v in lcg1.items():
        print(f"  {k:14s}: {v['obs_hits']:3d}/{v['n_pairs']:3d} ({v['acc']:.3f}) best={v['best_ac']} z={v['z']:+.2f} p={v['p']:.3f}")
    print("LCG2:")
    for k, v in lcg2.items():
        print(f"  {k:14s}: {v['obs_hits']:3d}/{v['n_triples']:3d} ({v['acc']:.3f}) best={v['best_abc']} z={v['z']:+.2f} p={v['p']:.3f}")
    print("Packed integers:")
    for k, v in packed.items():
        print(f"  {k:5s} (nv={v['n_complete_videos']}): r_BE={v['r_lag1_BE']:+.3f}(z={v['z_lag1_BE']:+.2f}) r_LE={v['r_lag1_LE']:+.3f} max_prime_z={v['max_prime_mod_z']:+.2f} (p={v['best_prime']})")


if __name__ == "__main__":
    main()

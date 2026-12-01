#!/usr/bin/env python3
"""
Round 18 Track 2: Mirror-X/Y/Rot180/Transpose 720-Permutation Test,
Vcol+Vrow Additive Synergy Decomposition of Vxy -> Mcol, and 18-Pair Mirror-X Audit.
Deterministic seed 20261252; strictly read-only on validation data.
"""
import itertools
import json
import math
import random
import time
from collections import Counter

SEED = 20261252
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round18/arcus_r18_track2_results.json"

COLS = "ABCDEF"


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_records():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = []
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        recs.append({
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "mx": mx,
            "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
            "vis": r["visual"], "mrs": r["morse"],
        })
    return recs


def build_pairs_map(fn):
    pairs = []
    seen = set()
    for x in range(6):
        for y in range(6):
            u = x * 6 + y
            nx, ny = fn(x, y)
            w = nx * 6 + ny
            if u < w and (u, w) not in seen:
                seen.add((u, w))
                pairs.append((u, w))
    return pairs


def test_720_symmetries(items, label, rng, n_perm=500):
    """Test all 720 Mcol perms (and 76 involutions) for Mirror-X, Mirror-Y, Rot-180, Transpose."""
    perms_720 = list(itertools.permutations(range(6)))
    involution_idxs = [i for i, p in enumerate(perms_720) if all(p[p[k]] == k for k in range(6))]
    id_idx = perms_720.index((0, 1, 2, 3, 4, 5))

    N = [[0] * 6 for _ in range(36)]
    tots = [0] * 36
    marg = [0] * 6
    n = len(items)
    for r in items:
        N[r["vxy"]][r["mx"]] += 1
        tots[r["vxy"]] += 1
        marg[r["mx"]] += 1
    marg_p = [m / n for m in marg]

    # Precompute unit-normalized centered profile vector per cell & weight
    vecs = []
    for c in range(36):
        den = tots[c] + 3.0
        cv = [((N[c][k] + 0.5) / den) - marg_p[k] for k in range(6)]
        nm = math.sqrt(sum(x * x for x in cv))
        vecs.append([x / nm if nm > 1e-12 else 0.0 for x in cv])

    sym_defs = {
        "Mirror-X": build_pairs_map(lambda x, y: (5 - x, y)),
        "Mirror-Y": build_pairs_map(lambda x, y: (x, 5 - y)),
        "Rot-180": build_pairs_map(lambda x, y: (5 - x, 5 - y)),
        "Transpose": build_pairs_map(lambda x, y: (y, x)),
    }

    out = {"label": label, "n": n}
    for sname, pairs in sym_defs.items():
        def eval_pairs(cell_perm):
            # Build 6x6 cross-product matrix M[k, m] weighted by min(tots[a], tots[b])
            M = [[0.0] * 6 for _ in range(6)]
            wsum = 0.0
            for a, b in pairs:
                pa, pb = cell_perm[a], cell_perm[b]
                w = min(tots[pa], tots[pb])
                if w == 0:
                    continue
                wsum += w
                va, vb = vecs[pa], vecs[pb]
                for k in range(6):
                    vak = w * va[k]
                    for m in range(6):
                        M[k][m] += vak * vb[m]
            if wsum == 0:
                return 0.0, 0, 0.0, 0, 0.0
            inv_w = 1.0 / wsum
            best_all = -1e9
            best_all_i = 0
            best_inv = -1e9
            best_inv_i = 0
            id_score = 0.0
            for idx, pi in enumerate(perms_720):
                sc = (M[0][pi[0]] + M[1][pi[1]] + M[2][pi[2]] +
                      M[3][pi[3]] + M[4][pi[4]] + M[5][pi[5]]) * inv_w
                if sc > best_all:
                    best_all = sc
                    best_all_i = idx
                if idx == id_idx:
                    id_score = sc
            for idx in involution_idxs:
                pi = perms_720[idx]
                sc = (M[0][pi[0]] + M[1][pi[1]] + M[2][pi[2]] +
                      M[3][pi[3]] + M[4][pi[4]] + M[5][pi[5]]) * inv_w
                if sc > best_inv:
                    best_inv = sc
                    best_inv_i = idx
            return id_score, best_all_i, best_all, best_inv_i, best_inv

        id_obs, b_idx, b_obs, bi_idx, bi_obs = eval_pairs(list(range(36)))
        null_all = []
        null_inv = []
        null_id = []
        cperm = list(range(36))
        for _ in range(n_perm):
            rng.shuffle(cperm)
            sid, _, sba, _, sbi = eval_pairs(cperm)
            null_id.append(sid)
            null_all.append(sba)
            null_inv.append(sbi)

        def summ(o, arr):
            mu = sum(arr) / n_perm
            sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
            return {"obs": o, "null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                    "p": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1)}

        out[sname] = {
            "identity": summ(id_obs, null_id),
            "best_720_perm": "".join(COLS[k] for k in perms_720[b_idx]),
            "best_720": summ(b_obs, null_all),
            "best_76_inv_perm": "".join(COLS[k] for k in perms_720[bi_idx]),
            "best_76_inv": summ(bi_obs, null_inv),
        }
    return out


def mi_2(xs, ys, Kx, Ky):
    n = len(xs)
    cx = [0] * Kx
    cy = [0] * Ky
    cxy = [[0] * Ky for _ in range(Kx)]
    for x, y in zip(xs, ys):
        cx[x] += 1; cy[y] += 1; cxy[x][y] += 1
    mi = 0.0
    for x in range(Kx):
        if cx[x] == 0: continue
        for y in range(Ky):
            if cxy[x][y] > 0:
                mi += (cxy[x][y] / n) * math.log2((cxy[x][y] * n) / (cx[x] * cy[y]))
    return mi


def info_synergy_and_additive_cv(recs, v_max, n_folds, label, rng, n_perm=1000):
    sub = [r for r in recs if r["v"] <= v_max]
    n = len(sub)
    vxy = [r["vxy"] for r in sub]
    vx = [r["vx"] for r in sub]
    vy = [r["vy"] for r in sub]
    mc = [r["mx"] for r in sub]

    i_vxy = mi_2(vxy, mc, 36, 6)
    i_vx = mi_2(vx, mc, 6, 6)
    i_vy = mi_2(vy, mc, 6, 6)
    syn = i_vxy - i_vx - i_vy

    pmc = list(mc)
    n_x, n_y, n_xy = [], [], []
    for _ in range(n_perm):
        rng.shuffle(pmc)
        n_x.append(mi_2(vx, pmc, 6, 6))
        n_y.append(mi_2(vy, pmc, 6, 6))
        n_xy.append(mi_2(vxy, pmc, 36, 6))

    def summ(o, arr):
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        return {"obs": o, "null_mean": mu, "z": (o - mu) / sd if sd > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in arr if x >= o)) / (n_perm + 1)}

    # Additive main-effects softmax vs full 36-cell on K-fold CV
    # Features for cell (x, y): [1.0, I(x==1)..I(x==5), I(y==1)..I(y==5)] -> 11 dims
    X_add = []
    X_f0 = []
    for x in range(6):
        for y in range(6):
            row = [1.0] + [1.0 if x == k else 0.0 for k in range(1, 6)] + [1.0 if y == k else 0.0 for k in range(1, 6)]
            X_add.append(row)
            X_f0.append([1.0])

    def fit_sm(X_36, N_tr, reg=1.5, steps=240, lr=0.35):
        F = len(X_36[0])
        W = [[0.0] * F for _ in range(6)]
        vel = [[0.0] * F for _ in range(6)]
        rt = [sum(N_tr[c]) for c in range(36)]
        inv_n = 1.0 / max(sum(rt), 1)
        for step in range(steps):
            grad = [[reg * inv_n * W[k][f] for f in range(F)] for k in range(6)]
            for k in range(6): grad[k][0] = 0.0
            for c in range(36):
                if rt[c] == 0: continue
                xc = X_36[c]
                logits = [sum(W[k][f] * xc[f] for f in range(F)) for k in range(6)]
                ml = max(logits)
                exps = [math.exp(l - ml) for l in logits]
                se = sum(exps)
                probs = [e / se for e in exps]
                for k in range(6):
                    diff = (rt[c] * probs[k] - N_tr[c][k]) * inv_n
                    for f in range(F):
                        grad[k][f] += diff * xc[f]
            slr = lr * (0.985 ** (step // 10))
            for k in range(6):
                for f in range(F):
                    vel[k][f] = 0.8 * vel[k][f] - slr * grad[k][f]
                    W[k][f] += vel[k][f]
        P = []
        for c in range(36):
            xc = X_36[c]
            logits = [sum(W[k][f] * xc[f] for f in range(F)) for k in range(6)]
            ml = max(logits); exps = [math.exp(l - ml) for l in logits]; se = sum(exps)
            P.append([e / se for e in exps])
        return P

    folds = [[] for _ in range(n_folds)]
    vpf = v_max // n_folds
    for r in sub:
        folds[min((r["v"] - 1) // vpf, n_folds - 1)].append(r)

    ll_0 = ll_add = ll_full = 0.0
    hits_0 = hits_add = hits_full = 0
    for fi in range(n_folds):
        te = folds[fi]
        tr = [r for fj in range(n_folds) if fj != fi for r in folds[fj]]
        N_tr = [[0] * 6 for _ in range(36)]
        mc_m = [0] * 6
        for r in tr:
            N_tr[r["vxy"]][r["mx"]] += 1
            mc_m[r["mx"]] += 1
        marg_p = [(mc_m[k] + 1.0) / (len(tr) + 6.0) for k in range(6)]
        P0 = fit_sm(X_f0, N_tr, 0.5)
        Padd = fit_sm(X_add, N_tr, 1.5)
        Pfull = [[(N_tr[c][k] + 4.0 * marg_p[k]) / (sum(N_tr[c]) + 4.0) for k in range(6)] for c in range(36)]
        for r in te:
            c, m = r["vxy"], r["mx"]
            ll_0 += -math.log2(P0[c][m])
            ll_add += -math.log2(Padd[c][m])
            ll_full += -math.log2(Pfull[c][m])
            if m == max(range(6), key=lambda k: P0[c][k]): hits_0 += 1
            if m == max(range(6), key=lambda k: Padd[c][k]): hits_add += 1
            if m == max(range(6), key=lambda k: Pfull[c][k]): hits_full += 1

    g_add = (ll_0 - ll_add) / n
    g_full = (ll_0 - ll_full) / n
    return {
        "label": label, "n": n,
        "I_Mcol_Vcol": summ(i_vx, n_x),
        "I_Mcol_Vrow": summ(i_vy, n_y),
        "I_Mcol_Vxy": summ(i_vxy, n_xy),
        "interaction_synergy_bits": syn,
        "cv_additive_vs_full36": {
            "ll_F0": ll_0 / n, "ll_additive": ll_add / n, "ll_full36": ll_full / n,
            "gain_additive": g_add, "gain_full36": g_full,
            "additive_share_pct": (g_add / g_full * 100.0) if g_full > 0 else 0.0,
            "acc_F0": hits_0 / n, "acc_additive": hits_add / n, "acc_full36": hits_full / n,
        },
    }


def mirror_18_pairs_table(items, label, rng, n_perm=500):
    tab = [[0] * 6 for _ in range(36)]
    for r in items:
        tab[r["vxy"]][r["mx"]] += 1

    def g_2dll(c1, c2):
        n1, n2 = sum(c1), sum(c2)
        nt = n1 + n2
        if n1 == 0 or n2 == 0:
            return 0.0
        s = 0.0
        for k in range(6):
            a, b = c1[k], c2[k]
            ab = a + b
            if ab > 0:
                p0 = ab / nt
                if a > 0: s += a * math.log((a / n1) / p0)
                if b > 0: s += b * math.log((b / n2) / p0)
        return 2.0 * s

    pairs = []
    for x in range(3):
        for y in range(6):
            u = x * 6 + y
            w = (5 - x) * 6 + y
            cu, cw = tab[u], tab[w]
            n1, n2 = sum(cu), sum(cw)
            obs_g = g_2dll(cu, cw)
            # Permutation test for 2x6 table
            pool = [k for k in range(6) for _ in range(cu[k] + cw[k])]
            cnt_ge = 0
            for _ in range(n_perm):
                rng.shuffle(pool)
                p1 = [0] * 6; p2 = [0] * 6
                for k in pool[:n1]: p1[k] += 1
                for k in pool[n1:]: p2[k] += 1
                if g_2dll(p1, p2) >= obs_g - 1e-12:
                    cnt_ge += 1
            mu = max(range(6), key=lambda k: cu[k]) if n1 else 0
            mw = max(range(6), key=lambda k: cw[k]) if n2 else 0
            pairs.append({
                "pair": f"{COLS[x]}{y+1}<->{COLS[5-x]}{y+1}",
                "n_left": n1, "n_right": n2,
                "mode_left": f"{COLS[mu]}({cu[mu]}/{n1})",
                "mode_right": f"{COLS[mw]}({cw[mw]}/{n2})",
                "2dll": obs_g,
                "p": (1 + cnt_ge) / (n_perm + 1),
            })
    pairs.sort(key=lambda d: d["p"])
    return {"label": label, "n_p_lt_005": sum(1 for p in pairs if p["p"] < 0.05), "pairs": pairs}


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    seen = set()
    v25_dedup = []
    for r in recs:
        if r["v"] >= 25 and r["strict_all"]:
            k = (r["vis"], r["mrs"])
            if k not in seen:
                seen.add(k)
                v25_dedup.append(r)

    sym720 = {
        "V01-96": test_720_symmetries(recs, "V01-96", rng, 500),
        "V01-77": test_720_symmetries([r for r in recs if r["v"] <= 77], "V01-77", rng, 500),
        "V25-96_dedup": test_720_symmetries(v25_dedup, "V25-96_dedup", rng, 500),
    }

    syn = {
        "V01-96_12fold": info_synergy_and_additive_cv(recs, 96, 12, "V01-96_12fold", rng, 1000),
        "V01-77_11fold": info_synergy_and_additive_cv(recs, 77, 11, "V01-77_11fold", rng, 1000),
    }

    pairs18 = mirror_18_pairs_table([r for r in recs if r["v"] <= 77], "V01-77", rng, 500)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": len(recs), "n_v25_dedup": len(v25_dedup), "elapsed_s": elapsed},
        "symmetries_720": sym720,
        "info_synergy_and_additive": syn,
        "mirror_18_pairs_V01_77": pairs18,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 2 done in {elapsed:.2f}s")
    for k, d in sym720.items():
        print(f"  Sym720 {k} (n={d['n']}):")
        for sm in ["Mirror-X", "Mirror-Y", "Rot-180", "Transpose"]:
            s = d[sm]
            print(f"    {sm:10s}: id={s['identity']['obs']:+.3f}(z={s['identity']['z']:+.2f}) | "
                  f"best720={s['best_720_perm']} {s['best_720']['obs']:+.3f}(z={s['best_720']['z']:+.2f}, p={s['best_720']['p']:.3f})")
    for k, s in syn.items():
        cv = s["cv_additive_vs_full36"]
        print(f"  Synergy {k}: I(Vx)={s['I_Mcol_Vcol']['obs']:.4f}(z={s['I_Mcol_Vcol']['z']:+.2f}) + "
              f"I(Vy)={s['I_Mcol_Vrow']['obs']:.4f}(z={s['I_Mcol_Vrow']['z']:+.2f}) vs I(Vxy)={s['I_Mcol_Vxy']['obs']:.4f} | "
              f"Syn={s['interaction_synergy_bits']:+.4f} | AdditiveCV share={cv['additive_share_pct']:.1f}% (acc={cv['acc_additive']:.3f} vs {cv['acc_full36']:.3f})")
    print(f"  18 Mirror-X pairs V01-77: p<0.05 in {pairs18['n_p_lt_005']}/18 pairs")
    for p in pairs18["pairs"][:6]:
        print(f"    {p['pair']}: {p['mode_left']} vs {p['mode_right']} (p={p['p']:.3f})")


if __name__ == "__main__":
    main()

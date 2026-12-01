#!/usr/bin/env python3
"""
Round 17 Track 4: Smooth 2D / Arcus Geometric Softmax Classifiers vs Full 36-Cell Table,
All 46,656 Quadratic Mod-6 Polynomials (V01-77 & V01-96), and Vxy Frequency-Purity Correlation.
Deterministic seed 20261250; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261250
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round17/arcus_r17_track4_results.json"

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
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy,
            "mx": mx, "my": my,
            "strict_xy": (r["morse_character_statuses"][1] == "identified"),
        })
    return recs


def build_feature_sets():
    """Return dict of name -> list of 36 feature vectors (one per Vxy cell)."""
    f0 = []
    f1 = []
    f2_arcus = []
    f3_quad = []
    for vx in range(6):
        cx = (vx - 2.5) / 2.5
        for vy in range(6):
            cy = (vy - 2.5) / 2.5
            r = math.sqrt(cx * cx + cy * cy)
            f0.append([1.0])
            f1.append([1.0, cx, cy])
            f2_arcus.append([1.0, cx * cx, cy, cy * cy, abs(cx), r])
            f3_quad.append([1.0, cx, cy, cx * cx, cy * cy, cx * cy, abs(cx), abs(cy)])
    return {
        "F0_marginal": f0,
        "F1_linear": f1,
        "F2_arcus_mirrorX_sym": f2_arcus,
        "F3_full_quad_2D": f3_quad,
    }


def fit_softmax_36(X_36, N_tr_36x6, reg=2.0, n_steps=200, lr=0.15):
    """L2-regularized multinomial logistic regression using aggregated 36x6 counts."""
    F = len(X_36[0])
    W = [[0.0] * F for _ in range(6)]
    row_tot = [sum(N_tr_36x6[c]) for c in range(36)]
    N_tot = max(sum(row_tot), 1)
    # Use momentum gradient descent for crisp convergence
    vel = [[0.0] * F for _ in range(6)]
    inv_n = 1.0 / N_tot

    for step in range(n_steps):
        grad = [[reg * inv_n * W[k][f] for f in range(F)] for k in range(6)]
        # Exclude bias feature f==0 from L2 penalty
        for k in range(6):
            grad[k][0] = 0.0
        for c in range(36):
            rt = row_tot[c]
            if rt == 0:
                continue
            xc = X_36[c]
            logits = [sum(W[k][f] * xc[f] for f in range(F)) for k in range(6)]
            ml = max(logits)
            exps = [math.exp(l - ml) for l in logits]
            se = sum(exps)
            probs = [e / se for e in exps]
            nc_row = N_tr_36x6[c]
            for k in range(6):
                diff = (rt * probs[k] - nc_row[k]) * inv_n
                gk = grad[k]
                for f in range(F):
                    gk[f] += diff * xc[f]
        step_lr = lr * (0.985 ** (step // 10))
        for k in range(6):
            for f in range(F):
                vel[k][f] = 0.8 * vel[k][f] - step_lr * grad[k][f]
                W[k][f] += vel[k][f]

    # Output 36x6 probabilities
    P_out = []
    for c in range(36):
        xc = X_36[c]
        logits = [sum(W[k][f] * xc[f] for f in range(F)) for k in range(6)]
        ml = max(logits)
        exps = [math.exp(l - ml) for l in logits]
        se = sum(exps)
        P_out.append([e / se for e in exps])
    return P_out


def eval_geometry_cv(recs, v_max, n_folds, label):
    """K-fold video-block CV comparing F0..F3 softmax vs F4_mirrorX_18 vs F5_full_36."""
    sub = [r for r in recs if r["v"] <= v_max]
    folds = [[] for _ in range(n_folds)]
    # Contiguous folds over videos 1..v_max
    vids_per_fold = v_max // n_folds
    for r in sub:
        fi = min((r["v"] - 1) // vids_per_fold, n_folds - 1)
        folds[fi].append(r)

    fsets = build_feature_sets()
    models = list(fsets.keys()) + ["F4_mirrorX_18_c4", "F5_full_36_c4"]
    tot_ll = {m: 0.0 for m in models}
    tot_hits = {m: 0 for m in models}
    n_tot = len(sub)

    for fi in range(n_folds):
        te = folds[fi]
        tr = [r for fj in range(n_folds) if fj != fi for r in folds[fj]]
        N_tr = [[0] * 6 for _ in range(36)]
        mc_marg = [0] * 6
        for r in tr:
            N_tr[r["vxy"]][r["mx"]] += 1
            mc_marg[r["mx"]] += 1
        marg_p = [(mc_marg[k] + 1.0) / (len(tr) + 6.0) for k in range(6)]

        # Fit F0..F3
        preds = {}
        for m, X_36 in fsets.items():
            preds[m] = fit_softmax_36(X_36, N_tr, reg=1.5 if m != "F0_marginal" else 0.5, n_steps=240, lr=0.35)

        # F4_mirrorX_18 (pool cell (x,y) with (5-x, y))
        p_mir = []
        for x in range(6):
            mx_mirror = 5 - x
            for y in range(6):
                c1 = x * 6 + y
                c2 = mx_mirror * 6 + y
                cts = [N_tr[c1][k] + N_tr[c2][k] for k in range(6)]
                rt = sum(cts)
                p_mir.append([(cts[k] + 4.0 * marg_p[k]) / (rt + 4.0) for k in range(6)])
        preds["F4_mirrorX_18_c4"] = p_mir

        # F5_full_36
        p_full = []
        for c in range(36):
            rt = sum(N_tr[c])
            p_full.append([(N_tr[c][k] + 4.0 * marg_p[k]) / (rt + 4.0) for k in range(6)])
        preds["F5_full_36_c4"] = p_full

        for r in te:
            vxy, mc = r["vxy"], r["mx"]
            for m in models:
                pv = preds[m][vxy]
                tot_ll[m] += -math.log2(max(pv[mc], 1e-12))
                if mc == max(range(6), key=lambda k: pv[k]):
                    tot_hits[m] += 1

    ll0 = tot_ll["F0_marginal"] / n_tot
    ll5 = tot_ll["F5_full_36_c4"] / n_tot
    full_gain = ll0 - ll5
    res = {"label": label, "n": n_tot, "n_folds": n_folds, "models": {}}
    for m in models:
        llm = tot_ll[m] / n_tot
        gain = ll0 - llm
        res["models"][m] = {
            "ll_bits": llm,
            "gain_vs_F0": gain,
            "pct_of_full_36": (gain / full_gain * 100.0) if full_gain > 1e-9 else 0.0,
            "acc": tot_hits[m] / n_tot,
            "hits": tot_hits[m],
        }
    return res


def quadratic_mod6_scan(recs, v_max, label, rng, n_perm=200):
    """Exact scan over all 46,656 quadratic mod-6 maps Mcol = (a*vx^2 + b*vy^2 + c*vx*vy + d*vx + e*vy + f) mod 6."""
    sub = [r for r in recs if r["v"] <= v_max]
    n = len(sub)
    N = [[0] * 6 for _ in range(36)]
    for r in sub:
        N[r["vxy"]][r["mx"]] += 1

    # Precompute 7,776 quadratic residue tables of length 36
    polys = []
    params_list = []
    for a in range(6):
        for b in range(6):
            for c in range(6):
                for d in range(6):
                    for e in range(6):
                        row = []
                        for vx in range(6):
                            vx2 = vx * vx
                            for vy in range(6):
                                val = (a * vx2 + b * vy * vy + c * vx * vy + d * vx + e * vy) % 6
                                row.append(val)
                        polys.append(row)
                        params_list.append((a, b, c, d, e))

    def best_match(tab_36x6):
        best_h = -1
        best_p = None
        for idx, row in enumerate(polys):
            fbins = [0, 0, 0, 0, 0, 0]
            for cell in range(36):
                sh = row[cell]
                crow = tab_36x6[cell]
                for f in range(6):
                    fbins[f] += crow[(sh + f) % 6]
            mh = max(fbins)
            if mh > best_h:
                best_h = mh
                best_p = params_list[idx] + (fbins.index(mh),)
        return best_h, best_p

    obs_h, obs_p = best_match(N)

    # Also evaluate 6 simple deterministic formulas (best over 6 shifts or 6! permutations)
    simple_rules = {}
    simple_defs = {
        "xor_vx_vy": [vx ^ vy for vx in range(6) for vy in range(6)],
        "prod_vx_vy_mod6": [(vx * vy) % 6 for vx in range(6) for vy in range(6)],
        "sum_vx_vy_mod6": [(vx + vy) % 6 for vx in range(6) for vy in range(6)],
        "abs_diff_vx_vy": [abs(vx - vy) for vx in range(6) for vy in range(6)],
        "max_center_ring": [int(max(abs(vx - 2.5), abs(vy - 2.5))) for vx in range(6) for vy in range(6)],
        "eucl_center_6bin": [min(5, int(math.sqrt((vx - 2.5) ** 2 + (vy - 2.5) ** 2) * 1.6)) for vx in range(6) for vy in range(6)],
    }
    import itertools
    perms_6 = list(itertools.permutations(range(6)))
    for nm, vec in simple_defs.items():
        # Best over all 720 label assignments
        # Build 6x6 group matrix G[val_group][mc]
        G = [[0] * 6 for _ in range(6)]
        for cell in range(36):
            g = vec[cell] % 6
            for mc in range(6):
                G[g][mc] += N[cell][mc]
        bh = max(sum(G[g][pi[g]] for g in range(6)) for pi in perms_6)
        simple_rules[nm] = {"best_hits_720label": bh, "acc": bh / n}

    # Null: permute the 36 cell rows of N (preserves marginal Vxy->Mcol purity distribution across 36 cells!)
    nulls = []
    idxs = list(range(36))
    for _ in range(n_perm):
        rng.shuffle(idxs)
        perm_N = [N[i] for i in idxs]
        bh, _ = best_match(perm_N)
        nulls.append(bh)

    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "label": label, "n": n,
        "quad_46656_best": {
            "hits": obs_h, "acc": obs_h / n, "params_abcdef": obs_p,
            "null_cellperm_mean": mu, "null_std": sd,
            "z": (obs_h - mu) / sd if sd > 1e-12 else 0.0,
            "p": (1 + sum(1 for x in nulls if x >= obs_h)) / (n_perm + 1),
        },
        "simple_geometric_rules": simple_rules,
    }


def frequency_purity_audit(recs, rng, n_perm=500):
    by_cell = [[] for _ in range(36)]
    for r in recs:
        by_cell[r["vxy"]].append(r)

    counts = []
    purities = []
    entropies = []
    lovo_accs = []
    # Compute LOVO cell accuracy cleanly
    for c in range(36):
        rs = by_cell[c]
        nc = len(rs)
        counts.append(nc)
        mc_c = Counter(r["mx"] for r in rs)
        purities.append(mc_c.most_common(1)[0][1] / nc)
        entropies.append(-sum((cnt / nc) * math.log2(cnt / nc) for cnt in mc_c.values()))
        # LOVO accuracy inside cell c (leave one video out)
        by_v = Counter()
        for r in rs:
            by_v[(r["v"], r["mx"])] += 1
        v_tot = Counter(r["v"] for r in rs)
        hits = 0
        for r in rs:
            v = r["v"]
            best = max(range(6), key=lambda k: mc_c[k] - by_v[(v, k)])
            if best == r["mx"]:
                hits += 1
        lovo_accs.append(hits / nc)

    def pearson(xs, ys):
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        return num / den if den > 0 else 0.0

    r_lovo = pearson(counts, lovo_accs)
    r_ent = pearson(counts, entropies)
    # Permute event labels? Wait: check Pearson(count, lovo_acc) across 36 cells via random perm of lovo_accs!
    null_r = []
    la = list(lovo_accs)
    for _ in range(n_perm):
        rng.shuffle(la)
        null_r.append(pearson(counts, la))
    p_r = (1 + sum(1 for x in null_r if x >= r_lovo)) / (n_perm + 1)

    top_cells = sorted(
        [{"cell": f"{COLS[c // 6]}{c % 6 + 1}", "n": counts[c], "lovo_acc": lovo_accs[c], "raw_purity": purities[c]}
         for c in range(36)],
        key=lambda d: -d["n"]
    )
    return {
        "pearson_count_vs_lovo_acc": r_lovo,
        "p_high_r_lovo": p_r,
        "pearson_count_vs_entropy": r_ent,
        "top8_frequent_cells": top_cells[:8],
        "bottom8_rare_cells": top_cells[-8:],
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    geo_cv = {
        "V01-77_11fold": eval_geometry_cv(recs, 77, 11, "V01-77_11fold"),
        "V01-96_12fold": eval_geometry_cv(recs, 96, 12, "V01-96_12fold"),
    }

    quad_scans = {
        "V01-77": quadratic_mod6_scan(recs, 77, "V01-77", rng, 200),
        "V01-96": quadratic_mod6_scan(recs, 96, "V01-96", rng, 200),
    }

    freq_pur = frequency_purity_audit(recs, rng, 500)

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": len(recs), "elapsed_s": elapsed},
        "geometry_cv": geo_cv,
        "quadratic_mod6_scans": quad_scans,
        "frequency_purity": freq_pur,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 4 done in {elapsed:.2f}s")
    for k, g in geo_cv.items():
        print(f"  Geometry CV {k} (n={g['n']}):")
        for m, stats in g["models"].items():
            print(f"    {m:22s}: ll={stats['ll_bits']:.4f} gain={stats['gain_vs_F0']:+.4f} ({stats['pct_of_full_36']:5.1f}%) acc={stats['acc']:.3f}")
    for k, q in quad_scans.items():
        qb = q["quad_46656_best"]
        print(f"  Quad46656 {k} (n={q['n']}): best={qb['hits']}/{q['n']} ({qb['acc']:.3f}) params={qb['params_abcdef']} | "
              f"null={qb['null_cellperm_mean']:.1f} z={qb['z']:+.2f} p={qb['p']:.3f}")
        print("    Simple:", {nm: round(v["acc"], 3) for nm, v in q["simple_geometric_rules"].items()})
    print(f"  Freq-Purity: r(n, lovo_acc)={freq_pur['pearson_count_vs_lovo_acc']:+.3f} (p={freq_pur['p_high_r_lovo']:.3f}), r(n, H)={freq_pur['pearson_count_vs_entropy']:+.3f}")


if __name__ == "__main__":
    main()

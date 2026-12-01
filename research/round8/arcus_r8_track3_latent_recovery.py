"""Round 8 Track 3: Cross-Validated Latent-Class EM Mixture & First-Order HMM,
plus 36x36 Spectral Co-Clustering of Mxy x Vxy.

Reads research/recording_all_validation.json without modifying any validated files.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261210
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r8_track3_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_8_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}
CLR_I = {k: i for i, k in enumerate(CLRS)}


def jacobi_eigvecs(mat: list[list[float]], max_sweeps: int = 25) -> tuple[list[float], list[list[float]]]:
    n = len(mat)
    a = [row[:] for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-11:
                    continue
                off += abs(apq)
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau) if tau != 0 else 1.0
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for i in range(n):
                    if i != p and i != q:
                        aip, aiq = a[i][p], a[i][q]
                        a[i][p] = a[p][i] = c * aip - s * aiq
                        a[i][q] = a[q][i] = s * aip + c * aiq
                    vip, viq = v[i][p], v[i][q]
                    v[i][p] = c * vip - s * viq
                    v[i][q] = s * vip + c * viq
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
        if off < 1e-9:
            break
    pairs = sorted(((max(0.0, a[i][i]), [v[r][i] for r in range(n)]) for i in range(n)), key=lambda x: -x[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def fit_nb_mixture_em(
    train_obs: list[list[int]],
    val_obs: list[list[int]],
    cardinalities: list[int],
    K: int,
    rng: random.Random,
    n_restarts: int = 3,
    n_iter: int = 25,
    alpha: float = 0.5,
) -> dict:
    """Naive-Bayes categorical mixture model over F features via EM."""
    F = len(cardinalities)
    N = len(train_obs)
    best_val_ll = -1e18
    best_model = None

    for _ in range(n_restarts):
        # Random initialization of responsibilities
        pi = [1.0 / K] * K
        emit = []
        for f in range(F):
            C = cardinalities[f]
            mat = []
            for k in range(K):
                raw = [rng.random() + 0.2 for _ in range(C)]
                s = sum(raw)
                mat.append([x / s for x in raw])
            emit.append(mat)

        for _it in range(n_iter):
            # E-step
            resp = []
            for x in train_obs:
                logs = []
                for k in range(K):
                    lp = math.log(pi[k] + 1e-15)
                    for f in range(F):
                        lp += math.log(emit[f][k][x[f]] + 1e-15)
                    logs.append(lp)
                mx = max(logs)
                exps = [math.exp(l - mx) for l in logs]
                se = sum(exps)
                resp.append([e / se for e in exps])

            # M-step with Laplace smoothing
            nk = [sum(resp[i][k] for i in range(N)) for k in range(K)]
            pi = [(nk[k] + alpha) / (N + K * alpha) for k in range(K)]
            for f in range(F):
                C = cardinalities[f]
                for k in range(K):
                    denom = nk[k] + C * alpha
                    counts = [alpha] * C
                    for i in range(N):
                        counts[train_obs[i][f]] += resp[i][k]
                    emit[f][k] = [c / denom for c in counts]

        # Evaluate held-out log-likelihood per observation
        val_ll = 0.0
        for x in val_obs:
            logs = [math.log(pi[k] + 1e-15) + sum(math.log(emit[f][k][x[f]] + 1e-15) for f in range(F)) for k in range(K)]
            mx = max(logs)
            val_ll += mx + math.log(sum(math.exp(l - mx) for l in logs))
        val_ll /= len(val_obs)
        if val_ll > best_val_ll:
            best_val_ll = val_ll
            best_model = (pi, emit)

    return {"val_ll": best_val_ll, "model": best_model}


def fit_hmm_baum_welch(
    train_seqs: list[list[list[int]]],
    val_seqs: list[list[list[int]]],
    cardinalities: list[int],
    K: int,
    rng: random.Random,
    n_iter: int = 20,
    alpha: float = 0.5,
) -> float:
    """First-order discrete HMM over contiguous sequences (or 4 interleaved chunks)."""
    F = len(cardinalities)
    # Init from random emission + near-uniform transition
    pi = [1.0 / K] * K
    trans = [[1.0 / K] * K for _ in range(K)]
    emit = []
    for f in range(F):
        C = cardinalities[f]
        mat = []
        for k in range(K):
            raw = [rng.random() + 0.3 for _ in range(C)]
            s = sum(raw)
            mat.append([x / s for x in raw])
        emit.append(mat)

    def emit_prob(x: list[int]) -> list[float]:
        return [math.prod(emit[f][k][x[f]] for f in range(F)) for k in range(K)]

    for _it in range(n_iter):
        pi_acc = [alpha] * K
        tr_acc = [[alpha] * K for _ in range(K)]
        em_acc = [[[alpha] * cardinalities[f] for _ in range(K)] for f in range(F)]

        for seq in train_seqs:
            T = len(seq)
            B = [emit_prob(x) for x in seq]
            # Forward scaled
            alpha_f = []
            scales = []
            a0 = [pi[k] * B[0][k] for k in range(K)]
            s0 = sum(a0) or 1e-300
            scales.append(s0)
            alpha_f.append([x / s0 for x in a0])
            for t in range(1, T):
                at = [sum(alpha_f[t - 1][i] * trans[i][j] for i in range(K)) * B[t][j] for j in range(K)]
                st = sum(at) or 1e-300
                scales.append(st)
                alpha_f.append([x / st for x in at])

            # Backward scaled
            beta_b = [[0.0] * K for _ in range(T)]
            beta_b[T - 1] = [1.0 / scales[T - 1]] * K
            for t in range(T - 2, -1, -1):
                sc = scales[t]
                for i in range(K):
                    beta_b[t][i] = sum(trans[i][j] * B[t + 1][j] * beta_b[t + 1][j] for j in range(K)) / sc

            # Accumulate
            g0 = [alpha_f[0][k] * beta_b[0][k] * scales[0] for k in range(K)]
            sg0 = sum(g0) or 1.0
            for k in range(K):
                pi_acc[k] += g0[k] / sg0

            for t in range(T):
                gt = [alpha_f[t][k] * beta_b[t][k] for k in range(K)]
                sgt = sum(gt) or 1.0
                for k in range(K):
                    gk = gt[k] / sgt
                    for f in range(F):
                        em_acc[f][k][seq[t][f]] += gk
                if t < T - 1:
                    xi_sum = 0.0
                    xi = [[0.0] * K for _ in range(K)]
                    for i in range(K):
                        for j in range(K):
                            val = alpha_f[t][i] * trans[i][j] * B[t + 1][j] * beta_b[t + 1][j]
                            xi[i][j] = val
                            xi_sum += val
                    if xi_sum > 0:
                        for i in range(K):
                            for j in range(K):
                                tr_acc[i][j] += xi[i][j] / xi_sum

        sp = sum(pi_acc)
        pi = [x / sp for x in pi_acc]
        for i in range(K):
            st = sum(tr_acc[i])
            trans[i] = [x / st for x in tr_acc[i]]
        for f in range(F):
            for k in range(K):
                se = sum(em_acc[f][k])
                emit[f][k] = [x / se for x in em_acc[f][k]]

    # Evaluate held-out log-likelihood per event
    tot_ll = 0.0
    tot_n = 0
    for seq in val_seqs:
        T = len(seq)
        B = [emit_prob(x) for x in seq]
        a = [pi[k] * B[0][k] for k in range(K)]
        s = sum(a) or 1e-300
        tot_ll += math.log(s)
        a = [x / s for x in a]
        for t in range(1, T):
            a = [sum(a[i] * trans[i][j] for i in range(K)) * B[t][j] for j in range(K)]
            s = sum(a) or 1e-300
            tot_ll += math.log(s)
            a = [x / s for x in a]
        tot_n += T
    return tot_ll / tot_n


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]

    # 1. 4-fold interleaved CV (v % 4 == f) for Mixture EM on 6-feature strict [Mc, Mr, Mk, Vc, Vr, Vk] and 2-feature [Mxy, Vxy]
    obs_6f = [
        [
            COL_I[r["morse"][0]], ROW_I[r["morse"][1]], CLR_I[r["morse"][2]],
            COL_I[r["visual"][0]], ROW_I[r["visual"][1]], CLR_I[r["visual"][2]],
        ]
        for r in strict
    ]
    vids_6f = [r["video"] for r in strict]
    cards_6f = [6, 6, 7, 6, 6, 7]

    obs_2f = [
        [COL_I[r["morse"][0]] * 6 + ROW_I[r["morse"][1]], COL_I[r["visual"][0]] * 6 + ROW_I[r["visual"][1]]]
        for r in records
    ]
    vids_2f = [r["video"] for r in records]
    cards_2f = [36, 36]

    ks_mix = [1, 2, 4, 6, 8, 12, 16, 20, 26, 36]
    cv_6f = {}
    cv_2f = {}
    for K in ks_mix:
        lls6, lls2 = [], []
        for f in range(4):
            tr6 = [obs_6f[i] for i in range(len(obs_6f)) if vids_6f[i] % 4 != f]
            va6 = [obs_6f[i] for i in range(len(obs_6f)) if vids_6f[i] % 4 == f]
            lls6.append(fit_nb_mixture_em(tr6, va6, cards_6f, K, rng, n_restarts=2, n_iter=20)["val_ll"])

            tr2 = [obs_2f[i] for i in range(len(obs_2f)) if vids_2f[i] % 4 != f]
            va2 = [obs_2f[i] for i in range(len(obs_2f)) if vids_2f[i] % 4 == f]
            lls2.append(fit_nb_mixture_em(tr2, va2, cards_2f, K, rng, n_restarts=2, n_iter=20)["val_ll"])
        cv_6f[str(K)] = round(sum(lls6) / 4, 5)
        cv_2f[str(K)] = round(sum(lls2) / 4, 5)

    # Fit best K=6 and K=16 on full obs_6f to inspect cluster profiles and MAP sequence!
    full_k6 = fit_nb_mixture_em(obs_6f, obs_6f, cards_6f, 6, rng, n_restarts=4, n_iter=30)
    pi6, em6 = full_k6["model"]
    # Decode MAP sequence
    map_k6 = []
    for x in obs_6f:
        best_k = max(range(6), key=lambda k: math.log(pi6[k] + 1e-15) + sum(math.log(em6[f][k][x[f]] + 1e-15) for f in range(6)))
        map_k6.append(best_k)
    k6_profiles = []
    for k in range(6):
        k6_profiles.append({
            "state": k,
            "weight": round(pi6[k], 4),
            "top_Mcol": sorted([(COLS[c], round(em6[0][k][c], 3)) for c in range(6)], key=lambda t: -t[1])[:3],
            "top_Vcol": sorted([(COLS[c], round(em6[3][k][c], 3)) for c in range(6)], key=lambda t: -t[1])[:3],
            "top_Vrow": sorted([(ROWS[r], round(em6[4][k][r], 3)) for r in range(6)], key=lambda t: -t[1])[:3],
        })

    # 2. First-order HMM vs Mixture on 4 contiguous blocks of 24 videos (eval held-out block f)
    obs_mcol_vxy = [[COL_I[r["morse"][0]], COL_I[r["visual"][0]] * 6 + ROW_I[r["visual"][1]]] for r in records]
    cards_mv = [6, 36]
    hmm_cmp = {}
    for K in (4, 6, 12, 16):
        mix_lls, hmm_lls = [], []
        for f in range(4):
            lo, hi = f * 24 + 1, (f + 1) * 24
            tr_seqs = []
            if lo > 1:
                tr_seqs.append([obs_mcol_vxy[i] for i in range(len(records)) if records[i]["video"] < lo])
            if hi < 96:
                tr_seqs.append([obs_mcol_vxy[i] for i in range(len(records)) if records[i]["video"] > hi])
            va_seq = [obs_mcol_vxy[i] for i in range(len(records)) if lo <= records[i]["video"] <= hi]
            tr_flat = [x for s in tr_seqs for x in s]
            mix_lls.append(fit_nb_mixture_em(tr_flat, va_seq, cards_mv, K, rng, n_restarts=2, n_iter=20)["val_ll"])
            hmm_lls.append(fit_hmm_baum_welch(tr_seqs, [va_seq], cards_mv, K, rng, n_iter=15))
        hmm_cmp[str(K)] = {"mixture_ll": round(sum(mix_lls) / 4, 5), "hmm_ll": round(sum(hmm_lls) / 4, 5)}

    # 3. Spectral co-clustering of 36x36 standardized residual matrix Mxy x Vxy
    cells = [c + rw for c in COLS for rw in ROWS]
    cell_idx = {xy: i for i, xy in enumerate(cells)}
    obs_mat = [[0.0] * 36 for _ in range(36)]
    rc, cc = [0.0] * 36, [0.0] * 36
    for r in records:
        mi = cell_idx[r["morse"][:2]]
        vi = cell_idx[r["visual"][:2]]
        obs_mat[mi][vi] += 1.0
        rc[mi] += 1.0
        cc[vi] += 1.0
    res_mat = [[(obs_mat[i][j] - rc[i] * cc[j] / 576.0) / math.sqrt(rc[i] * cc[j] / 576.0) for j in range(36)] for i in range(36)]
    gram_m = [[sum(res_mat[i][k] * res_mat[j][k] for k in range(36)) for j in range(36)] for i in range(36)]
    eigs, vecs = jacobi_eigvecs(gram_m)

    # Check if top 5 singular vectors of Mxy separate purely by Mcol
    # Compute within-Mcol variance vs total variance across top 5 eigenvectors
    within_var = 0.0
    tot_var = 0.0
    for d in range(5):
        u = vecs[d]
        tot_var += sum(x * x for x in u)
        for c in range(6):
            grp = u[c * 6:(c + 1) * 6]
            mg = sum(grp) / 6.0
            within_var += sum((x - mg) ** 2 for x in grp)
    mxy_mcol_r2 = 1.0 - (within_var / tot_var) if tot_var else 0.0

    res = {
        "seed": SEED,
        "cv_4fold_nb_mixture_6features_strict": cv_6f,
        "cv_4fold_nb_mixture_2features_Mxy_Vxy": cv_2f,
        "k6_full_profiles": k6_profiles,
        "k6_map_lag1_match": f"{sum(1 for i in range(len(map_k6)-1) if map_k6[i]==map_k6[i+1])}/{len(map_k6)-1}",
        "hmm_vs_mixture_Mcol_Vxy": hmm_cmp,
        "spectral_36x36_top6_sv": [round(math.sqrt(e), 3) for e in eigs[:6]],
        "spectral_top5_R2_explained_by_Mcol": round(mxy_mcol_r2, 4),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    lines = [
        "",
        "======================================================================",
        "TRACK 3: EM LATENT-STATE MIXTURE, BAUM-WELCH HMM & SPEKTRAL-CLUSTERING",
        "======================================================================",
        f"1. 4-Fold CV Log-Likelihood (6-Feature strict, K=1..36): {cv_6f}",
        f"   4-Fold CV Log-Likelihood (2-Feature Mxy+Vxy, K=1..36): {cv_2f}",
        f"   K=6 MAP-Zustandsfolge Lag-1 Gleichheit: {res['k6_map_lag1_match']}",
        f"   K=6 Profile: {k6_profiles}",
        f"2. HMM vs Mixture auf (Mcol, Vxy): {hmm_cmp}",
        f"3. 36x36 Spektral-Koclusterung Top-6 Singulärwerte: {res['spectral_36x36_top6_sv']}, Anteil durch Mcol erklärt (R^2): {res['spectral_top5_R2_explained_by_Mcol']}",
    ]
    prev = OUT_REPORT.read_text(encoding="utf-8") if OUT_REPORT.exists() else ""
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Track 3 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

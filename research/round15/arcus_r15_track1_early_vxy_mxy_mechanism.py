#!/usr/bin/env python3
"""
Round 15 Track 1: Mechanism of Early (V01-36) Vxy -> Mrow / Mxy Coupling & V37 Collapse Profile.
Strictly read-only on repo validation data; deterministic seed 20261239.
"""
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261239
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round15/arcus_r15_track1_results.json"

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
        vclr = r["visual"][2]
        mclr = r["morse"][2]
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        recs.append({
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
            "strict_xy": strict_xy,
            "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
        })
    return recs


def log2_loss(p):
    return -math.log2(max(p, 1e-12))


def lovo_cond_eval(items, cond_key, target_key, K=6, alpha=1.0):
    """Leave-one-video-out CV of P(target | cond) vs P(target) marginal."""
    by_vid = defaultdict(list)
    for it in items:
        by_vid[it["v"]].append(it)
    tot_tgt = Counter(it[target_key] for it in items)
    tot_cond_tgt = defaultdict(Counter)
    tot_cond = Counter()
    for it in items:
        c = it[cond_key]
        t = it[target_key]
        tot_cond_tgt[c][t] += 1
        tot_cond[c] += 1
    N = len(items)
    ll_marg = 0.0
    ll_cond = 0.0
    hits_marg = 0
    hits_cond = 0
    for v, vitems in by_vid.items():
        nv = len(vitems)
        vmarg = Counter(it[target_key] for it in vitems)
        vcond = Counter(it[cond_key] for it in vitems)
        vct = Counter((it[cond_key], it[target_key]) for it in vitems)
        # Marginal prediction for this video
        tr_n = N - nv
        probs_m = [(tot_tgt[k] - vmarg[k] + alpha) / (tr_n + K * alpha) for k in range(K)]
        best_m = max(range(K), key=lambda k: probs_m[k])
        for it in vitems:
            t = it[target_key]
            c = it[cond_key]
            ll_marg += log2_loss(probs_m[t])
            if t == best_m:
                hits_marg += 1
            cn = tot_cond[c] - vcond[c]
            probs_c = [(tot_cond_tgt[c][k] - vct[(c, k)] + alpha) / (cn + K * alpha) for k in range(K)]
            best_c = max(range(K), key=lambda k: probs_c[k])
            ll_cond += log2_loss(probs_c[t])
            if t == best_c:
                hits_cond += 1
    return {
        "n": N,
        "ll_marg": ll_marg / N,
        "ll_cond": ll_cond / N,
        "gain_bits": (ll_marg - ll_cond) / N,
        "acc_marg": hits_marg / N,
        "acc_cond": hits_cond / N,
    }


def train_test_cond_eval(train_items, test_items, cond_key, target_key, K=6, alpha=1.0):
    """Evaluate Dirichlet cond predictor from train_items vs marginal (both train and test marg)."""
    N_tr = len(train_items)
    N_te = len(test_items)
    tr_tgt = Counter(it[target_key] for it in train_items)
    tr_ct = defaultdict(lambda: [0] * K)
    tr_c = Counter()
    for it in train_items:
        c = it[cond_key]
        tr_ct[c][it[target_key]] += 1
        tr_c[c] += 1
    te_tgt = Counter(it[target_key] for it in test_items)
    ll_te_marg = 0.0
    ll_tr_marg = 0.0
    ll_cond = 0.0
    hits_cond = 0
    for it in test_items:
        t = it[target_key]
        c = it[cond_key]
        # test LOVO/plug-in marginal baseline (with alpha=1.0 from test_items, or train_items)
        p_te_m = (te_tgt[t] + alpha) / (N_te + K * alpha)
        p_tr_m = (tr_tgt[t] + alpha) / (N_tr + K * alpha)
        cn = tr_c[c]
        cts = tr_ct[c]
        probs_c = [(cts[k] + alpha) / (cn + K * alpha) for k in range(K)]
        best_c = max(range(K), key=lambda k: probs_c[k])
        ll_te_marg += log2_loss(p_te_m)
        ll_tr_marg += log2_loss(p_tr_m)
        ll_cond += log2_loss(probs_c[t])
        if t == best_c:
            hits_cond += 1
    return {
        "n_test": N_te,
        "ll_cond": ll_cond / N_te,
        "gain_vs_train_marg": (ll_tr_marg - ll_cond) / N_te,
        "gain_vs_test_marg": (ll_te_marg - ll_cond) / N_te,
        "acc_cond": hits_cond / N_te,
    }


def compute_cmi_mrow_vxy_given_mcol(vxy_arr, mc_arr, mr_arr):
    """Plug-in I(Mrow; Vxy | Mcol) in bits using integer arrays."""
    n = len(mr_arr)
    # Accumulate by mc in 0..5
    mc_cnt = [0] * 6
    mc_mr = [[0] * 6 for _ in range(6)]
    mc_vxy = [[0] * 36 for _ in range(6)]
    mc_vxy_mr = [[[0] * 6 for _ in range(36)] for _ in range(6)]
    for i in range(n):
        c = mc_arr[i]
        v = vxy_arr[i]
        r = mr_arr[i]
        mc_cnt[c] += 1
        mc_mr[c][r] += 1
        mc_vxy[c][v] += 1
        mc_vxy_mr[c][v][r] += 1
    cmi = 0.0
    inv_n = 1.0 / n
    for c in range(6):
        nc = mc_cnt[c]
        if nc == 0:
            continue
        row_mr = mc_mr[c]
        row_vxy = mc_vxy[c]
        mat = mc_vxy_mr[c]
        for v in range(36):
            ncv = row_vxy[v]
            if ncv == 0:
                continue
            row = mat[v]
            for r in range(6):
                ncvr = row[r]
                if ncvr > 0:
                    cmi += (ncvr * inv_n) * math.log2((ncvr * nc) / (ncv * row_mr[r]))
    return cmi


def cmi_perm_test(items, rng, n_perm=500):
    vxy_arr = [it["vxy"] for it in items]
    mc_arr = [it["mx"] for it in items]
    mr_arr = [it["my"] for it in items]
    obs = compute_cmi_mrow_vxy_given_mcol(vxy_arr, mc_arr, mr_arr)
    # Build indices per mc for within-Mcol shuffle
    by_mc = [[] for _ in range(6)]
    for i, c in enumerate(mc_arr):
        by_mc[c].append(i)
    nulls = []
    perm_mr = list(mr_arr)
    for _ in range(n_perm):
        for c in range(6):
            idxs = by_mc[c]
            vals = [mr_arr[i] for i in idxs]
            rng.shuffle(vals)
            for idx, val in zip(idxs, vals):
                perm_mr[idx] = val
        nulls.append(compute_cmi_mrow_vxy_given_mcol(vxy_arr, mc_arr, perm_mr))
    mean_null = sum(nulls) / n_perm
    std_null = math.sqrt(sum((x - mean_null) ** 2 for x in nulls) / n_perm)
    z = (obs - mean_null) / std_null if std_null > 1e-12 else 0.0
    p = (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)
    return {"obs_bits": obs, "null_mean": mean_null, "null_std": std_null, "z": z, "p": p, "n": len(items)}


def hungarian_max_weight(mat):
    """Exact max-weight bipartite matching for square n x n integer matrix using O(n^3) Jonker-Volgenant/Kuhn."""
    n = len(mat)
    max_val = max(max(row) for row in mat)
    # Convert to minimization of cost[i][j] = max_val - mat[i][j]
    cost = [[max_val - mat[i][j] for j in range(n)] for i in range(n)]
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    INF = 10 ** 12
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        row_i = cost[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row_i0 = cost[i0 - 1]
            ui0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    # p[j] = matched row (1-indexed) for column j (1-indexed)
    total = 0
    mapping = {}
    for j in range(1, n + 1):
        i = p[j]
        total += mat[i - 1][j - 1]
        mapping[i - 1] = j - 1
    return total, mapping


def linear_modular_scan(items, rng, n_perm=500):
    """Test all 216 (a*vx + b*vy + c)%6 and 1296 (a*vx + b*vy + d*mc + c)%6 vs within-Mcol shuffles."""
    vxy = [it["vxy"] for it in items]
    vx = [it["vx"] for it in items]
    vy = [it["vy"] for it in items]
    mc = [it["mx"] for it in items]
    mr = [it["my"] for it in items]
    n = len(items)

    # Precompute unique states (vx, vy, mc) to accelerate permutations
    state_map = {}
    state_ids = []
    state_vals = []
    for i in range(n):
        key = (vx[i], vy[i], mc[i])
        if key not in state_map:
            state_map[key] = len(state_vals)
            state_vals.append(key)
        state_ids.append(state_map[key])
    S = len(state_vals)

    # Precompute residue (a*vx + b*vy + d*mc) % 6 for every state s and (a,b,d)
    abd_list = [(a, b, d) for a in range(6) for b in range(6) for d in range(6)]
    abd_d0_idxs = [idx for idx, (a, b, d) in enumerate(abd_list) if d == 0]
    res_table = []
    for a, b, d in abd_list:
        res_table.append([((a * sx + b * sy + d * smc) % 6) for (sx, sy, smc) in state_vals])

    def eval_mr(mr_vec):
        # Build S x 6 count table
        tab = [[0] * 6 for _ in range(S)]
        for i in range(n):
            tab[state_ids[i]][mr_vec[i]] += 1
        best_216 = (-1, None)
        best_1296 = (-1, None)
        for idx, rrow in enumerate(res_table):
            c_bins = [0, 0, 0, 0, 0, 0]
            for s in range(S):
                sh = rrow[s]
                trow = tab[s]
                # c = (mr - sh) % 6 -> mr = (sh + c) % 6
                for c in range(6):
                    c_bins[c] += trow[(sh + c) % 6]
            mx_val = max(c_bins)
            c_best = c_bins.index(mx_val)
            a, b, d = abd_list[idx]
            if d == 0 and mx_val > best_216[0]:
                best_216 = (mx_val, (a, b, c_best))
            if mx_val > best_1296[0]:
                best_1296 = (mx_val, (a, b, d, c_best))
        return best_216, best_1296

    obs_216, obs_1296 = eval_mr(mr)

    by_mc = [[] for _ in range(6)]
    for i, c in enumerate(mc):
        by_mc[c].append(i)
    perm_mr = list(mr)
    null_216 = []
    null_1296 = []
    for _ in range(n_perm):
        for c in range(6):
            idxs = by_mc[c]
            vals = [mr[i] for i in idxs]
            rng.shuffle(vals)
            for idx, val in zip(idxs, vals):
                perm_mr[idx] = val
        b216, b1296 = eval_mr(perm_mr)
        null_216.append(b216[0])
        null_1296.append(b1296[0])

    def summarize(obs_tuple, nulls):
        hits, params = obs_tuple
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        z = (hits - mu) / sd if sd > 1e-12 else 0.0
        p = (1 + sum(1 for x in nulls if x >= hits)) / (n_perm + 1)
        return {"n": n, "best_hits": hits, "acc": hits / n, "params": params, "null_mean": mu, "null_std": sd, "z": z, "p": p}

    return {
        "linear_216_vx_vy": summarize(obs_216, null_216),
        "linear_1296_vx_vy_mc": summarize(obs_1296, null_1296),
    }


def bijection_test(items, rng, n_perm=300):
    vxy = [it["vxy"] for it in items]
    mxy = [it["mxy"] for it in items]
    mc = [it["mx"] for it in items]
    mr = [it["my"] for it in items]
    n = len(items)

    def score_mat(mr_vec):
        mat = [[0] * 36 for _ in range(36)]
        for i in range(n):
            mat[vxy[i]][mc[i] * 6 + mr_vec[i]] += 1
        tot, mapping = hungarian_max_weight(mat)
        return tot, mapping

    obs_tot, obs_map = score_mat(mr)

    # Null A: within-Mcol shuffle of Mrow (preserves Vxy -> Mcol exactly!)
    by_mc = [[] for _ in range(6)]
    for i, c in enumerate(mc):
        by_mc[c].append(i)
    perm_mr = list(mr)
    null_within_mc = []
    for _ in range(n_perm):
        for c in range(6):
            idxs = by_mc[c]
            vals = [mr[i] for i in idxs]
            rng.shuffle(vals)
            for idx, val in zip(idxs, vals):
                perm_mr[idx] = val
        tot, _ = score_mat(perm_mr)
        null_within_mc.append(tot)

    # Null B: free shuffle of full Mxy
    perm_mxy = list(mxy)
    null_free = []
    for _ in range(n_perm):
        rng.shuffle(perm_mxy)
        mat = [[0] * 36 for _ in range(36)]
        for i in range(n):
            mat[vxy[i]][perm_mxy[i]] += 1
        tot, _ = hungarian_max_weight(mat)
        null_free.append(tot)

    def summ(nulls):
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        z = (obs_tot - mu) / sd if sd > 1e-12 else 0.0
        p = (1 + sum(1 for x in nulls if x >= obs_tot)) / (n_perm + 1)
        return {"obs": obs_tot, "obs_rate": obs_tot / n, "null_mean": mu, "null_std": sd, "z": z, "p": p}

    return {
        "n": n,
        "vs_within_mcol_perm": summ(null_within_mc),
        "vs_free_mxy_perm": summ(null_free),
    }


def symmetry_test_v01_36(items, rng, n_perm=500):
    """Test whether P(Mrow | Vxy) in V01-36 obeys Mirror-X, Mirror-Y, Rot180, Transpose, or col-pairings."""
    vxy = [it["vxy"] for it in items]
    mc = [it["mx"] for it in items]
    mr = [it["my"] for it in items]
    n = len(items)

    # Generate all 15 pairings of {0..5} columns
    def gen_pairings(elems):
        if not elems:
            yield []
            return
        first = elems[0]
        for idx in range(1, len(elems)):
            pair = (first, elems[idx])
            rem = elems[1:idx] + elems[idx + 1:]
            for sub in gen_pairings(rem):
                yield [pair] + sub

    pairings_15 = list(gen_pairings([0, 1, 2, 3, 4, 5]))

    def build_pairs_from_map(fn):
        seen = set()
        prs = []
        for x in range(6):
            for y in range(6):
                a = x * 6 + y
                nx, ny = fn(x, y)
                b = nx * 6 + ny
                if a < b and (a, b) not in seen:
                    seen.add((a, b))
                    prs.append((a, b))
        return prs

    sym_maps = {
        "mirror_X": build_pairs_from_map(lambda x, y: (5 - x, y)),
        "mirror_Y": build_pairs_from_map(lambda x, y: (x, 5 - y)),
        "rot_180": build_pairs_from_map(lambda x, y: (5 - x, 5 - y)),
        "transpose": build_pairs_from_map(lambda x, y: (y, x)),
    }
    for idx, pset in enumerate(pairings_15):
        pmap = {}
        for u, w in pset:
            pmap[u] = w
            pmap[w] = u
        label = "colpair_" + "_".join(f"{COLS[u]}{COLS[w]}" for u, w in pset)
        sym_maps[label] = build_pairs_from_map(lambda x, y, m=pmap: (m[x], y))

    def eval_syms(mr_vec):
        cnts = [[0] * 6 for _ in range(36)]
        tots = [0] * 36
        marg = [0] * 6
        for i in range(n):
            v = vxy[i]
            r = mr_vec[i]
            cnts[v][r] += 1
            tots[v] += 1
            marg[r] += 1
        marg_p = [m / n for m in marg]
        # Centered smoothed vector per cell: (cnt + 0.5)/(tot + 3.0) - marg_p
        vecs = []
        for v in range(36):
            denom = tots[v] + 3.0
            vecs.append([((cnts[v][r] + 0.5) / denom) - marg_p[r] for r in range(6)])
        res = {}
        for name, prs in sym_maps.items():
            # Weighted or unweighted mean cosine across pairs where both cells have >= 1 count
            csum = 0.0
            wsum = 0
            for a, b in prs:
                if tots[a] == 0 or tots[b] == 0:
                    continue
                va = vecs[a]
                vb = vecs[b]
                na = math.sqrt(sum(x * x for x in va))
                nb = math.sqrt(sum(x * x for x in vb))
                if na > 1e-12 and nb > 1e-12:
                    dot = sum(x * y for x, y in zip(va, vb))
                    w = min(tots[a], tots[b])
                    csum += w * (dot / (na * nb))
                    wsum += w
            res[name] = csum / wsum if wsum > 0 else 0.0
        return res

    obs = eval_syms(mr)
    by_mc = [[] for _ in range(6)]
    for i, c in enumerate(mc):
        by_mc[c].append(i)
    perm_mr = list(mr)
    nulls_mc = {k: [] for k in sym_maps}
    for _ in range(n_perm):
        for c in range(6):
            idxs = by_mc[c]
            vals = [mr[i] for i in idxs]
            rng.shuffle(vals)
            for idx, val in zip(idxs, vals):
                perm_mr[idx] = val
        r = eval_syms(perm_mr)
        for k, val in r.items():
            nulls_mc[k].append(val)

    out = {}
    for k, oval in obs.items():
        arr = nulls_mc[k]
        mu = sum(arr) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / n_perm)
        z = (oval - mu) / sd if sd > 1e-12 else 0.0
        p = (1 + sum(1 for x in arr if x >= oval)) / (n_perm + 1)
        out[k] = {"obs_wcos": oval, "null_mean": mu, "null_std": sd, "z": z, "p": p}
    return out


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()
    strict_xy = [r for r in recs if r["strict_xy"]]

    # 1. 8-block trajectory (12 videos each)
    blocks_8 = []
    for b in range(8):
        v_lo, v_hi = b * 12 + 1, (b + 1) * 12
        sub = [r for r in strict_xy if v_lo <= r["v"] <= v_hi]
        lovo_mr = lovo_cond_eval(sub, "vxy", "my", K=6, alpha=1.0)
        lovo_mc = lovo_cond_eval(sub, "vxy", "mx", K=6, alpha=1.0)
        cmi_full = cmi_perm_test(sub, rng, n_perm=500)
        seen_mv = set()
        sub_dedup = []
        for r in sub:
            key = (r["mxy"], r["vxy"])
            if key not in seen_mv:
                seen_mv.add(key)
                sub_dedup.append(r)
        cmi_dedup = cmi_perm_test(sub_dedup, rng, n_perm=500)
        blocks_8.append({
            "block": f"V{v_lo:02d}-{v_hi:02d}",
            "n": len(sub),
            "n_dedup": len(sub_dedup),
            "lovo_vxy_to_mrow": lovo_mr,
            "lovo_vxy_to_mcol": lovo_mc,
            "cmi_mrow_vxy_given_mcol_full": cmi_full,
            "cmi_mrow_vxy_given_mcol_dedup": cmi_dedup,
        })

    # 8x8 cross-block transfer matrix
    block_items = []
    for b in range(8):
        v_lo, v_hi = b * 12 + 1, (b + 1) * 12
        block_items.append([r for r in strict_xy if v_lo <= r["v"] <= v_hi])
    transfer_mr_vs_te = [[0.0] * 8 for _ in range(8)]
    transfer_mr_vs_tr = [[0.0] * 8 for _ in range(8)]
    transfer_mc_vs_te = [[0.0] * 8 for _ in range(8)]
    for i in range(8):
        for j in range(8):
            if i == j:
                transfer_mr_vs_te[i][j] = blocks_8[i]["lovo_vxy_to_mrow"]["gain_bits"]
                transfer_mr_vs_tr[i][j] = blocks_8[i]["lovo_vxy_to_mrow"]["gain_bits"]
                transfer_mc_vs_te[i][j] = blocks_8[i]["lovo_vxy_to_mcol"]["gain_bits"]
            else:
                res_mr = train_test_cond_eval(block_items[i], block_items[j], "vxy", "my", K=6, alpha=1.0)
                res_mc = train_test_cond_eval(block_items[i], block_items[j], "vxy", "mx", K=6, alpha=1.0)
                transfer_mr_vs_te[i][j] = res_mr["gain_vs_test_marg"]
                transfer_mr_vs_tr[i][j] = res_mr["gain_vs_train_marg"]
                transfer_mc_vs_te[i][j] = res_mc["gain_vs_test_marg"]

    # 16-block (6 videos each) profile from V01-36
    v01_36 = [r for r in strict_xy if 1 <= r["v"] <= 36]
    v37_96 = [r for r in strict_xy if 37 <= r["v"] <= 96]
    v01_12 = [r for r in strict_xy if 1 <= r["v"] <= 12]
    v13_36 = [r for r in strict_xy if 13 <= r["v"] <= 36]
    blocks_16 = []
    for b in range(16):
        v_lo, v_hi = b * 6 + 1, (b + 1) * 6
        te = [r for r in strict_xy if v_lo <= r["v"] <= v_hi]
        tr = [r for r in v01_36 if not (v_lo <= r["v"] <= v_hi)]
        res_mr = train_test_cond_eval(tr, te, "vxy", "my", K=6, alpha=1.0)
        res_mc = train_test_cond_eval(tr, te, "vxy", "mx", K=6, alpha=1.0)
        blocks_16.append({
            "block": f"V{v_lo:02d}-{v_hi:02d}",
            "n_test": len(te),
            "vxy_to_mrow_gain_vs_tr_marg": res_mr["gain_vs_train_marg"],
            "vxy_to_mrow_gain_vs_te_marg": res_mr["gain_vs_test_marg"],
            "vxy_to_mrow_acc": res_mr["acc_cond"],
            "vxy_to_mcol_gain_vs_te_marg": res_mc["gain_vs_test_marg"],
            "vxy_to_mcol_acc": res_mc["acc_cond"],
        })

    # Check V37-60 and V61-96 separately (does V37-96 have its own Vxy -> Mrow or Mxy -> Vxy?)
    v37_60 = [r for r in strict_xy if 37 <= r["v"] <= 60]
    v61_96 = [r for r in strict_xy if 61 <= r["v"] <= 96]
    sub_regimes = {
        "V01-36_vxy_to_mrow_lovo": lovo_cond_eval(v01_36, "vxy", "my", K=6, alpha=1.0),
        "V37-96_vxy_to_mrow_lovo": lovo_cond_eval(v37_96, "vxy", "my", K=6, alpha=1.0),
        "V37-60_vxy_to_mrow_lovo": lovo_cond_eval(v37_60, "vxy", "my", K=6, alpha=1.0),
        "V61-96_vxy_to_mrow_lovo": lovo_cond_eval(v61_96, "vxy", "my", K=6, alpha=1.0),
        "V37-96_mxy_to_vx_lovo": lovo_cond_eval(v37_96, "mxy", "vx", K=6, alpha=1.0),
        "V37-96_mxy_to_vy_lovo": lovo_cond_eval(v37_96, "mxy", "vy", K=6, alpha=1.0),
    }

    # 2. Linear / modular scans
    lin_scans = {
        "V01-36": linear_modular_scan(v01_36, rng, n_perm=500),
        "V01-12": linear_modular_scan(v01_12, rng, n_perm=500),
        "V13-36": linear_modular_scan(v13_36, rng, n_perm=500),
    }

    # 3. 36x36 Bijection Hungarian test
    def dedup_mv(items):
        seen = set()
        out = []
        for r in items:
            k = (r["mxy"], r["vxy"])
            if k not in seen:
                seen.add(k)
                out.append(r)
        return out

    bij_tests = {
        "V01-36_all": bijection_test(v01_36, rng, n_perm=300),
        "V01-36_dedup": bijection_test(dedup_mv(v01_36), rng, n_perm=300),
        "V37-96_all": bijection_test(v37_96, rng, n_perm=300),
        "V37-96_dedup": bijection_test(dedup_mv(v37_96), rng, n_perm=300),
    }

    # 4. Symmetry test in V01-36
    syms = symmetry_test_v01_36(v01_36, rng, n_perm=500)
    colpair_items = [(k, v) for k, v in syms.items() if k.startswith("colpair_")]
    colpair_items.sort(key=lambda kv: -kv[1]["z"])
    sym_summary = {
        "geometric": {k: syms[k] for k in ["mirror_X", "mirror_Y", "rot_180", "transpose"]},
        "top5_colpairings": [{"name": k, **v} for k, v in colpair_items[:5]],
        "bottom2_colpairings": [{"name": k, **v} for k, v in colpair_items[-2:]],
    }

    elapsed = time.time() - t0
    out = {
        "meta": {
            "seed": SEED,
            "n_all": len(recs),
            "n_strict_xy": len(strict_xy),
            "n_v01_36": len(v01_36),
            "n_v37_96": len(v37_96),
            "elapsed_s": elapsed,
        },
        "blocks_8": blocks_8,
        "transfer_8x8_vxy_to_mrow_gain_vs_test_marg": transfer_mr_vs_te,
        "transfer_8x8_vxy_to_mrow_gain_vs_train_marg": transfer_mr_vs_tr,
        "transfer_8x8_vxy_to_mcol_gain_vs_test_marg": transfer_mc_vs_te,
        "blocks_16_from_V01_36": blocks_16,
        "sub_regimes": sub_regimes,
        "linear_modular_scans": lin_scans,
        "bijection_tests": bij_tests,
        "symmetry_v01_36": sym_summary,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 1 done in {elapsed:.2f}s")
    print("8-block trajectory:")
    for b in blocks_8:
        print(f"  {b['block']} (n={b['n']}, dedup={b['n_dedup']}): "
              f"LOVO Mrow gain={b['lovo_vxy_to_mrow']['gain_bits']:+.4f} acc={b['lovo_vxy_to_mrow']['acc_cond']:.3f} | "
              f"CMI_full z={b['cmi_mrow_vxy_given_mcol_full']['z']:+.2f} p={b['cmi_mrow_vxy_given_mcol_full']['p']:.3f} | "
              f"CMI_dedup z={b['cmi_mrow_vxy_given_mcol_dedup']['z']:+.2f} p={b['cmi_mrow_vxy_given_mcol_dedup']['p']:.3f} | "
              f"Mcol gain={b['lovo_vxy_to_mcol']['gain_bits']:+.4f}")
    print("16-block profile (trained on V01-36 \\ block):")
    for b in blocks_16:
        print(f"  {b['block']} (n={b['n_test']}): Mrow gain_vs_te={b['vxy_to_mrow_gain_vs_te_marg']:+.4f} acc={b['vxy_to_mrow_acc']:.3f} | Mcol gain={b['vxy_to_mcol_gain_vs_te_marg']:+.4f}")
    print("Linear modular scans:")
    for k, v in lin_scans.items():
        print(f"  {k}: 216 best={v['linear_216_vx_vy']['best_hits']}/{v['linear_216_vx_vy']['n']} z={v['linear_216_vx_vy']['z']:+.2f} p={v['linear_216_vx_vy']['p']:.3f} {v['linear_216_vx_vy']['params']} | "
              f"1296 best={v['linear_1296_vx_vy_mc']['best_hits']}/{v['linear_1296_vx_vy_mc']['n']} z={v['linear_1296_vx_vy_mc']['z']:+.2f} p={v['linear_1296_vx_vy_mc']['p']:.3f} {v['linear_1296_vx_vy_mc']['params']}")
    print("Bijection Hungarian tests:")
    for k, v in bij_tests.items():
        w = v["vs_within_mcol_perm"]
        f = v["vs_free_mxy_perm"]
        print(f"  {k} (n={v['n']}): obs={w['obs']} ({w['obs_rate']:.3f}) | vs within_mc z={w['z']:+.2f} p={w['p']:.3f} | vs free z={f['z']:+.2f} p={f['p']:.3f}")
    print("Symmetry V01-36:")
    for k, v in sym_summary["geometric"].items():
        print(f"  {k}: wcos={v['obs_wcos']:+.4f} z={v['z']:+.2f} p={v['p']:.3f}")
    for cp in sym_summary["top5_colpairings"][:3]:
        print(f"  top {cp['name']}: wcos={cp['obs_wcos']:+.4f} z={cp['z']:+.2f} p={cp['p']:.3f}")


if __name__ == "__main__":
    main()

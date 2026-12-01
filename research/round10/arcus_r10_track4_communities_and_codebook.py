#!/usr/bin/env python3
"""
Arcus Grid Round 10 - Track 4: Structured-Null Audit of 26 Louvain Communities & Linguistic Sequence Tests
Seed: 20261220
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round10/arcus_r10_track4_results.json")
SEED = 20261220

# Standard sorted letter probabilities (%) for English and German (26 letters)
ENG_PCT = sorted([12.70, 9.06, 8.17, 7.51, 6.97, 6.75, 6.33, 6.09, 5.99, 4.25, 4.03, 2.78, 2.76, 2.41, 2.36, 2.23, 2.02, 1.97, 1.93, 1.49, 0.98, 0.77, 0.15, 0.15, 0.10, 0.07], reverse=True)
GER_PCT = sorted([16.39, 9.78, 7.55, 7.27, 7.00, 6.52, 6.15, 5.08, 4.76, 4.35, 3.44, 3.06, 2.51, 2.51, 1.89, 1.66, 1.21, 0.79, 0.67, 0.31, 0.27, 0.24, 0.04, 0.03, 0.02, 0.01], reverse=True)


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def build_adj(edge_weights):
    adj = defaultdict(lambda: defaultdict(float))
    tot = 0.0
    for (m, v), w in edge_weights.items():
        adj[m][v] += w
        adj[v][m] += w
        tot += w
    return adj, tot


def louvain_weighted(adj, tot_w, rng, restarts=4):
    nodes = list(adj.keys())
    if tot_w == 0 or not nodes:
        return 0.0, {u: 0 for u in nodes}
    two_m = 2.0 * tot_w
    deg_orig = {u: sum(adj[u].values()) for u in nodes}

    def single_run():
        cur_adj = {u: dict(adj[u]) for u in nodes}
        orig_to_cur = {u: u for u in nodes}
        while True:
            cur_nodes = list(cur_adj.keys())
            deg = {u: sum(cur_adj[u].values()) for u in cur_nodes}
            comm = {u: i for i, u in enumerate(cur_nodes)}
            comm_tot = {i: deg[u] for i, u in enumerate(cur_nodes)}
            moved_any = False
            improved = True
            while improved:
                improved = False
                order = list(cur_nodes)
                rng.shuffle(order)
                for u in order:
                    cu = comm[u]
                    ku = deg[u]
                    nbr_w = defaultdict(float)
                    for v, w in cur_adj[u].items():
                        if v != u:
                            nbr_w[comm[v]] += w
                    comm_tot[cu] -= ku
                    ki_in_cu = nbr_w.get(cu, 0.0)
                    best_c = cu
                    best_gain = 0.0
                    for c, w_in in nbr_w.items():
                        gain = (w_in - ki_in_cu) - ku * (comm_tot[c] - comm_tot[cu]) / two_m
                        if gain > best_gain + 1e-12:
                            best_gain = gain
                            best_c = c
                    comm[u] = best_c
                    comm_tot[best_c] += ku
                    if best_c != cu:
                        improved = True
                        moved_any = True
            if not moved_any:
                break
            unique_c = sorted(set(comm.values()))
            remap = {c: idx for idx, c in enumerate(unique_c)}
            for u in list(orig_to_cur.keys()):
                orig_to_cur[u] = remap[comm[orig_to_cur[u]]]
            new_adj = {idx: defaultdict(float) for idx in range(len(unique_c))}
            for u, nbrs in cur_adj.items():
                cu = remap[comm[u]]
                for v, w in nbrs.items():
                    new_adj[cu][remap[comm[v]]] += w
            cur_adj = {k: dict(v) for k, v in new_adj.items()}
            if len(cur_adj) <= 1:
                break

        q = 0.0
        by_c = defaultdict(list)
        for u, c in orig_to_cur.items():
            by_c[c].append(u)
        for c, members in by_c.items():
            m_set = set(members)
            e_in = sum(w for u in members for v, w in adj[u].items() if v in m_set)
            k_sum = sum(deg_orig[u] for u in members)
            q += e_in / two_m - (k_sum / two_m) ** 2
        return q, orig_to_cur

    best_q = -1.0
    best_cm = None
    for _ in range(restarts):
        q, cm = single_run()
        if q > best_q:
            best_q = q
            best_cm = cm
    return best_q, best_cm


def structured_louvain_nulls(strict, rng, n_null=40):
    # Observed graph
    obs_edges = Counter(("M:" + r["morse"], "V:" + r["visual"]) for r in strict)
    obs_adj, tot_w = build_adj(obs_edges)
    obs_q, obs_cm = louvain_weighted(obs_adj, tot_w, rng, restarts=12)

    ms = [r["morse"] for r in strict]
    vs = [r["visual"] for r in strict]
    mcols = [m[0] for m in ms]
    vxys = [v[:2] for v in vs]

    by_mcol = defaultdict(list)
    for i, mc in enumerate(mcols):
        by_mcol[mc].append(i)
    by_vxy = defaultdict(list)
    for i, vx in enumerate(vxys):
        by_vxy[vx].append(i)

    # Unique edge table for Null D
    uniq_edge_items = [(m_n, v_n, float(w)) for (m_n, v_n), w in obs_edges.items()]
    edge_by_mcol = defaultdict(list)
    for idx, (m_n, v_n, w) in enumerate(uniq_edge_items):
        edge_by_mcol[m_n[2]].append(idx)  # m_n is "M:C5V", index 2 is Mcol

    def run_null_batch(gen_edges_fn, label):
        qs = []
        n_comms = []
        for _ in range(n_null):
            ew = gen_edges_fn()
            adj, tw = build_adj(ew)
            q, cm = louvain_weighted(adj, tw, rng, restarts=3)
            qs.append(q)
            n_comms.append(len({cm["M:" + m] for m in ms}))
        mu = sum(qs) / len(qs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in qs) / len(qs))
        z = (obs_q - mu) / sd if sd > 0 else 0.0
        p = (sum(1 for x in qs if x >= obs_q) + 1) / (len(qs) + 1)
        return {
            "label": label,
            "n_null": n_null,
            "null_mean_Q": round(mu, 5),
            "null_sd_Q": round(sd, 5),
            "null_mean_n_comms": round(sum(n_comms) / len(n_comms), 2),
            "z": round(z, 3),
            "p": round(p, 4),
        }

    # Null A: Config model (shuffle V stubs globally)
    v_w = list(vs)
    def gen_a():
        rng.shuffle(v_w)
        return Counter(("M:" + m, "V:" + v) for m, v in zip(ms, v_w))

    # Null B: Shuffle V strictly within Mcol
    v_wb = list(vs)
    def gen_b():
        for idxs in by_mcol.values():
            vals = [vs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                v_wb[i] = val
        return Counter(("M:" + m, "V:" + v) for m, v in zip(ms, v_wb))

    # Null C: Shuffle (Mrow, Mclr) within Mcol AND Vclr within Vxy
    mrowclr = [m[1:] for m in ms]
    vclrs = [v[2] for v in vs]
    def gen_c():
        mw = list(mrowclr)
        for idxs in by_mcol.values():
            vals = [mrowclr[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                mw[i] = val
        vw = list(vclrs)
        for idxs in by_vxy.values():
            vals = [vclrs[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                vw[i] = val
        return Counter(("M:" + mc + mr, "V:" + vx + vc) for mc, mr, vx, vc in zip(mcols, mw, vxys, vw))

    # Null D: Permute M endpoints within same Mcol on unique weighted edges preserving each edge's multiplicity w
    def gen_d():
        m_list = [e[0] for e in uniq_edge_items]
        m_new = list(m_list)
        for idxs in edge_by_mcol.values():
            vals = [m_list[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                m_new[i] = val
        ew = defaultdict(float)
        for i, (_, v_n, w) in enumerate(uniq_edge_items):
            ew[(m_new[i], v_n)] += w
        return ew

    nulls = {
        "Null_A_config_global": run_null_batch(gen_a, "Null A: Global Config"),
        "Null_B_shuffle_V_within_Mcol": run_null_batch(gen_b, "Null B: V within Mcol"),
        "Null_C_factorized_Mcol_Vxy": run_null_batch(gen_c, "Null C: Factorized Mrowclr|Mcol + Vclr|Vxy"),
        "Null_D_exact_mult_within_Mcol": run_null_batch(gen_d, "Null D: Unique-edge M within Mcol preserving w"),
    }
    return obs_q, obs_cm, nulls


def pearson_r(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def sequence_linguistic_audit(seq_576, eras_576, vids_576, label, rng, n_null=500):
    """Audit a sequence of length 576 with None at missing slots (never collapsing gaps)."""
    valid_idxs = [i for i, x in enumerate(seq_576) if x is not None]
    vals = [seq_576[i] for i in valid_idxs]
    n_valid = len(vals)
    cnt = Counter(vals)
    h1 = -sum((c / n_valid) * math.log2(c / n_valid) for c in cnt.values())
    ioc = sum(c * (c - 1) for c in cnt.values()) / (n_valid * (n_valid - 1))

    # Rank-freq comparison if ~26 symbols (pad to 26 with 0s if fewer, or compare top min(K,26))
    freqs_pct = sorted([100.0 * c / n_valid for c in cnt.values()], reverse=True)
    k_cmp = min(len(freqs_pct), 26)
    f_pad = (freqs_pct + [0.0] * 26)[:26]
    r_eng = pearson_r(f_pad, ENG_PCT)
    r_ger = pearson_r(f_pad, GER_PCT)

    adj_all_pairs = [(i, i + 1) for i in range(575) if seq_576[i] is not None and seq_576[i + 1] is not None]
    adj_within_pairs = [(i, i + 1) for i, j in [(i, i + 1) for i in range(575)] if seq_576[i] is not None and seq_576[j] is not None and vids_576[i] == vids_576[j]]
    tri_pairs = [(i, i + 1, i + 2) for i in range(574) if seq_576[i] is not None and seq_576[i + 1] is not None and seq_576[i + 2] is not None]

    def seq_metrics(s):
        # Bigram cond entropy H(C_t | C_{t-1}) = H(prev, cur) - H(prev)
        def cond_ent(pairs):
            m = len(pairs)
            c_prev = Counter(s[i] for i, _ in pairs)
            c_bi = Counter((s[i], s[j]) for i, j in pairs)
            h_prev = -sum((c / m) * math.log2(c / m) for c in c_prev.values())
            h_bi = -sum((c / m) * math.log2(c / m) for c in c_bi.values())
            bi_rep_pairs = sum(c * (c - 1) // 2 for c in c_bi.values())
            return h_bi - h_prev, bi_rep_pairs

        h_all, brep_all = cond_ent(adj_all_pairs)
        h_within, brep_within = cond_ent(adj_within_pairs)
        c_tri = Counter((s[i], s[j], s[k]) for i, j, k in tri_pairs)
        trep = sum(c * (c - 1) // 2 for c in c_tri.values())
        lag_rates = []
        for lag in range(1, 13):
            tot = same = 0
            for i in range(576 - lag):
                a, b = s[i], s[i + lag]
                if a is not None and b is not None:
                    tot += 1
                    if a == b:
                        same += 1
            lag_rates.append(same / tot if tot else 0.0)
        return h_all, brep_all, h_within, brep_within, trep, lag_rates

    obs_ha, obs_ba, obs_hw, obs_bw, obs_tr, obs_lags = seq_metrics(seq_576)

    # Shuffled nulls: global AND within-era (V<=36 vs V>=37)
    era_idxs = defaultdict(list)
    for i in valid_idxs:
        era_idxs[eras_576[i]].append(i)

    def run_shuf_nulls(within_era=False):
        ha_l, ba_l, hw_l, tr_l = [], [], [], []
        lags_l = [[] for _ in range(12)]
        sw = list(seq_576)
        wvals = list(vals)
        for _ in range(n_null):
            if not within_era:
                rng.shuffle(wvals)
                for idx, val in zip(valid_idxs, wvals):
                    sw[idx] = val
            else:
                for idxs in era_idxs.values():
                    subv = [seq_576[i] for i in idxs]
                    rng.shuffle(subv)
                    for idx, val in zip(idxs, subv):
                        sw[idx] = val
            ha, ba, hw, bw, tr, lr = seq_metrics(sw)
            ha_l.append(ha)
            ba_l.append(ba)
            hw_l.append(hw)
            tr_l.append(tr)
            for k in range(12):
                lags_l[k].append(lr[k])

        def sm(obs, nl):
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {"obs": round(obs, 5), "null_mean": round(mu, 5), "z": round((obs - mu) / sd, 3) if sd > 0 else 0.0}

        return {
            "H_cond_all_adj": sm(obs_ha, ha_l),
            "H_cond_within_vid_adj": sm(obs_hw, hw_l),
            "bigram_repeat_pairs": sm(obs_ba, ba_l),
            "trigram_repeat_pairs": sm(obs_tr, tr_l),
            "lags_1_to_12": {f"lag={k+1}": sm(obs_lags[k], lags_l[k]) for k in range(12)},
        }

    return {
        "label": label,
        "n_valid": n_valid,
        "n_states_used": len(cnt),
        "H1_bits": round(h1, 4),
        "ioc": round(ioc, 5),
        "rank_freq_top10": cnt.most_common(10),
        "pearson_r_vs_english26": round(r_eng, 4),
        "pearson_r_vs_german26": round(r_ger, 4),
        "global_shuffle_null500": run_shuf_nulls(within_era=False),
        "within_era_shuffle_null500": run_shuf_nulls(within_era=True),
    }


def fit_categorical_em(strict, K, rng, restarts=3, iters=25):
    """Fit K-state Categorical Mixture on (Mcol, Mrow, Mclr, Vcol, Vrow, Vclr) and return MAP state list."""
    feats = [
        ("ABCDEF", lambda r: r["morse"][0]),
        ("123456", lambda r: r["morse"][1]),
        ("ROYGBIV", lambda r: r["morse"][2]),
        ("ABCDEF", lambda r: r["visual"][0]),
        ("123456", lambda r: r["visual"][1]),
        ("ROYGBIV", lambda r: r["visual"][2]),
    ]
    n = len(strict)
    X = []
    alens = [len(a) for a, _ in feats]
    for r in strict:
        X.append([a.index(fn(r)) for a, fn in feats])

    best_ll = -1e18
    best_assign = None
    alpha = 0.2

    for _ in range(restarts):
        pi = [1.0 / K] * K
        theta = []
        for k in range(K):
            tk = []
            for m_len in alens:
                raw = [rng.random() + 0.5 for _ in range(m_len)]
                s = sum(raw)
                tk.append([x / s for x in raw])
            theta.append(tk)

        for _it in range(iters):
            log_pi = [math.log(max(p, 1e-12)) for p in pi]
            log_th = [[[math.log(max(p, 1e-12)) for p in dist] for dist in tk] for tk in theta]
            nk = [0.0] * K
            counts = [[[0.0] * m_len for m_len in alens] for _ in range(K)]
            total_ll = 0.0
            assign = [0] * n

            for i, row in enumerate(X):
                lps = []
                for k in range(K):
                    lp = log_pi[k]
                    ltk = log_th[k]
                    for j, val in enumerate(row):
                        lp += ltk[j][val]
                    lps.append(lp)
                mx = max(lps)
                exps = [math.exp(lp - mx) for lp in lps]
                Z = sum(exps)
                total_ll += mx + math.log(Z)
                best_k = max(range(K), key=lambda k: lps[k])
                assign[i] = best_k
                for k in range(K):
                    resp = exps[k] / Z
                    nk[k] += resp
                    ck = counts[k]
                    for j, val in enumerate(row):
                        ck[j][val] += resp

            # M-step
            pi = [(nk[k] + 0.5) / (n + 0.5 * K) for k in range(K)]
            for k in range(K):
                for j, m_len in enumerate(alens):
                    den = nk[k] + alpha * m_len
                    theta[k][j] = [(counts[k][j][v] + alpha) / den for v in range(m_len)]

        if total_ll > best_ll:
            best_ll = total_ll
            best_assign = assign

    return best_assign, best_ll


def main():
    rng = random.Random(SEED)
    recs = load_records()
    strict_mask = [r["strictly_supported_for_constraint_tests"] for r in recs]
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    eras_576 = ["E" if r["video"] <= 36 else "L" for r in recs]
    vids_576 = [r["video"] for r in recs]

    obs_q, obs_cm, nulls = structured_louvain_nulls(strict, rng, n_null=40)

    # Map Louvain community back to 576 timeline (None at non-strict slots)
    comm_576 = [None] * 576
    s_idx = 0
    for i, r in enumerate(recs):
        if strict_mask[i]:
            # Both M and V endpoints share same community inside strict graph or M's comm
            comm_576[i] = obs_cm["M:" + r["morse"]]
            s_idx += 1

    louvain_seq_res = sequence_linguistic_audit(comm_576, eras_576, vids_576, "Louvain_26_comms", rng, n_null=500)

    # Fit K=6 and K=16 EM mixtures and run sequential audit
    em_res = {}
    for K in [6, 16]:
        assign, ll = fit_categorical_em(strict, K, rng, restarts=3, iters=25)
        em_576 = [None] * 576
        j = 0
        for i in range(576):
            if strict_mask[i]:
                em_576[i] = assign[j]
                j += 1
        em_res[f"EM_K{K}"] = {
            "train_ll_nats": round(ll, 2),
            "sequence_audit": sequence_linguistic_audit(em_576, eras_576, vids_576, f"EM_K{K}", rng, n_null=500),
        }

    out = {
        "seed": SEED,
        "n_strict": len(strict),
        "louvain_obs_Q": round(obs_q, 5),
        "louvain_n_comms": len(set(x for x in comm_576 if x is not None)),
        "structured_nulls_40": nulls,
        "louvain_sequence_audit": louvain_seq_res,
        "em_mixtures_sequence_audit": em_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 10 Track 4 Summary ===")
    print(f"Observed Louvain Q={obs_q:.5f} ({out['louvain_n_comms']} comms)")
    for k, nr in nulls.items():
        print(f"  {nr['label']:46s}: mean={nr['null_mean_Q']:.5f} sd={nr['null_sd_Q']:.5f} comms={nr['null_mean_n_comms']} z={nr['z']:+.2f} p={nr['p']:.4f}")
    print("\nLouvain Sequence Audit:")
    print(f"  H1={louvain_seq_res['H1_bits']} bits, IoC={louvain_seq_res['ioc']:.5f}, r_eng={louvain_seq_res['pearson_r_vs_english26']}, r_ger={louvain_seq_res['pearson_r_vs_german26']}")
    for ntype in ["global_shuffle_null500", "within_era_shuffle_null500"]:
        d = louvain_seq_res[ntype]
        print(f"  [{ntype}] H_cond_all={d['H_cond_all_adj']} | H_cond_within={d['H_cond_within_vid_adj']} | birep={d['bigram_repeat_pairs']} | lag1={d['lags_1_to_12']['lag=1']}")
    for ek, er in em_res.items():
        sa = er["sequence_audit"]
        d = sa["within_era_shuffle_null500"]
        print(f"  [{ek} used={sa['n_states_used']}] ll={er['train_ll_nats']} | within_era H_cond_all={d['H_cond_all_adj']} | birep={d['bigram_repeat_pairs']} | lag1={d['lags_1_to_12']['lag=1']}")


if __name__ == "__main__":
    main()

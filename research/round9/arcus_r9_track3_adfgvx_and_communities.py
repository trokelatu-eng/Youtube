#!/usr/bin/env python3
"""
Arcus Grid Round 9 - Track 3: ADFGVX Digraph IoC, Columnar Untransposition & Bipartite Graph Communities
Seed: 20261215

1. Tests raw and columnar-untransposed ADFGVX digraph IoC (exact L! for L=2..6, greedy/shifts
   for L=7..16, vs shuffled-stream nulls) on Mcol, Mrow, Vcol, Vrow and interleaved pairs.
2. Inspects connected components (especially small isolated components) and modularity
   communities (vs 100 bipartite configuration-model nulls) on the 563-edge (M, V) graph.
"""

import itertools
import json
import math
import random
from collections import Counter, defaultdict, deque
from operator import itemgetter
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round9/arcus_r9_track3_results.json")
SEED = 20261215


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def digraph_ioc_int(seq_ints):
    """Digraph IoC over consecutive disjoint pairs (seq[0], seq[1]), (seq[2], seq[3]), ..."""
    m = len(seq_ints) // 2
    if m < 2:
        return 0.0
    cnt = Counter(zip(seq_ints[0:2 * m:2], seq_ints[1:2 * m:2]))
    num = sum(c * (c - 1) for c in cnt.values() if c > 1)
    return num / (m * (m - 1))


def encode_6(seq):
    vocab = sorted(set(seq))
    mp = {c: i for i, c in enumerate(vocab)}
    return [mp[c] for c in seq], vocab


def untranspose_columns(seq_len, width, perm):
    """
    Return index permutation `order` of length seq_len such that
    out[t] = seq[order[t]] undoes columnar transposition of width `width`
    where columns were read out in order `perm` (perm[rank] = orig_col).
    """
    q, rem = divmod(seq_len, width)
    col_chunks = [None] * width
    pos = 0
    for orig_col in perm:
        clen = q + (1 if orig_col < rem else 0)
        col_chunks[orig_col] = list(range(pos, pos + clen))
        pos += clen
    order = []
    max_r = q + (1 if rem > 0 else 0)
    for r in range(max_r):
        for c in range(width):
            if r < len(col_chunks[c]):
                order.append(col_chunks[c][r])
    return order


def precompute_orders(seq_len, max_exact_L=6):
    orders = {}
    m = seq_len // 2
    denom = m * (m - 1)
    for L in range(2, max_exact_L + 1):
        orders[L] = []
        for perm in itertools.permutations(range(L)):
            ord_idx = untranspose_columns(seq_len, L, perm)
            g_even = itemgetter(*ord_idx[0:2 * m:2])
            g_odd = itemgetter(*ord_idx[1:2 * m:2])
            orders[L].append((perm, g_even, g_odd, denom))
    return orders


def score_getters(seq_t, g_even, g_odd, denom):
    cnt = Counter(zip(g_even(seq_t), g_odd(seq_t)))
    return sum(c * (c - 1) for c in cnt.values() if c > 1) / denom


def greedy_best_ioc_for_L(seq_t, L, rng, restarts=8, max_steps=15):
    n = len(seq_t)
    m = n // 2
    denom = m * (m - 1)
    best_ioc = -1.0
    best_perm = list(range(L))

    def score_perm(perm):
        ord_idx = untranspose_columns(n, L, perm)
        cnt = Counter(zip([seq_t[i] for i in ord_idx[0:2 * m:2]], [seq_t[i] for i in ord_idx[1:2 * m:2]]))
        return sum(c * (c - 1) for c in cnt.values() if c > 1) / denom

    starts = [list(range(L))]
    for s in range(1, min(L, 4)):
        starts.append([(i + s) % L for i in range(L)])
    while len(starts) < restarts:
        p = list(range(L))
        rng.shuffle(p)
        starts.append(p)

    for st in starts[:restarts]:
        cur = list(st)
        cur_sc = score_perm(cur)
        improved = True
        steps = 0
        while improved and steps < max_steps:
            improved = False
            steps += 1
            for i in range(L):
                for j in range(i + 1, L):
                    cur[i], cur[j] = cur[j], cur[i]
                    sc = score_perm(cur)
                    if sc > cur_sc + 1e-12:
                        cur_sc = sc
                        improved = True
                    else:
                        cur[i], cur[j] = cur[j], cur[i]
        if cur_sc > best_ioc:
            best_ioc = cur_sc
            best_perm = list(cur)
    return best_ioc, best_perm


def run_adfgvx_tests(recs, rng):
    streams = {
        "Mcol_576": ([r["morse"][0] for r in recs]),
        "Mrow_575strict": ([r["morse"][1] for r in recs if not (r["video"] == 95 and r["position"] == 6)]),
        "Vcol_576": ([r["visual"][0] for r in recs]),
        "Vrow_576": ([r["visual"][1] for r in recs]),
    }
    interleaved = {
        "Mcol_Mrow": [ch for r in recs if not (r["video"] == 95 and r["position"] == 6) for ch in (r["morse"][0], r["morse"][1])],
        "Vcol_Vrow": [ch for r in recs for ch in (r["visual"][0], r["visual"][1])],
        "Mcol_Vcol": [ch for r in recs for ch in (r["morse"][0], r["visual"][0])],
        "Mcol_Vrow": [ch for r in recs for ch in (r["morse"][0], r["visual"][1])],
    }

    exact_cache = {}
    results = {}

    for group_name, s_dict in [("single_channels", streams), ("interleaved_pairs", interleaved)]:
        results[group_name] = {}
        for name, raw_seq in s_dict.items():
            seq, vocab = encode_6(raw_seq)
            seq_t = tuple(seq)
            n = len(seq)
            if n not in exact_cache:
                exact_cache[n] = precompute_orders(n, max_exact_L=6)
            orders_n = exact_cache[n]

            raw_ioc = digraph_ioc_int(seq)
            shifted_ioc = digraph_ioc_int(seq[1:-1] if len(seq) % 2 == 0 else seq[1:])

            # Exact L=2..6
            exact_obs = {}
            for L in range(2, 7):
                best_sc = -1.0
                best_p = None
                for perm, g_e, g_o, denom in orders_n[L]:
                    sc = score_getters(seq_t, g_e, g_o, denom)
                    if sc > best_sc:
                        best_sc = sc
                        best_p = perm
                exact_obs[L] = (best_sc, list(best_p))

            # Nulls for L=2..6
            n_null_exact = 100 if n <= 600 else 50
            null_max_exact = {L: [] for L in range(2, 7)}
            null_raw = []
            seq_w = list(seq)
            for _ in range(n_null_exact):
                rng.shuffle(seq_w)
                st = tuple(seq_w)
                null_raw.append(digraph_ioc_int(seq_w))
                for L in range(2, 7):
                    best_sc = -1.0
                    for _, g_e, g_o, denom in orders_n[L]:
                        sc = score_getters(st, g_e, g_o, denom)
                        if sc > best_sc:
                            best_sc = sc
                    null_max_exact[L].append(best_sc)

            exact_summary = {}
            for L in range(2, 7):
                obs_sc, obs_p = exact_obs[L]
                nl = null_max_exact[L]
                mu = sum(nl) / len(nl)
                sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
                p = (sum(1 for x in nl if x >= obs_sc) + 1) / (len(nl) + 1)
                exact_summary[f"L={L}"] = {
                    "obs_max_ioc": round(obs_sc, 5),
                    "best_perm": obs_p,
                    "null_mean_max_ioc": round(mu, 5),
                    "z": round((obs_sc - mu) / sd, 3) if sd > 0 else 0.0,
                    "p_null": round(p, 4),
                    "n_null": n_null_exact,
                }

            # Greedy L=7..16 vs fast nulls (1 restart, max 2 steps)
            greedy_summary = {}
            n_null_greedy = 15 if n <= 600 else 10
            for L in range(7, 17):
                obs_sc, obs_p = greedy_best_ioc_for_L(seq_t, L, rng, restarts=6, max_steps=15)
                nl = []
                for _ in range(n_null_greedy):
                    rng.shuffle(seq_w)
                    nsc, _ = greedy_best_ioc_for_L(tuple(seq_w), L, rng, restarts=1, max_steps=2)
                    nl.append(nsc)
                mu = sum(nl) / len(nl)
                sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
                p = (sum(1 for x in nl if x >= obs_sc) + 1) / (len(nl) + 1)
                greedy_summary[f"L={L}"] = {
                    "obs_ioc": round(obs_sc, 5),
                    "best_perm": obs_p,
                    "null_mean_ioc": round(mu, 5),
                    "z": round((obs_sc - mu) / sd, 3) if sd > 0 else 0.0,
                    "p_null": round(p, 4),
                    "n_null": n_null_greedy,
                }

            mu_raw = sum(null_raw) / len(null_raw)
            sd_raw = math.sqrt(sum((x - mu_raw) ** 2 for x in null_raw) / len(null_raw))
            results[group_name][name] = {
                "length": n,
                "vocab": vocab,
                "raw_digraph_ioc": round(raw_ioc, 5),
                "raw_null_mean": round(mu_raw, 5),
                "raw_z": round((raw_ioc - mu_raw) / sd_raw, 3) if sd_raw > 0 else 0.0,
                "shifted1_digraph_ioc": round(shifted_ioc, 5),
                "exact_L2_6": exact_summary,
                "greedy_L7_16": greedy_summary,
            }
            print(f"  done ADFGVX {group_name}/{name}", flush=True)
    return results


def louvain_weighted(adj, tot_w, rng, restarts=10):
    """Weighted undirected Louvain Phase-1 + Phase-2 modularity maximization."""
    nodes = list(adj.keys())
    if tot_w == 0 or not nodes:
        return 0.0, {u: 0 for u in nodes}

    def single_run():
        # Cur graph: node_id -> {nbr: weight}
        cur_adj = {u: dict(adj[u]) for u in nodes}
        orig_to_cur = {u: u for u in nodes}
        two_m = 2.0 * tot_w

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
                        if v == u:
                            continue
                        nbr_w[comm[v]] += w
                    # Remove u from cu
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

            # Condense graph
            unique_c = sorted(set(comm.values()))
            remap = {c: idx for idx, c in enumerate(unique_c)}
            for u in list(orig_to_cur.keys()):
                orig_to_cur[u] = remap[comm[orig_to_cur[u]]]

            new_adj = {idx: defaultdict(float) for idx in range(len(unique_c))}
            for u, nbrs in cur_adj.items():
                cu = remap[comm[u]]
                for v, w in nbrs.items():
                    cv = remap[comm[v]]
                    new_adj[cu][cv] += w
            cur_adj = {k: dict(v) for k, v in new_adj.items()}
            if len(cur_adj) <= 1:
                break

        # Compute exact Q on original adj
        q = 0.0
        deg_orig = {u: sum(adj[u].values()) for u in nodes}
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
    best_comm = None
    for _ in range(restarts):
        q, cm = single_run()
        if q > best_q:
            best_q = q
            best_comm = cm
    return best_q, best_comm


def analyze_bipartite_graph(recs, rng):
    strict = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    assert len(strict) == 563

    # Build bipartite multigraph (weighted simple bipartite edges M:xxx -- V:yyy)
    edge_records = defaultdict(list)
    for r in strict:
        m_node = "M:" + r["morse"]
        v_node = "V:" + r["visual"]
        edge_records[(m_node, v_node)].append(r)

    adj = defaultdict(lambda: defaultdict(float))
    m_nodes = sorted({m for m, _ in edge_records})
    v_nodes = sorted({v for _, v in edge_records})
    for (m, v), rlist in edge_records.items():
        w = float(len(rlist))
        adj[m][v] = w
        adj[v][m] = w

    all_nodes = m_nodes + v_nodes
    tot_w = float(len(strict))

    # Connected components
    seen = set()
    comps = []
    for u in all_nodes:
        if u in seen:
            continue
        q = deque([u])
        seen.add(u)
        comp_nodes = []
        while q:
            cur = q.popleft()
            comp_nodes.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comp_m = sorted(x for x in comp_nodes if x.startswith("M:"))
        comp_v = sorted(x for x in comp_nodes if x.startswith("V:"))
        comp_edges = []
        for m in comp_m:
            for v in adj[m]:
                for r in edge_records[(m, v)]:
                    comp_edges.append({
                        "video": r["video"],
                        "pos": r["position"],
                        "morse": r["morse"],
                        "visual": r["visual"],
                    })
        comp_edges.sort(key=lambda e: (e["video"], e["pos"]))
        comps.append({
            "n_nodes": len(comp_nodes),
            "n_m_nodes": len(comp_m),
            "n_v_nodes": len(comp_v),
            "n_tokens": len(comp_edges),
            "m_nodes": comp_m if len(comp_nodes) <= 25 else None,
            "v_nodes": comp_v if len(comp_nodes) <= 25 else None,
            "events": comp_edges if len(comp_nodes) <= 25 else None,
        })
    comps.sort(key=lambda c: (-c["n_nodes"], -c["n_tokens"]))

    # Louvain on full 563-edge graph
    obs_q, obs_comm = louvain_weighted(adj, tot_w, rng, restarts=12)

    # Profile communities
    comm_groups = defaultdict(list)
    for (m, v), rlist in edge_records.items():
        cm = obs_comm[m]
        for r in rlist:
            comm_groups[cm].append(r)

    comm_profiles = []
    for cm, rlist in sorted(comm_groups.items(), key=lambda kv: -len(kv[1])):
        n = len(rlist)
        v1_36 = sum(1 for r in rlist if r["video"] <= 36)
        comm_profiles.append({
            "comm_id": cm,
            "n_tokens": n,
            "v01_36_frac": round(v1_36 / n, 3),
            "top_mcols": dict(Counter(r["morse"][0] for r in rlist).most_common(3)),
            "top_mrows": dict(Counter(r["morse"][1] for r in rlist).most_common(3)),
            "top_vcols": dict(Counter(r["visual"][0] for r in rlist).most_common(3)),
            "top_vrows": dict(Counter(r["visual"][1] for r in rlist).most_common(3)),
            "top_mclrs": dict(Counter(r["morse"][2] for r in rlist).most_common(3)),
            "top_vclrs": dict(Counter(r["visual"][2] for r in rlist).most_common(3)),
        })

    # 100 configuration-model nulls: shuffle right endpoints of the 563 stubs!
    # Keep exact multidegree sequence of M nodes and V nodes (true multigraph config model).
    m_stubs = [r["morse"] for r in strict]
    v_stubs = [r["visual"] for r in strict]
    null_qs = []
    null_n_comps = []
    v_work = list(v_stubs)
    for _ in range(100):
        rng.shuffle(v_work)
        n_adj = defaultdict(lambda: defaultdict(float))
        for ms, vs in zip(m_stubs, v_work):
            mn = "M:" + ms
            vn = "V:" + vs
            n_adj[mn][vn] += 1.0
            n_adj[vn][mn] += 1.0
        # Count components
        n_seen = set()
        nc = 0
        for u in list(n_adj.keys()):
            if u in n_seen:
                continue
            nc += 1
            dq = deque([u])
            n_seen.add(u)
            while dq:
                cur = dq.popleft()
                for nb in n_adj[cur]:
                    if nb not in n_seen:
                        n_seen.add(nb)
                        dq.append(nb)
        null_n_comps.append(nc)
        nq, _ = louvain_weighted(n_adj, tot_w, rng, restarts=4)
        null_qs.append(nq)

    mu_q = sum(null_qs) / len(null_qs)
    sd_q = math.sqrt(sum((x - mu_q) ** 2 for x in null_qs) / len(null_qs))
    mu_c = sum(null_n_comps) / len(null_n_comps)
    sd_c = math.sqrt(sum((x - mu_c) ** 2 for x in null_n_comps) / len(null_n_comps))

    return {
        "n_strict_edges": len(strict),
        "n_unique_m_nodes": len(m_nodes),
        "n_unique_v_nodes": len(v_nodes),
        "n_unique_edge_types": len(edge_records),
        "n_connected_components": len(comps),
        "null100_n_components_mean": round(mu_c, 2),
        "null100_n_components_z": round((len(comps) - mu_c) / sd_c, 3) if sd_c > 0 else 0.0,
        "component_size_summary": [{"n_nodes": c["n_nodes"], "n_m": c["n_m_nodes"], "n_v": c["n_v_nodes"], "n_tokens": c["n_tokens"]} for c in comps],
        "small_components_detail": [c for c in comps if c["n_nodes"] <= 25],
        "louvain_obs_Q": round(obs_q, 5),
        "louvain_n_comms": len(comm_profiles),
        "null100_louvain_Q_mean": round(mu_q, 5),
        "null100_louvain_Q_z": round((obs_q - mu_q) / sd_q, 3) if sd_q > 0 else 0.0,
        "null100_louvain_Q_p": round((sum(1 for x in null_qs if x >= obs_q) + 1) / 101, 4),
        "top_communities": comm_profiles[:15],
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    adfgvx_res = run_adfgvx_tests(recs, rng)
    graph_res = analyze_bipartite_graph(recs, rng)

    out = {
        "seed": SEED,
        "adfgvx": adfgvx_res,
        "bipartite_graph_strict563": graph_res,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Track 3 Summary ===")
    for gname, gdict in adfgvx_res.items():
        print(f"\n[{gname}]")
        for sname, sres in gdict.items():
            best_ex = max(sres["exact_L2_6"].items(), key=lambda kv: kv[1]["obs_max_ioc"])
            best_gr = max(sres["greedy_L7_16"].items(), key=lambda kv: kv[1]["obs_ioc"])
            print(
                f"  {sname:16s} raw_ioc={sres['raw_digraph_ioc']:.5f} (z={sres['raw_z']:+.2f}) | "
                f"best exact {best_ex[0]}={best_ex[1]['obs_max_ioc']:.5f} (p={best_ex[1]['p_null']}) | "
                f"best greedy {best_gr[0]}={best_gr[1]['obs_ioc']:.5f} (p={best_gr[1]['p_null']})"
            )
    print("\nBipartite Graph (strict 563):")
    print(
        f"  Nodes: {graph_res['n_unique_m_nodes']} M + {graph_res['n_unique_v_nodes']} V | "
        f"Components: {graph_res['n_connected_components']} (null mean {graph_res['null100_n_components_mean']}, z={graph_res['null100_n_components_z']})"
    )
    print(
        f"  Louvain Q: {graph_res['louvain_obs_Q']} ({graph_res['louvain_n_comms']} comms) "
        f"vs null100 {graph_res['null100_louvain_Q_mean']} (z={graph_res['null100_louvain_Q_z']}, p={graph_res['null100_louvain_Q_p']})"
    )
    print(f"  Small components count: {len(graph_res['small_components_detail'])}")


if __name__ == "__main__":
    main()

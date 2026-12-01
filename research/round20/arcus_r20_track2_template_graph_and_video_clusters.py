#!/usr/bin/env python3
"""
Round 20 Track 2: Exact (M, V) & (Mxy, Vxy) 96-Video Shared-Template Graph,
Cross-Regime Edge Matrix, and Forensic V78-96 Mcol Breakdown.
Deterministic seed 20261260; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261260
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round20/arcus_r20_track2_results.json"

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
            "mxy": (mx * 6 + my) if r["morse_character_statuses"][1] == "identified" else None,
            "strict_xy": (r["morse_character_statuses"][1] == "identified"),
            "strict_all": bool(r["strictly_supported_for_constraint_tests"]),
            "vis": r["visual"], "mrs": r["morse"],
        })
    return recs


def graph_stats(recs, edge_key, filter_fn, label, rng, n_perm=500):
    by_token = defaultdict(list)
    for r in recs:
        if filter_fn(r):
            by_token[edge_key(r)].append(r["v"])

    n_events = sum(len(vs) for vs in by_token.values())
    n_types = len(by_token)
    rep_types = sum(1 for vs in by_token.values() if len(vs) > 1)
    pair_weights = Counter()
    for tok, vs in by_token.items():
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                a, b = min(vs[i], vs[j]), max(vs[i], vs[j])
                if a != b:
                    pair_weights[(a, b)] += 1
                else:
                    pair_weights[(a, b)] += 0

    tot_unordered_pairs = sum(len(vs) * (len(vs) - 1) // 2 for vs in by_token.values())
    adj = defaultdict(set)
    n_edges = 0
    for (u, w), wt in pair_weights.items():
        if wt > 0 and u < w:
            adj[u].add(w); adj[w].add(u)
            n_edges += 1

    # Connected components & triangles
    seen = set()
    comps = []
    for v in range(1, 97):
        if v not in seen and v in adj:
            q = [v]; seen.add(v); c = []
            while q:
                cur = q.pop()
                c.append(cur)
                for nb in adj[cur]:
                    if nb not in seen:
                        seen.add(nb); q.append(nb)
            comps.append(len(c))
    comps.sort(reverse=True)

    tri = 0
    for u in adj:
        nbs = sorted(x for x in adj[u] if x > u)
        for i in range(len(nbs)):
            a = nbs[i]
            for j in range(i + 1, len(nbs)):
                if nbs[j] in adj[a]:
                    tri += 1

    # 4x4 regime edge matrix (weighted pairs): V01-12, V13-36, V37-77, V78-96
    def reg_of(v):
        if v <= 12: return 0
        if v <= 36: return 1
        if v <= 77: return 2
        return 3

    reg_names = ["V01-12", "V13-36", "V37-77", "V78-96"]
    reg_mat = [[0] * 4 for _ in range(4)]
    within_vid_same = sum(wt for (u, w), wt in pair_weights.items() if u == w)
    for (u, w), wt in pair_weights.items():
        if wt > 0 and u < w:
            ru, rw = reg_of(u), reg_of(w)
            reg_mat[ru][rw] += wt
            if ru != rw:
                reg_mat[rw][ru] += wt

    # Degree-like null: permute video IDs 1..96 across the graph to test regime clustering & triangles?
    # Wait: permuting vertex IDs leaves triangles invariant! To test triangles, permute which tokens sit at which events (500 shuffles of tokens across strict events)!
    ev_vids = [r["v"] for r in recs if filter_fn(r)]
    ev_toks = [edge_key(r) for r in recs if filter_fn(r)]
    null_tri = []
    null_edges = []
    tbuf = list(ev_toks)
    for _ in range(n_perm):
        rng.shuffle(tbuf)
        bt = defaultdict(list)
        for v, tk in zip(ev_vids, tbuf):
            bt[tk].append(v)
        nad = defaultdict(set)
        ne = 0
        for vs in bt.values():
            if len(vs) > 1:
                for i in range(len(vs)):
                    for j in range(i + 1, len(vs)):
                        a, b = vs[i], vs[j]
                        if a != b and b not in nad[a]:
                            nad[a].add(b); nad[b].add(a); ne += 1
        nt = 0
        for u in nad:
            nbs = [x for x in nad[u] if x > u]
            for i in range(len(nbs)):
                a = nbs[i]
                for j in range(i + 1, len(nbs)):
                    if nbs[j] in nad[a]: nt += 1
        null_edges.append(ne); null_tri.append(nt)

    return {
        "label": label, "n_events": n_events, "n_unique_types": n_types, "n_repeated_types": rep_types,
        "tot_unordered_pairs": tot_unordered_pairs, "n_distinct_video_edges": n_edges,
        "within_same_video_pairs": within_vid_same,
        "top_component_sizes": comps[:5],
        "n_triangles": tri, "null_triangles_mean": sum(null_tri) / n_perm,
        "p_triangles": (1 + sum(1 for x in null_tri if x >= tri)) / (n_perm + 1),
        "null_edges_mean": sum(null_edges) / n_perm,
        "regime_names": reg_names,
        "regime_4x4_pair_counts": reg_mat,
    }


def v78_96_forensic(recs):
    early = [r for r in recs if r["v"] <= 77]
    late = [r for r in recs if r["v"] >= 78]
    tab = [[0] * 6 for _ in range(36)]
    for r in early:
        tab[r["vxy"]][r["mx"]] += 1
    modes = [max(range(6), key=lambda k: tab[c][k]) for c in range(36)]

    # Split V78-96 by subwindow & pos 1..5 vs pos 6
    def acc_sub(sub):
        h = sum(1 for r in sub if r["mx"] == modes[r["vxy"]])
        return {"hits": h, "n": len(sub), "acc": h / len(sub) if sub else 0.0}

    per_v = []
    for v in range(78, 97):
        vs = [r for r in late if r["v"] == v]
        per_v.append({"v": v, **acc_sub(vs)})

    # Cell breakdown inside V78-96
    cell_stats = []
    for c in range(36):
        cs = [r for r in late if r["vxy"] == c]
        if cs:
            h = sum(1 for r in cs if r["mx"] == modes[c])
            cell_stats.append({
                "cell": f"{COLS[c // 6]}{c % 6 + 1}",
                "v01_77_mode": COLS[modes[c]],
                "n_late": len(cs), "hits_late": h, "acc_late": h / len(cs),
                "late_mcols": "".join(COLS[r["mx"]] for r in cs),
            })
    cell_stats.sort(key=lambda d: (d["hits_late"] - d["n_late"], -d["n_late"]))
    return {
        "V78-96_all": acc_sub(late),
        "V78-84": acc_sub([r for r in late if r["v"] <= 84]),
        "V85-94": acc_sub([r for r in late if 85 <= r["v"] <= 94]),
        "V95-96": acc_sub([r for r in late if r["v"] >= 95]),
        "V78-96_pos1_5": acc_sub([r for r in late if r["p"] <= 5]),
        "V78-96_pos6": acc_sub([r for r in late if r["p"] == 6]),
        "per_video": per_v,
        "worst_missing_cells": cell_stats[:12],
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    g_exact = graph_stats(recs, lambda r: (r["vis"], r["mrs"]), lambda r: r["strict_all"], "G_exact_MV_563", rng, 500)
    g_coord = graph_stats(recs, lambda r: (r["vxy"], r["mxy"]), lambda r: r["strict_xy"], "G_coord_MxyVxy_575", rng, 500)
    v78 = v78_96_forensic(recs)

    elapsed = time.time() - t0
    out = {"meta": {"seed": SEED, "elapsed_s": elapsed}, "G_exact_MV": g_exact, "G_coord_XY": g_coord, "v78_96_forensic": v78}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 2 done in {elapsed:.2f}s")
    for g in [g_exact, g_coord]:
        print(f"  {g['label']}: n={g['n_events']} uniq={g['n_unique_types']} rep_types={g['n_repeated_types']} "
              f"pairs={g['tot_unordered_pairs']} edges={g['n_distinct_video_edges']} (null={g['null_edges_mean']:.1f}) "
              f"tri={g['n_triangles']} (null={g['null_triangles_mean']:.2f}, p={g['p_triangles']:.3f}) comps={g['top_component_sizes']}")
        print(f"    4x4 {g['regime_names']}: {g['regime_4x4_pair_counts']}")
    print("  V78-96 splits:", {k: v78[k] for k in ["V78-96_all", "V78-84", "V85-94", "V95-96", "V78-96_pos1_5", "V78-96_pos6"]})
    print("  Worst cells in V78-96:", v78["worst_missing_cells"][:8])


if __name__ == "__main__":
    main()

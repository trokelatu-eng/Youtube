#!/usr/bin/env python3
"""
Arcus Grid Round 9 - Track 4: Within-Video Ordering, Vclr XOR==1 Detrending & Mclr Order/Changepoints
Seed: 20261216

Tests:
1. Within-video partial-sorting / Kendall-Tau across all 6 components (Vcol, Vrow, Vclr, Mcol, Mrow, Mclr).
2. Vclr XOR==1 (within-video n=480 vs across-video n=95), including pos-marginal null (detrending
   monotonic R->V position order), directionality (O->Y vs Y->O), and XOR==1 vs non-XOR +1 step contrast.
3. Exact 2000-perm test of Mclr XOR==2 (and XOR==1..7) plus all 5040 permutations of ROYGBIV->1..7.
4. Per-color changepoints and era profiles for Vclr and Mclr.
"""

import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round9/arcus_r9_track4_results.json")
SEED = 20261216
N_PERMS = 2000

COLORS = ["R", "O", "Y", "G", "B", "I", "V"]
CLR_INT = {c: i + 1 for i, c in enumerate(COLORS)}
COL_INT = {c: i for i, c in enumerate(["A", "B", "C", "D", "E", "F"])}
ROW_INT = {str(i + 1): i for i in range(6)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def kendall_within_video(by_vid_vals, rng, n_perms=N_PERMS):
    """Compute within-video Kendall tau-a (concordant - discordant) / total_pairs and pos-shuffle null."""
    def stats(vdict):
        conc = 0
        disc = 0
        ties = 0
        adj_asc = 0
        adj_desc = 0
        adj_tie = 0
        pos_sums = [0.0] * 6
        pos_n = [0] * 6
        for v, arr in vdict.items():
            for p_idx, val in enumerate(arr):
                if val is not None:
                    pos_sums[p_idx] += val
                    pos_n[p_idx] += 1
            for i in range(len(arr)):
                if arr[i] is None:
                    continue
                for j in range(i + 1, len(arr)):
                    if arr[j] is None:
                        continue
                    if arr[j] > arr[i]:
                        conc += 1
                    elif arr[j] < arr[i]:
                        disc += 1
                    else:
                        ties += 1
            for i in range(len(arr) - 1):
                if arr[i] is None or arr[i + 1] is None:
                    continue
                if arr[i + 1] > arr[i]:
                    adj_asc += 1
                elif arr[i + 1] < arr[i]:
                    adj_desc += 1
                else:
                    adj_tie += 1
        tot_pairs = conc + disc + ties
        tau = (conc - disc) / tot_pairs if tot_pairs else 0.0
        pos_means = [round(pos_sums[i] / pos_n[i], 4) if pos_n[i] else None for i in range(6)]
        return tau, conc, disc, ties, adj_asc, adj_desc, adj_tie, pos_means

    obs_tau, conc, disc, ties, a_asc, a_desc, a_tie, pos_means = stats(by_vid_vals)

    null_taus = []
    work = {v: list(arr) for v, arr in by_vid_vals.items()}
    for _ in range(n_perms):
        for v in work:
            rng.shuffle(work[v])
        nt, *_ = stats(work)
        null_taus.append(nt)

    mu = sum(null_taus) / n_perms
    sd = math.sqrt(sum((x - mu) ** 2 for x in null_taus) / n_perms)
    z = (obs_tau - mu) / sd if sd > 0 else 0.0
    p_two = (sum(1 for x in null_taus if abs(x - mu) >= abs(obs_tau - mu)) + 1) / (n_perms + 1)
    return {
        "kendall_tau_a": round(obs_tau, 5),
        "concordant": conc,
        "discordant": disc,
        "ties": ties,
        "adj_asc": a_asc,
        "adj_desc": a_desc,
        "adj_tie": a_tie,
        "pos_means_1_to_6": pos_means,
        "null_z": round(z, 3),
        "null_p_twosided": round(p_two, 4),
    }


def color_transition_diagnostics(by_vid, ch_fn, label, rng, target_xor=1):
    """
    Analyze within-video (n<=480) and across-video (n<=95) transitions for a color channel.
    Tests:
      - global multiset shuffle null (within-video n=2000 perms)
      - within-position cross-video shuffle null (detrends position marginal R->V order, n=2000 perms)
      - within-video position shuffle null (preserves per-video color multiset, destroys intra-video order)
    """
    within_pairs = []
    for v in range(1, 97):
        seq = [ch_fn(r) for r in by_vid[v]]
        for p in range(5):
            a, b = seq[p], seq[p + 1]
            if a != "?" and b != "?":
                within_pairs.append((v, p, a, b))

    across_pairs = []
    for v in range(1, 96):
        a = ch_fn(by_vid[v][5])
        b = ch_fn(by_vid[v + 1][0])
        if a != "?" and b != "?":
            across_pairs.append((v, a, b))

    def xor_count(pairs_ab, code_map, xor_k):
        return sum(1 for a, b in pairs_ab if (code_map[a] ^ code_map[b]) == xor_k)

    obs_within_all_xors = {
        k: xor_count([(a, b) for _, _, a, b in within_pairs], CLR_INT, k)
        for k in range(8)
    }
    obs_across_all_xors = {
        k: xor_count([(a, b) for _, a, b in across_pairs], CLR_INT, k)
        for k in range(8)
    }

    # Detailed +1 steps: (2,3) O->Y, (4,5) G->B, (6,7) I->V have XOR==1; (1,2) R->O, (3,4) Y->G, (5,6) B->I do NOT
    trans_cnt = Counter((a, b) for _, _, a, b in within_pairs)
    plus1_xor1 = sum(trans_cnt[(COLORS[i], COLORS[i + 1])] for i in [1, 3, 5])  # O->Y, G->B, I->V
    minus1_xor1 = sum(trans_cnt[(COLORS[i + 1], COLORS[i])] for i in [1, 3, 5])  # Y->O, B->G, V->I
    plus1_other = sum(trans_cnt[(COLORS[i], COLORS[i + 1])] for i in [0, 2, 4])  # R->O, Y->G, B->I
    minus1_other = sum(trans_cnt[(COLORS[i + 1], COLORS[i])] for i in [0, 2, 4])

    # Build grid [v][p] for exact null simulations
    grid = {v: [ch_fn(r) for r in by_vid[v]] for v in range(1, 97)}

    def count_grid_xor(g, xk):
        cnt = 0
        for v in range(1, 97):
            row = g[v]
            for p in range(5):
                a, b = row[p], row[p + 1]
                if a != "?" and b != "?" and (CLR_INT[a] ^ CLR_INT[b]) == xk:
                    cnt += 1
        return cnt

    # Null 1: Global shuffle across all valid tokens (multiset preserving, destroys pos trend & video multiset)
    valid_coords = [(v, p) for v in range(1, 97) for p in range(6) if grid[v][p] != "?"]
    valid_vals = [grid[v][p] for v, p in valid_coords]
    null_global = []
    g_work = {v: list(grid[v]) for v in range(1, 97)}
    for _ in range(N_PERMS):
        rng.shuffle(valid_vals)
        for (v, p), val in zip(valid_coords, valid_vals):
            g_work[v][p] = val
        null_global.append(count_grid_xor(g_work, target_xor))

    # Null 2: Within-position cross-video shuffle (DETRENDS position R->V order, keeps ? fixed)
    by_pos_coords = defaultdict(list)
    by_pos_vals = defaultdict(list)
    for v in range(1, 97):
        for p in range(6):
            if grid[v][p] != "?":
                by_pos_coords[p].append(v)
                by_pos_vals[p].append(grid[v][p])
    null_within_pos = []
    null_within_pos_plus1_xor1 = []
    null_within_pos_plus1_other = []
    g_work = {v: list(grid[v]) for v in range(1, 97)}
    for _ in range(N_PERMS):
        for p in range(6):
            vs = by_pos_coords[p]
            vals = list(by_pos_vals[p])
            rng.shuffle(vals)
            for v, val in zip(vs, vals):
                g_work[v][p] = val
        cnt_tx = 0
        c_p1x1 = 0
        c_p1o = 0
        for v in range(1, 97):
            row = g_work[v]
            for p in range(5):
                a, b = row[p], row[p + 1]
                if a != "?" and b != "?":
                    ia, ib = CLR_INT[a], CLR_INT[b]
                    if (ia ^ ib) == target_xor:
                        cnt_tx += 1
                    if ib - ia == 1:
                        if (ia ^ ib) == 1:
                            c_p1x1 += 1
                        else:
                            c_p1o += 1
        null_within_pos.append(cnt_tx)
        null_within_pos_plus1_xor1.append(c_p1x1)
        null_within_pos_plus1_other.append(c_p1o)

    # Null 3: Within-video shuffle (keeps video multiset, destroys pos order)
    null_within_vid = []
    g_work = {v: list(grid[v]) for v in range(1, 97)}
    for _ in range(N_PERMS):
        for v in range(1, 97):
            # keep '?' positions if any or shuffle non-? positions
            idxs = [p for p in range(6) if grid[v][p] != "?"]
            vals = [grid[v][p] for p in idxs]
            rng.shuffle(vals)
            for p, val in zip(idxs, vals):
                g_work[v][p] = val
        null_within_vid.append(count_grid_xor(g_work, target_xor))

    # Across-video global null for target_xor
    ac_as = [a for _, a, _ in across_pairs]
    ac_bs = [b for _, _, b in across_pairs]
    null_across = []
    for _ in range(N_PERMS):
        rng.shuffle(ac_bs)
        null_across.append(sum(1 for a, b in zip(ac_as, ac_bs) if (CLR_INT[a] ^ CLR_INT[b]) == target_xor))

    def sum_null(obs, nl):
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        z = (obs - mu) / sd if sd > 0 else 0.0
        p = (sum(1 for x in nl if x >= obs) + 1) / (len(nl) + 1)
        return {"obs": obs, "null_mean": round(mu, 2), "z": round(z, 3), "p": round(p, 4)}

    # All 5040 permutations of COLORS -> 1..7
    pair_mults = Counter((a, b) for _, _, a, b in within_pairs)
    perm_scores_xor1 = []
    perm_scores_xor2 = []
    idx_pairs = [(COLORS.index(a), COLORS.index(b), c) for (a, b), c in pair_mults.items()]
    for perm in itertools.permutations(range(1, 8)):
        c1 = 0
        c2 = 0
        for ia, ib, mult in idx_pairs:
            xv = perm[ia] ^ perm[ib]
            if xv == 1:
                c1 += mult
            elif xv == 2:
                c2 += mult
        perm_scores_xor1.append(c1)
        perm_scores_xor2.append(c2)

    id_xor1 = obs_within_all_xors[1]
    id_xor2 = obs_within_all_xors[2]
    rank_xor1 = sum(1 for x in perm_scores_xor1 if x > id_xor1) + 1
    ties_xor1 = sum(1 for x in perm_scores_xor1 if x == id_xor1)
    rank_xor2 = sum(1 for x in perm_scores_xor2 if x > id_xor2) + 1
    ties_xor2 = sum(1 for x in perm_scores_xor2 if x == id_xor2)

    return {
        "label": label,
        "n_within_pairs": len(within_pairs),
        "n_across_pairs": len(across_pairs),
        "target_xor": target_xor,
        "within_xor_hist": obs_within_all_xors,
        "across_xor_hist": obs_across_all_xors,
        "directed_adjacent_steps": {
            "plus1_xor1 (OY,GB,IV)": plus1_xor1,
            "minus1_xor1 (YO,BG,VI)": minus1_xor1,
            "plus1_other (RO,YG,BI)": plus1_other,
            "minus1_other (OR,GY,IB)": minus1_other,
            "null_pos_shuf_plus1_xor1": sum_null(plus1_xor1, null_within_pos_plus1_xor1),
            "null_pos_shuf_plus1_other": sum_null(plus1_other, null_within_pos_plus1_other),
        },
        "target_xor_tests": {
            "global_multiset_null": sum_null(obs_within_all_xors[target_xor], null_global),
            "within_pos_detrended_null": sum_null(obs_within_all_xors[target_xor], null_within_pos),
            "within_video_shuffle_null": sum_null(obs_within_all_xors[target_xor], null_within_vid),
            "across_video_null": sum_null(obs_across_all_xors[target_xor], null_across),
        },
        "perm5040_optimality": {
            "id_xor1": id_xor1,
            "max_xor1": max(perm_scores_xor1),
            "rank_gt_xor1": rank_xor1,
            "ties_eq_xor1": ties_xor1,
            "id_xor2": id_xor2,
            "max_xor2": max(perm_scores_xor2),
            "rank_gt_xor2": rank_xor2,
            "ties_eq_xor2": ties_xor2,
        },
    }


def color_changepoints(by_vid, ch_fn, label, rng):
    """Test overall and per-color binary splits across videos t=1..95 plus era counts."""
    eras = [(1, 24), (25, 36), (37, 48), (49, 72), (73, 96)]
    era_counts = {}
    for lo, hi in eras:
        cnt = Counter(
            ch_fn(r)
            for v in range(lo, hi + 1)
            for r in by_vid[v]
            if ch_fn(r) != "?"
        )
        era_counts[f"V{lo:02d}_{hi:02d}"] = {c: cnt[c] for c in COLORS}

    # Multinomial 2*dLL across cutoffs t in 12..84
    def multinom_2dll(t):
        early = [ch_fn(r) for v in range(1, t + 1) for r in by_vid[v] if ch_fn(r) != "?"]
        late = [ch_fn(r) for v in range(t + 1, 97) for r in by_vid[v] if ch_fn(r) != "?"]
        both = early + late

        def ll(seq):
            c = Counter(seq)
            n = len(seq)
            return sum(k * math.log(k / n) for k in c.values() if k > 0)

        return 2.0 * (ll(early) + ll(late) - ll(both))

    scan = [(t, multinom_2dll(t)) for t in range(12, 85)]
    best_t, best_2dll = max(scan, key=lambda x: x[1])
    v36_2dll = multinom_2dll(36)

    # Permutation null for max_t over 12..84 shuffling video indices (1000 perms)
    vid_seqs = [[ch_fn(r) for r in by_vid[v] if ch_fn(r) != "?"] for v in range(1, 97)]
    null_max = []
    null_36 = []
    idxs = list(range(96))
    for _ in range(1000):
        rng.shuffle(idxs)
        perm_vids = [vid_seqs[i] for i in idxs]
        # compute prefix counts for fast scan
        pref = Counter()
        tot = Counter()
        for seq in perm_vids:
            tot.update(seq)
        tot_n = sum(tot.values())
        tot_ll = sum(k * math.log(k / tot_n) for k in tot.values() if k > 0)
        mx = 0.0
        for idx_v in range(84):
            pref.update(perm_vids[idx_v])
            t_cur = idx_v + 1
            if t_cur >= 12:
                en = sum(pref.values())
                ln = tot_n - en
                ell = sum(k * math.log(k / en) for k in pref.values() if k > 0)
                lll = sum((tot[c] - pref[c]) * math.log((tot[c] - pref[c]) / ln) for c in tot if tot[c] - pref[c] > 0)
                val = 2.0 * (ell + lll - tot_ll)
                if val > mx:
                    mx = val
                if t_cur == 36:
                    null_36.append(val)
        null_max.append(mx)

    # Per-color best split t and 2-sample z-test
    per_color_best = {}
    for c in COLORS:
        vid_c = [sum(1 for r in by_vid[v] if ch_fn(r) == c) for v in range(1, 97)]
        vid_n = [sum(1 for r in by_vid[v] if ch_fn(r) != "?") for v in range(1, 97)]
        tot_c = sum(vid_c)
        tot_n = sum(vid_n)
        best_z = 0.0
        best_tc = None
        best_rates = None
        for t in range(12, 85):
            c1 = sum(vid_c[:t])
            n1 = sum(vid_n[:t])
            c2 = tot_c - c1
            n2 = tot_n - n1
            p_pool = tot_c / tot_n
            se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
            z = (c1 / n1 - c2 / n2) / se if se > 0 else 0.0
            if abs(z) > abs(best_z):
                best_z = z
                best_tc = t
                best_rates = (round(c1 / n1, 4), round(c2 / n2, 4))
        per_color_best[c] = {
            "total": tot_c,
            "best_split_after_video": best_tc,
            "z": round(best_z, 3),
            "early_vs_late_rate": best_rates,
        }

    return {
        "label": label,
        "era_counts": era_counts,
        "v36_2dLL": round(v36_2dll, 3),
        "v36_vidperm_p": round((sum(1 for x in null_36 if x >= v36_2dll) + 1) / 1001, 4),
        "best_split_after_video": best_t,
        "best_2dLL": round(best_2dll, 3),
        "max_scan_vidperm_p": round((sum(1 for x in null_max if x >= best_2dll) + 1) / 1001, 4),
        "per_color_best_split": per_color_best,
    }


def main():
    rng = random.Random(SEED)
    recs = load_records()
    by_vid = defaultdict(list)
    for r in recs:
        by_vid[r["video"]].append(r)
    for v in by_vid:
        by_vid[v].sort(key=lambda r: r["position"])

    # 1. Within-video Kendall Tau across all 6 components
    comp_extractors = {
        "Vcol_AF": lambda r: COL_INT[r["visual"][0]],
        "Vrow_16": lambda r: ROW_INT[r["visual"][1]],
        "Vclr_ROYGBIV": lambda r: CLR_INT[r["visual"][2]],
        "Mcol_AF": lambda r: COL_INT[r["morse"][0]],
        "Mrow_16_strict": lambda r: None if (r["video"] == 95 and r["position"] == 6) else ROW_INT[r["morse"][1]],
        "Mclr_ROYGBIV_id570": lambda r: None if r["morse"][2] == "?" else CLR_INT[r["morse"][2]],
    }
    kendall_res = {}
    for cname, fn in comp_extractors.items():
        vdict = {v: [fn(r) for r in by_vid[v]] for v in range(1, 97)}
        kendall_res[cname] = kendall_within_video(vdict, rng, n_perms=N_PERMS)

    # 2. Vclr XOR==1 & Mclr XOR==2 diagnostics
    vclr_diag = color_transition_diagnostics(by_vid, lambda r: r["visual"][2], "Vclr", rng, target_xor=1)
    mclr_diag = color_transition_diagnostics(by_vid, lambda r: r["morse"][2], "Mclr", rng, target_xor=2)

    # 3. Color changepoints
    cp_vclr = color_changepoints(by_vid, lambda r: r["visual"][2], "Vclr", rng)
    cp_mclr = color_changepoints(by_vid, lambda r: r["morse"][2], "Mclr", rng)

    out = {
        "seed": SEED,
        "within_video_kendall_tau": kendall_res,
        "vclr_transitions": vclr_diag,
        "mclr_transitions": mclr_diag,
        "color_changepoints": {"Vclr": cp_vclr, "Mclr": cp_mclr},
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Track 4 Summary ===")
    print("Within-video Kendall tau-a (perm=2000):")
    for cname, kr in kendall_res.items():
        print(
            f"  {cname:20s} tau={kr['kendall_tau_a']:+.5f} z={kr['null_z']:+.3f} p={kr['null_p_twosided']:.4f} "
            f"adj=({kr['adj_asc']}+,{kr['adj_desc']}-,{kr['adj_tie']}=) means={kr['pos_means_1_to_6']}"
        )
    print("\nVclr XOR==1:")
    print("  Tests:", vclr_diag["target_xor_tests"])
    print("  Directed:", vclr_diag["directed_adjacent_steps"])
    print("  5040 opt:", vclr_diag["perm5040_optimality"])
    print("\nMclr XOR==2:")
    print("  Tests:", mclr_diag["target_xor_tests"])
    print("  5040 opt:", mclr_diag["perm5040_optimality"])
    print("\nColor changepoints:")
    for k, cp in [("Vclr", cp_vclr), ("Mclr", cp_mclr)]:
        print(f"  {k}: v36_2dLL={cp['v36_2dLL']} (p={cp['v36_vidperm_p']}) | best_after_V{cp['best_split_after_video']}={cp['best_2dLL']} (max_p={cp['max_scan_vidperm_p']})")


if __name__ == "__main__":
    main()

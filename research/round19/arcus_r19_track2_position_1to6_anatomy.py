#!/usr/bin/env python3
"""
Round 19 Track 2: Position-by-Position (pos 1..6) Heterogeneity Anatomy
(Vxy -> Mcol per Position, Marginal Position Shifts, and Transition-Slot 1->2..5->6 Rates).
Deterministic seed 20261256; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261256
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round19/arcus_r19_track2_results.json"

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
        mclr_s = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        mclr_a = CLR_IDX[mc_char] if (r["all_characters_identified"] and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "vclr": vclr,
            "mx": mx, "my": my if strict_xy else None,
            "mclr_s": mclr_s, "mclr_a": mclr_a, "strict_xy": strict_xy,
        }
    return by_v


def pos_2dll(table):
    R = len(table)
    K = len(table[0])
    row_tots = [sum(row) for row in table]
    col_tots = [sum(table[r][c] for r in range(R)) for c in range(K)]
    N = sum(row_tots)
    if N == 0:
        return 0.0
    stat = 0.0
    for r in range(R):
        nr = row_tots[r]
        if nr == 0: continue
        for c in range(K):
            cnt = table[r][c]
            if cnt > 0:
                stat += cnt * math.log((cnt / nr) / (col_tots[c] / N))
    return 2.0 * stat


def pos_mcol_acc(by_v, rng, n_perm=1000):
    """Per-position Vxy -> Mcol LOVO accuracy across all regimes & permutation heterogeneity test."""
    # Precompute global LOVO hits for each event (v, p) using all 96 videos
    tot_tab = [[0] * 6 for _ in range(36)]
    for v in range(1, 97):
        for r in by_v[v]:
            tot_tab[r["vxy"]][r["mx"]] += 1

    hits_mat = [[0] * 6 for _ in range(97)]
    for v in range(1, 97):
        vr = by_v[v]
        vsub = Counter((r["vxy"], r["mx"]) for r in vr)
        for p_idx in range(6):
            r = vr[p_idx]
            mode = max(range(6), key=lambda k: tot_tab[r["vxy"]][k] - vsub[(r["vxy"], k)])
            hits_mat[v][p_idx] = 1 if r["mx"] == mode else 0

    def eval_range(v_lo, v_hi):
        vids = list(range(v_lo, v_hi + 1))
        nv = len(vids)
        pos_hits = [sum(hits_mat[v][p] for v in vids) for p in range(6)]
        obs_tab = [[h, nv - h] for h in pos_hits]
        obs_stat = pos_2dll(obs_tab)
        pos6_vs_15 = (pos_hits[5] / nv) - (sum(pos_hits[:5]) / (5 * nv))

        null_stats = []
        null_p6 = []
        for _ in range(n_perm):
            sh = [0] * 6
            for v in vids:
                row = list(hits_mat[v])
                rng.shuffle(row)
                for p in range(6):
                    sh[p] += row[p]
            null_stats.append(pos_2dll([[h, nv - h] for h in sh]))
            null_p6.append((sh[5] / nv) - (sum(sh[:5]) / (5 * nv)))
        mu_s = sum(null_stats) / n_perm
        sd_s = math.sqrt(sum((x - mu_s) ** 2 for x in null_stats) / n_perm)
        mu_6 = sum(null_p6) / n_perm
        sd_6 = math.sqrt(sum((x - mu_6) ** 2 for x in null_p6) / n_perm)
        return {
            "v_range": [v_lo, v_hi], "nv": nv,
            "pos_hits": pos_hits, "pos_acc": [h / nv for h in pos_hits],
            "hetero_2dll": obs_stat, "z_hetero": (obs_stat - mu_s) / sd_s if sd_s > 1e-12 else 0.0,
            "p_hetero": (1 + sum(1 for x in null_stats if x >= obs_stat)) / (n_perm + 1),
            "pos6_minus_pos15": pos6_vs_15,
            "z_pos6_drop": (pos6_vs_15 - mu_6) / sd_6 if sd_6 > 1e-12 else 0.0,
            "p_pos6_low": (1 + sum(1 for x in null_p6 if x <= pos6_vs_15)) / (n_perm + 1),
        }

    return {
        "V01-96": eval_range(1, 96),
        "V01-77": eval_range(1, 77),
        "V01-36": eval_range(1, 36),
        "V37-77": eval_range(37, 77),
        "V78-96": eval_range(78, 96),
    }


def pos_marginal_shifts(by_v, rng, n_perm=1000):
    comps = [("Vcol", "vx", 6), ("Vrow", "vy", 6), ("Vclr", "vclr", 7),
             ("Mcol", "mx", 6), ("Mrow", "my", 6), ("Mclr_strict564", "mclr_s", 7), ("Mclr_allid570", "mclr_a", 7)]
    out = {}
    for nm, key, K in comps:
        vids = [v for v in range(1, 97)]
        def build_tab(v_seqs):
            tab = [[0] * K for _ in range(6)]
            for s in v_seqs:
                for p in range(6):
                    if s[p] is not None:
                        tab[p][s[p]] += 1
            return tab
        seqs = [[by_v[v][p][key] for p in range(6)] for v in vids]
        obs_tab = build_tab(seqs)
        obs_s = pos_2dll(obs_tab)
        # Check pos 1..5 homogeneity too
        obs_s15 = pos_2dll(obs_tab[:5])
        nulls = []
        nulls_15 = []
        for _ in range(n_perm):
            sh_s = []
            for s in seqs:
                cp = list(s); rng.shuffle(cp)
                sh_s.append(cp)
            t = build_tab(sh_s)
            nulls.append(pos_2dll(t))
            nulls_15.append(pos_2dll(t[:5]))
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        mu15 = sum(nulls_15) / n_perm
        sd15 = math.sqrt(sum((x - mu15) ** 2 for x in nulls_15) / n_perm)
        out[nm] = {
            "pos1_6_2dll": obs_s, "z": (obs_s - mu) / sd if sd > 1e-12 else 0.0,
            "p": (1 + sum(1 for x in nulls if x >= obs_s)) / (n_perm + 1),
            "pos1_5_2dll": obs_s15, "z_15": (obs_s15 - mu15) / sd15 if sd15 > 1e-12 else 0.0,
            "p_15": (1 + sum(1 for x in nulls_15 if x >= obs_s15)) / (n_perm + 1),
        }
    return out


def transition_slot_audit(by_v, rng, n_perm=1000):
    """Analyze the 5 within-video transition slots (1->2, 2->3, 3->4, 4->5, 5->6)."""
    def calc_slots(vmap):
        xor1 = [0] * 5
        vc_same = [0] * 5
        mc_same = [0] * 5
        mc_tot = [0] * 5
        manh = [0.0] * 5
        for v in range(1, 97):
            vr = vmap[v]
            for k in range(5):
                a, b = vr[k], vr[k + 1]
                if OYGBIV_MAP[a["vclr"]] == b["vclr"]:
                    xor1[k] += 1
                if a["vclr"] == b["vclr"]:
                    vc_same[k] += 1
                if a["mclr_s"] is not None and b["mclr_s"] is not None:
                    mc_tot[k] += 1
                    if a["mclr_s"] == b["mclr_s"]:
                        mc_same[k] += 1
                manh[k] += abs(b["vx"] - a["vx"]) + abs(b["vy"] - a["vy"])
        return (
            xor1, vc_same, [mc_same[k] / mc_tot[k] for k in range(5)],
            [m / 96.0 for m in manh], mc_same, mc_tot
        )

    obs_x1, obs_vcs, obs_mcr, obs_manh, obs_mcs, obs_mct = calc_slots(by_v)
    odd_vs_even_obs = ((obs_x1[0] + obs_x1[2] + obs_x1[4]) / 288.0) - ((obs_x1[1] + obs_x1[3]) / 192.0)

    null_oe = []
    null_chi_x1 = []
    vbuf = {}
    for _ in range(n_perm):
        for v in range(1, 97):
            arr = list(by_v[v]); rng.shuffle(arr)
            vbuf[v] = arr
        x1, _, _, _, _, _ = calc_slots(vbuf)
        oe = ((x1[0] + x1[2] + x1[4]) / 288.0) - ((x1[1] + x1[3]) / 192.0)
        null_oe.append(oe)
        null_chi_x1.append(pos_2dll([[c, 96 - c] for c in x1][:5]))

    obs_chi_x1 = pos_2dll([[c, 96 - c] for c in obs_x1][:5])
    mu_oe = sum(null_oe) / n_perm
    sd_oe = math.sqrt(sum((x - mu_oe) ** 2 for x in null_oe) / n_perm)
    return {
        "vclr_xor1_counts_by_slot": obs_x1,
        "vclr_xor1_rates_by_slot": [c / 96.0 for c in obs_x1],
        "vclr_xor1_odd_minus_even": odd_vs_even_obs,
        "z_odd_vs_even": (odd_vs_even_obs - mu_oe) / sd_oe if sd_oe > 1e-12 else 0.0,
        "p_two_odd_vs_even": (1 + sum(1 for x in null_oe if abs(x) >= abs(odd_vs_even_obs))) / (n_perm + 1),
        "p_slot5_hetero_xor1": (1 + sum(1 for x in null_chi_x1 if x >= obs_chi_x1)) / (n_perm + 1),
        "vclr_same_by_slot": obs_vcs,
        "mclr_same_rates_by_slot": obs_mcr,
        "vxy_manh_by_slot": obs_manh,
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v = load_by_v()

    mcol_pos = pos_mcol_acc(by_v, rng, 1000)
    marg_pos = pos_marginal_shifts(by_v, rng, 1000)
    slots = transition_slot_audit(by_v, rng, 1000)

    elapsed = time.time() - t0
    out = {"meta": {"seed": SEED, "elapsed_s": elapsed}, "pos_mcol_acc": mcol_pos, "pos_marginals": marg_pos, "transition_slots": slots}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 2 done in {elapsed:.2f}s")
    for k, d in mcol_pos.items():
        accs = " ".join(f"{x:.3f}" for x in d["pos_acc"])
        print(f"  Mcol acc {k:7s}: [{accs}] | hetero z={d['z_hetero']:+.2f}(p={d['p_hetero']:.3f}) | p6-p15={d['pos6_minus_pos15']:+.3f}(z={d['z_pos6_drop']:+.2f}, p_low={d['p_pos6_low']:.3f})")
    print("  Marginals across pos 1..6:")
    for nm, v in marg_pos.items():
        print(f"    {nm:16s}: pos1-6 z={v['z']:+.2f}(p={v['p']:.3f}) | pos1-5 z={v['z_15']:+.2f}(p={v['p_15']:.3f})")
    print("  Transition slots (1->2..5->6):")
    print(f"    Vclr XOR1 counts={slots['vclr_xor1_counts_by_slot']} rates={[round(x,3) for x in slots['vclr_xor1_rates_by_slot']]} | odd-even={slots['vclr_xor1_odd_minus_even']:+.3f}(z={slots['z_odd_vs_even']:+.2f}, p={slots['p_two_odd_vs_even']:.3f})")
    print(f"    Mclr same rates ={[round(x,3) for x in slots['mclr_same_rates_by_slot']]}")


if __name__ == "__main__":
    main()

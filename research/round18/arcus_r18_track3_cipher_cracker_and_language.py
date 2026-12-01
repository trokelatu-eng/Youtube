#!/usr/bin/env python3
"""
Round 18 Track 3: Unigram Rank-Frequency Distance & Null-Calibrated Natural-Language
(English & German) Bigram Cryptogram Solver on Vxy, Mxy, and Paired Base-6 Streams.
Deterministic seed 20261253; strictly read-only on validation data.
"""
import json
import math
import random
import time
from collections import Counter

SEED = 20261253
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round18/arcus_r18_track3_results.json"

COLS = "ABCDEF"
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Standard English & German letter relative frequencies (A..Z)
EN_FREQ = [
    0.08167, 0.01492, 0.02782, 0.04253, 0.12702, 0.02228, 0.02015,
    0.06094, 0.06966, 0.00153, 0.00772, 0.04025, 0.02406, 0.06749,
    0.07507, 0.01929, 0.00095, 0.05987, 0.06327, 0.09056, 0.02758,
    0.00978, 0.02360, 0.00150, 0.01974, 0.00074
]
DE_FREQ = [
    0.06516, 0.01886, 0.02732, 0.05076, 0.16396, 0.01656, 0.03009,
    0.04577, 0.06550, 0.00268, 0.01417, 0.03437, 0.02534, 0.09776,
    0.02594, 0.00670, 0.00018, 0.07003, 0.07270, 0.06154, 0.04166,
    0.00846, 0.01921, 0.00034, 0.00039, 0.01134
]

EN_TOP_BIGRAMS = [
    "TH", "HE", "IN", "ER", "AN", "RE", "ON", "AT", "EN", "ND", "TI", "ES", "OR", "TE",
    "OF", "ED", "IS", "IT", "AL", "AR", "ST", "TO", "NT", "NG", "SE", "HA", "AS", "OU",
    "IO", "LE", "VE", "CO", "ME", "DE", "HI", "RI", "RO", "IC", "NE", "EA", "RA", "CE",
    "LI", "CH", "LL", "BE", "MA", "SI", "OM", "UR"
]
DE_TOP_BIGRAMS = [
    "EN", "ER", "CH", "DE", "EI", "TE", "IN", "ND", "IE", "GE", "ST", "NE", "BE", "ES",
    "UN", "RE", "AN", "HE", "AU", "NG", "SE", "IT", "DI", "IC", "SC", "LE", "DA", "NS",
    "IS", "RA", "AR", "EU", "AL", "SS", "LI", "RI", "SI", "AT", "ME", "EL", "EC", "HT",
    "EM", "NI", "NA", "WE", "AS", "RO", "TA", "ZU"
]


def build_bigram_logmat(unig, top_bg):
    mat = [[unig[a] * unig[b] for b in range(26)] for a in range(26)]
    for rank, bg in enumerate(top_bg):
        a, b = ALPHA.index(bg[0]), ALPHA.index(bg[1])
        boost = 6.0 * (1.0 - rank / 80.0)
        mat[a][b] *= boost
    tot = sum(mat[a][b] for a in range(26) for b in range(26))
    return [[math.log(mat[a][b] / tot) for b in range(26)] for a in range(26)]


EN_MAT = build_bigram_logmat(EN_FREQ, EN_TOP_BIGRAMS)
DE_MAT = build_bigram_logmat(DE_FREQ, DE_TOP_BIGRAMS)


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
            "mx": mx, "my": my if r["morse_character_statuses"][1] == "identified" else None,
            "mxy": (mx * 6 + my) if r["morse_character_statuses"][1] == "identified" else None,
            "strict_xy": (r["morse_character_statuses"][1] == "identified"),
        })
    return recs


def rank_freq_comparison(seq, label, rng, n_sim=1000):
    n = len(seq)
    cnt = Counter(seq)
    probs_obs = sorted([c / n for c in cnt.values()], reverse=True)
    probs_36 = probs_obs + [0.0] * (36 - len(probs_obs))
    en_sorted = sorted(EN_FREQ, reverse=True) + [0.0] * 10
    de_sorted = sorted(DE_FREQ, reverse=True) + [0.0] * 10
    unif_36 = [1.0 / 36.0] * 36

    def l1(p, q):
        return sum(abs(a - b) for a, b in zip(p, q))

    obs_en = l1(probs_36, en_sorted)
    obs_de = l1(probs_36, de_sorted)
    obs_unif = l1(probs_36, unif_36)

    # Simulate sorted order stats under 36-uniform and English-26
    sim_unif_en = []
    sim_en_en = []
    cum_en = []
    s = 0.0
    for x in EN_FREQ:
        s += x; cum_en.append(s)
    for _ in range(n_sim):
        u_c = [0] * 36
        for _j in range(n):
            u_c[rng.randrange(36)] += 1
        pu = sorted([c / n for c in u_c], reverse=True)
        sim_unif_en.append(l1(pu, en_sorted))
        e_c = [0] * 26
        for _j in range(n):
            r = rng.random()
            idx = 0
            while idx < 25 and r > cum_en[idx]:
                idx += 1
            e_c[idx] += 1
        pe = sorted([c / n for c in e_c], reverse=True) + [0.0] * 10
        sim_en_en.append(l1(pe, en_sorted))

    return {
        "label": label, "n": n, "n_unique": len(cnt),
        "L1_vs_uniform36": obs_unif,
        "L1_vs_English26": obs_en,
        "L1_vs_German26": obs_de,
        "expected_L1_English_from_true_English": sum(sim_en_en) / n_sim,
        "expected_L1_English_from_Uniform36": sum(sim_unif_en) / n_sim,
        "top10_freqs": [round(x, 4) for x in probs_obs[:10]],
    }


def solve_stream(seq, K_sym, lang_mat, rng, n_restarts=5, n_steps=1200):
    """Hill-climb / SA mapping from K_sym symbols -> 26 letters using precomputed K_sym x K_sym bigram counts."""
    B = [[0] * K_sym for _ in range(K_sym)]
    for i in range(len(seq) - 1):
        B[seq[i]][seq[i + 1]] += 1
    n_bg = max(len(seq) - 1, 1)

    # Active edges per symbol for fast O(K_sym) delta eval
    out_edges = [[] for _ in range(K_sym)]
    in_edges = [[] for _ in range(K_sym)]
    for a in range(K_sym):
        for b in range(K_sym):
            if B[a][b] > 0:
                out_edges[a].append((b, B[a][b]))
                in_edges[b].append((a, B[a][b]))

    best_score = -1e18
    best_map = None

    for _r in range(n_restarts):
        if K_sym == 26:
            mp = list(range(26))
            rng.shuffle(mp)
        else:
            # 36 -> 26 homophonic: assign 0..25 to first 26 symbols + random 0..25 to remaining, then shuffle
            mp = list(range(26)) + [rng.randrange(26) for _ in range(K_sym - 26)]
            rng.shuffle(mp)

        # Compute full score
        cur = sum(cnt * lang_mat[mp[a]][mp[b]] for a in range(K_sym) for b, cnt in out_edges[a])
        for step in range(n_steps):
            temp = 0.8 * (1.0 - step / n_steps) + 0.02
            if K_sym == 26:
                i = rng.randrange(26)
                j = rng.randrange(25)
                if j >= i:
                    j += 1
                old_i, old_j = mp[i], mp[j]
                new_i, new_j = old_j, old_i
                # Delta for swapping i <-> j
                delta = 0.0
                for b, cnt in out_edges[i]:
                    if b == i:
                        delta += cnt * (lang_mat[new_i][new_i] - lang_mat[old_i][old_i])
                    elif b == j:
                        delta += cnt * (lang_mat[new_i][new_j] - lang_mat[old_i][old_j])
                    else:
                        delta += cnt * (lang_mat[new_i][mp[b]] - lang_mat[old_i][mp[b]])
                for a, cnt in in_edges[i]:
                    if a != i and a != j:
                        delta += cnt * (lang_mat[mp[a]][new_i] - lang_mat[mp[a]][old_i])
                for b, cnt in out_edges[j]:
                    if b == j:
                        delta += cnt * (lang_mat[new_j][new_j] - lang_mat[old_j][old_j])
                    elif b == i:
                        delta += cnt * (lang_mat[new_j][new_i] - lang_mat[old_j][old_i])
                    else:
                        delta += cnt * (lang_mat[new_j][mp[b]] - lang_mat[old_j][mp[b]])
                for a, cnt in in_edges[j]:
                    if a != i and a != j:
                        delta += cnt * (lang_mat[mp[a]][new_j] - lang_mat[mp[a]][old_j])
                if delta >= 0 or rng.random() < math.exp(delta / temp):
                    mp[i] = new_i
                    mp[j] = new_j
                    cur += delta
            else:
                # 50% swap two symbols, 50% reassign one symbol to another letter
                if rng.random() < 0.5:
                    i = rng.randrange(K_sym)
                    j = rng.randrange(K_sym - 1)
                    if j >= i: j += 1
                    old_i, old_j = mp[i], mp[j]
                    if old_i == old_j: continue
                    delta = 0.0
                    for b, cnt in out_edges[i]:
                        mb = old_j if b == j else (old_i if b == i else mp[b])
                        delta += cnt * (lang_mat[old_j][mb] - lang_mat[old_i][mp[b]])
                    for a, cnt in in_edges[i]:
                        if a != i and a != j:
                            delta += cnt * (lang_mat[mp[a]][old_j] - lang_mat[mp[a]][old_i])
                    for b, cnt in out_edges[j]:
                        mb = old_i if b == i else (old_j if b == j else mp[b])
                        delta += cnt * (lang_mat[old_i][mb] - lang_mat[old_j][mp[b]])
                    for a, cnt in in_edges[j]:
                        if a != i and a != j:
                            delta += cnt * (lang_mat[mp[a]][old_i] - lang_mat[mp[a]][old_j])
                    if delta >= 0 or rng.random() < math.exp(delta / temp):
                        mp[i] = old_j; mp[j] = old_i; cur += delta
                else:
                    i = rng.randrange(K_sym)
                    old_l = mp[i]
                    new_l = rng.randrange(25)
                    if new_l >= old_l: new_l += 1
                    delta = 0.0
                    for b, cnt in out_edges[i]:
                        mb = new_l if b == i else mp[b]
                        delta += cnt * (lang_mat[new_l][mb] - lang_mat[old_l][mp[b]])
                    for a, cnt in in_edges[i]:
                        if a != i:
                            delta += cnt * (lang_mat[mp[a]][new_l] - lang_mat[mp[a]][old_l])
                    if delta >= 0 or rng.random() < math.exp(delta / temp):
                        mp[i] = new_l; cur += delta

        if cur > best_score:
            best_score = cur
            best_map = list(mp)

    # Recompute exact normalized mean log-prob per bigram cleanly
    exact = sum(lang_mat[best_map[seq[i]]][best_map[seq[i + 1]]] for i in range(n_bg)) / n_bg
    sample_txt = "".join(ALPHA[best_map[x]] for x in seq[:60])
    return exact, sample_txt


def calibrated_crack(seq_raw, collapse_to_26, label, lang_name, lang_mat, rng, n_null=25):
    # Remap unique symbols dense 0..K-1 ordered by decreasing frequency
    cnt = Counter(seq_raw)
    ordered = [sym for sym, _ in cnt.most_common()]
    sym_to_id = {s: idx for idx, s in enumerate(ordered)}
    if collapse_to_26 and len(ordered) > 26:
        seq = [min(sym_to_id[s], 25) for s in seq_raw]
        K_sym = 26
    else:
        seq = [sym_to_id[s] for s in seq_raw]
        K_sym = len(ordered)

    obs_score, sample_txt = solve_stream(seq, K_sym, lang_mat, rng, n_restarts=5, n_steps=1000)

    null_scores = []
    shuf = list(seq)
    for _ in range(n_null):
        rng.shuffle(shuf)
        sc, _ = solve_stream(shuf, K_sym, lang_mat, rng, n_restarts=5, n_steps=1000)
        null_scores.append(sc)

    mu = sum(null_scores) / n_null
    sd = math.sqrt(sum((x - mu) ** 2 for x in null_scores) / n_null)
    return {
        "label": label, "lang": lang_name, "mode": ("collapse26" if collapse_to_26 else f"homophonic_{K_sym}to26"),
        "n_tokens": len(seq), "n_syms": K_sym,
        "obs_mean_logp": obs_score,
        "null_mean_logp": mu, "null_std": sd,
        "z": (obs_score - mu) / sd if sd > 1e-12 else 0.0,
        "p_high": (1 + sum(1 for x in null_scores if x >= obs_score)) / (n_null + 1),
        "sample_60": sample_txt,
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()

    vxy_all = [r["vxy"] for r in recs]
    vxy_early = [r["vxy"] for r in recs if r["v"] <= 36]
    mxy_all = [r["mxy"] for r in recs if r["strict_xy"]]
    mxy_late = [r["mxy"] for r in recs if r["v"] >= 37 and r["strict_xy"]]
    mcol_pairs = [recs[i]["mx"] * 6 + recs[i + 1]["mx"] for i in range(0, len(recs), 2)]
    vcol_pairs = [recs[i]["vx"] * 6 + recs[i + 1]["vx"] for i in range(0, len(recs), 2)]

    rf_stats = {
        "Vxy_576": rank_freq_comparison(vxy_all, "Vxy_576", rng, 1000),
        "Mxy_575": rank_freq_comparison(mxy_all, "Mxy_575", rng, 1000),
        "Mcol_pairs_288": rank_freq_comparison(mcol_pairs, "Mcol_pairs_288", rng, 1000),
    }

    crack_jobs = [
        ("Vxy_576", vxy_all, True, "EN", EN_MAT),
        ("Vxy_576", vxy_all, False, "EN", EN_MAT),
        ("Vxy_576", vxy_all, False, "DE", DE_MAT),
        ("Vxy_V01_36", vxy_early, False, "EN", EN_MAT),
        ("Mxy_575", mxy_all, True, "EN", EN_MAT),
        ("Mxy_575", mxy_all, False, "EN", EN_MAT),
        ("Mxy_V37_96", mxy_late, False, "EN", EN_MAT),
        ("Mxy_V37_96", mxy_late, False, "DE", DE_MAT),
        ("Mcol_pairs_288", mcol_pairs, False, "EN", EN_MAT),
        ("Vcol_pairs_288", vcol_pairs, False, "EN", EN_MAT),
    ]
    crack_results = []
    for lbl, seq, col26, lname, lmat in crack_jobs:
        crack_results.append(calibrated_crack(seq, col26, lbl, lname, lmat, rng, n_null=25))

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "elapsed_s": elapsed},
        "rank_frequency_distances": rf_stats,
        "calibrated_crack_results": crack_results,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 3 done in {elapsed:.2f}s")
    for k, v in rf_stats.items():
        print(f"  RankFreq {k}: L1_unif={v['L1_vs_uniform36']:.3f} L1_EN={v['L1_vs_English26']:.3f} "
              f"(exp_EN={v['expected_L1_English_from_true_English']:.3f}, exp_Unif={v['expected_L1_English_from_Uniform36']:.3f}) L1_DE={v['L1_vs_German26']:.3f}")
    for c in crack_results:
        print(f"  Crack {c['label']:14s} [{c['mode']:18s}] {c['lang']}: obs={c['obs_mean_logp']:.3f} vs null={c['null_mean_logp']:.3f} z={c['z']:+.2f} p={c['p_high']:.3f} | {c['sample_60'][:36]}")


if __name__ == "__main__":
    main()

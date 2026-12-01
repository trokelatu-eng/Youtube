#!/usr/bin/env python3
"""
Arcus Grid Round 9 - Track 2: Chaff/Signal Split (S_hit vs S_miss) & Repeated (M,V) Profile
Seed: 20261214

Tests whether Vxy->Mcol misses behave as chaff (no repeat excess, no Vclr XOR==1,
no V37 changepoint, flat distributions) vs hits, using BOTH dom_all and strict
past-only predictors (V13-96 and V25-96), plus profiles repeated (M,V) types vs singletons.
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round9/arcus_r9_track2_results.json")
SEED = 20261214
N_PERMS = 1000

MCOLS = ["A", "B", "C", "D", "E", "F"]
CLR_INT = {"R": 1, "O": 2, "Y": 3, "G": 4, "B": 5, "I": 6, "V": 7}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def entropy_bits(items):
    n = len(items)
    if n == 0:
        return 0.0
    cnt = Counter(items)
    return -sum((c / n) * math.log2(c / n) for c in cnt.values())


def build_dom_all_flags(recs):
    """Map vxy -> majority mcol over all 576 rows."""
    by_vxy = defaultdict(Counter)
    for r in recs:
        by_vxy[r["visual"][:2]][r["morse"][0]] += 1
    dom = {}
    for vxy, cnt in by_vxy.items():
        dom[vxy] = max(MCOLS, key=lambda m: (cnt[m], -MCOLS.index(m)))
    return [r["morse"][0] == dom[r["visual"][:2]] for r in recs], dom


def build_past_only_flags(recs):
    """Strict past-only V1..12k -> V(12k+1)..12(k+1) for V13..96 (conc=1.0)."""
    flags = {}
    for k in range(1, 8):
        train = [r for r in recs if (r["video"] - 1) // 12 < k]
        test = [r for r in recs if (r["video"] - 1) // 12 == k]
        marg_cnt = Counter(r["morse"][0] for r in train)
        p_marg = {m: (marg_cnt[m] + 0.5) / (len(train) + 3.0) for m in MCOLS}
        vxy_cnt = defaultdict(Counter)
        for r in train:
            vxy_cnt[r["visual"][:2]][r["morse"][0]] += 1
        for r in test:
            vxy = r["visual"][:2]
            tot = sum(vxy_cnt[vxy].values())
            probs = {m: (vxy_cnt[vxy][m] + 1.0 * p_marg[m]) / (tot + 1.0) for m in MCOLS}
            pred = max(MCOLS, key=lambda m: (probs[m], -MCOLS.index(m)))
            flags[(r["video"], r["position"])] = (pred == r["morse"][0])
    return flags


def repeat_excess_within_mcol(sub_recs, rng, n_perms=N_PERMS):
    """
    Inside a subset of records, compute exact same-M -> same-V and same-M -> same-Vxy
    pair counts, compared against a null shuffling visual values strictly within each Mcol.
    """
    n = len(sub_recs)
    if n < 2:
        return {"n": n}

    def calc_stats(m_list, v_list):
        same_m_tot = 0
        same_mv = 0
        same_mvxy = 0
        # Group by M for O(N) pair counting
        by_m = defaultdict(list)
        for m, v in zip(m_list, v_list):
            by_m[m].append(v)
        for m, vs in by_m.items():
            k = len(vs)
            if k < 2:
                continue
            same_m_tot += k * (k - 1) // 2
            cv = Counter(vs)
            same_mv += sum(c * (c - 1) // 2 for c in cv.values())
            cvxy = Counter(x[:2] for x in vs)
            same_mvxy += sum(c * (c - 1) // 2 for c in cvxy.values())
        return same_m_tot, same_mv, same_mvxy

    m_list = [r["morse"] for r in sub_recs]
    v_list = [r["visual"] for r in sub_recs]
    mcol_list = [r["morse"][0] for r in sub_recs]

    same_m_tot, obs_mv, obs_mvxy = calc_stats(m_list, v_list)

    by_mcol = defaultdict(list)
    for i, mc in enumerate(mcol_list):
        by_mcol[mc].append(i)

    null_mv = []
    null_mvxy = []
    v_work = list(v_list)
    for _ in range(n_perms):
        for mc, idxs in by_mcol.items():
            vals = [v_list[i] for i in idxs]
            rng.shuffle(vals)
            for i, val in zip(idxs, vals):
                v_work[i] = val
        _, nmv, nmvxy = calc_stats(m_list, v_work)
        null_mv.append(nmv)
        null_mvxy.append(nmvxy)

    def summarize(obs, nulls):
        mu = sum(nulls) / n_perms
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perms)
        z = (obs - mu) / sd if sd > 0 else 0.0
        p = (sum(1 for x in nulls if x >= obs) + 1) / (n_perms + 1)
        return {
            "obs": obs,
            "null_mean": round(mu, 3),
            "excess": round(obs - mu, 3),
            "z": round(z, 3),
            "p": round(p, 4),
            "obs_rate_given_sameM": round(obs / same_m_tot, 4) if same_m_tot else None,
            "null_rate_given_sameM": round(mu / same_m_tot, 4) if same_m_tot else None,
        }

    return {
        "n": n,
        "same_M_pairs": same_m_tot,
        "same_MV": summarize(obs_mv, null_mv),
        "same_MVxy": summarize(obs_mvxy, null_mvxy),
    }


def changepoint_2dll(vals, mask_early):
    """Compute 2 * (LL_split - LL_pooled) multinomial LLR."""
    def ll_mult(seq):
        c = Counter(seq)
        n = len(seq)
        if n == 0:
            return 0.0
        return sum(k * math.log(k / n) for k in c.values() if k > 0)

    early = [v for v, e in zip(vals, mask_early) if e]
    late = [v for v, e in zip(vals, mask_early) if not e]
    return 2.0 * (ll_mult(early) + ll_mult(late) - ll_mult(vals))


def subset_diagnostics(recs, is_hit_fn, label, rng):
    hits = [r for r in recs if is_hit_fn(r)]
    misses = [r for r in recs if not is_hit_fn(r)]

    def diag(sub, name):
        # Strictly exclude '?' from Mrow/Mclr where appropriate, report both
        sub_25 = [r for r in sub if r["video"] >= 25]
        rep_all = repeat_excess_within_mcol(sub, rng, N_PERMS)
        rep_25 = repeat_excess_within_mcol(sub_25, rng, N_PERMS)

        # V37 changepoint on Mrow (strict Mrow != '?') and Vcol
        sub_mrow = [r for r in sub if not (r["video"] == 95 and r["position"] == 6)]
        obs_2dll_mrow = changepoint_2dll([r["morse"][1] for r in sub_mrow], [r["video"] <= 36 for r in sub_mrow])
        obs_2dll_vcol = changepoint_2dll([r["visual"][0] for r in sub], [r["video"] <= 36 for r in sub])

        # Permute video labels (1..96) within subset to get honest changepoint p-value
        vids = sorted({r["video"] for r in sub_mrow})
        null_mrow = []
        null_vcol = []
        early_set_size = sum(1 for v in vids if v <= 36)
        for _ in range(N_PERMS):
            shuf_vids = list(vids)
            rng.shuffle(shuf_vids)
            early_vids = set(shuf_vids[:early_set_size])
            null_mrow.append(changepoint_2dll([r["morse"][1] for r in sub_mrow], [r["video"] in early_vids for r in sub_mrow]))
            null_vcol.append(changepoint_2dll([r["visual"][0] for r in sub], [r["video"] in early_vids for r in sub]))

        p_mrow = (sum(1 for x in null_mrow if x >= obs_2dll_mrow) + 1) / (N_PERMS + 1)
        p_vcol = (sum(1 for x in null_vcol if x >= obs_2dll_vcol) + 1) / (N_PERMS + 1)

        mclr_cnt = dict(sorted(Counter(r["morse"][2] for r in sub).items()))
        vclr_cnt = dict(sorted(Counter(r["visual"][2] for r in sub).items()))
        return {
            "name": name,
            "n": len(sub),
            "n_strict": sum(1 for r in sub if r["strictly_supported_for_constraint_tests"]),
            "n_v25_96": len(sub_25),
            "H_Vxy_bits": round(entropy_bits([r["visual"][:2] for r in sub]), 4),
            "H_Mxy_bits": round(entropy_bits([r["morse"][:2] for r in sub]), 4),
            "H_Vclr_bits": round(entropy_bits([r["visual"][2] for r in sub]), 4),
            "H_Mclr_bits": round(entropy_bits([r["morse"][2] for r in sub if r["morse"][2] != "?"]), 4),
            "mclr_counts": mclr_cnt,
            "vclr_counts": vclr_cnt,
            "mrow_v37_2dLL": round(obs_2dll_mrow, 3),
            "mrow_v37_vidperm_p": round(p_mrow, 4),
            "vcol_v37_2dLL": round(obs_2dll_vcol, 3),
            "vcol_v37_vidperm_p": round(p_vcol, 4),
            "repeat_all": rep_all,
            "repeat_v25_96": rep_25,
        }

    # Pair-level Vclr XOR == 1 split by (both hit, hit+miss, both miss)
    by_vid = defaultdict(list)
    for r in recs:
        by_vid[r["video"]].append(r)

    pair_cats = defaultdict(list)
    for v, items in by_vid.items():
        items.sort(key=lambda r: r["position"])
        for a, b in zip(items[:-1], items[1:]):
            ha = is_hit_fn(a)
            hb = is_hit_fn(b)
            cat = "both_hit" if (ha and hb) else ("both_miss" if (not ha and not hb) else "mixed")
            xor_val = CLR_INT[a["visual"][2]] ^ CLR_INT[b["visual"][2]]
            pair_cats[cat].append((a["visual"][2], b["visual"][2], xor_val == 1))

    xor_stats = {}
    for cat, plist in pair_cats.items():
        n_p = len(plist)
        obs = sum(1 for _, _, x in plist if x)
        # Expected under random shuffling of Vclr across pairs inside this category
        xs = [a for a, _, _ in plist]
        ys = [b for _, b, _ in plist]
        null_c = []
        for _ in range(N_PERMS):
            rng.shuffle(ys)
            null_c.append(sum(1 for a, b in zip(xs, ys) if (CLR_INT[a] ^ CLR_INT[b]) == 1))
        mu = sum(null_c) / N_PERMS
        sd = math.sqrt(sum((x - mu) ** 2 for x in null_c) / N_PERMS)
        z = (obs - mu) / sd if sd > 0 else 0.0
        xor_stats[cat] = {
            "n_pairs": n_p,
            "xor1_obs": obs,
            "obs_rate": round(obs / n_p, 4) if n_p else None,
            "null_mean": round(mu, 2),
            "null_rate": round(mu / n_p, 4) if n_p else None,
            "z": round(z, 3),
        }

    # Hit rate by era and position
    hit_by_era = {}
    for lo, hi in [(1, 24), (25, 36), (37, 72), (73, 96)]:
        sub_e = [r for r in recs if lo <= r["video"] <= hi]
        if sub_e:
            nh = sum(1 for r in sub_e if is_hit_fn(r))
            hit_by_era[f"V{lo:02d}_{hi:02d}"] = {"n": len(sub_e), "hits": nh, "rate": round(nh / len(sub_e), 4)}

    return {
        "label": label,
        "S_hit": diag(hits, "S_hit"),
        "S_miss": diag(misses, "S_miss"),
        "vclr_xor1_adjacent_pairs": xor_stats,
        "hit_rate_by_era": hit_by_era,
    }


def profile_repeated_mv_types(recs, dom_flags, past_flags):
    """Profile repeated (M, V) types vs singletons on all 576 AND strict 563."""
    results = {}
    for name, sub in [
        ("all_576", recs),
        ("strict_563", [r for r in recs if r["strictly_supported_for_constraint_tests"]]),
    ]:
        by_mv = defaultdict(list)
        dom_map = {(r["video"], r["position"]): f for r, f in zip(recs, dom_flags)}
        for r in sub:
            by_mv[(r["morse"], r["visual"])].append(r)
        rep_groups = {k: v for k, v in by_mv.items() if len(v) >= 2}
        sing_groups = {k: v for k, v in by_mv.items() if len(v) == 1}

        rep_recs = [r for v in rep_groups.values() for r in v]
        sing_recs = [r for v in sing_groups.values() for r in v]

        def group_stats(g_recs, g_types):
            n = len(g_recs)
            v1_24 = sum(1 for r in g_recs if r["video"] <= 24)
            dom_hits = sum(1 for r in g_recs if dom_map[(r["video"], r["position"])])
            past_sub = [r for r in g_recs if (r["video"], r["position"]) in past_flags]
            past_hits = sum(1 for r in past_sub if past_flags[(r["video"], r["position"])])
            return {
                "n_types": len(g_types),
                "n_tokens": n,
                "v01_24_tokens": v1_24,
                "v01_24_frac": round(v1_24 / n, 4) if n else None,
                "dom_all_hit_rate": round(dom_hits / n, 4) if n else None,
                "past_only_n": len(past_sub),
                "past_only_hit_rate": round(past_hits / len(past_sub), 4) if past_sub else None,
                "top_mcols": dict(Counter(r["morse"][0] for r in g_recs).most_common()),
                "top_pos": dict(sorted(Counter(r["position"] for r in g_recs).items())),
            }

        # List repeated types that occur in V25-96 too
        rep_v25_only = [
            {"M": k[0], "V": k[1], "count": len(v), "videos": [r["video"] for r in v]}
            for k, v in rep_groups.items()
            if all(r["video"] >= 25 for r in v)
        ]
        rep_v25_only.sort(key=lambda x: (-x["count"], x["videos"][0]))

        results[name] = {
            "repeated": group_stats(rep_recs, rep_groups),
            "singletons": group_stats(sing_recs, sing_groups),
            "repeated_exclusively_in_v25_96_count": len(rep_v25_only),
            "repeated_exclusively_in_v25_96_sample": rep_v25_only[:15],
        }
    return results


def main():
    rng = random.Random(SEED)
    recs = load_records()
    dom_flags, _ = build_dom_all_flags(recs)
    past_flags = build_past_only_flags(recs)

    dom_map = {(r["video"], r["position"]): f for r, f in zip(recs, dom_flags)}
    strict_recs = [r for r in recs if r["strictly_supported_for_constraint_tests"]]
    v13_recs = [r for r in recs if r["video"] >= 13]
    v13_strict = [r for r in strict_recs if r["video"] >= 13]

    splits = {
        "dom_all_576": subset_diagnostics(recs, lambda r: dom_map[(r["video"], r["position"])], "dom_all_576", rng),
        "dom_strict_563": subset_diagnostics(strict_recs, lambda r: dom_map[(r["video"], r["position"])], "dom_strict_563", rng),
        "past_only_v13_96_all504": subset_diagnostics(v13_recs, lambda r: past_flags[(r["video"], r["position"])], "past_only_v13_96_all504", rng),
        "past_only_v13_96_strict": subset_diagnostics(v13_strict, lambda r: past_flags[(r["video"], r["position"])], "past_only_v13_96_strict", rng),
    }

    mv_profile = profile_repeated_mv_types(recs, dom_flags, past_flags)

    out = {
        "seed": SEED,
        "splits": splits,
        "repeated_mv_profile": mv_profile,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Track 2 Summary ===")
    for sname in ["dom_all_576", "past_only_v13_96_all504"]:
        sp = splits[sname]
        print(f"\n[{sname}]")
        for g in ["S_hit", "S_miss"]:
            d = sp[g]
            ra = d["repeat_all"]
            r25 = d["repeat_v25_96"]
            print(
                f"  {g:6s} n={d['n']:3d} (v25+={d['n_v25_96']:3d}) | "
                f"rep_all: sameMV={ra['same_MV']['obs']}/{ra['same_MV']['null_mean']} z={ra['same_MV']['z']} | "
                f"rep_v25+: sameMV={r25['same_MV']['obs']}/{r25['same_MV']['null_mean']} z={r25['same_MV']['z']} | "
                f"MrowV37={d['mrow_v37_2dLL']} (p={d['mrow_v37_vidperm_p']}) | "
                f"H_Vxy={d['H_Vxy_bits']} H_Mxy={d['H_Mxy_bits']}"
            )
        print("  Vclr XOR==1 pairs:", sp["vclr_xor1_adjacent_pairs"])
    print("\nRepeated (M,V) profile (all_576):", mv_profile["all_576"]["repeated"], "vs singletons:", mv_profile["all_576"]["singletons"])


if __name__ == "__main__":
    main()

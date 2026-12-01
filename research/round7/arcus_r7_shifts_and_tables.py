"""Round 7 Phase 2: Model Family Tests (A: Shifts/Rotors, B: Swaps/Multi-Table Regimes, C: Hidden-Channel/Repeat Signatures).

Reads research/recording_all_validation.json without modifying any validated files.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path

SEED = 20261202
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r7_shifts_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_7_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}
CLR_I = {k: i for i, k in enumerate(CLRS)}


def shift_char(ch: str, s: int, alphabet: str) -> str:
    if ch not in alphabet:
        return ch
    return alphabet[(alphabet.index(ch) + s) % len(alphabet)]


def dihedral_xy(xy: str, op: int) -> str:
    x, y = COL_I[xy[0]], ROW_I[xy[1]]
    if op & 1:
        x = 5 - x
    if op & 2:
        y = 5 - y
    if op & 4:
        x, y = y, x
    return COLS[x] + ROWS[y]


def build_dom_mcol(records: list[dict], max_vid: int) -> dict[str, str]:
    all_c = {c + r: Counter() for c in COLS for r in ROWS}
    sub_c = {c + r: Counter() for c in COLS for r in ROWS}
    for r in records:
        xy = r["visual"][:2]
        all_c[xy][r["morse"][0]] += 1
        if r["video"] <= max_vid:
            sub_c[xy][r["morse"][0]] += 1
    out = {}
    for xy in all_c:
        c = sub_c[xy] if sub_c[xy] else all_c[xy]
        out[xy] = c.most_common(1)[0][0]
    return out


def test_family_a(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    dom24 = build_dom_mcol(records, 24)
    dom72 = build_dom_mcol(records, 72)

    # A1: V85-96 Mcol shift & full 6! permutation test
    v85_96 = [r for r in records if r["video"] >= 85]
    raw_hits_24 = sum(1 for r in v85_96 if dom24[r["visual"][:2]] == r["morse"][0])
    raw_hits_72 = sum(1 for r in v85_96 if dom72[r["visual"][:2]] == r["morse"][0])

    shift_scores_72 = {}
    for s in range(6):
        shift_scores_72[s] = sum(1 for r in v85_96 if dom72[r["visual"][:2]] == shift_char(r["morse"][0], s, COLS))

    best_perm_score = -1
    best_perm = None
    for perm in permutations(COLS):
        mp = dict(zip(COLS, perm))
        sc = sum(1 for r in v85_96 if dom72[r["visual"][:2]] == mp[r["morse"][0]])
        if sc > best_perm_score:
            best_perm_score = sc
            best_perm = "".join(perm)

    # Null for 6! global permutation on V85-96
    mcols_85 = [r["morse"][0] for r in v85_96]
    vxys_85 = [r["visual"][:2] for r in v85_96]
    null_perm_best = []
    for _ in range(300):
        sh = list(mcols_85)
        rng.shuffle(sh)
        best_n = 0
        for perm in permutations(COLS):
            mp = dict(zip(COLS, perm))
            sc = sum(1 for mc, xy in zip(sh, vxys_85) if dom72[xy] == mp[mc])
            if sc > best_n:
                best_n = sc
        null_perm_best.append(best_n)
    m_np = sum(null_perm_best) / len(null_perm_best)
    sd_np = math.sqrt(sum((v - m_np) ** 2 for v in null_perm_best) / len(null_perm_best))

    # Per-video optimal Mcol shift (overfitting-controlled) across V1-96 and V85-96
    per_vid_best_shift = []
    per_vid_raw = []
    for v in range(1, 97):
        vr = [r for r in records if r["video"] == v]
        raw_h = sum(1 for r in vr if dom72[r["visual"][:2]] == r["morse"][0])
        best_s = max(range(6), key=lambda s: sum(1 for r in vr if dom72[r["visual"][:2]] == shift_char(r["morse"][0], s, COLS)))
        best_h = sum(1 for r in vr if dom72[r["visual"][:2]] == shift_char(r["morse"][0], best_s, COLS))
        per_vid_raw.append(raw_h)
        per_vid_best_shift.append({"video": v, "raw": raw_h, "best_shift": best_s, "best_hits": best_h})

    obs_v85_pervid = sum(x["best_hits"] for x in per_vid_best_shift if x["video"] >= 85)
    null_v85_pervid = []
    for _ in range(1000):
        sh = list(mcols_85)
        rng.shuffle(sh)
        tot = 0
        for k in range(12):
            sub_m = sh[k * 6:(k + 1) * 6]
            sub_v = vxys_85[k * 6:(k + 1) * 6]
            tot += max(sum(1 for mc, xy in zip(sub_m, sub_v) if dom72[xy] == shift_char(mc, s, COLS)) for s in range(6))
        null_v85_pervid.append(tot)
    m_pv = sum(null_v85_pervid) / len(null_v85_pervid)
    sd_pv = math.sqrt(sum((v - m_pv) ** 2 for v in null_v85_pervid) / len(null_v85_pervid))

    # A2: Per-video (s_row, s_clr) shift restoration against T0 (V1-12 and V1-24)
    def run_t0_shift_test(t0_max_vid: int) -> dict:
        ref_xy = defaultdict(Counter)
        ref_full = defaultdict(Counter)
        for r in strict:
            if r["video"] <= t0_max_vid:
                ref_xy[r["morse"][:2]][r["visual"][:2]] += 1
                ref_full[r["morse"]][r["visual"]] += 1
        t0_xy = {k: v.most_common(1)[0][0] for k, v in ref_xy.items()}
        t0_full = {k: v.most_common(1)[0][0] for k, v in ref_full.items()}

        held = [r for r in strict if r["video"] > t0_max_vid]
        by_v = defaultdict(list)
        for r in held:
            by_v[r["video"]].append(r)

        # Raw hits vs per-video best (s_row) on Mxy->Vxy, and per-video best (s_row, s_clr) on M->V
        raw_xy_hits = sum(1 for r in held if t0_xy.get(r["morse"][:2]) == r["visual"][:2])
        raw_full_hits = sum(1 for r in held if t0_full.get(r["morse"]) == r["visual"])

        best_srow_xy = 0
        inferred_srow = {}
        best_sr_sc_full = 0
        for v, vr in sorted(by_v.items()):
            b_s, b_h = 0, -1
            for s in range(6):
                h = sum(1 for r in vr if t0_xy.get(r["morse"][0] + shift_char(r["morse"][1], s, ROWS)) == r["visual"][:2])
                if h > b_h:
                    b_h, b_s = h, s
            best_srow_xy += b_h
            inferred_srow[v] = b_s

            b_f = 0
            for sr in range(6):
                for sk in range(7):
                    h = sum(
                        1 for r in vr
                        if t0_full.get(r["morse"][0] + shift_char(r["morse"][1], sr, ROWS) + shift_char(r["morse"][2], sk, CLRS)) == r["visual"]
                    )
                    if h > b_f:
                        b_f = h
            best_sr_sc_full += b_f

        # Null control: shuffle Mrow (and Mclr) ONLY within each Mcol in held-out videos
        by_mcol_idx = defaultdict(list)
        for idx, r in enumerate(held):
            by_mcol_idx[r["morse"][0]].append(idx)

        null_xy, null_full = [], []
        for _ in range(300):
            mrow_p = [r["morse"][1] for r in held]
            mclr_p = [r["morse"][2] for r in held]
            for idxs in by_mcol_idx.values():
                sub_r = [mrow_p[i] for i in idxs]
                sub_k = [mclr_p[i] for i in idxs]
                rng.shuffle(sub_r)
                rng.shuffle(sub_k)
                for i, rv, kv in zip(idxs, sub_r, sub_k):
                    mrow_p[i] = rv
                    mclr_p[i] = kv
            # Group shuffled held by video
            v_groups = defaultdict(list)
            for idx, r in enumerate(held):
                v_groups[r["video"]].append((r["morse"][0], mrow_p[idx], mclr_p[idx], r["visual"]))
            n_xy = 0
            n_full = 0
            for vr in v_groups.values():
                n_xy += max(sum(1 for mc, mr, _, vis in vr if t0_xy.get(mc + shift_char(mr, s, ROWS)) == vis[:2]) for s in range(6))
                n_full += max(
                    sum(1 for mc, mr, mk, vis in vr if t0_full.get(mc + shift_char(mr, sr, ROWS) + shift_char(mk, sk, CLRS)) == vis)
                    for sr in range(6) for sk in range(7)
                )
            null_xy.append(n_xy)
            null_full.append(n_full)

        m_xy = sum(null_xy) / len(null_xy)
        sd_xy = math.sqrt(sum((v - m_xy) ** 2 for v in null_xy) / len(null_xy))
        m_f = sum(null_full) / len(null_full)
        sd_f = math.sqrt(sum((v - m_f) ** 2 for v in null_full) / len(null_full))

        return {
            "t0_max_vid": t0_max_vid,
            "n_held": len(held),
            "raw_xy_hits": raw_xy_hits,
            "best_per_vid_srow_xy_hits": best_srow_xy,
            "null_xy_mean": round(m_xy, 2),
            "null_xy_z": round((best_srow_xy - m_xy) / sd_xy if sd_xy else 0.0, 2),
            "raw_full_hits": raw_full_hits,
            "best_per_vid_srow_sclr_full_hits": best_sr_sc_full,
            "null_full_mean": round(m_f, 2),
            "null_full_z": round((best_sr_sc_full - m_f) / sd_f if sd_f else 0.0, 2),
            "inferred_srow_V49_72_dist": dict(sorted(Counter(s for v, s in inferred_srow.items() if 49 <= v <= 72).items())),
        }

    # A2b: Progressive linear rotor stepping on Mrow / Mcol / Mclr (global a*v + b or a*i + b)
    ref24_xy = defaultdict(Counter)
    for r in records:
        if r["video"] <= 24:
            ref24_xy[r["morse"][:2]][r["visual"][:2]] += 1
    t24_xy = {k: v.most_common(1)[0][0] for k, v in ref24_xy.items()}
    best_rotor_xy = {"hits": -1}
    for step_unit in ("video", "event"):
        for a_c in range(6):
            for a_r in range(6):
                hits = 0
                for idx, r in enumerate(records):
                    if r["video"] <= 24:
                        continue
                    t = (r["video"] - 1) if step_unit == "video" else idx
                    mc = shift_char(r["morse"][0], a_c * t, COLS)
                    mr = shift_char(r["morse"][1], a_r * t, ROWS)
                    if t24_xy.get(mc + mr) == r["visual"][:2]:
                        hits += 1
                if hits > best_rotor_xy["hits"]:
                    best_rotor_xy = {"unit": step_unit, "a_col": a_c, "a_row": a_r, "hits": hits, "out_of": 432}

    # A3: Visual-side dihedral (8 ops) or cyclic shift (36 ops) per video against T24
    held_all = [r for r in records if r["video"] > 24]
    by_v_all = defaultdict(list)
    for r in held_all:
        by_v_all[r["video"]].append(r)

    best_dihedral_sum = 0
    for v, vr in by_v_all.items():
        best_dihedral_sum += max(
            sum(1 for r in vr if t24_xy.get(r["morse"][:2]) == dihedral_xy(r["visual"][:2], op))
            for op in range(8)
        )
    # Null for per-video dihedral (permute Vxy within V25-96)
    vxys_25 = [r["visual"][:2] for r in held_all]
    mxs_25 = [r["morse"][:2] for r in held_all]
    null_dih = []
    for _ in range(300):
        sh = list(vxys_25)
        rng.shuffle(sh)
        tot = 0
        for k in range(72):
            sub_v = sh[k * 6:(k + 1) * 6]
            sub_m = mxs_25[k * 6:(k + 1) * 6]
            tot += max(sum(1 for mx, vx in zip(sub_m, sub_v) if t24_xy.get(mx) == dihedral_xy(vx, op)) for op in range(8))
        null_dih.append(tot)
    m_d = sum(null_dih) / len(null_dih)
    sd_d = math.sqrt(sum((v - m_d) ** 2 for v in null_dih) / len(null_dih))

    return {
        "A1_V85_96_Mcol": {
            "raw_hits_dom24": raw_hits_24,
            "raw_hits_dom72": raw_hits_72,
            "out_of": len(v85_96),
            "shift_scores_dom72": shift_scores_72,
            "best_global_perm_score": best_perm_score,
            "best_global_perm": best_perm,
            "null_global_perm_mean": round(m_np, 2),
            "null_global_perm_z": round((best_perm_score - m_np) / sd_np if sd_np else 0.0, 2),
            "per_video_v85_96_best_shift_sum": obs_v85_pervid,
            "null_per_video_v85_96_mean": round(m_pv, 2),
            "null_per_video_v85_96_z": round((obs_v85_pervid - m_pv) / sd_pv if sd_pv else 0.0, 2),
            "v85_96_per_video_detail": [x for x in per_vid_best_shift if x["video"] >= 85],
            "v73_84_raw_sum": sum(x["raw"] for x in per_vid_best_shift if 73 <= x["video"] <= 84),
        },
        "A2_per_video_srow_sclr": {
            "T0_V1_12": run_t0_shift_test(12),
            "T0_V1_24": run_t0_shift_test(24),
            "linear_rotor_V25_96_best": best_rotor_xy,
        },
        "A3_visual_dihedral_per_video_V25_96": {
            "obs_hits": best_dihedral_sum,
            "out_of": len(held_all),
            "null_mean": round(m_d, 2),
            "null_z": round((best_dihedral_sum - m_d) / sd_d if sd_d else 0.0, 2),
        },
    }


def test_family_b(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # B1: Early contradictions & swap-diffusion check in V1-30
    early = [r for r in strict if r["video"] <= 30]
    last_v_for_m = {}
    last_m_for_v = {}
    swaps = []
    oscillations = defaultdict(list)
    for r in early:
        m, v = r["morse"], r["visual"]
        oscillations[m].append((r["video"], r["position"], v))
        if m in last_v_for_m and last_v_for_m[m] != v:
            old_v = last_v_for_m[m]
            prev_owner_of_new_v = last_m_for_v.get(v)
            # Check if prev_owner_of_new_v ever maps to old_v later
            swaps.append({
                "at": f"V{r['video']:02d}P{r['position']}",
                "morse": m,
                "old_v": old_v,
                "new_v": v,
                "prev_owner_of_new_v": prev_owner_of_new_v,
            })
        last_v_for_m[m] = v
        last_m_for_v[v] = m

    # Check oscillation counts: for repeated M with >1 V, how often does V return to an earlier V?
    osc_return = 0
    osc_total_changes = 0
    by_m_all = defaultdict(list)
    for r in strict:
        by_m_all[r["morse"]].append(r["visual"])
    for m, vs in by_m_all.items():
        if len(set(vs)) > 1:
            seen = set()
            prev = None
            for v in vs:
                if prev is not None and v != prev:
                    osc_total_changes += 1
                    if v in seen:
                        osc_return += 1
                seen.add(v)
                prev = v

    # B2: Conflict graph & Regime clustering across 96 videos
    # Video-level agreement vs conflict on shared M (strict)
    by_vid = defaultdict(list)
    for r in strict:
        by_vid[r["video"]].append(r)

    vid_agree_pairs = set()
    vid_conflict_pairs = set()
    m_to_events = defaultdict(list)
    for r in strict:
        m_to_events[r["morse"]].append((r["video"], r["visual"]))
    for m, evs in m_to_events.items():
        for (v1, vis1), (v2, vis2) in combinations(evs, 2):
            if v1 == v2:
                continue
            pair = (min(v1, v2), max(v1, v2))
            if vis1 == vis2:
                vid_agree_pairs.add(pair)
            else:
                vid_conflict_pairs.add(pair)

    # Max clique lower bound on M-conflict graph over videos (videos sharing M with diff V)
    adj_conf = defaultdict(set)
    for v1, v2 in vid_conflict_pairs:
        adj_conf[v1].add(v2)
        adj_conf[v2].add(v1)
    # Greedy max clique search from highest-degree nodes
    nodes_desc = sorted(range(1, 97), key=lambda v: len(adj_conf[v]), reverse=True)
    greedy_clique = []
    for v in nodes_desc:
        if all(u in adj_conf[v] for u in greedy_clique):
            greedy_clique.append(v)

    # Greedy graph coloring of video conflict graph
    color_of = {}
    for v in nodes_desc:
        used = {color_of[u] for u in adj_conf[v] if u in color_of}
        c = 0
        while c in used:
            c += 1
        color_of[v] = c
    n_colors = max(color_of.values()) + 1 if color_of else 0

    # Regime clustering test: for distant video pairs (|v1-v2| > 24) that share >=1 exact (M,V) repeat,
    # count OTHER (Mxy,Vxy) matches and (M,V) conflicts vs distance-matched pairs without an exact repeat!
    late_agree_pairs = [(v1, v2) for (v1, v2) in vid_agree_pairs if v2 - v1 > 24]
    def other_xy_matches(v1: int, v2: int) -> tuple[int, int]:
        # Excluding exact (M,V) matches, count shared (Mxy,Vxy) and M-conflicts
        ev1 = by_vid[v1]
        ev2 = by_vid[v2]
        m_exact = {(r["morse"], r["visual"]) for r in ev1} & {(r["morse"], r["visual"]) for r in ev2}
        xy_match = 0
        m_conf = 0
        for r1 in ev1:
            for r2 in ev2:
                if (r1["morse"], r1["visual"]) in m_exact and r1["morse"] == r2["morse"] and r1["visual"] == r2["visual"]:
                    continue
                if r1["morse"][:2] == r2["morse"][:2] and r1["visual"][:2] == r2["visual"][:2]:
                    xy_match += 1
                if r1["morse"] == r2["morse"] and r1["visual"] != r2["visual"]:
                    m_conf += 1
        return xy_match, m_conf

    obs_xy_m = sum(other_xy_matches(v1, v2)[0] for v1, v2 in late_agree_pairs)
    obs_m_c = sum(other_xy_matches(v1, v2)[1] for v1, v2 in late_agree_pairs)
    # Null: random pairs of videos with |v1-v2| > 24
    all_dist_pairs = [(v1, v2) for v1 in range(1, 97) for v2 in range(v1 + 25, 97)]
    null_xy_m, null_m_c = [], []
    for _ in range(500):
        samp = rng.sample(all_dist_pairs, len(late_agree_pairs))
        s1 = s2 = 0
        for v1, v2 in samp:
            a, b = other_xy_matches(v1, v2)
            s1 += a
            s2 += b
        null_xy_m.append(s1)
        null_m_c.append(s2)

    return {
        "B1_early_contradictions_V1_30": len(swaps),
        "B1_sample_contradictions": swaps[:15],
        "B1_oscillation_returns_on_M_changes": {"returns_to_earlier_V": osc_return, "total_V_changes": osc_total_changes},
        "B2_video_conflict_graph": {
            "agree_video_pairs": len(vid_agree_pairs),
            "conflict_video_pairs": len(vid_conflict_pairs),
            "overlap_both_agree_and_conflict": len(vid_agree_pairs & vid_conflict_pairs),
            "greedy_clique_size": len(greedy_clique),
            "greedy_coloring_k": n_colors,
        },
        "B2_regime_clustering_dv_gt_24": {
            "n_pairs": len(late_agree_pairs),
            "other_Mxy_Vxy_matches_obs": obs_xy_m,
            "other_Mxy_Vxy_matches_null_mean": round(sum(null_xy_m) / len(null_xy_m), 2),
            "other_M_conflicts_obs": obs_m_c,
            "other_M_conflicts_null_mean": round(sum(null_m_c) / len(null_m_c), 2),
        },
    }


def test_family_c(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # C1: Exact repeat position equality (pos1 == pos2) and video-delta mod k
    groups = defaultdict(list)
    for r in strict:
        groups[(r["morse"], r["visual"])].append((r["video"], r["position"]))
    pairs = [(a, b) for g in groups.values() for a, b in combinations(g, 2)]

    same_pos_all = sum(1 for a, b in pairs if a[1] == b[1])
    early_pairs = [(a, b) for a, b in pairs if a[0] <= 24 and b[0] <= 24]
    late_pairs = [(a, b) for a, b in pairs if a[0] > 24 or b[0] > 24]
    both_late = [(a, b) for a, b in pairs if a[0] > 24 and b[0] > 24]

    # Exact permutation p-value for pos1 == pos2 across all 68 pairs (permute positions within each video or across records)
    pos_hits_null = []
    strict_pos = [r["position"] for r in strict]
    # Index pairs in strict
    idx_groups = defaultdict(list)
    for idx, r in enumerate(strict):
        idx_groups[(r["morse"], r["visual"])].append(idx)
    idx_pairs = [(i, j) for g in idx_groups.values() for i, j in combinations(g, 2)]
    for _ in range(2000):
        sh = list(strict_pos)
        rng.shuffle(sh)
        pos_hits_null.append(sum(1 for i, j in idx_pairs if sh[i] == sh[j]))
    m_p = sum(pos_hits_null) / len(pos_hits_null)
    sd_p = math.sqrt(sum((v - m_p) ** 2 for v in pos_hits_null) / len(pos_hits_null))

    # Video lag mod k (k = 2..24)
    dvs = [abs(a[0] - b[0]) for a, b in pairs]
    mod_peaks = {}
    for k in range(2, 25):
        c = Counter(dv % k for dv in dvs)
        exp = len(dvs) / k
        chi2 = sum(((c[r] - exp) ** 2) / exp for r in range(k))
        # Z-score approximation via dof = k - 1
        z_approx = (chi2 - (k - 1)) / math.sqrt(2 * (k - 1))
        mod_peaks[str(k)] = {"zero_mod_count": c[0], "exp": round(exp, 2), "chi2": round(chi2, 2), "z_approx": round(z_approx, 2)}

    # C2: Vclr OY/GB/IV step vs M and Vxy properties
    oygbiv = {("O", "Y"), ("Y", "O"), ("G", "B"), ("B", "G"), ("I", "V"), ("V", "I")}
    in_pair_stats = Counter()
    out_pair_stats = Counter()
    for i in range(len(records) - 1):
        r1, r2 = records[i], records[i + 1]
        if r1["video"] != r2["video"]:
            continue
        is_pair = (r1["visual"][2], r2["visual"][2]) in oygbiv
        tgt = in_pair_stats if is_pair else out_pair_stats
        tgt["n"] += 1
        if r1["morse"][0] == r2["morse"][0]:
            tgt["same_Mcol"] += 1
        if r1["morse"][1] == r2["morse"][1]:
            tgt["same_Mrow"] += 1
        if r1["morse"][2] != "?" and r2["morse"][2] != "?" and r1["morse"][2] == r2["morse"][2]:
            tgt["same_Mclr"] += 1
        if r1["morse"][2] != "?" and r2["morse"][2] != "?" and (r1["morse"][2], r2["morse"][2]) in oygbiv:
            tgt["Mclr_also_OYGBIV"] += 1
        if r1["visual"][0] == r2["visual"][0]:
            tgt["same_Vcol"] += 1
        if r1["visual"][1] == r2["visual"][1]:
            tgt["same_Vrow"] += 1
        dist = abs(COL_I[r1["visual"][0]] - COL_I[r2["visual"][0]]) + abs(ROW_I[r1["visual"][1]] - ROW_I[r2["visual"][1]])
        tgt["sum_Vxy_manhattan"] += dist

    # C3: 6x6 partition induced by dom_Mcol (all 576)
    dom_all = build_dom_mcol(records, 96)
    partition = {mc: [] for mc in COLS}
    for row in ROWS:
        for col in COLS:
            xy = col + row
            partition[dom_all[xy]].append(xy)

    return {
        "C1_exact_repeat_positions": {
            "all_68": {"same_pos": same_pos_all, "total": len(pairs), "rate": round(same_pos_all / len(pairs), 4), "null_mean": round(m_p, 2), "z": round((same_pos_all - m_p) / sd_p if sd_p else 0.0, 2)},
            "both_le_24": {"same_pos": sum(1 for a, b in early_pairs if a[1] == b[1]), "total": len(early_pairs)},
            "at_least_one_gt_24": {"same_pos": sum(1 for a, b in late_pairs if a[1] == b[1]), "total": len(late_pairs)},
            "both_gt_24": {"same_pos": sum(1 for a, b in both_late if a[1] == b[1]), "total": len(both_late)},
            "late_pairs_detail": [{"morse": r1, "visual": r2, "occ": g} for (r1, r2), g in sorted(groups.items(), key=lambda x: x[1][0]) if len(g) > 1 and any(v > 24 for v, _ in g)],
            "video_lag_mod_k": mod_peaks,
        },
        "C2_Vclr_OYGBIV_joint_step": {
            "in_pair": dict(in_pair_stats),
            "out_pair": dict(out_pair_stats),
            "in_pair_mean_Vxy_dist": round(in_pair_stats["sum_Vxy_manhattan"] / in_pair_stats["n"], 4),
            "out_pair_mean_Vxy_dist": round(out_pair_stats["sum_Vxy_manhattan"] / out_pair_stats["n"], 4),
        },
        "C3_dom_Mcol_6x6_partition": partition,
    }


def main() -> None:
    rng = random.Random(SEED)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    records = data["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]

    res = {
        "seed": SEED,
        "family_a": test_family_a(records, strict, rng),
        "family_b": test_family_b(records, strict, rng),
        "family_c": test_family_c(records, strict, rng),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    fa, fb, fc = res["family_a"], res["family_b"], res["family_c"]
    lines = [
        "",
        "======================================================================",
        "PHASE 2: MODELLFAMILIEN A (SHIFTS/ROTOREN), B (SWAPS/REGIME), C (VERBORGENE KANÄLE)",
        "======================================================================",
        "",
        "--- FAMILIE A1: V85-96 Mcol-SHIFT / PERMUTATION (gegen dom72, n=72) ---",
        f"  Rohtreffer V85-96 (dom24 / dom72): {fa['A1_V85_96_Mcol']['raw_hits_dom24']} / {fa['A1_V85_96_Mcol']['raw_hits_dom72']} von 72",
        f"  Zyklische Shifts s=0..5 (dom72):  {fa['A1_V85_96_Mcol']['shift_scores_dom72']}",
        f"  Beste globale 6!-Perm auf V85-96:  {fa['A1_V85_96_Mcol']['best_global_perm_score']}/72 ({fa['A1_V85_96_Mcol']['best_global_perm']}) "
        f"| Null={fa['A1_V85_96_Mcol']['null_global_perm_mean']} (z={fa['A1_V85_96_Mcol']['null_global_perm_z']:+.2f})",
        f"  Pro-Video bester Mcol-Shift Summe: {fa['A1_V85_96_Mcol']['per_video_v85_96_best_shift_sum']}/72 "
        f"| Null={fa['A1_V85_96_Mcol']['null_per_video_v85_96_mean']} (z={fa['A1_V85_96_Mcol']['null_per_video_v85_96_z']:+.2f})",
        "",
        "--- FAMILIE A2: PRO-VIDEO (s_row, s_clr)-SHIFTS GEGEN T0 (strenge Paare) ---",
        f"  T0=V01-12: {fa['A2_per_video_srow_sclr']['T0_V1_12']}",
        f"  T0=V01-24: {fa['A2_per_video_srow_sclr']['T0_V1_24']}",
        f"  Linearer Rotor (V25-96): {fa['A2_per_video_srow_sclr']['linear_rotor_V25_96_best']}",
        "",
        "--- FAMILIE A3: VISUELLE DIEDER-SYMMETRIE PRO VIDEO (V25-96) ---",
        f"  {fa['A3_visual_dihedral_per_video_V25_96']}",
        "",
        "--- FAMILIE B: SWAPS, KONFLIKTGRAPH & REGIME-CLUSTERING ---",
        f"  B1 Oszillationen (Rückkehr zu früherem V): {fb['B1_oscillation_returns_on_M_changes']}",
        f"  B2 Videokonflikt-Graph: {fb['B2_video_conflict_graph']}",
        f"  B2 Regime-Clustering (|v1-v2|>24 mit mind. 1 exakter Wiederholung): {fb['B2_regime_clustering_dv_gt_24']}",
        "",
        "--- FAMILIE C: WIEDERHOLUNGS-POSITIONEN, OYGBIV-KOPPLUNG & 6x6-PARTITION ---",
        f"  C1 Gleiche Position (pos1==pos2) gesamt: {fc['C1_exact_repeat_positions']['all_68']}",
        f"  C1 Gleiche Position both<=24: {fc['C1_exact_repeat_positions']['both_le_24']} | any>24: {fc['C1_exact_repeat_positions']['at_least_one_gt_24']} | both>24: {fc['C1_exact_repeat_positions']['both_gt_24']}",
        f"  C2 Vclr OY/GB/IV vs Nicht-Paar: in_pair={fc['C2_Vclr_OYGBIV_joint_step']['in_pair']}, out_pair={fc['C2_Vclr_OYGBIV_joint_step']['out_pair']}",
        f"  C3 6x6-Partition nach dom_Mcol (all 576): {fc['C3_dom_Mcol_6x6_partition']}",
    ]
    prev = OUT_REPORT.read_text(encoding="utf-8") if OUT_REPORT.exists() else ""
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Phase 2 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

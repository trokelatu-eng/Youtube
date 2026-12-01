#!/usr/bin/env python3
"""
Round 15 Track 3: Unified Strict-Causal 6-Component Joint Model & Residual Entropy Budget (V13-96).
All hyperparameters selected strictly past-only (prequential CV on V1..v-1) with zero future leakage.
Deterministic seed 20261241; strictly read-only on validation data.
"""
import json
import math
import random
import time

SEED = 20261241
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round15/arcus_r15_track3_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"
CLR_IDX = {c: i for i, c in enumerate(CLRS)}


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_by_video():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    by_v = {v: [None] * 6 for v in range(1, 97)}
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = CLR_IDX[r["visual"][2]]
        mc_char = r["morse"][2]
        st_mc = r["morse_character_statuses"][2]
        mclr = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        strict_all = bool(r["strictly_supported_for_constraint_tests"])
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"],
            "p": r["position"],
            "vx": vx,
            "vy": vy,
            "vxy": vx * 6 + vy,
            "vclr": vclr,
            "v_id": (vx * 6 + vy) * 7 + vclr,  # 0..251
            "mx": mx,
            "my": my if strict_xy else None,
            "mxy": (mx * 6 + my) if strict_xy else None,
            "mclr": mclr,
            "m_id": ((mx * 6 + my) * 7 + mclr) if (strict_xy and mclr is not None) else None,
            "strict_xy": strict_xy,
            "strict_mclr": (mclr is not None),
            "strict_all": strict_all,
        }
    return by_v


def gen_105_pairings():
    pairings = []
    def rec(rem, cur):
        if not rem:
            pairings.append(cur)
            return
        a = rem[0]
        for i in range(1, len(rem)):
            b = rem[i]
            nxt = rem[1:i] + rem[i + 1:]
            rec(nxt, cur + [(a, b)])
    # 7 colors -> 1 singleton + 3 pairs = 105 pairings
    for single in range(7):
        rem = [x for x in range(7) if x != single]
        sub_list = []
        def rec_sub(r, c):
            if not r:
                sub_list.append(c)
                return
            a = r[0]
            for i in range(1, len(r)):
                rec_sub(r[1:i] + r[i + 1:], c + [(a, r[i])])
        rec_sub(rem, [])
        for prs in sub_list:
            # Build 7-element partner map (-1 for singleton)
            pmap = [-1] * 7
            for u, w in prs:
                pmap[u] = w
                pmap[w] = u
            pairings.append(pmap)
    return pairings


PAIRINGS_105 = gen_105_pairings()
# Fixed OY/GB/IV pairing (R=0 singleton; O=1<->Y=2, G=3<->B=4, I=5<->V=6)
OYGBIV_MAP = [-1, 2, 1, 4, 3, 6, 5]
OYGBIV_IDX = PAIRINGS_105.index(OYGBIV_MAP)


def nll(p):
    return -math.log2(max(p, 1e-15))


def normalize(vec):
    s = sum(vec)
    if s <= 0:
        n = len(vec)
        return [1.0 / n] * n
    inv = 1.0 / s
    return [x * inv for x in vec]


def run_unified_causal(by_v):
    # Track cumulative prequential losses up to v-1 for zero-leakage selection
    # 1. Vxy component (36 states)
    vxy_counts = [0.0] * 36
    vxy_tot = 0.0
    gammas_vxy = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    cum_ll_vxy_gam = [0.0] * len(gammas_vxy)

    # 2. Vclr component (7 states)
    vclr_counts = [0.0] * 7
    vclr_tot = 0.0
    excl_grid = [0.0, 0.1, 0.25, 0.4, 0.6, 1.0]
    pair_boost_grid = [1.0, 1.3, 1.6, 2.0, 2.5, 3.2]
    # Track pair stats (105 pairings x 6 boosts) and excl-only (6 excl vals)
    cum_ll_vclr_excl = [0.0] * len(excl_grid)
    cum_ll_vclr_oy = [[0.0] * len(pair_boost_grid) for _ in excl_grid]
    cum_ll_vclr_pair = [[[0.0] * len(pair_boost_grid) for _ in range(105)] for _ in excl_grid]

    # 3. Mcol | Vxy (6 states given 36)
    mc_counts = [0.0] * 6
    mc_tot = 0.0
    mc_lam_grid = [0.95, 0.98, 1.00]
    mc_conc_grid = [2.0, 3.0, 4.0, 6.0]
    # State tables for each lam in mc_lam_grid
    mc_vxy_tabs = [[[0.0] * 6 for _ in range(36)] for _ in mc_lam_grid]
    mc_vxy_rowtot = [[0.0] * 36 for _ in mc_lam_grid]
    mc_marg_tabs = [[0.0] * 6 for _ in mc_lam_grid]
    mc_marg_tot = [0.0] * len(mc_lam_grid)
    cum_ll_mc = [[0.0] * len(mc_conc_grid) for _ in mc_lam_grid]

    # 4. Mrow | past, Vxy (6 states)
    mr_cum_counts = [0.0] * 6
    mr_cum_tot = 0.0
    mr_lam_grid = [0.90, 0.95, 0.98, 1.00]
    mr_tabs = [[0.0] * 6 for _ in mr_lam_grid]
    mr_tots = [0.0] * len(mr_lam_grid)
    cum_ll_mr_online = [0.0] * len(mr_lam_grid)

    # Mrow lag2 boost on top of best online (evaluated jointly across lag2 weights)
    lag2_weights = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    cum_ll_mr_lag2 = [0.0] * len(lag2_weights)

    # Decaying Vxy -> Mrow (exponential decay across videos) blended with lag2 model
    vxy_mr_lams = [0.80, 0.90, 0.95, 1.00]
    vxy_mr_tabs = [[[0.0] * 6 for _ in range(36)] for _ in vxy_mr_lams]
    vxy_mr_tots = [[0.0] * 36 for _ in vxy_mr_lams]
    vxy_mr_alpha = 3.0
    vxy_mr_weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    cum_ll_mr_full = [[0.0] * len(vxy_mr_weights) for _ in vxy_mr_lams]

    # 5. Mclr | past (7 states)
    mclr_counts = [0.0] * 7
    mclr_tot = 0.0
    cum_ll_mclr_excl = [0.0] * len(excl_grid)
    cum_ll_mclr_pair = [[[0.0] * len(pair_boost_grid) for _ in range(105)] for _ in excl_grid]

    # 6. Exact repeat memory M | V_seen and V | M_seen
    seen_v_to_m = [[0] * 252 for _ in range(252)]
    seen_v_cnt = [0] * 252
    seen_m_to_v = [[0] * 252 for _ in range(252)]
    seen_m_cnt = [0] * 252
    w_mem_grid = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25]
    cum_ll_joint_mv = [0.0] * len(w_mem_grid)
    cum_ll_joint_vm = [0.0] * len(w_mem_grid)

    # Per-video losses in V13-96
    per_vid = {}

    for v in range(1, 97):
        recs = by_v[v]

        # ---- Choose strictly past-only best params from videos < v (for v >= 13; before v=13 default sensible or prequential) ----
        best_g_vxy = min(range(len(gammas_vxy)), key=lambda i: cum_ll_vxy_gam[i]) if v >= 3 else 0
        best_ei_vc = min(range(len(excl_grid)), key=lambda i: cum_ll_vclr_excl[i]) if v >= 3 else 1
        # best OY/GB/IV pair params
        best_oy_ei, best_oy_bi = min(
            ((ei, bi) for ei in range(len(excl_grid)) for bi in range(len(pair_boost_grid))),
            key=lambda x: cum_ll_vclr_oy[x[0]][x[1]]
        ) if v >= 3 else (1, 2)
        # best adaptive 105-pairing params
        best_ad_ei, best_ad_pi, best_ad_bi = min(
            ((ei, pi, bi) for ei in range(len(excl_grid)) for pi in range(105) for bi in range(len(pair_boost_grid))),
            key=lambda x: cum_ll_vclr_pair[x[0]][x[1]][x[2]]
        ) if v >= 3 else (1, OYGBIV_IDX, 2)

        best_mc_li, best_mc_ci = min(
            ((li, ci) for li in range(len(mc_lam_grid)) for ci in range(len(mc_conc_grid))),
            key=lambda x: cum_ll_mc[x[0]][x[1]]
        ) if v >= 3 else (1, 2)

        best_mr_li = min(range(len(mr_lam_grid)), key=lambda i: cum_ll_mr_online[i]) if v >= 3 else 1
        best_mr_l2 = min(range(len(lag2_weights)), key=lambda i: cum_ll_mr_lag2[i]) if v >= 4 else 2
        best_mr_vlam, best_mr_vw = min(
            ((li, wi) for li in range(len(vxy_mr_lams)) for wi in range(len(vxy_mr_weights))),
            key=lambda x: cum_ll_mr_full[x[0]][x[1]]
        ) if v >= 4 else (1, 1)

        best_ei_mc = min(range(len(excl_grid)), key=lambda i: cum_ll_mclr_excl[i]) if v >= 3 else 5
        best_ad_mclr = min(
            ((ei, pi, bi) for ei in range(len(excl_grid)) for pi in range(105) for bi in range(len(pair_boost_grid))),
            key=lambda x: cum_ll_mclr_pair[x[0]][x[1]][x[2]]
        ) if v >= 3 else (5, 0, 0)

        best_w_mv = min(range(len(w_mem_grid)), key=lambda i: cum_ll_joint_mv[i]) if v >= 5 else 2
        best_w_vm = min(range(len(w_mem_grid)), key=lambda i: cum_ll_joint_vm[i]) if v >= 5 else 2

        # ---- Prepare base marginals from V1..v-1 (frozen before video v!) ----
        p_vxy_marg = [(vxy_counts[k] + 0.5) / (vxy_tot + 18.0) for k in range(36)]
        p_vc_marg = [(vclr_counts[k] + 1.0) / (vclr_tot + 7.0) for k in range(7)]
        p_mc_marg = [(mc_counts[k] + 1.0) / (mc_tot + 6.0) for k in range(6)]
        p_mr_marg = [(mr_cum_counts[k] + 1.0) / (mr_cum_tot + 6.0) for k in range(6)]
        p_mclr_marg = [(mclr_counts[k] + 1.0) / (mclr_tot + 7.0) for k in range(7)]

        # Mrow online vectors (for all lam_mr and best_mr_li)
        mr_online_vecs = [
            [(mr_tabs[li][k] + 1.0) / (mr_tots[li] + 6.0) for k in range(6)]
            for li in range(len(mr_lam_grid))
        ]
        p_mr_online_best = mr_online_vecs[best_mr_li]

        # Track seen within this video v for sequential position evaluation
        seen_vxy = [0] * 36
        seen_vc = [0] * 7
        seen_mc = [0] * 7

        vid_losses = {
            "vxy_m0": [], "vxy_m1": [],
            "vc_m0": [], "vc_excl": [], "vc_ad": [], "vc_oy": [],
            "vc_pos26_m0": [], "vc_pos26_excl": [], "vc_pos26_ad": [], "vc_pos26_oy": [],
            "mc_m0": [], "mc_m1": [], "mc_hits_m0": 0, "mc_hits_m1": 0,
            "mr_m0": [], "mr_onl": [], "mr_lag2": [], "mr_full": [],
            "mclr_m0": [], "mclr_excl": [], "mclr_ad": [],
            # Joint M|V (only strict_all) -> total on 492
            "joint_m0": [], "joint_m1_fact": [], "joint_m2_mem": [],
            # Dir A: V + M|V
            "fullA_m0": [], "fullA_m1": [], "fullA_m2": [],
            # Dir B: M + V|M
            "fullB_m0": [], "fullB_m1": [], "fullB_m2": [],
            "mem_exact_elig_mv": 0, "mem_exact_hits_mv": 0,
            "mem_exact_elig_vm": 0, "mem_exact_hits_vm": 0,
        }

        for p_idx in range(6):
            r = recs[p_idx]
            vxy = r["vxy"]
            vc = r["vclr"]
            mc = r["mx"]
            mr = r["my"]
            mclr = r["mclr"]

            # --- 1. Vxy ---
            p0_vxy = p_vxy_marg[vxy]
            # Evaluate all gammas and record prequential losses
            chosen_p_vxy_dist = None
            for gi, gam in enumerate(gammas_vxy):
                dist = normalize([p_vxy_marg[k] * (gam if seen_vxy[k] else 1.0) for k in range(36)])
                cum_ll_vxy_gam[gi] += nll(dist[vxy])
                if gi == best_g_vxy:
                    chosen_p_vxy_dist = dist
            p1_vxy = chosen_p_vxy_dist[vxy]

            # --- 2. Vclr ---
            p0_vc = p_vc_marg[vc]
            prev_vc = recs[p_idx - 1]["vclr"] if p_idx >= 1 else None
            # Update prequential Vclr learners (for pos >= 2 use excl + pairing; for pos == 1 use marginal)
            chosen_vc_excl = p0_vc
            chosen_vc_ad = p0_vc
            chosen_vc_oy = p0_vc
            if p_idx >= 1:
                for ei, ex in enumerate(excl_grid):
                    base_w = [p_vc_marg[k] * (ex if seen_vc[k] > 0 else 1.0) for k in range(7)]
                    dist_ex = normalize(base_w)
                    cum_ll_vclr_excl[ei] += nll(dist_ex[vc])
                    if ei == best_ei_vc:
                        chosen_vc_excl = dist_ex[vc]

                    # OYGBIV + 105 pairings
                    for pi in range(105):
                        partner = PAIRINGS_105[pi][prev_vc]
                        for bi, pb in enumerate(pair_boost_grid):
                            w = list(base_w)
                            if partner >= 0:
                                w[partner] *= pb
                            d = normalize(w)
                            ll_val = nll(d[vc])
                            cum_ll_vclr_pair[ei][pi][bi] += ll_val
                            if pi == OYGBIV_IDX:
                                cum_ll_vclr_oy[ei][bi] += ll_val
                            if ei == best_ad_ei and pi == best_ad_pi and bi == best_ad_bi:
                                chosen_vc_ad = d[vc]
                            if ei == best_oy_ei and pi == OYGBIV_IDX and bi == best_oy_bi:
                                chosen_vc_oy = d[vc]

            # --- 3. Mcol | Vxy ---
            p0_mc = p_mc_marg[mc]
            chosen_mc_dist = None
            for li, lam in enumerate(mc_lam_grid):
                m_vec = [(mc_marg_tabs[li][k] + 1.0) / (mc_marg_tot[li] + 6.0) for k in range(6)]
                row = mc_vxy_tabs[li][vxy]
                rt = mc_vxy_rowtot[li][vxy]
                for ci, conc in enumerate(mc_conc_grid):
                    d = [(row[k] + conc * m_vec[k]) / (rt + conc) for k in range(6)]
                    cum_ll_mc[li][ci] += nll(d[mc])
                    if li == best_mc_li and ci == best_mc_ci:
                        chosen_mc_dist = d

            # For Direction B (P(Vxy | Mcol)), we also need P(Mcol | k_vxy) for all k_vxy in 0..35
            mcol_given_all_vxy = []
            li_b, ci_b = best_mc_li, best_mc_ci
            conc_b = mc_conc_grid[ci_b]
            m_vec_b = [(mc_marg_tabs[li_b][k] + 1.0) / (mc_marg_tot[li_b] + 6.0) for k in range(6)]
            for kv in range(36):
                row_kv = mc_vxy_tabs[li_b][kv]
                rt_kv = mc_vxy_rowtot[li_b][kv]
                mcol_given_all_vxy.append([(row_kv[k] + conc_b * m_vec_b[k]) / (rt_kv + conc_b) for k in range(6)])

            # --- 4. Mrow | past, Vxy ---
            lag2_mr = by_v[v - 2][p_idx]["my"] if v >= 3 and by_v[v - 2][p_idx]["strict_xy"] else None
            if r["strict_xy"]:
                p0_mr = p_mr_marg[mr]
                for li in range(len(mr_lam_grid)):
                    cum_ll_mr_online[li] += nll(mr_online_vecs[li][mr])
                # Lag2 on top of best online
                chosen_mr_lag2_dist = None
                for wi, bw in enumerate(lag2_weights):
                    vec = list(p_mr_online_best)
                    if lag2_mr is not None:
                        vec[lag2_mr] += bw * 0.1  # smooth probability boost
                    d = normalize(vec)
                    cum_ll_mr_lag2[wi] += nll(d[mr])
                    if wi == best_mr_l2:
                        chosen_mr_lag2_dist = d
                # Decaying Vxy -> Mrow blended with lag2 model
                bw_best = lag2_weights[best_mr_l2]
                base_l2 = list(p_mr_online_best)
                if lag2_mr is not None:
                    base_l2[lag2_mr] += bw_best * 0.1
                base_l2 = normalize(base_l2)

                chosen_mr_full_dist = None
                for vli in range(len(vxy_mr_lams)):
                    row_vr = vxy_mr_tabs[vli][vxy]
                    rt_vr = vxy_mr_tots[vli][vxy]
                    v_dist = [(row_vr[k] + vxy_mr_alpha * base_l2[k]) / (rt_vr + vxy_mr_alpha) for k in range(6)]
                    for vwi, vw in enumerate(vxy_mr_weights):
                        d = [(1.0 - vw) * base_l2[k] + vw * v_dist[k] for k in range(6)]
                        cum_ll_mr_full[vli][vwi] += nll(d[mr])
                        if vli == best_mr_vlam and vwi == best_mr_vw:
                            chosen_mr_full_dist = d

            # --- 5. Mclr | past ---
            chosen_mclr_excl = None
            chosen_mclr_ad = None
            if r["strict_mclr"]:
                p0_mclr = p_mclr_marg[mclr]
                chosen_mclr_excl = p0_mclr
                chosen_mclr_ad = p0_mclr
                if p_idx >= 1:
                    prev_mc = recs[p_idx - 1]["mclr"]
                    for ei, ex in enumerate(excl_grid):
                        base_w = [p_mclr_marg[k] * (ex if seen_mc[k] > 0 else 1.0) for k in range(7)]
                        d_ex = normalize(base_w)
                        cum_ll_mclr_excl[ei] += nll(d_ex[mclr])
                        if ei == best_ei_mc:
                            chosen_mclr_excl = d_ex[mclr]
                        for pi in range(105):
                            partner = PAIRINGS_105[pi][prev_mc] if prev_mc is not None else -1
                            for bi, pb in enumerate(pair_boost_grid):
                                w = list(base_w)
                                if partner >= 0:
                                    w[partner] *= pb
                                d = normalize(w)
                                cum_ll_mclr_pair[ei][pi][bi] += nll(d[mclr])
                                if ei == best_ad_mclr[0] and pi == best_ad_mclr[1] and bi == best_ad_mclr[2]:
                                    chosen_mclr_ad = d[mclr]
                # Full 7-dim Mclr dist for joint 252-state table
                if p_idx >= 1:
                    ei_c, pi_c, bi_c = best_ad_mclr
                    ex_c = excl_grid[ei_c]
                    bw_c = [p_mclr_marg[k] * (ex_c if seen_mc[k] > 0 else 1.0) for k in range(7)]
                    prev_mc = recs[p_idx - 1]["mclr"]
                    if prev_mc is not None and PAIRINGS_105[pi_c][prev_mc] >= 0:
                        bw_c[PAIRINGS_105[pi_c][prev_mc]] *= pair_boost_grid[bi_c]
                    chosen_mclr_dist = normalize(bw_c)
                else:
                    chosen_mclr_dist = p_mclr_marg

            # --- Record V13-96 evaluations BEFORE updating history with video v ---
            if v >= 13:
                vid_losses["vxy_m0"].append(nll(p0_vxy))
                vid_losses["vxy_m1"].append(nll(p1_vxy))
                vid_losses["vc_m0"].append(nll(p0_vc))
                vid_losses["vc_excl"].append(nll(chosen_vc_excl))
                vid_losses["vc_ad"].append(nll(chosen_vc_ad))
                vid_losses["vc_oy"].append(nll(chosen_vc_oy))
                if p_idx >= 1:
                    vid_losses["vc_pos26_m0"].append(nll(p0_vc))
                    vid_losses["vc_pos26_excl"].append(nll(chosen_vc_excl))
                    vid_losses["vc_pos26_ad"].append(nll(chosen_vc_ad))
                    vid_losses["vc_pos26_oy"].append(nll(chosen_vc_oy))
                vid_losses["mc_m0"].append(nll(p0_mc))
                vid_losses["mc_m1"].append(nll(chosen_mc_dist[mc]))
                if mc == max(range(6), key=lambda k: p_mc_marg[k]):
                    vid_losses["mc_hits_m0"] += 1
                if mc == max(range(6), key=lambda k: chosen_mc_dist[k]):
                    vid_losses["mc_hits_m1"] += 1
                if r["strict_xy"]:
                    vid_losses["mr_m0"].append(nll(p0_mr))
                    vid_losses["mr_onl"].append(nll(p_mr_online_best[mr]))
                    vid_losses["mr_lag2"].append(nll(chosen_mr_lag2_dist[mr]))
                    vid_losses["mr_full"].append(nll(chosen_mr_full_dist[mr]))
                if r["strict_mclr"]:
                    vid_losses["mclr_m0"].append(nll(p0_mclr))
                    vid_losses["mclr_excl"].append(nll(chosen_mclr_excl))
                    vid_losses["mclr_ad"].append(nll(chosen_mclr_ad))

            # --- Joint 252-state M | V and V | M with Exact Repeat Memory ---
            if r["strict_all"]:
                v_id = r["v_id"]
                m_id = r["m_id"]
                # M0 joint (product of empirical past marginals)
                p0_m_joint = p0_mc * p0_mr * p0_mclr
                p0_v_joint = p0_vxy * p0_vc

                # Factorized P(M | V)
                p1_m_vec = [0.0] * 252
                for kmc in range(6):
                    pmc_v = chosen_mc_dist[kmc]
                    for kmr in range(6):
                        pmr_v = chosen_mr_full_dist[kmr]
                        base_idx = (kmc * 6 + kmr) * 7
                        for kmcl in range(7):
                            p1_m_vec[base_idx + kmcl] = pmc_v * pmr_v * chosen_mclr_dist[kmcl]

                # Exact repeat memory P_mem(M | V_seen)
                cnt_v = seen_v_cnt[v_id]
                if cnt_v > 0:
                    row_vm = seen_v_to_m[v_id]
                    # Empirical match distribution smoothed slightly? Pure empirical (row_vm[k]/cnt_v) blended with factorized!
                    p_mem_m = [row_vm[k] / cnt_v for k in range(252)]
                    for wi, w in enumerate(w_mem_grid):
                        p_blend = (1.0 - w) * p1_m_vec[m_id] + w * p_mem_m[m_id]
                        cum_ll_joint_mv[wi] += nll(p_blend)
                    w_mv = w_mem_grid[best_w_mv]
                    p2_m = (1.0 - w_mv) * p1_m_vec[m_id] + w_mv * p_mem_m[m_id]
                    if v >= 13:
                        vid_losses["mem_exact_elig_mv"] += 1
                        if row_vm[m_id] > 0:
                            vid_losses["mem_exact_hits_mv"] += 1
                else:
                    p2_m = p1_m_vec[m_id]
                p1_m = p1_m_vec[m_id]

                # Direction B: Factorized P(V | M)
                # P(Vxy | Mcol, within-vid seen Vxy) propto P(Mcol | Vxy) * P_excl(Vxy)
                p_vxy_g_mc = normalize([mcol_given_all_vxy[kv][mc] * chosen_p_vxy_dist[kv] for kv in range(36)])
                # Vclr dist used by OY/GB/IV causal model (or adaptive)
                if p_idx >= 1:
                    bw_vc = [p_vc_marg[k] * (excl_grid[best_oy_ei] if seen_vc[k] > 0 else 1.0) for k in range(7)]
                    part_vc = OYGBIV_MAP[prev_vc]
                    if part_vc >= 0:
                        bw_vc[part_vc] *= pair_boost_grid[best_oy_bi]
                    p_vc_dist = normalize(bw_vc)
                else:
                    p_vc_dist = p_vc_marg
                p1_v_vec = [0.0] * 252
                for kv in range(36):
                    pv = p_vxy_g_mc[kv]
                    b_idx = kv * 7
                    for kvc in range(7):
                        p1_v_vec[b_idx + kvc] = pv * p_vc_dist[kvc]
                cnt_m = seen_m_cnt[m_id]
                if cnt_m > 0:
                    row_mv = seen_m_to_v[m_id]
                    p_mem_v = [row_mv[k] / cnt_m for k in range(252)]
                    for wi, w in enumerate(w_mem_grid):
                        p_blend = (1.0 - w) * p1_v_vec[v_id] + w * p_mem_v[v_id]
                        cum_ll_joint_vm[wi] += nll(p_blend)
                    w_vm = w_mem_grid[best_w_vm]
                    p2_v = (1.0 - w_vm) * p1_v_vec[v_id] + w_vm * p_mem_v[v_id]
                    if v >= 13:
                        vid_losses["mem_exact_elig_vm"] += 1
                        if row_mv[v_id] > 0:
                            vid_losses["mem_exact_hits_vm"] += 1
                else:
                    p2_v = p1_v_vec[v_id]
                p1_v = p1_v_vec[v_id]

                if v >= 13:
                    # Joint M|V alone
                    vid_losses["joint_m0"].append(nll(p0_m_joint))
                    vid_losses["joint_m1_fact"].append(nll(p1_m))
                    vid_losses["joint_m2_mem"].append(nll(p2_m))
                    # Full 6-tuple Dir A: P(V) * P(M|V)
                    vid_losses["fullA_m0"].append(nll(p0_v_joint * p0_m_joint))
                    vid_losses["fullA_m1"].append(nll(p1_vxy * chosen_vc_oy * p1_m))
                    vid_losses["fullA_m2"].append(nll(p1_vxy * chosen_vc_oy * p2_m))
                    # Full 6-tuple Dir B: P(M) * P(V|M)
                    p1_m_prior = chosen_mr_full_dist[mr] * chosen_mclr_dist[mclr] * p_mc_marg[mc]
                    vid_losses["fullB_m0"].append(nll(p0_m_joint * p0_v_joint))
                    vid_losses["fullB_m1"].append(nll(p1_m_prior * p1_v))
                    vid_losses["fullB_m2"].append(nll(p1_m_prior * p2_v))

            # Update within-video seen trackers
            seen_vxy[vxy] += 1
            seen_vc[vc] += 1
            if mclr is not None:
                seen_mc[mclr] += 1

        if v >= 13:
            per_vid[v] = vid_losses

        # ---- End-of-video updates (strictly after video v is completely predicted!) ----
        # First decay exponentially-weighted tables once per video
        for li, lam in enumerate(mc_lam_grid):
            if lam < 1.0:
                for kv in range(36):
                    row = mc_vxy_tabs[li][kv]
                    for k in range(6):
                        row[k] *= lam
                    mc_vxy_rowtot[li][kv] *= lam
                for k in range(6):
                    mc_marg_tabs[li][k] *= lam
                mc_marg_tot[li] *= lam

        for li, lam in enumerate(mr_lam_grid):
            if lam < 1.0:
                for k in range(6):
                    mr_tabs[li][k] *= lam
                mr_tots[li] *= lam

        for li, lam in enumerate(vxy_mr_lams):
            if lam < 1.0:
                for kv in range(36):
                    row = vxy_mr_tabs[li][kv]
                    for k in range(6):
                        row[k] *= lam
                    vxy_mr_tots[li][kv] *= lam

        for r in recs:
            vxy_counts[r["vxy"]] += 1.0
            vxy_tot += 1.0
            vclr_counts[r["vclr"]] += 1.0
            vclr_tot += 1.0
            mc_counts[r["mx"]] += 1.0
            mc_tot += 1.0
            for li in range(len(mc_lam_grid)):
                mc_vxy_tabs[li][r["vxy"]][r["mx"]] += 1.0
                mc_vxy_rowtot[li][r["vxy"]] += 1.0
                mc_marg_tabs[li][r["mx"]] += 1.0
                mc_marg_tot[li] += 1.0
            if r["strict_xy"]:
                mr_cum_counts[r["my"]] += 1.0
                mr_cum_tot += 1.0
                for li in range(len(mr_lam_grid)):
                    mr_tabs[li][r["my"]] += 1.0
                    mr_tots[li] += 1.0
                for li in range(len(vxy_mr_lams)):
                    vxy_mr_tabs[li][r["vxy"]][r["my"]] += 1.0
                    vxy_mr_tots[li][r["vxy"]] += 1.0
            if r["strict_mclr"]:
                mclr_counts[r["mclr"]] += 1.0
                mclr_tot += 1.0
            if r["strict_all"]:
                seen_v_to_m[r["v_id"]][r["m_id"]] += 1
                seen_v_cnt[r["v_id"]] += 1
                seen_m_to_v[r["m_id"]][r["v_id"]] += 1
                seen_m_cnt[r["m_id"]] += 1

    return per_vid


def summarize_paired_boot(per_vid, vids, key_base, key_cand, rng, n_boot=2000):
    # Sum losses & counts per video for block bootstrap over videos
    v_pairs = []
    tot_b = 0.0
    tot_c = 0.0
    tot_n = 0
    for v in vids:
        lb = per_vid[v][key_base]
        lc = per_vid[v][key_cand]
        assert len(lb) == len(lc)
        sb = sum(lb)
        sc = sum(lc)
        n = len(lb)
        if n > 0:
            v_pairs.append((sb, sc, n))
            tot_b += sb
            tot_c += sc
            tot_n += n
    mean_b = tot_b / tot_n
    mean_c = tot_c / tot_n
    gain = mean_b - mean_c
    nv = len(v_pairs)
    gains = []
    for _ in range(n_boot):
        bs = 0.0
        cs = 0.0
        ns = 0
        for _j in range(nv):
            sb, sc, n = v_pairs[rng.randrange(nv)]
            bs += sb
            cs += sc
            ns += n
        gains.append((bs - cs) / ns)
    gains.sort()
    mu = sum(gains) / n_boot
    sd = math.sqrt(sum((x - mu) ** 2 for x in gains) / n_boot)
    z = gain / sd if sd > 1e-12 else 0.0
    return {
        "n_events": tot_n,
        "n_videos": nv,
        "base_bits": mean_b,
        "cand_bits": mean_c,
        "gain_bits": gain,
        "boot_se": sd,
        "z": z,
        "ci95": [gains[int(0.025 * n_boot)], gains[int(0.975 * n_boot)]],
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v = load_by_video()
    per_vid = run_unified_causal(by_v)

    v_all = list(range(13, 97))
    v_early = list(range(13, 37))
    v_late = list(range(37, 97))

    comparisons = [
        ("Vxy_excl_vs_M0", "vxy_m0", "vxy_m1"),
        ("Vclr_all6_excl_vs_M0", "vc_m0", "vc_excl"),
        ("Vclr_all6_ad_vs_M0", "vc_m0", "vc_ad"),
        ("Vclr_all6_OYGBIV_vs_M0", "vc_m0", "vc_oy"),
        ("Vclr_pos26_excl_vs_M0", "vc_pos26_m0", "vc_pos26_excl"),
        ("Vclr_pos26_ad_vs_M0", "vc_pos26_m0", "vc_pos26_ad"),
        ("Vclr_pos26_OYGBIV_vs_M0", "vc_pos26_m0", "vc_pos26_oy"),
        ("Mcol_given_Vxy_vs_M0", "mc_m0", "mc_m1"),
        ("Mrow_online_vs_M0", "mr_m0", "mr_onl"),
        ("Mrow_lag2_vs_online", "mr_onl", "mr_lag2"),
        ("Mrow_full_VxyLag2_vs_online", "mr_onl", "mr_full"),
        ("Mrow_full_vs_M0", "mr_m0", "mr_full"),
        ("Mclr_excl_vs_M0", "mclr_m0", "mclr_excl"),
        ("Mclr_ad_vs_M0", "mclr_m0", "mclr_ad"),
        ("Joint_M_given_V_fact_vs_M0", "joint_m0", "joint_m1_fact"),
        ("Joint_M_given_V_mem_vs_fact", "joint_m1_fact", "joint_m2_mem"),
        ("Joint_M_given_V_mem_vs_M0", "joint_m0", "joint_m2_mem"),
        ("Full_6tuple_DirA_fact_vs_M0", "fullA_m0", "fullA_m1"),
        ("Full_6tuple_DirA_mem_vs_fact", "fullA_m1", "fullA_m2"),
        ("Full_6tuple_DirA_mem_vs_M0", "fullA_m0", "fullA_m2"),
        ("Full_6tuple_DirB_fact_vs_M0", "fullB_m0", "fullB_m1"),
        ("Full_6tuple_DirB_mem_vs_fact", "fullB_m1", "fullB_m2"),
        ("Full_6tuple_DirB_mem_vs_M0", "fullB_m0", "fullB_m2"),
    ]

    summary = {"V13-96": {}, "V13-36": {}, "V37-96": {}}
    for era_name, vids in [("V13-96", v_all), ("V13-36", v_early), ("V37-96", v_late)]:
        for label, kb, kc in comparisons:
            summary[era_name][label] = summarize_paired_boot(per_vid, vids, kb, kc, rng, n_boot=2000)

    # Raw uniform baseline bits per 6-tuple = log2(36 * 7 * 36 * 7)
    uniform_bits = math.log2(36 * 7 * 36 * 7)
    mem_stats = {
        "V13-96_mv_elig": sum(per_vid[v]["mem_exact_elig_mv"] for v in v_all),
        "V13-96_mv_hits": sum(per_vid[v]["mem_exact_hits_mv"] for v in v_all),
        "V13-96_vm_elig": sum(per_vid[v]["mem_exact_elig_vm"] for v in v_all),
        "V13-96_vm_hits": sum(per_vid[v]["mem_exact_hits_vm"] for v in v_all),
        "V13-96_mc_hits_m0": sum(per_vid[v]["mc_hits_m0"] for v in v_all),
        "V13-96_mc_hits_m1": sum(per_vid[v]["mc_hits_m1"] for v in v_all),
    }

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "uniform_full_6tuple_bits": uniform_bits, "elapsed_s": elapsed},
        "mem_and_hit_stats": mem_stats,
        "summary": summary,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 3 done in {elapsed:.2f}s | Uniform 6-tuple={uniform_bits:.4f} bits")
    print(f"Stats: {mem_stats}")
    for era in ["V13-96", "V13-36", "V37-96"]:
        print(f"\n=== {era} ===")
        for label, _, _ in comparisons:
            r = summary[era][label]
            print(f"  {label:30s} (n={r['n_events']}): base={r['base_bits']:.4f} -> cand={r['cand_bits']:.4f} | gain={r['gain_bits']:+.5f} z={r['z']:+.2f} CI=[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()

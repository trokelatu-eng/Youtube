#!/usr/bin/env python3
"""
Round 16 Track 1: V85-96 Vxy -> Mcol Anomaly, Exact Changepoint #3 Scan,
720 Mcol-Permutation / 288 D4*shift Key-Change Search, Per-Cell Drift & Overdispersion.
Deterministic seed 20261243; strictly read-only on validation data.
"""
import itertools
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261243
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round16/arcus_r16_track1_results.json"

COLS = "ABCDEF"
CLRS = "ROYGBIV"


def parse_xy(s):
    return COLS.index(s[0]), int(s[1]) - 1


def load_records():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = []
    for r in raw["records"]:
        vx, vy = parse_xy(r["visual"])
        mx, my = parse_xy(r["morse"])
        vclr = CLRS.index(r["visual"][2])
        mc_char = r["morse"][2]
        st_mc = r["morse_character_statuses"][2]
        mclr = CLRS.index(mc_char) if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLRS) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        recs.append({
            "v": r["video"],
            "p": r["position"],
            "vx": vx,
            "vy": vy,
            "vxy": vx * 6 + vy,
            "mx": mx,
            "my": my if strict_xy else None,
            "vclr": vclr,
            "mclr": mclr,
            "strict_xy": strict_xy,
            "strict_mclr": (mclr is not None),
        })
    return recs


def binom_2dll(k1, n1, k2, n2):
    n = n1 + n2
    k = k1 + k2
    if k == 0 or k == n:
        return 0.0
    p0 = k / n
    ll0 = k * math.log(p0) + (n - k) * math.log(1.0 - p0)
    ll1 = 0.0
    if 0 < k1 < n1:
        p1 = k1 / n1
        ll1 += k1 * math.log(p1) + (n1 - k1) * math.log(1.0 - p1)
    if 0 < k2 < n2:
        p2 = k2 / n2
        ll1 += k2 * math.log(p2) + (n2 - k2) * math.log(1.0 - p2)
    return 2.0 * (ll1 - ll0)


def changepoint_scan(hits_per_vid, rng, start_idx=5, end_idx=90, v_offset=1, n_perm=1000):
    """hits_per_vid: list of integers in 0..6 for contiguous videos."""
    nv = len(hits_per_vid)
    tot_h = sum(hits_per_vid)
    tot_n = nv * 6

    def scan_max(arr):
        pref = 0
        best_dll = -1.0
        best_s = -1
        best_diff = -1.0
        best_sd = -1
        # s_local is split count of videos on left (1..nv-1), constrained to start_idx..end_idx
        for s in range(start_idx, end_idx + 1):
            pass
        # Compute prefix sums cleanly
        ps = [0]
        for x in arr:
            ps.append(ps[-1] + x)
        for s in range(start_idx, end_idx + 1):
            k1 = ps[s]
            n1 = s * 6
            k2 = tot_h - k1
            n2 = tot_n - n1
            dll = binom_2dll(k1, n1, k2, n2)
            diff = (k1 / n1) - (k2 / n2)
            if dll > best_dll:
                best_dll = dll
                best_s = s
            if diff > best_diff:
                best_diff = diff
                best_sd = s
        return best_dll, best_s, best_diff, best_sd

    obs_dll, obs_s, obs_diff, obs_sd = scan_max(hits_per_vid)
    null_dll = []
    null_diff = []
    arr = list(hits_per_vid)
    for _ in range(n_perm):
        rng.shuffle(arr)
        d1, _, df1, _ = scan_max(arr)
        null_dll.append(d1)
        null_diff.append(df1)

    mu_d = sum(null_dll) / n_perm
    sd_d = math.sqrt(sum((x - mu_d) ** 2 for x in null_dll) / n_perm)
    p_dll = (1 + sum(1 for x in null_dll if x >= obs_dll)) / (n_perm + 1)

    mu_f = sum(null_diff) / n_perm
    sd_f = math.sqrt(sum((x - mu_f) ** 2 for x in null_diff) / n_perm)
    p_diff = (1 + sum(1 for x in null_diff if x >= obs_diff)) / (n_perm + 1)

    return {
        "n_videos": nv,
        "v_range": [v_offset, v_offset + nv - 1],
        "obs_max_2dll": obs_dll,
        "split_after_video_2dll": v_offset + obs_s - 1,
        "left_rate": sum(hits_per_vid[:obs_s]) / (6 * obs_s),
        "right_rate": sum(hits_per_vid[obs_s:]) / (6 * (nv - obs_s)),
        "z_2dll": (obs_dll - mu_d) / sd_d if sd_d > 1e-12 else 0.0,
        "max_p_2dll": p_dll,
        "obs_max_drop": obs_diff,
        "split_after_video_drop": v_offset + obs_sd - 1,
        "z_drop": (obs_diff - mu_f) / sd_f if sd_f > 1e-12 else 0.0,
        "max_p_drop": p_diff,
    }


def build_d4_shifts():
    """All 288 D4 * (6x6 torus shift) mappings on 0..35."""
    transforms = []
    for swap in (False, True):
        for rx in (False, True):
            for ry in (False, True):
                for sx in range(6):
                    for sy in range(6):
                        mp = []
                        for x in range(6):
                            for y in range(6):
                                nx, ny = (y, x) if swap else (x, y)
                                if rx:
                                    nx = 5 - nx
                                if ry:
                                    ny = 5 - ny
                                nx = (nx + sx) % 6
                                ny = (ny + sy) % 6
                                mp.append(nx * 6 + ny)
                        transforms.append(((swap, rx, ry, sx, sy), mp))
    return transforms


def key_change_search(train_recs, test_recs, label, d4_list, rng, n_perm=500):
    """Train conc=4.0 P(Mcol | Vxy) on V01-72; test 720 Mcol perms and 288 D4*shifts on test_recs."""
    n_te = len(test_recs)
    # Build V01-72 probability table conc=4.0
    mc_marg = [0] * 6
    tab = [[0] * 6 for _ in range(36)]
    row_tot = [0] * 36
    for r in train_recs:
        mc_marg[r["mx"]] += 1
        tab[r["vxy"]][r["mx"]] += 1
        row_tot[r["vxy"]] += 1
    n_tr = len(train_recs)
    marg_p = [(mc_marg[k] + 1.0) / (n_tr + 6.0) for k in range(6)]
    probs = []
    modes = []
    logp = []
    conc = 4.0
    for v in range(36):
        pv = [(tab[v][k] + conc * marg_p[k]) / (row_tot[v] + conc) for k in range(6)]
        probs.append(pv)
        modes.append(max(range(6), key=lambda k: pv[k]))
        logp.append([-math.log2(x) for x in pv])

    te_vxy = [r["vxy"] for r in test_recs]
    te_mc = [r["mx"] for r in test_recs]

    # 1. Identity performance
    id_hits = sum(1 for v, c in zip(te_vxy, te_mc) if modes[v] == c)
    id_ll = sum(logp[v][c] for v, c in zip(te_vxy, te_mc)) / n_te

    # 2. All 720 Mcol permutations pi: score pred mode -> pi[mode] vs actual mc (or logp[v][inv_pi[c]])
    perms_720 = list(itertools.permutations(range(6)))

    def eval_720(mc_vec):
        # Build 6x6 confusion C[pred_mode, actual_mc] and sum_logp[k_perm_slot]
        # Wait: logp depends on individual cell vxy, so also build N_vm[vxy][mc] (36x6)
        C = [[0] * 6 for _ in range(6)]
        N_vm = [[0] * 6 for _ in range(36)]
        for v, c in zip(te_vxy, mc_vec):
            C[modes[v]][c] += 1
            N_vm[v][c] += 1
        # Evaluate all 720 perms for hits and log-loss
        best_h = -1
        best_h_pi = None
        best_ll = 1e9
        best_ll_pi = None
        # Flatten non-zero C entries and cell distributions
        nz_cells = [(v, c, N_vm[v][c]) for v in range(36) for c in range(6) if N_vm[v][c] > 0]
        #Wait for ll, for perm pi applied to actual mc -> inv_pi[mc], or pred[vxy] -> pi(Mcol):
        # Sum over (v, c) of N_vm[v][c] * logp[v][pi[c]]
        # Actually group by (c) marginal? No, 36*6=216 pairs max! Precompute cost_col[c_orig][c_mapped] = sum_v N_vm[v][c_orig] * logp[v][c_mapped] (6x6 matrix!)
        ll_mat = [[0.0] * 6 for _ in range(6)]
        for c_orig in range(6):
            for c_map in range(6):
                ll_mat[c_orig][c_map] = sum(N_vm[v][c_orig] * logp[v][c_map] for v in range(36))
        for pi in perms_720:
            # Map actual c -> pi[c]
            h = C[pi[0]][0] + C[pi[1]][1] + C[pi[2]][2] + C[pi[3]][3] + C[pi[4]][4] + C[pi[5]][5]
            if h > best_h:
                best_h = h
                best_h_pi = pi
            ll = (ll_mat[0][pi[0]] + ll_mat[1][pi[1]] + ll_mat[2][pi[2]] +
                  ll_mat[3][pi[3]] + ll_mat[4][pi[4]] + ll_mat[5][pi[5]]) / n_te
            if ll < best_ll:
                best_ll = ll
                best_ll_pi = pi
        return best_h, best_h_pi, best_ll, best_ll_pi

    obs_720_h, obs_720_hpi, obs_720_ll, obs_720_lpi = eval_720(te_mc)

    # 3. All 288 D4*shift transforms of Vxy
    def eval_288(mc_vec):
        # Precompute list of (te_vxy[i], mc_vec[i]) pairs aggregated
        pairs = Counter(zip(te_vxy, mc_vec)).items()
        best_h = -1
        best_hp = None
        best_ll = 1e9
        best_lp = None
        for params, mp in d4_list:
            h = 0
            ll = 0.0
            for (v, c), cnt in pairs:
                tv = mp[v]
                if modes[tv] == c:
                    h += cnt
                ll += cnt * logp[tv][c]
            ll /= n_te
            if h > best_h:
                best_h = h
                best_hp = params
            if ll < best_ll:
                best_ll = ll
                best_lp = params
        return best_h, best_hp, best_ll, best_lp

    obs_288_h, obs_288_hp, obs_288_ll, obs_288_lp = eval_288(te_mc)

    # Null permutations of te_mc
    null_720_h = []
    null_288_h = []
    null_720_ll = []
    null_288_ll = []
    perm_mc = list(te_mc)
    for _ in range(n_perm):
        rng.shuffle(perm_mc)
        bh1, _, bl1, _ = eval_720(perm_mc)
        bh2, _, bl2, _ = eval_288(perm_mc)
        null_720_h.append(bh1)
        null_720_ll.append(bl1)
        null_288_h.append(bh2)
        null_288_ll.append(bl2)

    def summ_max(obs, nulls, higher_better=True):
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        if higher_better:
            z = (obs - mu) / sd if sd > 1e-12 else 0.0
            p = (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)
        else:
            z = (mu - obs) / sd if sd > 1e-12 else 0.0
            p = (1 + sum(1 for x in nulls if x <= obs)) / (n_perm + 1)
        return {"obs": obs, "null_mean": mu, "null_std": sd, "z": z, "p": p}

    return {
        "label": label,
        "n_test": n_te,
        "identity": {"hits": id_hits, "acc": id_hits / n_te, "ll": id_ll},
        "mcol_720_perms": {
            "best_hits": summ_max(obs_720_h, null_720_h, True),
            "best_hits_acc": obs_720_h / n_te,
            "best_hits_pi": "".join(COLS[k] for k in obs_720_hpi),
            "best_ll": summ_max(obs_720_ll, null_720_ll, False),
            "best_ll_pi": "".join(COLS[k] for k in obs_720_lpi),
        },
        "d4_shift_288": {
            "best_hits": summ_max(obs_288_h, null_288_h, True),
            "best_hits_acc": obs_288_h / n_te,
            "best_hits_params": obs_288_hp,
            "best_ll": summ_max(obs_288_ll, null_288_ll, False),
            "best_ll_params": obs_288_lp,
        },
    }


def mi_perm_discrete(xs, ys, Kx, Ky, rng, n_perm=500):
    n = len(xs)
    def calc_mi(y_arr):
        cx = [0] * Kx
        cy = [0] * Ky
        cxy = [[0] * Ky for _ in range(Kx)]
        for x, y in zip(xs, y_arr):
            cx[x] += 1
            cy[y] += 1
            cxy[x][y] += 1
        mi = 0.0
        for x in range(Kx):
            if cx[x] == 0:
                continue
            for y in range(Ky):
                if cxy[x][y] > 0:
                    mi += (cxy[x][y] / n) * math.log2((cxy[x][y] * n) / (cx[x] * cy[y]))
        return mi
    obs = calc_mi(ys)
    perm_y = list(ys)
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(perm_y)
        nulls.append(calc_mi(perm_y))
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    z = (obs - mu) / sd if sd > 1e-12 else 0.0
    p = (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)
    return {"n": n, "obs_bits": obs, "null_mean": mu, "z": z, "p": p}


def per_cell_drift(by_v, split_v, rng, n_perm=500):
    """Compare Mcol distribution per Vxy cell for v <= split_v vs v > split_v against video-label shuffles."""
    all_vs = list(range(1, 97))
    n_early = split_v
    # Precompute per-video cell x mcol counts for speed
    vid_cell_mc = []
    for v in all_vs:
        items = [(r["vxy"], r["mx"]) for r in by_v[v]]
        vid_cell_mc.append(items)

    def eval_split(early_idxs):
        e_set = set(early_idxs)
        tab_e = [[0] * 6 for _ in range(36)]
        tab_l = [[0] * 6 for _ in range(36)]
        tot_e = [0] * 36
        tot_l = [0] * 36
        for vi, items in enumerate(vid_cell_mc):
            if vi in e_set:
                for cell, mc in items:
                    tab_e[cell][mc] += 1
                    tot_e[cell] += 1
            else:
                for cell, mc in items:
                    tab_l[cell][mc] += 1
                    tot_l[cell] += 1
        chi2 = 0.0
        w_jsd = 0.0
        n_both = 0
        cell_details = []
        for cell in range(36):
            ne, nl = tot_e[cell], tot_l[cell]
            nt = ne + nl
            if ne == 0 or nl == 0:
                continue
            n_both += nt
            # Chi2 on 2x6 cell table
            c_stat = 0.0
            jsd = 0.0
            for k in range(6):
                ce, cl = tab_e[cell][k], tab_l[cell][k]
                ct = ce + cl
                if ct > 0:
                    ee = ct * ne / nt
                    el = ct * nl / nt
                    c_stat += (ce - ee) ** 2 / ee + (cl - el) ** 2 / el
                    pe = ce / ne
                    pl = cl / nl
                    pm = 0.5 * (pe + pl)
                    if pe > 0:
                        jsd += 0.5 * pe * math.log2(pe / pm)
                    if pl > 0:
                        jsd += 0.5 * pl * math.log2(pl / pm)
            chi2 += c_stat
            # Weight JSD by harmonic-ish pair sample size (ne*nl/nt)
            w_jsd += (ne * nl / nt) * jsd
            cell_details.append((c_stat, cell, ne, nl, tab_e[cell], tab_l[cell]))
        cell_details.sort(reverse=True)
        return chi2, w_jsd, cell_details

    early_obs = list(range(n_early))
    obs_chi2, obs_wjsd, details = eval_split(early_obs)

    null_chi2 = []
    null_wjsd = []
    idxs = list(range(96))
    for _ in range(n_perm):
        rng.shuffle(idxs)
        c2, wj, _ = eval_split(idxs[:n_early])
        null_chi2.append(c2)
        null_wjsd.append(wj)

    def summ(obs, nulls):
        mu = sum(nulls) / n_perm
        sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
        return {"obs": obs, "null_mean": mu, "null_std": sd, "z": (obs - mu) / sd if sd > 1e-12 else 0.0,
                "p": (1 + sum(1 for x in nulls if x >= obs)) / (n_perm + 1)}

    top_cells = []
    for c_stat, cell, ne, nl, te, tl in details[:8]:
        vx, vy = cell // 6, cell % 6
        me = max(range(6), key=lambda k: te[k])
        ml = max(range(6), key=lambda k: tl[k])
        top_cells.append({
            "cell": f"{COLS[vx]}{vy+1}",
            "chi2": c_stat,
            "n_early": ne, "n_late": nl,
            "early_mode": f"{COLS[me]}({te[me]}/{ne})",
            "late_mode": f"{COLS[ml]}({tl[ml]}/{nl})",
            "early_counts": te, "late_counts": tl,
        })
    return {
        "split": f"V01-{split_v:02d}_vs_V{split_v+1:02d}-96",
        "sum_chi2": summ(obs_chi2, null_chi2),
        "weighted_jsd": summ(obs_wjsd, null_wjsd),
        "top8_shifted_cells": top_cells,
    }


def overdispersion_test(by_v, lovo_probs, vids, label, rng, n_sim=1000):
    """Test whether per-video hit count H_v shows excess variance / H_v<=1 videos vs Poisson-Binomial."""
    obs_h = []
    p_vecs = []
    for v in vids:
        hv = 0
        pvec = []
        for r in by_v[v]:
            mode_mc, p_mode, hit = lovo_probs[(v, r["p"])]
            hv += hit
            pvec.append(p_mode)
        obs_h.append(hv)
        p_vecs.append(pvec)
    nv = len(vids)
    obs_mean = sum(obs_h) / nv
    obs_var = sum((x - obs_mean) ** 2 for x in obs_h) / nv
    obs_le1 = sum(1 for x in obs_h if x <= 1)
    obs_ge5 = sum(1 for x in obs_h if x >= 5)

    exp_var_analytic = sum(sum(p * (1.0 - p) for p in pv) for pv in p_vecs) / nv
    # Exact Monte Carlo from Poisson-Binomial probabilities
    sim_vars = []
    sim_le1 = []
    sim_ge5 = []
    for _ in range(n_sim):
        hs = []
        for pv in p_vecs:
            h = sum(1 for p in pv if rng.random() < p)
            hs.append(h)
        m = sum(hs) / nv
        sim_vars.append(sum((x - m) ** 2 for x in hs) / nv)
        sim_le1.append(sum(1 for x in hs if x <= 1))
        sim_ge5.append(sum(1 for x in hs if x >= 5))

    mu_v = sum(sim_vars) / n_sim
    sd_v = math.sqrt(sum((x - mu_v) ** 2 for x in sim_vars) / n_sim)
    return {
        "label": label,
        "n_videos": nv,
        "obs_mean_hits_per_vid": obs_mean,
        "obs_var": obs_var,
        "analytic_pb_var": exp_var_analytic,
        "sim_pb_var_mean": mu_v,
        "z_var": (obs_var - mu_v) / sd_v if sd_v > 1e-12 else 0.0,
        "p_high_var": (1 + sum(1 for x in sim_vars if x >= obs_var)) / (n_sim + 1),
        "obs_le1": obs_le1,
        "sim_le1_mean": sum(sim_le1) / n_sim,
        "p_high_le1": (1 + sum(1 for x in sim_le1 if x >= obs_le1)) / (n_sim + 1),
        "obs_ge5": obs_ge5,
        "sim_ge5_mean": sum(sim_ge5) / n_sim,
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    recs = load_records()
    by_v = defaultdict(list)
    for r in recs:
        by_v[r["v"]].append(r)

    # Precompute LOVO Vxy -> Mcol for all 96 videos (n=576)
    tot_tab = [[0] * 6 for _ in range(36)]
    tot_row = [0] * 36
    for r in recs:
        tot_tab[r["vxy"]][r["mx"]] += 1
        tot_row[r["vxy"]] += 1

    hits_per_vid = []
    ll_per_vid = []
    lovo_probs = {}
    for v in range(1, 97):
        v_recs = sorted(by_v[v], key=lambda r: r["p"])
        v_sub = Counter((r["vxy"], r["mx"]) for r in v_recs)
        v_rtot = Counter(r["vxy"] for r in v_recs)
        h = 0
        ll_sum = 0.0
        for r in v_recs:
            vxy, mc = r["vxy"], r["mx"]
            rn = tot_row[vxy] - v_rtot[vxy]
            cts = [tot_tab[vxy][k] - v_sub[(vxy, k)] for k in range(6)]
            probs = [(cts[k] + 1.0) / (rn + 6.0) for k in range(6)]
            mode_k = max(range(6), key=lambda k: probs[k])
            hit = 1 if mode_k == mc else 0
            h += hit
            ll_sum += -math.log2(probs[mc])
            lovo_probs[(v, r["p"])] = (mode_k, probs[mode_k], hit)
        hits_per_vid.append(h)
        ll_per_vid.append(ll_sum / 6.0)

    # 1. Changepoint scans
    cp_all = changepoint_scan(hits_per_vid, rng, start_idx=6, end_idx=90, v_offset=1, n_perm=1000)
    cp_late = changepoint_scan(hits_per_vid[36:], rng, start_idx=6, end_idx=54, v_offset=37, n_perm=1000)

    # 2. Key-change search (train V01-72)
    tr_v01_72 = [r for r in recs if r["v"] <= 72]
    d4_list = build_d4_shifts()
    kc_scans = {
        "V85-96": key_change_search(tr_v01_72, [r for r in recs if r["v"] >= 85], "V85-96", d4_list, rng, 500),
        "V85-94": key_change_search(tr_v01_72, [r for r in recs if 85 <= r["v"] <= 94], "V85-94", d4_list, rng, 500),
        "V73-96": key_change_search(tr_v01_72, [r for r in recs if r["v"] >= 73], "V73-96", d4_list, rng, 500),
    }

    # Check if Vxy in V85-96 maps to Mrow, Mclr, or Vclr
    v85_96 = [r for r in recs if r["v"] >= 85]
    v85_96_sxy = [r for r in v85_96 if r["strict_xy"]]
    v85_96_smc = [r for r in v85_96 if r["strict_mclr"]]
    v85_other_mi = {
        "Vxy_to_Mcol_all72": mi_perm_discrete([r["vxy"] for r in v85_96], [r["mx"] for r in v85_96], 36, 6, rng),
        "Vxy_to_Mrow_strict71": mi_perm_discrete([r["vxy"] for r in v85_96_sxy], [r["my"] for r in v85_96_sxy], 36, 6, rng),
        "Vxy_to_Mclr_strict71": mi_perm_discrete([r["vxy"] for r in v85_96_smc], [r["mclr"] for r in v85_96_smc], 36, 7, rng),
        "Vxy_to_Vclr_all72": mi_perm_discrete([r["vxy"] for r in v85_96], [r["vclr"] for r in v85_96], 36, 7, rng),
    }

    # 3. Per-cell drift
    drifts = {
        "V60": per_cell_drift(by_v, 60, rng, n_perm=500),
        "V72": per_cell_drift(by_v, 72, rng, n_perm=500),
        "V84": per_cell_drift(by_v, 84, rng, n_perm=500),
    }

    # 4. Overdispersion tests
    overdisp = {
        "V01-96": overdispersion_test(by_v, lovo_probs, list(range(1, 97)), "V01-96", rng, 1000),
        "V01-72": overdispersion_test(by_v, lovo_probs, list(range(1, 73)), "V01-72", rng, 1000),
        "V37-72": overdispersion_test(by_v, lovo_probs, list(range(37, 73)), "V37-72", rng, 1000),
    }

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_all": len(recs), "n_strict_xy": sum(1 for r in recs if r["strict_xy"]), "elapsed_s": elapsed},
        "hits_per_vid_V01_96": hits_per_vid,
        "changepoint_V01_96": cp_all,
        "changepoint_V37_96": cp_late,
        "key_change_scans": kc_scans,
        "v85_96_other_targets_mi": v85_other_mi,
        "per_cell_drift": drifts,
        "overdispersion": overdisp,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 1 done in {elapsed:.2f}s")
    print("CP V01-96:", cp_all)
    print("CP V37-96:", cp_late)
    for k, v in kc_scans.items():
        b720 = v["mcol_720_perms"]["best_hits"]
        b288 = v["d4_shift_288"]["best_hits"]
        print(f"  KC {k} (n={v['n_test']}): id={v['identity']['hits']}/{v['n_test']} ({v['identity']['acc']:.3f}, ll={v['identity']['ll']:.3f}) | "
              f"720_best={b720['obs']} ({v['mcol_720_perms']['best_hits_acc']:.3f}) pi={v['mcol_720_perms']['best_hits_pi']} z={b720['z']:+.2f} p={b720['p']:.3f} | "
              f"288_best={b288['obs']} ({v['d4_shift_288']['best_hits_acc']:.3f}) z={b288['z']:+.2f} p={b288['p']:.3f}")
    print("V85-96 MI checks:", v85_other_mi)
    for k, d in drifts.items():
        print(f"  Drift {d['split']}: chi2 z={d['sum_chi2']['z']:+.2f} p={d['sum_chi2']['p']:.3f} | w_jsd z={d['weighted_jsd']['z']:+.2f} p={d['weighted_jsd']['p']:.3f}")
        for tc in d["top8_shifted_cells"][:4]:
            print(f"    {tc['cell']}: early={tc['early_mode']} -> late={tc['late_mode']} (chi2={tc['chi2']:.2f})")
    for k, o in overdisp.items():
        print(f"  Overdisp {k}: mean={o['obs_mean_hits_per_vid']:.3f} var={o['obs_var']:.3f} (PB={o['sim_pb_var_mean']:.3f}, z={o['z_var']:+.2f}, p={o['p_high_var']:.3f}) | "
              f"le1={o['obs_le1']} (sim={o['sim_le1_mean']:.2f}, p={o['p_high_le1']:.3f})")


if __name__ == "__main__":
    main()

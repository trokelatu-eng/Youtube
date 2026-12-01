#!/usr/bin/env python3
"""
Round 19 Track 4: Final Consolidated Strict-Causal 6-Component Master Benchmark
across V13-36, V37-77, V78-96, V37-96, and V13-96 (zero future leakage, adaptive Mcol decay).
Deterministic seed 20261258; strictly read-only on validation data.
"""
import json
import math
import random
import time

SEED = 20261258
DATA_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
OUT_PATH = "/root/Projekte/Youtube/research/round19/arcus_r19_track4_results.json"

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
        mclr = CLR_IDX[mc_char] if (st_mc in ("identified", "identified_terminal_fragment") and mc_char in CLR_IDX) else None
        strict_xy = (r["morse_character_statuses"][1] == "identified")
        strict_all = bool(r["strictly_supported_for_constraint_tests"])
        by_v[r["video"]][r["position"] - 1] = {
            "v": r["video"], "p": r["position"],
            "vx": vx, "vy": vy, "vxy": vx * 6 + vy, "vclr": vclr,
            "v_id": (vx * 6 + vy) * 7 + vclr,
            "mx": mx, "my": my if strict_xy else None,
            "mxy": (mx * 6 + my) if strict_xy else None,
            "mclr": mclr,
            "m_id": ((mx * 6 + my) * 7 + mclr) if (strict_xy and mclr is not None) else None,
            "strict_xy": strict_xy, "strict_mclr": (mclr is not None), "strict_all": strict_all,
        }
    return by_v


def nll(p):
    return -math.log2(max(p, 1e-15))


def normalize(vec):
    s = sum(vec)
    if s <= 0:
        n = len(vec)
        return [1.0 / n] * n
    inv = 1.0 / s
    return [x * inv for x in vec]


def run_master(by_v):
    vxy_counts = [0.0] * 36; vxy_tot = 0.0
    gammas_vxy = [0.0, 0.15, 0.35, 0.55, 0.8, 1.0]
    cum_vxy = [0.0] * len(gammas_vxy)

    vc_counts = [0.0] * 7; vc_tot = 0.0
    excl_grid = [0.0, 0.1, 0.25, 0.4, 0.6, 1.0]
    pb_grid = [1.0, 1.3, 1.6, 2.0, 2.5, 3.2]
    cum_vc_oy = [[0.0] * len(pb_grid) for _ in excl_grid]

    mc_counts = [0.0] * 6; mc_tot = 0.0
    mc_lams = [0.90, 0.95, 0.98, 1.00]
    mc_concs = [2.0, 4.0, 6.0]
    mc_tabs = [[[0.0] * 6 for _ in range(36)] for _ in mc_lams]
    mc_rtots = [[0.0] * 36 for _ in mc_lams]
    mc_mtabs = [[0.0] * 6 for _ in mc_lams]
    mc_mtot = [0.0] * len(mc_lams)
    cum_mc = [[0.0] * len(mc_concs) for _ in mc_lams]

    mr_counts = [0.0] * 6; mr_tot = 0.0
    mr_lams = [0.90, 0.95, 0.98, 1.00]
    mr_tabs = [[0.0] * 6 for _ in mr_lams]
    mr_tots = [0.0] * len(mr_lams)
    cum_mr_onl = [0.0] * len(mr_lams)
    l2_weights = [0.0, 0.5, 1.0, 1.5, 2.5]
    cum_mr_l2 = [0.0] * len(l2_weights)
    vmr_lams = [0.80, 0.90, 0.95, 1.00]
    vmr_tabs = [[[0.0] * 6 for _ in range(36)] for _ in vmr_lams]
    vmr_tots = [[0.0] * 36 for _ in vmr_lams]
    vmr_ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    cum_mr_full = [[0.0] * len(vmr_ws) for _ in vmr_lams]

    mclr_counts = [0.0] * 7; mclr_tot = 0.0
    mclr_l1_gams = [0.25, 0.45, 0.65, 0.85, 1.00]
    cum_mclr = [0.0] * len(mclr_l1_gams)

    seen_vm = [[0] * 252 for _ in range(252)]; seen_v_c = [0] * 252
    seen_mv = [[0] * 252 for _ in range(252)]; seen_m_c = [0] * 252
    w_grid = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25]
    cum_mv = [0.0] * len(w_grid)
    cum_vm = [0.0] * len(w_grid)

    per_vid = {}
    for v in range(1, 97):
        recs = by_v[v]
        bg_vxy = min(range(len(gammas_vxy)), key=lambda i: cum_vxy[i]) if v >= 3 else 3
        bei_vc, bpi_vc = min(((ei, bi) for ei in range(len(excl_grid)) for bi in range(len(pb_grid))),
                             key=lambda x: cum_vc_oy[x[0]][x[1]]) if v >= 3 else (1, 2)
        bli_mc, bci_mc = min(((li, ci) for li in range(len(mc_lams)) for ci in range(len(mc_concs))),
                             key=lambda x: cum_mc[x[0]][x[1]]) if v >= 3 else (2, 1)
        bli_mr = min(range(len(mr_lams)), key=lambda i: cum_mr_onl[i]) if v >= 3 else 1
        bl2_mr = min(range(len(l2_weights)), key=lambda i: cum_mr_l2[i]) if v >= 4 else 2
        bvli_mr, bvwi_mr = min(((li, wi) for li in range(len(vmr_lams)) for wi in range(len(vmr_ws))),
                               key=lambda x: cum_mr_full[x[0]][x[1]]) if v >= 4 else (1, 1)
        bg_mclr = min(range(len(mclr_l1_gams)), key=lambda i: cum_mclr[i]) if v >= 3 else 3
        bw_mv = min(range(len(w_grid)), key=lambda i: cum_mv[i]) if v >= 5 else 2
        bw_vm = min(range(len(w_grid)), key=lambda i: cum_vm[i]) if v >= 5 else 2

        p0_vxy = [(vxy_counts[k] + 0.5) / (vxy_tot + 18.0) for k in range(36)]
        p0_vc = [(vc_counts[k] + 1.0) / (vc_tot + 7.0) for k in range(7)]
        p0_mc = [(mc_counts[k] + 1.0) / (mc_tot + 6.0) for k in range(6)]
        p0_mr = [(mr_counts[k] + 1.0) / (mr_tot + 6.0) for k in range(6)]
        p0_mcl = [(mclr_counts[k] + 1.0) / (mclr_tot + 7.0) for k in range(7)]
        mr_onl_vecs = [[(mr_tabs[li][k] + 1.0) / (mr_tots[li] + 6.0) for k in range(6)] for li in range(len(mr_lams))]
        p_mr_onl_b = mr_onl_vecs[bli_mr]

        # Precompute Mcol | all Vxy for Dir B
        li_b, ci_b = bli_mc, bci_mc
        conc_b = mc_concs[ci_b]
        m_vec_b = [(mc_mtabs[li_b][k] + 1.0) / (mc_mtot[li_b] + 6.0) for k in range(6)]
        mcol_g_vxy_all = [
            [(mc_tabs[li_b][kv][k] + conc_b * m_vec_b[k]) / (mc_rtots[li_b][kv] + conc_b) for k in range(6)]
            for kv in range(36)
        ]

        seen_vxy = [0] * 36
        seen_vc = [0] * 7
        vl = {k: [] for k in ["mc_m0", "mc_m1", "vc_m0", "vc_g2", "mr_m0", "mr_full", "mcl_m0", "mcl_l1",
                              "dirA_m0", "dirA_m1", "dirA_m2", "dirB_m0", "dirB_m1", "dirB_m2"]}

        for p_idx in range(6):
            r = recs[p_idx]
            vxy, vc, mc, mr, mclr = r["vxy"], r["vclr"], r["mx"], r["my"], r["mclr"]

            # 1. Vxy
            ch_vxy_dist = None
            for gi, gam in enumerate(gammas_vxy):
                d = normalize([p0_vxy[k] * (gam if seen_vxy[k] else 1.0) for k in range(36)])
                cum_vxy[gi] += nll(d[vxy])
                if gi == bg_vxy: ch_vxy_dist = d

            # 2. Vclr
            ch_vc_dist = p0_vc
            if p_idx >= 1:
                prev_vc = recs[p_idx - 1]["vclr"]
                part = OYGBIV_MAP[prev_vc]
                for ei, ex in enumerate(excl_grid):
                    bw = [p0_vc[k] * (ex if seen_vc[k] else 1.0) for k in range(7)]
                    for bi, pb in enumerate(pb_grid):
                        w = list(bw)
                        if part >= 0: w[part] *= pb
                        d = normalize(w)
                        cum_vc_oy[ei][bi] += nll(d[vc])
                        if ei == bei_vc and bi == bpi_vc: ch_vc_dist = d

            # 3. Mcol | Vxy (adaptive decay!)
            ch_mc_dist = None
            for li in range(len(mc_lams)):
                mv = [(mc_mtabs[li][k] + 1.0) / (mc_mtot[li] + 6.0) for k in range(6)]
                row = mc_tabs[li][vxy]; rt = mc_rtots[li][vxy]
                for ci, conc in enumerate(mc_concs):
                    d = [(row[k] + conc * mv[k]) / (rt + conc) for k in range(6)]
                    cum_mc[li][ci] += nll(d[mc])
                    if li == bli_mc and ci == bci_mc: ch_mc_dist = d

            # 4. Mrow
            lag2_mr = by_v[v - 2][p_idx]["my"] if v >= 3 and by_v[v - 2][p_idx]["strict_xy"] else None
            ch_mr_dist = None
            if r["strict_xy"]:
                for li in range(len(mr_lams)): cum_mr_onl[li] += nll(mr_onl_vecs[li][mr])
                for wi, bw in enumerate(l2_weights):
                    vec = list(p_mr_onl_b)
                    if lag2_mr is not None: vec[lag2_mr] += bw * 0.1
                    cum_mr_l2[wi] += nll(normalize(vec)[mr])
                base_l2 = list(p_mr_onl_b)
                if lag2_mr is not None: base_l2[lag2_mr] += l2_weights[bl2_mr] * 0.1
                base_l2 = normalize(base_l2)
                for vli in range(len(vmr_lams)):
                    row_vr = vmr_tabs[vli][vxy]; rt_vr = vmr_tots[vli][vxy]
                    v_dist = [(row_vr[k] + 3.0 * base_l2[k]) / (rt_vr + 3.0) for k in range(6)]
                    for vwi, vw in enumerate(vmr_ws):
                        d = [(1.0 - vw) * base_l2[k] + vw * v_dist[k] for k in range(6)]
                        cum_mr_full[vli][vwi] += nll(d[mr])
                        if vli == bvli_mr and vwi == bvwi_mr: ch_mr_dist = d

            # 5. Mclr lag-1 only
            ch_mcl_dist = p0_mcl
            if r["strict_mclr"]:
                if p_idx >= 1 and recs[p_idx - 1]["strict_mclr"]:
                    pmcl = recs[p_idx - 1]["mclr"]
                    for gi, gm in enumerate(mclr_l1_gams):
                        w = list(p0_mcl); w[pmcl] *= gm
                        d = normalize(w)
                        cum_mclr[gi] += nll(d[mclr])
                        if gi == bg_mclr: ch_mcl_dist = d

            if v >= 13:
                vl["mc_m0"].append(nll(p0_mc[mc])); vl["mc_m1"].append(nll(ch_mc_dist[mc]))
                vl["vc_m0"].append(nll(p0_vc[vc])); vl["vc_g2"].append(nll(ch_vc_dist[vc]))
                if r["strict_xy"]:
                    vl["mr_m0"].append(nll(p0_mr[mr])); vl["mr_full"].append(nll(ch_mr_dist[mr]))
                if r["strict_mclr"]:
                    vl["mcl_m0"].append(nll(p0_mcl[mclr])); vl["mcl_l1"].append(nll(ch_mcl_dist[mclr]))

            if r["strict_all"]:
                vid, mid = r["v_id"], r["m_id"]
                p0_v = p0_vxy[vxy] * p0_vc[vc]
                p0_m = p0_mc[mc] * p0_mr[mr] * p0_mcl[mclr]
                p1_m_vec = [ch_mc_dist[kmc] * ch_mr_dist[kmr] * ch_mcl_dist[kmcl]
                            for kmc in range(6) for kmr in range(6) for kmcl in range(7)]
                if seen_v_c[vid] > 0:
                    cv = seen_v_c[vid]; row = seen_vm[vid]
                    for wi, w in enumerate(w_grid):
                        cum_mv[wi] += nll((1.0 - w) * p1_m_vec[mid] + w * (row[mid] / cv))
                    wm = w_grid[bw_mv]
                    p2_m = (1.0 - wm) * p1_m_vec[mid] + wm * (row[mid] / cv)
                else:
                    p2_m = p1_m_vec[mid]

                p_vxy_g_mc = normalize([mcol_g_vxy_all[kv][mc] * ch_vxy_dist[kv] for kv in range(36)])
                p1_v_vec = [p_vxy_g_mc[kv] * ch_vc_dist[kvc] for kv in range(36) for kvc in range(7)]
                if seen_m_c[mid] > 0:
                    cm = seen_m_c[mid]; row = seen_mv[mid]
                    for wi, w in enumerate(w_grid):
                        cum_vm[wi] += nll((1.0 - w) * p1_v_vec[vid] + w * (row[vid] / cm))
                    wm = w_grid[bw_vm]
                    p2_v = (1.0 - wm) * p1_v_vec[vid] + wm * (row[vid] / cm)
                else:
                    p2_v = p1_v_vec[vid]

                if v >= 13:
                    p_v1 = ch_vxy_dist[vxy] * ch_vc_dist[vc]
                    p_mp = p0_mc[mc] * ch_mr_dist[mr] * ch_mcl_dist[mclr]
                    vl["dirA_m0"].append(nll(p0_v * p0_m))
                    vl["dirA_m1"].append(nll(p_v1 * p1_m_vec[mid]))
                    vl["dirA_m2"].append(nll(p_v1 * p2_m))
                    vl["dirB_m0"].append(nll(p0_v * p0_m))
                    vl["dirB_m1"].append(nll(p_mp * p1_v_vec[vid]))
                    vl["dirB_m2"].append(nll(p_mp * p2_v))

            seen_vxy[vxy] += 1; seen_vc[vc] += 1

        if v >= 13:
            per_vid[v] = vl

        # End-of-video decays & updates
        for li, lam in enumerate(mc_lams):
            if lam < 1.0:
                for kv in range(36):
                    for k in range(6): mc_tabs[li][kv][k] *= lam
                    mc_rtots[li][kv] *= lam
                for k in range(6): mc_mtabs[li][k] *= lam
                mc_mtot[li] *= lam
        for li, lam in enumerate(mr_lams):
            if lam < 1.0:
                for k in range(6): mr_tabs[li][k] *= lam
                mr_tots[li] *= lam
        for li, lam in enumerate(vmr_lams):
            if lam < 1.0:
                for kv in range(36):
                    for k in range(6): vmr_tabs[li][kv][k] *= lam
                    vmr_tots[li][kv] *= lam
        for r in recs:
            vxy_counts[r["vxy"]] += 1.0; vxy_tot += 1.0
            vc_counts[r["vclr"]] += 1.0; vc_tot += 1.0
            mc_counts[r["mx"]] += 1.0; mc_tot += 1.0
            for li in range(len(mc_lams)):
                mc_tabs[li][r["vxy"]][r["mx"]] += 1.0; mc_rtots[li][r["vxy"]] += 1.0
                mc_mtabs[li][r["mx"]] += 1.0; mc_mtot[li] += 1.0
            if r["strict_xy"]:
                mr_counts[r["my"]] += 1.0; mr_tot += 1.0
                for li in range(len(mr_lams)): mr_tabs[li][r["my"]] += 1.0; mr_tots[li] += 1.0
                for li in range(len(vmr_lams)): vmr_tabs[li][r["vxy"]][r["my"]] += 1.0; vmr_tots[li][r["vxy"]] += 1.0
            if r["strict_mclr"]: mclr_counts[r["mclr"]] += 1.0; mclr_tot += 1.0
            if r["strict_all"]:
                seen_vm[r["v_id"]][r["m_id"]] += 1; seen_v_c[r["v_id"]] += 1
                seen_mv[r["m_id"]][r["v_id"]] += 1; seen_m_c[r["m_id"]] += 1
    return per_vid


def boot_eval(per_vid, vids, kb, kc, rng, n_boot=2000):
    vp = [(sum(per_vid[v][kb]), sum(per_vid[v][kc]), len(per_vid[v][kb])) for v in vids]
    tb = sum(x[0] for x in vp); tc = sum(x[1] for x in vp); tn = sum(x[2] for x in vp)
    gain = (tb - tc) / tn
    nv = len(vp)
    gs = []
    for _ in range(n_boot):
        bs = cs = ns = 0
        for _j in range(nv):
            sb, sc, n = vp[rng.randrange(nv)]
            bs += sb; cs += sc; ns += n
        gs.append((bs - cs) / ns)
    gs.sort()
    mu = sum(gs) / n_boot
    sd = math.sqrt(sum((x - mu) ** 2 for x in gs) / n_boot)
    return {
        "n": tn, "base": tb / tn, "cand": tc / tn, "gain": gain,
        "z": gain / sd if sd > 1e-12 else 0.0,
        "ci95": [gs[int(0.025 * n_boot)], gs[int(0.975 * n_boot)]],
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v = load_by_v()
    per_vid = run_master(by_v)

    regimes = [
        ("V13-96", list(range(13, 97))),
        ("V13-36", list(range(13, 37))),
        ("V37-77", list(range(37, 78))),
        ("V78-96", list(range(78, 97))),
        ("V37-96", list(range(37, 97))),
    ]
    comps = [
        ("Mcol_decay", "mc_m0", "mc_m1"),
        ("Vclr_G2", "vc_m0", "vc_g2"),
        ("Mrow_full", "mr_m0", "mr_full"),
        ("Mclr_lag1", "mcl_m0", "mcl_l1"),
        ("DirA_fact", "dirA_m0", "dirA_m1"),
        ("DirA_mem", "dirA_m0", "dirA_m2"),
        ("DirB_fact", "dirB_m0", "dirB_m1"),
        ("DirB_mem", "dirB_m0", "dirB_m2"),
    ]
    unif = math.log2(36 * 7 * 36 * 7)
    summary = {}
    for rname, vs in regimes:
        summary[rname] = {cname: boot_eval(per_vid, vs, kb, kc, rng, 2000) for cname, kb, kc in comps}

    elapsed = time.time() - t0
    out = {"meta": {"seed": SEED, "uniform_bits": unif, "elapsed_s": elapsed}, "regimes": summary}
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 4 done in {elapsed:.2f}s | Uniform={unif:.4f} bits")
    for rname, _ in regimes:
        d = summary[rname]
        db = d["DirB_mem"]
        print(f"  {rname:7s} (n={db['n']:3d}): M0={db['base']:.4f} -> DirB_mem={db['cand']:.4f} (gain={db['gain']:+.4f}, z={db['z']:+.2f}) | "
              f"Mcol={d['Mcol_decay']['gain']:+.3f} Vclr={d['Vclr_G2']['gain']:+.3f} Mrow={d['Mrow_full']['gain']:+.3f} Mclr={d['Mclr_lag1']['gain']:+.3f}")


if __name__ == "__main__":
    main()

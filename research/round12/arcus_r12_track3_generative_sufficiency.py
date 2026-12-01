#!/usr/bin/env python3
"""
Arcus Grid Round 12 - Track 3: Minimal Synthetic Generator G_minimal & Residual Anomaly Detector
Seed: 20261228

Generates 200 synthetic 96-video datasets from G_minimal encoding ONLY our 5 confirmed laws:
  1. Era marginals (V01-36 vs V37-96 for Vxy, Mrow, Mclr; plus within-vid Vxy exclusion 0.5)
  2. P(Mcol | Vxy) conditional mapping table
  3. Continuous Vclr within-video seen_pen=0.4 + adj OY/GB/IV XOR==1 boost=1.75
  4. Calibrated exact 6-tuple (M, V) copy-rate higher in V01-12 than V13-96
Compares REAL dataset against 200 G_minimal simulations on 16+ diagnostics to expose any |z| > 3 gaps.
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round12/arcus_r12_track3_results.json")
SEED = 20261228

MCOLS = list("ABCDEF")
ROWS = list("123456")
CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}
COL_I = {c: i for i, c in enumerate(MCOLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def cosine(v1, v2):
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    return None if (n1 == 0 or n2 == 0) else sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)


def mi_bits(xs, ys):
    n = len(xs)
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    return sum((c / n) * math.log2((c / n) / ((cx[x] / n) * (cy[y] / n))) for (x, y), c in cxy.items())


def louvain_q(strict_m, strict_v, rng, restarts=2):
    edges = Counter(("M:" + m, "V:" + v) for m, v in zip(strict_m, strict_v))
    adj = defaultdict(lambda: defaultdict(float))
    tot = 0.0
    for (m, v), w in edges.items():
        adj[m][v] += w
        adj[v][m] += w
        tot += w
    nodes = list(adj.keys())
    two_m = 2.0 * tot
    deg_orig = {u: sum(adj[u].values()) for u in nodes}
    best_q = -1.0
    for _ in range(restarts):
        cur_adj = {u: dict(adj[u]) for u in nodes}
        o2c = {u: u for u in nodes}
        while True:
            cnodes = list(cur_adj.keys())
            deg = {u: sum(cur_adj[u].values()) for u in cnodes}
            cm = {u: i for i, u in enumerate(cnodes)}
            ctot = {i: deg[u] for i, u in enumerate(cnodes)}
            moved = False
            imp = True
            while imp:
                imp = False
                order = list(cnodes)
                rng.shuffle(order)
                for u in order:
                    cu, ku = cm[u], deg[u]
                    nb = defaultdict(float)
                    for v, w in cur_adj[u].items():
                        if v != u:
                            nb[cm[v]] += w
                    ctot[cu] -= ku
                    ki_in = nb.get(cu, 0.0)
                    bc, bg = cu, 0.0
                    for c, win in nb.items():
                        g = (win - ki_in) - ku * (ctot[c] - ctot[cu]) / two_m
                        if g > bg + 1e-12:
                            bg, bc = g, c
                    cm[u] = bc
                    ctot[bc] += ku
                    if bc != cu:
                        imp = True
                        moved = True
            if not moved:
                break
            uc = sorted(set(cm.values()))
            rm = {c: i for i, c in enumerate(uc)}
            for u in list(o2c.keys()):
                o2c[u] = rm[cm[o2c[u]]]
            nadj = {i: defaultdict(float) for i in range(len(uc))}
            for u, nbrs in cur_adj.items():
                cu = rm[cm[u]]
                for v, w in nbrs.items():
                    nadj[cu][rm[cm[v]]] += w
            cur_adj = {k: dict(v) for k, v in nadj.items()}
            if len(cur_adj) <= 1:
                break
        q = 0.0
        byc = defaultdict(list)
        for u, c in o2c.items():
            byc[c].append(u)
        for members in byc.values():
            ms = set(members)
            ein = sum(w for u in members for v, w in adj[u].items() if v in ms)
            ks = sum(deg_orig[u] for u in members)
            q += ein / two_m - (ks / two_m) ** 2
        if q > best_q:
            best_q = q
    return best_q


def compute_diagnostics(m_list, v_list, strict_mask, run_louvain=False, rng=None):
    """Compute all 16+ diagnostics on a 576-event (m_list, v_list) timeline."""
    n = 576
    mcols = [x[0] for x in m_list]
    mrows = [x[1] for x in m_list]
    mclrs = [x[2] for x in m_list]
    vcols = [x[0] for x in v_list]
    vrows = [x[1] for x in v_list]
    vxys = [x[:2] for x in v_list]
    vclrs = [x[2] for x in v_list]

    # strict subsets
    s_idx = [i for i in range(n) if strict_mask[i]]
    sm = [m_list[i] for i in s_idx]
    sv = [v_list[i] for i in s_idx]

    # 1. Vxy -> Mcol MI & mirror_X cos
    mi_vxy_mcol = mi_bits(vxys, mcols)
    grid_vxy = defaultdict(lambda: [0] * 6)
    for vx, mc in zip(vxys, mcols):
        grid_vxy[(COL_I[vx[0]], ROW_I[vx[1]])][MCOLS.index(mc)] += 1
    cos_mirx = [cosine(grid_vxy[(c, r)], grid_vxy[(5 - c, r)]) for r in range(6) for c in range(3)]
    cos_mirx = [x for x in cos_mirx if x is not None]
    mean_cos_mirx = sum(cos_mirx) / len(cos_mirx)

    # 2. Mrow mirror_Y (1-6/2-5/3-4) cosine on Vcol (strict)
    grid_mxy = defaultdict(lambda: [0] * 6)
    for m, v in zip(sm, sv):
        grid_mxy[(COL_I[m[0]], ROW_I[m[1]])][MCOLS.index(v[0])] += 1
    cos_miry = [cosine(grid_mxy[(mc, a)], grid_mxy[(mc, 5 - a)]) for mc in range(6) for a in range(3)]
    cos_miry = [x for x in cos_miry if x is not None]
    mean_cos_miry = sum(cos_miry) / len(cos_miry)

    # 3 & 4. Mrow lag P=2 and P=1 aligned (all, early V01-36, late V37-96, strict Mrow)
    def mrow_lag_rate(P, vlo, vhi):
        h = t = 0
        for v in range(vlo, vhi - P):
            for p in range(6):
                i1, i2 = v * 6 + p, (v + P) * 6 + p
                if mrows[i1] != "?" and mrows[i2] != "?" and not (v + P == 94 and p == 5):
                    # Skip V95P6 cleanly via strict_mask if desired, or check '?'
                    t += 1
                    if mrows[i1] == mrows[i2]:
                        h += 1
        return h / t if t else 0.0

    # Strict Mrow excludes V95P6 (vid 94 zero-based pos 5)
    def mrow_lag_strict(P, vlo, vhi):
        h = t = 0
        for v in range(vlo, vhi - P):
            for p in range(6):
                i1, i2 = v * 6 + p, (v + P) * 6 + p
                if i1 == 94 * 6 + 5 or i2 == 94 * 6 + 5:
                    continue
                t += 1
                if mrows[i1] == mrows[i2]:
                    h += 1
        return h / t if t else 0.0

    mrow_p2_all = mrow_lag_strict(2, 0, 96)
    mrow_p2_e = mrow_lag_strict(2, 0, 36)
    mrow_p2_l = mrow_lag_strict(2, 36, 96)
    mrow_p1_all = mrow_lag_strict(1, 0, 96)

    # 5 & 6. Mclr XOR==2 within vid, Vclr XOR==1 within & across vid
    mclr_xor2 = sum(
        1 for v in range(96) for p in range(5)
        if mclrs[v * 6 + p] != "?" and mclrs[v * 6 + p + 1] != "?"
        and (CLR_INT[mclrs[v * 6 + p]] ^ CLR_INT[mclrs[v * 6 + p + 1]]) == 2
    )
    vclr_xor1_in = sum(
        1 for v in range(96) for p in range(5)
        if (CLR_INT[vclrs[v * 6 + p]] ^ CLR_INT[vclrs[v * 6 + p + 1]]) == 1
    )
    vclr_xor1_ac = sum(
        1 for v in range(95)
        if (CLR_INT[vclrs[v * 6 + 5]] ^ CLR_INT[vclrs[(v + 1) * 6]]) == 1
    )

    # 7. Vclr Kendall tau-a within video
    conc = disc = tot_kp = 0
    for v in range(96):
        arr = [CLR_INT[vclrs[v * 6 + p]] for p in range(6)]
        for i in range(6):
            for j in range(i + 1, 6):
                tot_kp += 1
                if arr[j] > arr[i]:
                    conc += 1
                elif arr[j] < arr[i]:
                    disc += 1
    vclr_tau = (conc - disc) / tot_kp

    # 8. Unique per vid: Vclr, Mclr (90 full), Mcol, Vxy
    u_vclr = sum(len(set(vclrs[v * 6 : (v + 1) * 6])) for v in range(96)) / 96.0
    full_m_v = [v for v in range(96) if "?" not in mclrs[v * 6 : (v + 1) * 6]]
    u_mclr = sum(len(set(mclrs[v * 6 : (v + 1) * 6])) for v in full_m_v) / len(full_m_v)
    u_mcol = sum(len(set(mcols[v * 6 : (v + 1) * 6])) for v in range(96)) / 96.0
    u_vxy = sum(len(set(vxys[v * 6 : (v + 1) * 6])) for v in range(96)) / 96.0

    # 9 & 10. Differential pairs A_diff & C2_diff (strict)
    a_den = a_hit = c2_den = c2_hit = 0
    by_m = defaultdict(list)
    by_v = defaultdict(list)
    for i in s_idx:
        by_m[m_list[i]].append(i)
        by_v[v_list[i]].append(i)
    for idxs in by_m.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                v1, v2 = v_list[idxs[a]], v_list[idxs[b]]
                if v1[2] != v2[2]:
                    a_den += 1
                    if v1[:2] == v2[:2]:
                        a_hit += 1
    for idxs in by_v.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                m1, m2 = m_list[idxs[a]], m_list[idxs[b]]
                if m1[2] != m2[2]:
                    c2_den += 1
                    if m1[1] == m2[1]:
                        c2_hit += 1
    a_rate = a_hit / a_den if a_den else 0.0
    c2_rate = c2_hit / c2_den if c2_den else 0.0

    # 11. Mrow <-> Vcol MI early vs late
    e_idx = [i for i in s_idx if i < 36 * 6]
    l_idx = [i for i in s_idx if i >= 36 * 6]
    mi_mrow_vcol_e = mi_bits([mrows[i] for i in e_idx], [vcols[i] for i in e_idx])
    mi_mrow_vcol_l = mi_bits([mrows[i] for i in l_idx], [vcols[i] for i in l_idx])

    # 12. Vcol <-> Vclr_g MI all & dedup
    vg_all = [CLR_INT[c] >> 1 for c in vclrs]
    mi_vcol_vg_all = mi_bits(vcols, vg_all)
    seen_mv = set()
    d_vc, d_vg = [], []
    for m, v in zip(m_list, v_list):
        if (m, v) not in seen_mv:
            seen_mv.add((m, v))
            d_vc.append(v[0])
            d_vg.append(CLR_INT[v[2]] >> 1)
    mi_vcol_vg_dedup = mi_bits(d_vc, d_vg)

    # 13. Same-pos Vxy - Mxy cyclic displacement H
    cyc = Counter(((COL_I[vxys[i][0]] - COL_I[mcols[i]]) % 6, (ROW_I[vxys[i][1]] - ROW_I[mrows[i]]) % 6) for i in range(n) if i != 94 * 6 + 5)
    cyc_n = sum(cyc.values())
    cyc_h = -sum((c / cyc_n) * math.log2(c / cyc_n) for c in cyc.values())

    # 14. Exact (M, V) repeats (strict): pair count, mean lag, pos match rate
    by_mv_s = defaultdict(list)
    for i in s_idx:
        by_mv_s[(m_list[i], v_list[i])].append((i // 6, i % 6))
    rep_lags = []
    rep_peq = 0
    for lst in by_mv_s.values():
        if len(lst) >= 2:
            for a in range(len(lst)):
                for b in range(a + 1, len(lst)):
                    rep_lags.append(abs(lst[b][0] - lst[a][0]))
                    if lst[a][1] == lst[b][1]:
                        rep_peq += 1
    n_rep_pairs = len(rep_lags)
    mean_rep_lag = sum(rep_lags) / n_rep_pairs if n_rep_pairs else 0.0
    rep_pos_rate = rep_peq / n_rep_pairs if n_rep_pairs else 0.0

    # 15. Cross-channel lag-1 MI
    mi_mcol_next_vxy = mi_bits(mcols[:-1], vxys[1:])
    mi_vxy_next_mcol = mi_bits(vxys[:-1], mcols[1:])

    # 16. Louvain Q (optional)
    q_val = louvain_q(sm, sv, rng, restarts=2) if run_louvain else None

    out = {
        "mi_vxy_mcol": mi_vxy_mcol,
        "mirx_cosine": mean_cos_mirx,
        "mrow_miry_vcol_cos": mean_cos_miry,
        "mrow_P2_all": mrow_p2_all,
        "mrow_P2_V01_36": mrow_p2_e,
        "mrow_P2_V37_96": mrow_p2_l,
        "mrow_P1_all": mrow_p1_all,
        "mclr_xor2_in": mclr_xor2,
        "vclr_xor1_in": vclr_xor1_in,
        "vclr_xor1_across": vclr_xor1_ac,
        "vclr_kendall_tau": vclr_tau,
        "uniq_vclr_per_vid": u_vclr,
        "uniq_mclr_per_vid": u_mclr,
        "uniq_mcol_per_vid": u_mcol,
        "uniq_vxy_per_vid": u_vxy,
        "diff_A_sameM_diffVclr_to_Vxy": a_rate,
        "diff_C2_sameV_diffMclr_to_Mrow": c2_rate,
        "mi_mrow_vcol_V01_36": mi_mrow_vcol_e,
        "mi_mrow_vcol_V37_96": mi_mrow_vcol_l,
        "mi_vcol_vclr_g_all": mi_vcol_vg_all,
        "mi_vcol_vclr_g_dedup": mi_vcol_vg_dedup,
        "cyclic_disp_H_bits": cyc_h,
        "exact_MV_repeat_pairs": float(n_rep_pairs),
        "exact_MV_mean_lag": mean_rep_lag,
        "exact_MV_pos_match": rep_pos_rate,
        "mi_mcol_to_next_vxy": mi_mcol_next_vxy,
        "mi_vxy_to_next_mcol": mi_vxy_next_mcol,
    }
    if q_val is not None:
        out["louvain_Q"] = q_val
    return out


class GMinimalModel:
    def __init__(self, recs):
        # Era marginals (strict where appropriate)
        self.vxy_pool = {"E": [], "L": []}
        self.mrow_pool = {"E": [], "L": []}
        self.mclr_pool = {"E": [], "L": []}
        self.vclr_probs = {}
        vclr_c = Counter(r["visual"][2] for r in recs)
        for c in CLRS:
            self.vclr_probs[c] = vclr_c[c] / 576.0

        vxy_mcol = defaultdict(Counter)
        for r in recs:
            era = "E" if r["video"] <= 36 else "L"
            self.vxy_pool[era].append(r["visual"][:2])
            if not (r["video"] == 95 and r["position"] == 6):
                self.mrow_pool[era].append(r["morse"][1])
            if r["morse"][2] != "?":
                self.mclr_pool[era].append(r["morse"][2])
            vxy_mcol[r["visual"][:2]][r["morse"][0]] += 1

        self.vxy_cdfs = {}
        for vxy, cnt in vxy_mcol.items():
            tot = sum(cnt.values())
            self.vxy_cdfs[vxy] = [(m, cnt[m] / tot) for m in MCOLS]

        # Vxy empirical prob for within-video exclusion sampling
        self.vxy_probs = {}
        for era in ["E", "L"]:
            c = Counter(self.vxy_pool[era])
            n = len(self.vxy_pool[era])
            self.vxy_probs[era] = {k: v / n for k, v in c.items()}

    def weighted_choice(self, items_probs, rng):
        u = rng.random()
        acc = 0.0
        for item, p in items_probs:
            acc += p
            if u <= acc:
                return item
        return items_probs[-1][0]

    def generate(self, p_copy_v1_12, p_copy_v13_96, rng):
        m_list = []
        v_list = []
        history = []  # generated (m, v) tuples so far
        prev_vclr = None
        for v in range(96):
            era = "E" if v < 36 else "L"
            p_copy = p_copy_v1_12 if v < 12 else p_copy_v13_96
            vid_vxys = set()
            vid_vclrs = set()
            vid_mvs = set()
            for p in range(6):
                if history and rng.random() < p_copy:
                    # Sample an earlier (m, v) not already in this video
                    for _ in range(15):
                        cand_m, cand_v = history[rng.randrange(len(history))]
                        if (cand_m, cand_v) not in vid_mvs:
                            m_tok, v_tok = cand_m, cand_v
                            break
                    else:
                        cand_m, cand_v = history[rng.randrange(len(history))]
                        m_tok, v_tok = cand_m, cand_v
                else:
                    # Sample Vxy with within-vid 0.5 penalty
                    vp = self.vxy_probs[era]
                    w_vxy = [(k, prob * (0.5 if k in vid_vxys else 1.0)) for k, prob in vp.items()]
                    sw = sum(w for _, w in w_vxy)
                    vxy = self.weighted_choice([(k, w / sw) for k, w in w_vxy], rng)

                    # Sample Mcol from P(Mcol | Vxy)
                    mcol = self.weighted_choice(self.vxy_cdfs[vxy], rng)
                    mrow = self.mrow_pool[era][rng.randrange(len(self.mrow_pool[era]))]
                    mclr = self.mclr_pool[era][rng.randrange(len(self.mclr_pool[era]))]

                    # Sample Vclr with seen_pen=0.4 + adj OY/GB/IV XOR==1 boost=1.75
                    wc = []
                    for c in CLRS:
                        w = self.vclr_probs[c]
                        if c in vid_vclrs:
                            w *= 0.4
                        if prev_vclr is not None and (CLR_INT[c] ^ CLR_INT[prev_vclr]) == 1:
                            w *= 1.75
                        wc.append((c, w))
                    sc = sum(w for _, w in wc)
                    vclr = self.weighted_choice([(c, w / sc) for c, w in wc], rng)

                    m_tok = mcol + mrow + mclr
                    v_tok = vxy + vclr

                vid_vxys.add(v_tok[:2])
                vid_vclrs.add(v_tok[2])
                vid_mvs.add((m_tok, v_tok))
                prev_vclr = v_tok[2]
                m_list.append(m_tok)
                v_list.append(v_tok)
                history.append((m_tok, v_tok))
        return m_list, v_list


def calibrate_p_copy(model, strict_mask, rng):
    """Quick 20-sim calibration grid for (p_copy_v1_12, p_copy_v13_96) to match ~33 early and ~35 late exact MV pairs."""
    # Grid search p_early in [0.28, 0.34, 0.40], p_late in [0.03, 0.04, 0.05]
    best = None
    for pe in [0.28, 0.34, 0.40]:
        for pl in [0.025, 0.035, 0.045, 0.055]:
            tot_pairs = []
            for _ in range(15):
                ml, vl = model.generate(pe, pl, rng)
                by_mv = Counter((ml[i], vl[i]) for i in range(576) if strict_mask[i])
                tot_pairs.append(sum(k * (k - 1) // 2 for k in by_mv.values()))
            mean_p = sum(tot_pairs) / len(tot_pairs)
            err = abs(mean_p - 68.0)
            if best is None or err < best[0]:
                best = (err, pe, pl, mean_p)
    return best[1], best[2], best[3]


def main():
    rng = random.Random(SEED)
    recs = load_records()
    strict_mask = [r["strictly_supported_for_constraint_tests"] for r in recs]
    real_m = [r["morse"] for r in recs]
    real_v = [r["visual"] for r in recs]

    obs = compute_diagnostics(real_m, real_v, strict_mask, run_louvain=True, rng=rng)
    model = GMinimalModel(recs)
    pe, pl, cal_mean = calibrate_p_copy(model, strict_mask, rng)

    n_sims = 200
    n_louvain = 50
    sim_vals = defaultdict(list)
    for s_i in range(n_sims):
        ml, vl = model.generate(pe, pl, rng)
        # Preserve identical '?' positions on m_list where mclrs=='?' so uniq_mclr matches 90 full vids
        for idx, r in enumerate(recs):
            if r["morse"][2] == "?":
                ml[idx] = ml[idx][:2] + "?"
        d = compute_diagnostics(ml, vl, strict_mask, run_louvain=(s_i < n_louvain), rng=rng)
        for k, val in d.items():
            sim_vals[k].append(val)

    summary = {}
    anomalies = []
    for k, oval in obs.items():
        nl = sim_vals[k]
        mu = sum(nl) / len(nl)
        sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
        z = (oval - mu) / sd if sd > 0 else 0.0
        p2 = (sum(1 for x in nl if abs(x - mu) >= abs(oval - mu)) + 1) / (len(nl) + 1)
        row = {
            "obs": round(oval, 4),
            "sim_mean": round(mu, 4),
            "sim_sd": round(sd, 4),
            "z": round(z, 3),
            "p_two": round(p2, 4),
            "n_sims": len(nl),
        }
        summary[k] = row
        if abs(z) >= 2.5:
            anomalies.append((abs(z), k, row))
    anomalies.sort(reverse=True)

    out = {
        "seed": SEED,
        "calibrated_p_copy": {"v01_12": pe, "v13_96": pl, "cal_mean_pairs": round(cal_mean, 2)},
        "diagnostics": summary,
        "residual_anomalies_abs_z_ge_2_5": [{"metric": k, **row} for _, k, row in anomalies],
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 12 Track 3 Summary (G_minimal 200 sims) ===")
    print("Calibrated p_copy:", out["calibrated_p_copy"])
    print("\nResidual anomalies (|z| >= 2.5):")
    for _, k, row in anomalies:
        print(f"  {k:32s}: obs={row['obs']} sim={row['sim_mean']}+-{row['sim_sd']} z={row['z']:+.2f} p={row['p_two']:.4f}")
    print("\nExplained checks (|z| < 2.5):")
    for k, row in summary.items():
        if abs(row["z"]) < 2.5:
            print(f"  {k:32s}: obs={row['obs']} sim={row['sim_mean']} z={row['z']:+.2f}")


if __name__ == "__main__":
    main()

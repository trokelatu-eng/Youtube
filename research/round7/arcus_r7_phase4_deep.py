"""Round 7 Phase 4: Deep diagnostics.

1. Deduplicated & V25-96 audit of Phase 3 top combiners (diff252, sum256, idx36_sum, swapped_mod6).
2. Exact Walsh-Hadamard (FWHT) linear cryptanalysis across 8-bit mixed-radix and 9-bit packed encodings.
3. V37 regime split anatomy, 6x6 confusion matrix, per-video overdispersion of Vxy->Mcol, and bigram/overlap audit.
4. Mclr non-uniformity (Y/G/R/B vs I/O/V) and cross-channel contingency audit.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

SEED = 20261204
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r7_phase4_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_7_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}
CLR_I = {k: i for i, k in enumerate(CLRS)}
PEAK_MAP = {COL_I[c]: idx for idx, c in enumerate("FBDCAE")}


def shannon_entropy(seq: list) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    c = Counter(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def ioc(seq: list) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    c = Counter(seq)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1))


def mi_perm_z(xs: list, ys: list, n_perm: int, rng: random.Random) -> dict:
    n = len(xs)
    ux = {v: i for i, v in enumerate(dict.fromkeys(xs))}
    uy = {v: i for i, v in enumerate(dict.fromkeys(ys))}
    kx, ky = len(ux), len(uy)
    xi = [ux[v] for v in xs]
    yi = [uy[v] for v in ys]
    cx, cy = [0] * kx, [0] * ky
    for a, b in zip(xi, yi):
        cx[a] += 1
        cy[b] += 1
    inv_n = 1.0 / n
    log2 = math.log2
    base_xy = [log2(n / (cx[a] * cy[b])) for a in range(kx) for b in range(ky)]

    def fast_mi(y_seq: list[int]) -> float:
        cxy = [0] * (kx * ky)
        for a, b in zip(xi, y_seq):
            cxy[a * ky + b] += 1
        return sum(v * (log2(v) + base_xy[idx]) for idx, v in enumerate(cxy) if v) * inv_n

    obs = fast_mi(yi)
    yw = list(yi)
    vals = []
    for _ in range(n_perm):
        rng.shuffle(yw)
        vals.append(fast_mi(yw))
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
    return {"n": n, "obs": round(obs, 5), "null_mean": round(m, 5), "z": round((obs - m) / sd if sd else 0.0, 2)}


def fwht_inplace(a: list[int]) -> None:
    """In-place Fast Walsh-Hadamard Transform (unnormalized) on length power-of-2."""
    n = len(a)
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                x = a[j]
                y = a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h = step


def test1_combiner_audit(strict: list[dict], rng: random.Random) -> dict:
    # Build subsets
    seen_mv = set()
    dedup_strict = []
    for r in strict:
        key = (r["morse"], r["visual"])
        if key not in seen_mv:
            seen_mv.add(key)
            dedup_strict.append(r)

    late_strict = [r for r in strict if r["video"] >= 25]
    seen_mv_late = set()
    dedup_late = []
    for r in late_strict:
        key = (r["morse"], r["visual"])
        if key not in seen_mv_late:
            seen_mv_late.add(key)
            dedup_late.append(r)

    def eval_subset(label: str, rows: list[dict]) -> dict:
        n = len(rows)
        mc = [COL_I[r["morse"][0]] for r in rows]
        mr = [ROW_I[r["morse"][1]] for r in rows]
        mk = [CLR_I[r["morse"][2]] for r in rows]
        vc = [COL_I[r["visual"][0]] for r in rows]
        vr = [ROW_I[r["visual"][1]] for r in rows]
        vk = [CLR_I[r["visual"][2]] for r in rows]

        by_mc = defaultdict(list)
        for i, c in enumerate(mc):
            by_mc[c].append(i)

        def make_streams(vc_a, vr_a, vk_a):
            s_diff252 = []
            s_sum256 = []
            s_idx36 = []
            s_swap6 = []
            for i in range(n):
                # canonical_rck_fx0_fy1_diff252: fy=1 means row inverted (5-r)
                mv1_exact = ((5 - mr[i]) * 6 + mc[i]) * 7 + mk[i]
                vv1_exact = ((5 - vr_a[i]) * 6 + vc_a[i]) * 7 + vk_a[i]
                s_diff252.append((vv1_exact - mv1_exact) % 252)

                # peak_vrow_FBDCAE_ckr_fx0_fy0_sum256
                mv2 = (PEAK_MAP[mc[i]] * 7 + mk[i]) * 6 + mr[i]
                vv2 = (vc_a[i] * 7 + vk_a[i]) * 6 + vr_a[i]
                s_sum256.append((vv2 + mv2) % 256)

                # idx36_sum_row_major_fx0_fy1
                m36 = (5 - mr[i]) * 6 + mc[i]
                v36 = (5 - vr_a[i]) * 6 + vc_a[i]
                s_idx36.append((v36 + m36) % 36)

                # swapped_mod6_diff_vc_mr
                s_swap6.append(((vc_a[i] - mr[i]) % 6, (vr_a[i] - mc[i]) % 6))
            return {
                "canonical_rck_fx0_fy1_diff252": s_diff252,
                "peak_vrow_FBDCAE_ckr_fx0_fy0_sum256": s_sum256,
                "idx36_sum_row_major_fx0_fy1": s_idx36,
                "swapped_mod6_diff_vc_mr": s_swap6,
            }

        obs_streams = make_streams(vc, vr, vk)
        obs_ioc = {k: ioc(v) for k, v in obs_streams.items()}
        obs_h = {k: shannon_entropy(v) for k, v in obs_streams.items()}

        null_iocs = defaultdict(list)
        null_hs = defaultdict(list)
        for _ in range(300):
            vcp, vrp, vkp = list(vc), list(vr), list(vk)
            for idxs in by_mc.values():
                sub = [(vc[i], vr[i], vk[i]) for i in idxs]
                rng.shuffle(sub)
                for i, (a, b, c) in zip(idxs, sub):
                    vcp[i], vrp[i], vkp[i] = a, b, c
            ns = make_streams(vcp, vrp, vkp)
            for k, seq in ns.items():
                null_iocs[k].append(ioc(seq))
                null_hs[k].append(shannon_entropy(seq))

        out = {"n": n, "combiners": {}}
        for k in obs_streams:
            ni = null_iocs[k]
            nh = null_hs[k]
            mi, mh = sum(ni) / len(ni), sum(nh) / len(nh)
            sdi = math.sqrt(sum((x - mi) ** 2 for x in ni) / len(ni))
            sdh = math.sqrt(sum((x - mh) ** 2 for x in nh) / len(nh))
            out["combiners"][k] = {
                "IoC": round(obs_ioc[k], 5),
                "null_IoC": round(mi, 5),
                "z_IoC": round((obs_ioc[k] - mi) / sdi if sdi else 0.0, 2),
                "H": round(obs_h[k], 4),
                "null_H": round(mh, 4),
                "z_H": round((obs_h[k] - mh) / sdh if sdh else 0.0, 2),
            }
        return out

    # Also top 10 values in V1-12 and V25-96 for diff252 and sum256
    def top10_vals(rows: list[dict]) -> dict:
        d252, s256 = [], []
        for r in rows:
            mc, mr, mk = COL_I[r["morse"][0]], ROW_I[r["morse"][1]], CLR_I[r["morse"][2]]
            vc, vr, vk = COL_I[r["visual"][0]], ROW_I[r["visual"][1]], CLR_I[r["visual"][2]]
            mv1 = ((5 - mr) * 6 + mc) * 7 + mk
            vv1 = ((5 - vr) * 6 + vc) * 7 + vk
            d252.append((vv1 - mv1) % 252)
            mv2 = (PEAK_MAP[mc] * 7 + mk) * 6 + mr
            vv2 = (vc * 7 + vk) * 6 + vr
            s256.append((vv2 + mv2) % 256)
        return {
            "diff252_top10": Counter(d252).most_common(10),
            "sum256_top10": Counter(s256).most_common(10),
        }

    return {
        "dedup_MV_506": eval_subset("dedup_MV_506", dedup_strict),
        "V25_96_421": eval_subset("V25_96_421", late_strict),
        "V25_96_dedup_MV_395": eval_subset("V25_96_dedup_MV_395", dedup_late),
        "freq_V01_12": top10_vals([r for r in strict if r["video"] <= 12]),
        "freq_V25_96": top10_vals(late_strict),
    }


def test2_fwht_linear(strict: list[dict], rng: random.Random) -> dict:
    def analyze_8bit_mixed_radix(label: str, rows: list[dict], n_perm: int) -> dict:
        n = len(rows)
        mc = [COL_I[r["morse"][0]] for r in rows]
        mr = [ROW_I[r["morse"][1]] for r in rows]
        mk = [CLR_I[r["morse"][2]] for r in rows]
        vc = [COL_I[r["visual"][0]] for r in rows]
        vr = [ROW_I[r["visual"][1]] for r in rows]
        vk = [CLR_I[r["visual"][2]] for r in rows]
        m8 = [(mc[i] * 6 + mr[i]) * 7 + mk[i] for i in range(n)]
        v8 = [(vc[i] * 6 + vr[i]) * 7 + vk[i] for i in range(n)]

        def max_bias(v_arr: list[int]) -> tuple[float, int, int, int]:
            arr = [0] * 65536
            for a, b in zip(m8, v_arr):
                arr[(a << 8) | b] += 1
            fwht_inplace(arr)
            best_abs = 0
            best_idx = 0
            for mask_m in range(1, 256):
                base = mask_m << 8
                for mask_v in range(1, 256):
                    val = abs(arr[base | mask_v])
                    if val > best_abs:
                        best_abs = val
                        best_idx = base | mask_v
            return best_abs / (2.0 * n), best_idx >> 8, best_idx & 0xFF, best_abs

        obs_bias, obs_mm, obs_mv, obs_abs = max_bias(v8)
        by_mc = defaultdict(list)
        for i, c in enumerate(mc):
            by_mc[c].append(i)
        null_biases = []
        for _ in range(n_perm):
            vp = list(v8)
            for idxs in by_mc.values():
                sub = [v8[i] for i in idxs]
                rng.shuffle(sub)
                for i, val in zip(idxs, sub):
                    vp[i] = val
            b, _, _, _ = max_bias(vp)
            null_biases.append(b)
        m = sum(null_biases) / len(null_biases)
        sd = math.sqrt(sum((x - m) ** 2 for x in null_biases) / len(null_biases))
        return {
            "label": label,
            "n": n,
            "obs_max_bias": round(obs_bias, 5),
            "obs_abs_walsh": obs_abs,
            "best_mask_m": f"0x{obs_mm:02x}",
            "best_mask_v": f"0x{obs_mv:02x}",
            "null_within_Mcol_mean": round(m, 5),
            "null_sd": round(sd, 5),
            "z_vs_within_Mcol": round((obs_bias - m) / sd if sd else 0.0, 2),
        }

    def analyze_15bit_packed(label: str, rows: list[dict], one_based: bool, n_perm: int) -> dict:
        n = len(rows)
        off = 1 if one_based else 0
        mc = [COL_I[r["morse"][0]] for r in rows]
        mr = [ROW_I[r["morse"][1]] + off for r in rows]
        mk = [CLR_I[r["morse"][2]] + off for r in rows]
        vc = [COL_I[r["visual"][0]] + off for r in rows]
        vr = [ROW_I[r["visual"][1]] + off for r in rows]
        vk = [CLR_I[r["visual"][2]] + off for r in rows]
        # 6-bit (Mrow, Mclr) x 9-bit (Vcol, Vrow, Vclr)
        m6 = [(mr[i] << 3) | mk[i] for i in range(n)]
        v9 = [(vc[i] << 6) | (vr[i] << 3) | vk[i] for i in range(n)]

        def max_bias(v_arr: list[int]) -> tuple[float, int, int, int]:
            arr = [0] * 32768
            for a, b in zip(m6, v_arr):
                arr[(a << 9) | b] += 1
            fwht_inplace(arr)
            best_abs = 0
            best_idx = 0
            for mask_m in range(1, 64):
                base = mask_m << 9
                for mask_v in range(1, 512):
                    val = abs(arr[base | mask_v])
                    if val > best_abs:
                        best_abs = val
                        best_idx = base | mask_v
            return best_abs / (2.0 * n), best_idx >> 9, best_idx & 0x1FF, best_abs

        obs_bias, obs_mm, obs_mv, obs_abs = max_bias(v9)
        by_mc = defaultdict(list)
        for i, c in enumerate(mc):
            by_mc[c].append(i)
        null_biases = []
        for _ in range(n_perm):
            vp = list(v9)
            for idxs in by_mc.values():
                sub = [v9[i] for i in idxs]
                rng.shuffle(sub)
                for i, val in zip(idxs, sub):
                    vp[i] = val
            b, _, _, _ = max_bias(vp)
            null_biases.append(b)
        m = sum(null_biases) / len(null_biases)
        sd = math.sqrt(sum((x - m) ** 2 for x in null_biases) / len(null_biases))
        return {
            "label": label,
            "n": n,
            "obs_max_bias": round(obs_bias, 5),
            "obs_abs_walsh": obs_abs,
            "best_mask_m6": f"0b{obs_mm:06b}",
            "best_mask_v9": f"0b{obs_mv:09b}",
            "null_within_Mcol_mean": round(m, 5),
            "z_vs_within_Mcol": round((obs_bias - m) / sd if sd else 0.0, 2),
        }

    # Deduplicated distinct M (n = 204)
    seen_m = set()
    dedup_m = []
    for r in strict:
        if r["morse"] not in seen_m:
            seen_m.add(r["morse"])
            dedup_m.append(r)

    late = [r for r in strict if r["video"] >= 25]
    return {
        "8bit_all_563": analyze_8bit_mixed_radix("all_563", strict, 80),
        "8bit_dedup_M_204": analyze_8bit_mixed_radix("dedup_M_204", dedup_m, 80),
        "8bit_V25_96_421": analyze_8bit_mixed_radix("V25_96_421", late, 80),
        "15bit_0based_all_563": analyze_15bit_packed("0based_563", strict, False, 100),
        "15bit_1based_all_563": analyze_15bit_packed("1based_563", strict, True, 100),
        "15bit_0based_V25_96": analyze_15bit_packed("0based_V25_96", late, False, 100),
    }


def test3_v37_overdispersion_bigrams(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # 3a: Mrow <-> Vcol inside V1-36 and inside V37-96
    v1_36 = [r for r in records if r["video"] <= 36]
    v37_96 = [r for r in records if r["video"] >= 37]
    v37_84 = [r for r in records if 37 <= r["video"] <= 84]

    mrow_vcol_1_36 = mi_perm_z([r["morse"][1] for r in v1_36], [r["visual"][0] for r in v1_36], 1000, rng)
    mrow_vcol_37_96 = mi_perm_z([r["morse"][1] for r in v37_96], [r["visual"][0] for r in v37_96], 1000, rng)

    # Compare dom_Mcol between V1-36 and V37-84
    dom_all, dom_1_36, dom_37_84 = {}, {}, {}
    for c in COLS:
        for rw in ROWS:
            xy = c + rw
            ca = Counter(r["morse"][0] for r in records if r["visual"][:2] == xy)
            c1 = Counter(r["morse"][0] for r in v1_36 if r["visual"][:2] == xy)
            c2 = Counter(r["morse"][0] for r in v37_84 if r["visual"][:2] == xy)
            dom_all[xy] = ca.most_common(1)[0][0]
            dom_1_36[xy] = c1.most_common(1)[0][0] if c1 else None
            dom_37_84[xy] = c2.most_common(1)[0][0] if c2 else None
    both_36_84 = [xy for xy in dom_all if dom_1_36[xy] and dom_37_84[xy]]
    agree_36_84 = sum(1 for xy in both_36_84 if dom_1_36[xy] == dom_37_84[xy])

    # 3b: 6x6 confusion matrix (predicted dom_all(Vxy) vs actual Mcol)
    def conf_mat(sub: list[dict]) -> dict:
        mat = {p: {a: 0 for a in COLS} for p in COLS}
        for r in sub:
            mat[dom_all[r["visual"][:2]]][r["morse"][0]] += 1
        off_vals = [mat[p][a] for p in COLS for a in COLS if p != a]
        mean_off = sum(off_vals) / len(off_vals)
        chi2_off = sum((x - mean_off) ** 2 / mean_off for x in off_vals) if mean_off else 0.0
        return {"matrix": mat, "off_diag_mean": round(mean_off, 2), "off_diag_chi2_df29": round(chi2_off, 2)}

    # 3c: Per-video overdispersion of E[i] = 1 if Mcol == dom_all(Vxy) else 0
    hits = [1 if dom_all[r["visual"][:2]] == r["morse"][0] else 0 for r in records]
    hv = [sum(hits[v * 6:(v + 1) * 6]) for v in range(96)]

    def overdispersion_block(label: str, v_lo: int, v_hi: int) -> dict:
        sub_hv = hv[v_lo - 1:v_hi]
        nv = len(sub_hv)
        mean_h = sum(sub_hv) / nv
        var_obs = sum((x - mean_h) ** 2 for x in sub_hv) / nv
        # Null: permute binary hits across videos within 12-video sub-blocks (or across the whole block)
        sub_bits = hits[(v_lo - 1) * 6:v_hi * 6]
        null_vars = []
        for _ in range(1000):
            sb = list(sub_bits)
            # permute within 12-video chunks to preserve decay trend!
            for b0 in range(0, len(sb), 72):
                chunk = sb[b0:b0 + 72]
                rng.shuffle(chunk)
                sb[b0:b0 + 72] = chunk
            hsim = [sum(sb[k * 6:(k + 1) * 6]) for k in range(nv)]
            mh = sum(hsim) / nv
            null_vars.append(sum((x - mh) ** 2 for x in hsim) / nv)
        mv = sum(null_vars) / len(null_vars)
        sdv = math.sqrt(sum((x - mv) ** 2 for x in null_vars) / len(null_vars))
        return {
            "label": label,
            "n_videos": nv,
            "mean_hits_out_of_6": round(mean_h, 3),
            "var_obs": round(var_obs, 4),
            "var_null_mean": round(mv, 4),
            "z_overdispersion": round((var_obs - mv) / sdv if sdv else 0.0, 2),
            "min_hv": min(sub_hv),
            "max_hv": max(sub_hv),
            "hv_list": sub_hv,
        }

    # Lag-1 autocorrelation of binary hits within videos and across videos
    within_same = sum(1 for v in range(96) for p in range(5) if hits[v * 6 + p] == hits[v * 6 + p + 1])
    low_vids_1_84 = [(v + 1, hv[v]) for v in range(84) if hv[v] <= 1]
    high_vids_25_84 = [(v + 1, hv[v]) for v in range(24, 84) if hv[v] == 6]

    # 3d: Bigram & Video-to-Video Similarity Audit
    def bigram_test(label: str, getter) -> dict:
        bgs = []
        for v in range(96):
            vr = records[v * 6:(v + 1) * 6]
            seq = [getter(r) for r in vr]
            for p in range(5):
                bgs.append((seq[p], seq[p + 1]))
        c = Counter(bgs)
        obs_rep = sum(cnt - 1 for cnt in c.values() if cnt > 1)
        obs_pairs = sum(cnt * (cnt - 1) // 2 for cnt in c.values())
        top5 = [(list(k), v) for k, v in c.most_common(5)]
        # Null: shuffle sequence globally preserving within-video uniqueness? Shuffle all 576 tokens
        toks = [getter(r) for r in records]
        null_pairs = []
        for _ in range(400):
            sh = list(toks)
            rng.shuffle(sh)
            bg_s = Counter((sh[v * 6 + p], sh[v * 6 + p + 1]) for v in range(96) for p in range(5))
            null_pairs.append(sum(cnt * (cnt - 1) // 2 for cnt in bg_s.values()))
        mn = sum(null_pairs) / len(null_pairs)
        sdn = math.sqrt(sum((x - mn) ** 2 for x in null_pairs) / len(null_pairs))
        return {
            "label": label,
            "obs_repeat_pairs": obs_pairs,
            "null_repeat_pairs_mean": round(mn, 2),
            "z": round((obs_pairs - mn) / sdn if sdn else 0.0, 2),
            "top5": top5,
        }

    # Video-to-video overlap (out of 6)
    def vid_overlap(label: str, getter) -> dict:
        vsets = [set(getter(r) for r in records[v * 6:(v + 1) * 6]) for v in range(96)]
        overlaps = []
        for i in range(96):
            for j in range(i + 1, 96):
                ov = len(vsets[i] & vsets[j])
                if ov >= 2:
                    overlaps.append((ov, i + 1, j + 1))
        overlaps.sort(reverse=True)
        hist = Counter(len(vsets[i] & vsets[j]) for i in range(96) for j in range(i + 1, 96))
        return {"label": label, "overlap_hist": dict(sorted(hist.items())), "top10": overlaps[:10]}

    return {
        "Mrow_Vcol_within_V1_36": mrow_vcol_1_36,
        "Mrow_Vcol_within_V37_96": mrow_vcol_37_96,
        "dom_Mcol_agree_V1_36_vs_V37_84": {"agree": agree_36_84, "total": len(both_36_84)},
        "confusion_all_576": conf_mat(records),
        "confusion_V37_84": conf_mat(records[36 * 6:84 * 6]),
        "confusion_V85_96": conf_mat(records[84 * 6:]),
        "overdispersion_V01_96": overdispersion_block("V01_96", 1, 96),
        "overdispersion_V01_24": overdispersion_block("V01_24", 1, 24),
        "overdispersion_V25_84": overdispersion_block("V25_84", 25, 84),
        "overdispersion_V85_96": overdispersion_block("V85_96", 85, 96),
        "within_video_adjacent_hit_match": f"{within_same}/480",
        "low_hit_videos_V01_84_le1": low_vids_1_84,
        "perfect_6_of_6_videos_V25_84": high_vids_25_84,
        "bigrams": {
            "Mfull": bigram_test("Mfull", lambda r: r["morse"]),
            "Vfull": bigram_test("Vfull", lambda r: r["visual"]),
            "Mxy": bigram_test("Mxy", lambda r: r["morse"][:2]),
            "Vxy": bigram_test("Vxy", lambda r: r["visual"][:2]),
        },
        "video_overlaps": {
            "Mfull": vid_overlap("Mfull", lambda r: r["morse"]),
            "Vfull": vid_overlap("Vfull", lambda r: r["visual"]),
            "Mxy": vid_overlap("Mxy", lambda r: r["morse"][:2]),
            "Vxy": vid_overlap("Vxy", lambda r: r["visual"][:2]),
        },
    }


def test4_mclr_audit(records: list[dict], strict: list[dict], rng: random.Random) -> dict:
    # Mclr (570 identified or 563 strict) vs Mrow, Mcol, V1-36 vs V37-96, and {Y,G,R,B} vs {I,O,V}
    ident = [r for r in records if r["morse"][2] != "?"]
    mrow_mclr = {rw: {k: 0 for k in CLRS} for rw in ROWS}
    mcol_mclr = {c: {k: 0 for k in CLRS} for c in COLS}
    for r in ident:
        mrow_mclr[r["morse"][1]][r["morse"][2]] += 1
        mcol_mclr[r["morse"][0]][r["morse"][2]] += 1

    v1_36 = Counter(r["morse"][2] for r in ident if r["video"] <= 36)
    v37_96 = Counter(r["morse"][2] for r in ident if r["video"] >= 37)

    # High-freq Mclr {Y,G,R,B} vs low-freq {I,O,V} vs visual properties & dom_Mcol hit
    dom_all = {}
    for c in COLS:
        for rw in ROWS:
            xy = c + rw
            dom_all[xy] = Counter(r["morse"][0] for r in records if r["visual"][:2] == xy).most_common(1)[0][0]

    hi_set = set("YGRB")
    hi_sub = [r for r in ident if r["morse"][2] in hi_set]
    lo_sub = [r for r in ident if r["morse"][2] not in hi_set]
    hi_hit = sum(1 for r in hi_sub if dom_all[r["visual"][:2]] == r["morse"][0]) / len(hi_sub)
    lo_hit = sum(1 for r in lo_sub if dom_all[r["visual"][:2]] == r["morse"][0]) / len(lo_sub)

    return {
        "n_identified_mclr": len(ident),
        "Mrow_x_Mclr": mrow_mclr,
        "Mcol_x_Mclr": mcol_mclr,
        "Mrow_Mclr_mi_z": mi_perm_z([r["morse"][1] for r in ident], [r["morse"][2] for r in ident], 1000, rng),
        "Mcol_Mclr_mi_z": mi_perm_z([r["morse"][0] for r in ident], [r["morse"][2] for r in ident], 1000, rng),
        "Mclr_V1_36": {k: v1_36[k] for k in CLRS},
        "Mclr_V37_96": {k: v37_96[k] for k in CLRS},
        "YGRB_vs_IOV_dom_Mcol_hit": {"YGRB_rate": round(hi_hit, 4), "n_YGRB": len(hi_sub), "IOV_rate": round(lo_hit, 4), "n_IOV": len(lo_sub)},
        "YGRB_vs_Vclr_mi_z": mi_perm_z(["H" if r["morse"][2] in hi_set else "L" for r in ident], [r["visual"][2] for r in ident], 1000, rng),
        "YGRB_vs_Vxy_mi_z": mi_perm_z(["H" if r["morse"][2] in hi_set else "L" for r in ident], [r["visual"][:2] for r in ident], 1000, rng),
    }


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]

    res = {
        "seed": SEED,
        "test1_combiner_audit": test1_combiner_audit(strict, rng),
        "test2_fwht_linear": test2_fwht_linear(strict, rng),
        "test3_v37_overdispersion_bigrams": test3_v37_overdispersion_bigrams(records, strict, rng),
        "test4_mclr_audit": test4_mclr_audit(records, strict, rng),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    t1, t2, t3, t4 = res["test1_combiner_audit"], res["test2_fwht_linear"], res["test3_v37_overdispersion_bigrams"], res["test4_mclr_audit"]
    lines = [
        "",
        "======================================================================",
        "PHASE 4: TIEFENPRÜFUNG (KOMBINATOR-DEDUP, FWHT-LINEAR, V37, ÜBERDISPERSION, Mclr)",
        "======================================================================",
        "",
        "--- TEST 1: PHASE-3-KOMBINATOREN AUF DEDUP (n=506) & V25-96 (n=421 / 395) ---",
    ]
    for subk in ("dedup_MV_506", "V25_96_421", "V25_96_dedup_MV_395"):
        lines.append(f"  Subset {subk}:")
        for ck, cv in t1[subk]["combiners"].items():
            lines.append(f"    {ck:36s}: IoC={cv['IoC']:.5f} (null={cv['null_IoC']:.5f}, z={cv['z_IoC']:+5.2f}) | H z={cv['z_H']:+5.2f}")

    lines += ["", "--- TEST 2: WALSH-HADAMARD (FWHT) LINEARE KRYPTOANALYSE ---"]
    for tk, tv in t2.items():
        lines.append(f"  {tk:22s}: {tv}")

    lines += [
        "",
        "--- TEST 3: VIDEO-37-TRENNUNG, KONFUSION, ÜBERDISPERSION & BIGRAMME ---",
        f"  Mrow<->Vcol innerhalb V01-36: {t3['Mrow_Vcol_within_V1_36']}",
        f"  Mrow<->Vcol innerhalb V37-96: {t3['Mrow_Vcol_within_V37_96']}",
        f"  dom_Mcol Übereinstimmung V01-36 vs V37-84: {t3['dom_Mcol_agree_V1_36_vs_V37_84']}",
        f"  Konfusionsmatrix Off-Diagonal Chi2(df=29): all={t3['confusion_all_576']['off_diag_chi2_df29']}, V37-84={t3['confusion_V37_84']['off_diag_chi2_df29']}, V85-96={t3['confusion_V85_96']['off_diag_chi2_df29']}",
    ]
    for ok in ("overdispersion_V01_96", "overdispersion_V01_24", "overdispersion_V25_84", "overdispersion_V85_96"):
        od = t3[ok]
        lines.append(f"  {ok:22s}: mean={od['mean_hits_out_of_6']:.3f}, var_obs={od['var_obs']:.4f} (null={od['var_null_mean']:.4f}, z={od['z_overdispersion']:+5.2f}, range={od['min_hv']}..{od['max_hv']})")
    lines.append(f"  Low-Hit Videos (<=1/6) in V01-84: {t3['low_hit_videos_V01_84_le1']}")
    lines.append(f"  Perfect 6/6 Videos in V25-84:     {t3['perfect_6_of_6_videos_V25_84']}")
    for bk, bv in t3["bigrams"].items():
        lines.append(f"  Bigramm {bk:5s}: repeat_pairs={bv['obs_repeat_pairs']} (null={bv['null_repeat_pairs_mean']}, z={bv['z']:+5.2f}) top5={bv['top5'][:3]}")
    for vk, vv in t3["video_overlaps"].items():
        lines.append(f"  Video-Overlap {vk:5s}: hist={vv['overlap_hist']} top3={vv['top10'][:3]}")

    lines += [
        "",
        "--- TEST 4: Mclr-UNTERSUCHUNG (Y/G/R/B vs I/O/V) ---",
        f"  Mrow<->Mclr (570): {t4['Mrow_Mclr_mi_z']} | Mcol<->Mclr: {t4['Mcol_Mclr_mi_z']}",
        f"  Mclr V01-36: {t4['Mclr_V1_36']}",
        f"  Mclr V37-96: {t4['Mclr_V37_96']}",
        f"  YGRB vs IOV dom_Mcol hit: {t4['YGRB_vs_IOV_dom_Mcol_hit']}",
    ]

    prev = OUT_REPORT.read_text(encoding="utf-8")
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Phase 4 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

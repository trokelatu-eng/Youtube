#!/usr/bin/env python3
"""
Round 19 Track 1: International Morse Code Physics (Dit/Dah Unit Lengths,
Video-Level Duration Budget, Truncation Prediction, and Raw Dit/Dah Bitstream Audit).
Deterministic seed 20261255; strictly read-only on validation & audio TSV data.
"""
import csv
import json
import math
import random
import time
from collections import Counter, defaultdict

SEED = 20261255
VAL_PATH = "/root/Projekte/Youtube/research/recording_all_validation.json"
TSV_PATH = "/root/Projekte/Youtube/research/recording_all_audio_video_summary.tsv"
OUT_PATH = "/root/Projekte/Youtube/research/round19/arcus_r19_track1_results.json"

MORSE_MAP = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....",
    "R": ".-.", "O": "---", "Y": "-.--", "G": "--.", "I": "..", "V": "...-",
}


def unit_len(pat):
    # dot=1, dash=3, intra-character gap=1 -> sum(1 or 3) + (len - 1)
    return sum(1 if c == "." else 3 for c in pat) + (len(pat) - 1)


CHAR_UNITS = {k: unit_len(v) for k, v in MORSE_MAP.items()}
CHAR_BITS = {k: [0 if c == "." else 1 for c in v] for k, v in MORSE_MAP.items()}


def load_data():
    with open(VAL_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    by_v = defaultdict(list)
    for r in raw["records"]:
        by_v[r["video"]].append(r)
    for v in by_v:
        by_v[v].sort(key=lambda r: r["position"])
    tsv = {}
    with open(TSV_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tsv[int(row["video"])] = {
                "unit_ms": float(row["unit_ms"]),
                "audio_dur": float(row["audio_end_s"]) - float(row["audio_start_s"]),
            }
    return by_v, tsv


def pearson(xs, ys):
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def corr_perm(xs, ys, rng, n_perm=1000):
    obs = pearson(xs, ys)
    py = list(ys)
    nulls = []
    for _ in range(n_perm):
        rng.shuffle(py)
        nulls.append(pearson(xs, py))
    mu = sum(nulls) / n_perm
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n_perm)
    return {
        "n": len(xs), "r": obs, "z": (obs - mu) / sd if sd > 1e-12 else 0.0,
        "p_two": (1 + sum(1 for x in nulls if abs(x) >= abs(obs))) / (n_perm + 1),
    }


def main():
    t0 = time.time()
    rng = random.Random(SEED)
    by_v, tsv = load_data()

    # 1. Video-level Morse length budget & anti-correlation
    strict_vids = [v for v in range(1, 97) if all(r["strictly_supported_for_constraint_tests"] for r in by_v[v])]
    non_strict_pos6_color = [v for v in range(1, 97) if not by_v[v][5]["strictly_supported_for_constraint_tests"] and v != 95]

    def triple_units(m):
        # 3 chars + 2*3 inter-char gaps = +6 units
        return CHAR_UNITS[m[0]] + CHAR_UNITS[m[1]] + CHAR_UNITS[m[2]] + 6

    vid_tot_units = []
    p15_units_strict = []
    p6_units_strict = []
    unit_ms_strict = []
    all_event_units_strict = []

    for v in strict_vids:
        vr = by_v[v]
        us = [triple_units(r["morse"]) for r in vr]
        all_event_units_strict.extend(us)
        vid_tot_units.append(sum(us))
        p15_units_strict.append(sum(us[:5]))
        p6_units_strict.append(us[5])
        unit_ms_strict.append(tsv[v]["unit_ms"])

    obs_var_vid = sum((x - sum(vid_tot_units) / len(strict_vids)) ** 2 for x in vid_tot_units) / len(strict_vids)
    # Permute event units across the 83 strict videos
    flat_u = list(all_event_units_strict)
    null_vars = []
    nv = len(strict_vids)
    for _ in range(1000):
        rng.shuffle(flat_u)
        vt = [sum(flat_u[i * 6:(i + 1) * 6]) for i in range(nv)]
        m = sum(vt) / nv
        null_vars.append(sum((x - m) ** 2 for x in vt) / nv)
    mu_vv = sum(null_vars) / 1000
    sd_vv = math.sqrt(sum((x - mu_vv) ** 2 for x in null_vars) / 1000)

    # Check if the 12 truncated/unresolved pos-6 color videos have higher pos 1..5 Morse length than the 83 strict videos
    p15_trunc = [sum(triple_units(r["morse"]) for r in by_v[v][:5]) for v in non_strict_pos6_color]
    p15_all = p15_units_strict + p15_trunc
    trunc_flags = [0] * len(p15_units_strict) + [1] * len(p15_trunc)
    diff_trunc = (sum(p15_trunc) / len(p15_trunc)) - (sum(p15_units_strict) / len(p15_units_strict))
    null_dt = []
    tf = list(trunc_flags)
    nt = len(p15_trunc)
    ns = len(p15_units_strict)
    tot_p15 = sum(p15_all)
    for _ in range(1000):
        rng.shuffle(tf)
        s1 = sum(p15_all[i] for i in range(len(p15_all)) if tf[i])
        null_dt.append((s1 / nt) - ((tot_p15 - s1) / ns))
    mu_dt = sum(null_dt) / 1000
    sd_dt = math.sqrt(sum((x - mu_dt) ** 2 for x in null_dt) / 1000)

    # Mean Mrow Morse units V01-36 vs V37-96 (strict XY 575)
    mr_u_early = [CHAR_UNITS[by_v[v][p]["morse"][1]] for v in range(1, 37) for p in range(6)]
    mr_u_late = [CHAR_UNITS[by_v[v][p]["morse"][1]] for v in range(37, 97) for p in range(6) if by_v[v][p]["morse_character_statuses"][1] == "identified"]

    # 2. Mcol length vs Vxy / Vclr length
    all_recs = [by_v[v][p] for v in range(1, 97) for p in range(6)]
    COLS = "ABCDEF"
    mc_units = [CHAR_UNITS[r["morse"][0]] for r in all_recs]
    vc_units = [CHAR_UNITS[r["visual"][2]] for r in all_recs]
    vr_units = [CHAR_UNITS[r["visual"][1]] for r in all_recs]
    vcol_units = [CHAR_UNITS[r["visual"][0]] for r in all_recs]
    vx_arr = [COLS.index(r["visual"][0]) for r in all_recs]
    vy_arr = [int(r["visual"][1]) - 1 for r in all_recs]

    # 3. Raw concatenated dit/dah bitstream across V01-96 (strictly identified characters only)
    char_list = []
    bits = []
    for r in all_recs:
        m = r["morse"]
        st = r["morse_character_statuses"]
        for idx_c in range(3):
            if st[idx_c] in ("identified", "identified_terminal_fragment", "identified_complete_form_with_cut_assumption") and m[idx_c] in CHAR_BITS:
                # Strict chars only: exclude unresolved '?' and V95P6 distorted Mrow and cut assumptions for strict stream
                pass
    # Strict bitstream: only chars where r["strictly_supported_for_constraint_tests"] (563 events x 3 chars = 1689 chars)
    strict_chars = []
    for r in all_recs:
        if r["strictly_supported_for_constraint_tests"]:
            for ch in r["morse"]:
                strict_chars.append(ch)
                bits.extend(CHAR_BITS[ch])

    nb = len(bits)
    ones = sum(bits)
    p1 = ones / nb
    # Lag 1..32 autocorrelation of bits
    def bit_autocorr(b_arr):
        n = len(b_arr)
        m = sum(b_arr) / n
        den = sum((x - m) ** 2 for x in b_arr)
        res = []
        for lag in range(1, 33):
            num = sum((b_arr[i] - m) * (b_arr[i + lag] - m) for i in range(n - lag))
            res.append(num / den)
        return res

    obs_ac = bit_autocorr(bits)
    # 8-bit chunks entropy & printable ASCII (32..126)
    def chunk8_stats(b_arr):
        n8 = len(b_arr) // 8
        bytes8 = []
        for i in range(n8):
            val = 0
            for k in range(8):
                val = (val << 1) | b_arr[i * 8 + k]
            bytes8.append(val)
        c = Counter(bytes8)
        h8 = -sum((cnt / n8) * math.log2(cnt / n8) for cnt in c.values())
        pr = sum(1 for x in bytes8 if 32 <= x <= 126) / n8
        return h8, pr

    obs_h8, obs_pr = chunk8_stats(bits)

    # Character-level shuffles (500) preserving exact Morse codewords!
    null_ac = [[] for _ in range(32)]
    null_h8 = []
    null_pr = []
    ch_perm = list(strict_chars)
    for _ in range(500):
        rng.shuffle(ch_perm)
        b_p = []
        for ch in ch_perm:
            b_p.extend(CHAR_BITS[ch])
        ac = bit_autocorr(b_p)
        for li in range(32):
            null_ac[li].append(ac[li])
        h8, pr = chunk8_stats(b_p)
        null_h8.append(h8); null_pr.append(pr)

    ac_z_max = 0.0
    ac_best_lag = 1
    ac_rows = []
    for li in range(32):
        arr = null_ac[li]
        mu = sum(arr) / 500
        sd = math.sqrt(sum((x - mu) ** 2 for x in arr) / 500)
        z = (obs_ac[li] - mu) / sd if sd > 1e-12 else 0.0
        ac_rows.append({"lag": li + 1, "r": obs_ac[li], "z": z})
        if abs(z) > abs(ac_z_max):
            ac_z_max = z
            ac_best_lag = li + 1

    elapsed = time.time() - t0
    out = {
        "meta": {"seed": SEED, "n_strict_videos": nv, "n_trunc_pos6_videos": nt, "elapsed_s": elapsed},
        "video_length_budget": {
            "mean_units_per_vid": sum(vid_tot_units) / nv,
            "obs_var": obs_var_vid, "null_var_mean": mu_vv,
            "z_var": (obs_var_vid - mu_vv) / sd_vv if sd_vv > 1e-12 else 0.0,
            "p_low_var": (1 + sum(1 for x in null_vars if x <= obs_var_vid)) / 1001,
            "corr_p15_vs_p6": corr_perm(p15_units_strict, p6_units_strict, rng, 1000),
            "corr_tot_units_vs_unit_ms": corr_perm(vid_tot_units, unit_ms_strict, rng, 1000),
            "trunc_pos6_mean_p15_units": sum(p15_trunc) / nt,
            "strict_pos6_mean_p15_units": sum(p15_units_strict) / nv,
            "diff_trunc_minus_strict": diff_trunc,
            "z_trunc_higher_p15": (diff_trunc - mu_dt) / sd_dt if sd_dt > 1e-12 else 0.0,
            "p_trunc_higher_p15": (1 + sum(1 for x in null_dt if x >= diff_trunc)) / 1001,
            "mrow_mean_units_early": sum(mr_u_early) / len(mr_u_early),
            "mrow_mean_units_late": sum(mr_u_late) / len(mr_u_late),
        },
        "mcol_length_couplings": {
            "mc_units_vs_vcol_units": corr_perm(mc_units, vcol_units, rng, 1000),
            "mc_units_vs_vrow_units": corr_perm(mc_units, vr_units, rng, 1000),
            "mc_units_vs_vclr_units": corr_perm(mc_units, vc_units, rng, 1000),
            "mc_units_vs_vx": corr_perm(mc_units, vx_arr, rng, 1000),
            "mc_units_vs_vy": corr_perm(mc_units, vy_arr, rng, 1000),
        },
        "dit_dah_bitstream": {
            "n_chars": len(strict_chars), "n_bits": nb, "dash_rate": p1,
            "max_abs_z_lag1_32": ac_z_max, "best_lag": ac_best_lag,
            "top5_lags": sorted(ac_rows, key=lambda r: -abs(r["z"]))[:5],
            "chunk8_H": obs_h8, "null_chunk8_H": sum(null_h8) / 500,
            "chunk8_printable_ascii": obs_pr, "null_chunk8_printable": sum(null_pr) / 500,
        },
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Track 1 done in {elapsed:.2f}s")
    vb = out["video_length_budget"]
    print(f"  VidBudget (nv={nv}): mean={vb['mean_units_per_vid']:.1f}u var={vb['obs_var']:.1f} vs {vb['null_var_mean']:.1f} (z={vb['z_var']:+.2f}, p_low={vb['p_low_var']:.3f})")
    print(f"  corr(p1..5, p6)={vb['corr_p15_vs_p6']['r']:+.3f} (z={vb['corr_p15_vs_p6']['z']:+.2f}) | corr(units, unit_ms)={vb['corr_tot_units_vs_unit_ms']['r']:+.3f} (z={vb['corr_tot_units_vs_unit_ms']['z']:+.2f})")
    print(f"  Trunc Pos6 p1..5 len={vb['trunc_pos6_mean_p15_units']:.1f}u vs strict={vb['strict_pos6_mean_p15_units']:.1f}u (z={vb['z_trunc_higher_p15']:+.2f}, p={vb['p_trunc_higher_p15']:.3f})")
    print(f"  Mcol units vs vx/vy/vclr: vx z={out['mcol_length_couplings']['mc_units_vs_vx']['z']:+.2f} | vy z={out['mcol_length_couplings']['mc_units_vs_vy']['z']:+.2f} | vc z={out['mcol_length_couplings']['mc_units_vs_vclr_units']['z']:+.2f}")
    bs = out["dit_dah_bitstream"]
    print(f"  Bitstream ({bs['n_bits']} bits, dash={bs['dash_rate']:.3f}): max|z|={abs(bs['max_abs_z_lag1_32']):.2f} at lag={bs['best_lag']} | H8={bs['chunk8_H']:.3f} vs {bs['null_chunk8_H']:.3f} | ascii={bs['chunk8_printable_ascii']:.3f} vs {bs['null_chunk8_printable']:.3f}")


if __name__ == "__main__":
    main()

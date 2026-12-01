#!/usr/bin/env python3
"""
Arcus Grid Round 14 - Track 4: Bitstreams (Berlekamp-Massey, Runs, DFT, ASCII), Word Isomorphs & 6x6 Pos-Matrix
Seed: 20261238
"""

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path("/root/Projekte/Youtube/research/recording_all_validation.json")
OUT_PATH = Path("/root/Projekte/Youtube/research/round14/arcus_r14_track4_results.json")
SEED = 20261238

CLRS = list("ROYGBIV")
CLR_INT = {c: i + 1 for i, c in enumerate(CLRS)}


def load_records():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    recs = sorted(raw["records"], key=lambda r: (r["video"], r["position"]))
    assert len(recs) == 576
    return recs


def berlekamp_massey_gf2(bits):
    """Exact Berlekamp-Massey GF(2) linear complexity L over ints (as bitmasks or lists)."""
    n = len(bits)
    c = [0] * n
    b = [0] * n
    c[0] = 1
    b[0] = 1
    L = 0
    m = -1
    for N in range(n):
        d = bits[N]
        for i in range(1, L + 1):
            d ^= (c[i] & bits[N - i])
        if d == 1:
            t = c[: L + 1]
            shift = N - m
            limit = max(L, N + 1 - L)
            for i in range(shift, min(n, len(b) + shift)):
                if b[i - shift]:
                    c[i] ^= 1
            if 2 * L <= N:
                L = N + 1 - L
                m = N
                b[: len(t)] = t
                for j in range(len(t), n):
                    b[j] = 0
    return L


def wald_wolfowitz_runs_z(bits):
    n = len(bits)
    n1 = sum(bits)
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return 0, 0.0, 0.0
    runs = 1 + sum(1 for a, b in zip(bits[:-1], bits[1:]) if a != b)
    mu = 1.0 + (2.0 * n1 * n0) / n
    var = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / (n * n * (n - 1))
    sd = math.sqrt(var) if var > 0 else 1.0
    return runs, round(mu, 2), round((runs - mu) / sd, 3)


def dft_spectrum_test(bits, rng, n_nulls=100):
    """Full DFT power spectrum f=1..N//2 with normalized power P_f / mean_power vs shuffled nulls."""
    n = len(bits)
    half = n // 2
    two_pi_over_n = 2.0 * math.pi / n
    # Precompute cos/sin tables for f=1..half
    cos_t = [[math.cos(two_pi_over_n * f * t) for t in range(n)] for f in range(1, half + 1)]
    sin_t = [[math.sin(two_pi_over_n * f * t) for t in range(n)] for f in range(1, half + 1)]

    def max_norm_power(bseq):
        ones = [t for t, v in enumerate(bseq) if v == 1]
        p_mean = (len(ones) * (n - len(ones))) / n  # Parseval expected power per bin under white noise ~ n*p*(1-p)
        if p_mean == 0:
            return 0.0, []
        powers = []
        for idx in range(half):
            ct = cos_t[idx]
            st = sin_t[idx]
            re = sum(ct[t] for t in ones)
            im = sum(st[t] for t in ones)
            norm_p = (re * re + im * im) / p_mean
            powers.append((norm_p, idx + 1))
        powers.sort(reverse=True)
        return powers[0][0], powers[:3]

    obs_max, top3 = max_norm_power(bits)
    bw = list(bits)
    nl_max = []
    for _ in range(n_nulls):
        rng.shuffle(bw)
        mx, _ = max_norm_power(bw)
        nl_max.append(mx)
    p_val = (sum(1 for x in nl_max if x >= obs_max) + 1) / (n_nulls + 1)
    top3_fmt = [{"f": f, "period_events": round(n / f, 2), "norm_power": round(p, 3)} for p, f in top3]
    return {"n_bins": half, "obs_max_norm_power": round(obs_max, 3), "null_mean_max": round(sum(nl_max) / n_nulls, 3), "p_max_dft": round(p_val, 4), "top3": top3_fmt}


def ascii_byte_audit(bits):
    n = len(bits)
    best_ascii = 0.0
    best_info = None
    min_h = 9.0
    for msb_first in [True, False]:
        for off in range(8):
            nb = (n - off) // 8
            bs = []
            for k in range(nb):
                val = 0
                for j in range(8):
                    bit = bits[off + k * 8 + j]
                    if msb_first:
                        val = (val << 1) | bit
                    else:
                        val |= (bit << j)
                bs.append(val)
            asc = sum(1 for b in bs if 32 <= b <= 126) / nb
            cnt = Counter(bs)
            h = -sum((c / nb) * math.log2(c / nb) for c in cnt.values())
            if asc > best_ascii:
                best_ascii = asc
                best_info = {"msb_first": msb_first, "offset": off, "n_bytes": nb, "printable_frac": round(asc, 4), "H_byte_bits": round(h, 4)}
            if h < min_h:
                min_h = h
    return {"best_printable": best_info, "min_byte_H_bits": round(min_h, 4)}


def analyze_bitstreams(recs, rng):
    streams = {
        "Vclr_3bit_1728": [((CLR_INT[r["visual"][2]] >> shift) & 1) for r in recs for shift in (2, 1, 0)],
        "Vclr_b0": [CLR_INT[r["visual"][2]] & 1 for r in recs],
        "Vclr_b1": [(CLR_INT[r["visual"][2]] >> 1) & 1 for r in recs],
        "Vclr_b2": [(CLR_INT[r["visual"][2]] >> 2) & 1 for r in recs],
        "Mcol_ACF": [1 if r["morse"][0] in "ACF" else 0 for r in recs],
        "Vrow_145": [1 if r["visual"][1] in "145" else 0 for r in recs],
        "Vcol_ABC": [1 if r["visual"][0] in "ABC" else 0 for r in recs],
    }
    res = {}
    for sname, bits in streams.items():
        n = len(bits)
        bm_L = berlekamp_massey_gf2(bits)
        runs, r_mu, r_z = wald_wolfowitz_runs_z(bits)
        n_null_dft = 50 if n > 1000 else 120
        dft = dft_spectrum_test(bits, rng, n_nulls=n_null_dft)
        asc = ascii_byte_audit(bits)
        res[sname] = {
            "n_bits": n,
            "ones": sum(bits),
            "bm_linear_complexity_L": bm_L,
            "bm_expected_N_half": n / 2.0,
            "bm_diff_from_half": bm_L - (n / 2.0),
            "runs": {"obs": runs, "null_mean": r_mu, "z": r_z},
            "dft": dft,
            "ascii_packing": asc,
        }
        print(f"  done bitstream {sname}: L={bm_L}/{n//2}, runs_z={r_z}, dft_p={dft['p_max_dft']}", flush=True)
    return res


def video_isomorph_audit(recs, rng, n_perms=1000):
    by_v = [recs[v * 6 : (v + 1) * 6] for v in range(96)]
    specs = [
        ("Mcol", list(range(96)), lambda r: r["morse"][0]),
        ("Vcol", list(range(96)), lambda r: r["visual"][0]),
        ("Vrow", list(range(96)), lambda r: r["visual"][1]),
        ("Mrow_95clean", [v for v in range(96) if v != 94], lambda r: r["morse"][1]),
        ("Vclr", list(range(96)), lambda r: r["visual"][2]),
        ("Mclr_90clean", [v for v in range(96) if all(r["morse"][2] != "?" for r in by_v[v])], lambda r: r["morse"][2]),
    ]

    def canon(seq):
        mp = {}
        out = []
        for x in seq:
            if x not in mp:
                mp[x] = len(mp)
            out.append(mp[x])
        return tuple(out)

    res = {}
    for cname, vids, fn in specs:
        nv = len(vids)
        seqs = [tuple(fn(r) for r in by_v[v]) for v in vids]
        isos = [canon(s) for s in seqs]

        def metrics(s_list, i_list):
            ci = Counter(i_list)
            cs = Counter(s_list)
            return len(ci), max(ci.values()), sum(k * (k - 1) // 2 for k in cs.values())

        o_ui, o_mx, o_rep6 = metrics(seqs, isos)
        flat = [x for s in seqs for x in s]
        nl_ui, nl_mx, nl_rep6 = [], [], []
        for _ in range(n_perms):
            rng.shuffle(flat)
            ns = [tuple(flat[i * 6 : (i + 1) * 6]) for i in range(nv)]
            ni = [canon(s) for s in ns]
            u, m, r6 = metrics(ns, ni)
            nl_ui.append(u)
            nl_mx.append(m)
            nl_rep6.append(r6)

        def sm(o, nl):
            mu = sum(nl) / len(nl)
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / len(nl))
            return {"obs": o, "null": round(mu, 2), "z": round((o - mu) / sd, 3) if sd > 0 else 0.0}

        res[cname] = {
            "n_videos": nv,
            "unique_isomorphs": sm(o_ui, nl_ui),
            "max_isomorph_freq": sm(o_mx, nl_mx),
            "exact_6tuple_repeats": sm(o_rep6, nl_rep6),
            "top5_isomorphs": [["".join(str(x) for x in pat), cnt] for pat, cnt in Counter(isos).most_common(5)],
        }
    return res


def pos_6x6_mi_matrix(recs, rng, n_perms=500):
    by_v = [recs[v * 6 : (v + 1) * 6] for v in range(96)]
    vxys = [[by_v[v][p]["visual"][:2] for v in range(96)] for p in range(6)]
    mcols = [[by_v[v][p]["morse"][0] for v in range(96)] for p in range(6)]

    def mi96(xs, ys):
        cx = Counter(xs)
        cy = Counter(ys)
        cxy = Counter(zip(xs, ys))
        return sum((c / 96.0) * math.log2((c / 96.0) / ((cx[x] / 96.0) * (cy[y] / 96.0))) for (x, y), c in cxy.items())

    mat_z = [[0.0] * 6 for _ in range(6)]
    mat_mi = [[0.0] * 6 for _ in range(6)]
    offdiag_max_z = 0.0
    offdiag_best = None
    diag_zs = []
    for pv in range(6):
        xs = vxys[pv]
        for pm in range(6):
            ys = list(mcols[pm])
            obs = mi96(xs, ys)
            yw = list(ys)
            nl = []
            for _ in range(n_perms):
                rng.shuffle(yw)
                nl.append(mi96(xs, yw))
            mu = sum(nl) / n_perms
            sd = math.sqrt(sum((x - mu) ** 2 for x in nl) / n_perms)
            z = (obs - mu) / sd if sd > 0 else 0.0
            mat_mi[pv][pm] = round(obs, 4)
            mat_z[pv][pm] = round(z, 2)
            if pv == pm:
                diag_zs.append(round(z, 2))
            elif abs(z) > abs(offdiag_max_z):
                offdiag_max_z = round(z, 2)
                offdiag_best = (pv + 1, pm + 1, round(obs, 4), round(z, 2))

    return {"mi_matrix": mat_mi, "z_matrix": mat_z, "diag_zs": diag_zs, "offdiag_max": offdiag_best}


def main():
    rng = random.Random(SEED)
    recs = load_records()
    bs = analyze_bitstreams(recs, rng)
    iso = video_isomorph_audit(recs, rng, n_perms=1000)
    pm = pos_6x6_mi_matrix(recs, rng, n_perms=500)

    out = {"seed": SEED, "bitstreams": bs, "video_isomorphs": iso, "pos_6x6_mi_matrix": pm}
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Round 14 Track 4 Summary ===")
    print("Isomorphs:", {k: (v["unique_isomorphs"]["z"], v["exact_6tuple_repeats"]["obs"], v["exact_6tuple_repeats"]["z"]) for k, v in iso.items()})
    print("6x6 Pos MI diag z:", pm["diag_zs"], "| offdiag max:", pm["offdiag_max"])


if __name__ == "__main__":
    main()

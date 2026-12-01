"""Round 8 Track 4: Vclr Bit-Plane / XOR-1 / Gray-Code & 7! Mapping Optimality,
Bit-Stream ASCII/English Search, and Mclr Non-Uniformity Audit.

Reads research/recording_all_validation.json without modifying any validated files.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from itertools import permutations
from pathlib import Path

SEED = 20261211
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r8_track4_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_8_Bericht.txt"

CLRS = "ROYGBIV"
CLR_1 = {k: i + 1 for i, k in enumerate(CLRS)}
CLR_0 = {k: i for i, k in enumerate(CLRS)}
GRAY3 = [0, 1, 3, 2, 6, 7, 5]


def popcount(x: int) -> int:
    return bin(x).count("1")


def eval_bitstream(bits: list[int], label: str) -> dict:
    # Test 8-bit ASCII across 8 bit-offsets and both MSB/LSB bit-orders, plus 5-bit & 6-bit entropy
    best_ascii = {"printable_frac": 0.0}
    for msb_first in (True, False):
        for off in range(8):
            chars = []
            for i in range(off, len(bits) - 7, 8):
                b = 0
                for k in range(8):
                    bit = bits[i + k]
                    if msb_first:
                        b = (b << 1) | bit
                    else:
                        b |= bit << k
                chars.append(b)
            if not chars:
                continue
            pr = sum(1 for c in chars if 32 <= c <= 126 or c in (9, 10, 13))
            frac = pr / len(chars)
            if frac > best_ascii["printable_frac"]:
                best_ascii = {
                    "printable_frac": round(frac, 4),
                    "printable": f"{pr}/{len(chars)}",
                    "msb_first": msb_first,
                    "offset": off,
                    "sample": "".join(chr(c) if 32 <= c <= 126 else "." for c in chars[:40]),
                }
    # 5-bit entropy
    g5 = [sum((bits[i + k] << (4 - k)) for k in range(5)) for i in range(0, len(bits) - 4, 5)]
    c5 = Counter(g5)
    h5 = -sum((v / len(g5)) * math.log2(v / len(g5)) for v in c5.values()) if g5 else 0.0
    return {"label": label, "n_bits": len(bits), "ones": sum(bits), "best_8bit_ascii": best_ascii, "h_5bit": round(h5, 4)}


def main() -> None:
    rng = random.Random(SEED)
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]

    # 1. Vclr 3-bit XOR transitions within videos (n=480) vs across videos (n=95)
    within_pairs = [(records[i]["visual"][2], records[i + 1]["visual"][2]) for i in range(575) if records[i]["video"] == records[i + 1]["video"]]
    across_pairs = [(records[i]["visual"][2], records[i + 1]["visual"][2]) for i in range(575) if records[i]["video"] != records[i + 1]["video"]]

    xor1_within = Counter(CLR_1[a] ^ CLR_1[b] for a, b in within_pairs)
    xor1_across = Counter(CLR_1[a] ^ CLR_1[b] for a, b in across_pairs)

    # Bit-flip rates under ROYGBIV = 1..7 and 0..6 and Gray
    def bit_flip_stats(pairs: list[tuple[str, str]], mp: dict[str, int]) -> dict:
        flips = [0, 0, 0]
        ham = Counter()
        for a, b in pairs:
            x = mp[a] ^ mp[b]
            ham[popcount(x)] += 1
            for bit in range(3):
                if (x >> bit) & 1:
                    flips[bit] += 1
        return {"n": len(pairs), "bit_flips_b0_b1_b2": flips, "hamming_dist": dict(sorted(ham.items()))}

    # Exact null preserving per-video multiset (2000 perms)
    by_v = [[records[v * 6 + p]["visual"][2] for p in range(6)] for v in range(96)]
    null_xor_counts = {x: [] for x in range(8)}
    for _ in range(2000):
        c_tmp = Counter()
        for vr in by_v:
            sh = list(vr)
            rng.shuffle(sh)
            for p in range(5):
                c_tmp[CLR_1[sh[p]] ^ CLR_1[sh[p + 1]]] += 1
        for x in range(8):
            null_xor_counts[x].append(c_tmp[x])

    xor_z = {}
    for x in range(8):
        arr = null_xor_counts[x]
        m = sum(arr) / len(arr)
        sd = math.sqrt(sum((v - m) ** 2 for v in arr) / len(arr))
        xor_z[str(x)] = {"obs": xor1_within[x], "null_mean": round(m, 2), "z": round((xor1_within[x] - m) / sd if sd else 0.0, 2)}

    # Test ALL 7! = 5040 bijections ROYGBIV -> 1..7 for max XOR == 1 (and min mean Hamming distance)
    obs_trans = Counter(within_pairs)
    pair_list = [(CLRS.index(a), CLRS.index(b), cnt) for (a, b), cnt in obs_trans.items()]
    all_5040_xor1 = []
    all_5040_ham = []
    for perm in permutations(range(1, 8)):
        x1 = 0
        hsum = 0
        for ai, bi, cnt in pair_list:
            xr = perm[ai] ^ perm[bi]
            if xr == 1:
                x1 += cnt
            hsum += cnt * popcount(xr)
        label = "".join(CLRS[perm.index(v)] for v in range(1, 8))
        # wait: perm[i] is code for CLRS[i], so label for codes 1..7:
        code_to_clr = "".join(CLRS[perm.index(code)] for code in range(1, 8))
        all_5040_xor1.append((x1, code_to_clr))
        all_5040_ham.append((hsum, code_to_clr))
    all_5040_xor1.sort(reverse=True)
    all_5040_ham.sort()
    canon_rank_xor1 = next(idx + 1 for idx, (_, lbl) in enumerate(all_5040_xor1) if lbl == CLRS)
    canon_rank_ham = next(idx + 1 for idx, (_, lbl) in enumerate(all_5040_ham) if lbl == CLRS)

    # 2. Extract candidate bit-streams from Vclr
    v1_bits = [CLR_1[r["visual"][2]] for r in records]
    stream_tests = [
        eval_bitstream([x & 1 for x in v1_bits], "Vclr_1..7_bit0_all576"),
        eval_bitstream([(x >> 1) & 1 for x in v1_bits], "Vclr_1..7_bit1_all576"),
        eval_bitstream([(x >> 2) & 1 for x in v1_bits], "Vclr_1..7_bit2_all576"),
        eval_bitstream([1 if (CLR_1[a] ^ CLR_1[b]) == 1 else 0 for a, b in within_pairs], "Vclr_within_is_XOR1_480"),
        eval_bitstream([1 if (CLR_0[b] - CLR_0[a]) % 7 in (1, 2, 3) else 0 for a, b in within_pairs], "Vclr_within_fwd_step_480"),
    ]

    # 3. Mclr within-video XOR1 distribution (excluding '?' in last positions)
    m_within = [(records[i]["morse"][2], records[i + 1]["morse"][2])
                for i in range(575)
                if records[i]["video"] == records[i + 1]["video"] and records[i]["morse"][2] != "?" and records[i + 1]["morse"][2] != "?"]
    mxor1 = Counter(CLR_1[a] ^ CLR_1[b] for a, b in m_within)

    res = {
        "seed": SEED,
        "Vclr_within_XOR_1_to_7_z": xor_z,
        "Vclr_across_XOR_1_to_7": {str(k): xor1_across[k] for k in range(8)},
        "Vclr_bit_flips_1to7": bit_flip_stats(within_pairs, CLR_1),
        "Vclr_bit_flips_0to6": bit_flip_stats(within_pairs, CLR_0),
        "Vclr_bit_flips_gray3": bit_flip_stats(within_pairs, {k: GRAY3[i] for i, k in enumerate(CLRS)}),
        "all_5040_xor1_top10": all_5040_xor1[:10],
        "canonical_ROYGBIV_rank_in_5040_xor1": canon_rank_xor1,
        "all_5040_min_hamming_top10": all_5040_ham[:10],
        "canonical_ROYGBIV_rank_in_5040_hamming": canon_rank_ham,
        "bitstream_tests": stream_tests,
        "Mclr_within_XOR_1_to_7": {str(k): mxor1[k] for k in range(8)},
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    lines = [
        "",
        "======================================================================",
        "TRACK 4: Vclr BIT-EBENEN (XOR 1 / GRAY / 7!-OPT) & Mclr-ÜBERGÄNGE",
        "======================================================================",
        f"1. Vclr innerhalb Video XOR (ROYGBIV=1..7) gegen Multiset-Null: {xor_z}",
        f"   Bit-Flips (1..7): {res['Vclr_bit_flips_1to7']}",
        f"   Bit-Flips (0..6): {res['Vclr_bit_flips_0to6']}",
        f"   Kanonisches ROYGBIV=1..7 Rang unter allen 5040 Permutationen: XOR==1 Rang {canon_rank_xor1}/5040 (Top3={all_5040_xor1[:3]}), Min-Hamming Rang {canon_rank_ham}/5040 (Top3={all_5040_ham[:3]})",
        f"2. Bitstream-Tests (ASCII/5-Bit): {stream_tests}",
        f"3. Mclr innerhalb Video XOR (1..7): {res['Mclr_within_XOR_1_to_7']}",
    ]
    prev = OUT_REPORT.read_text(encoding="utf-8") if OUT_REPORT.exists() else ""
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Track 4 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

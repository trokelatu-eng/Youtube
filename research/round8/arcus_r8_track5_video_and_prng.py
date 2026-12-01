"""Round 8 Track 5: Video-Level 6-Bit/Braille/Base64 Encodings,
PRNG/Recurrence Fingerprinting, and 6x6 Superposition Heatmaps.

Reads research/recording_all_validation.json without modifying any validated files.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

SEED = 20261212
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "recording_all_validation.json"
OUT_JSON = ROOT / "arcus_r8_track5_results.json"
OUT_REPORT = ROOT / "Arcus_Runde_8_Bericht.txt"

COLS = "ABCDEF"
ROWS = "123456"
CLRS = "ROYGBIV"
COL_I = {c: i for i, c in enumerate(COLS)}
ROW_I = {r: i for i, r in enumerate(ROWS)}
CLR_1 = {k: i + 1 for i, k in enumerate(CLRS)}

# Standard Grade-1 Braille 6-dot pattern -> a..z (dots 1..6 as bits 0..5)
BRAILLE_AZ = {
    0b000001: "a", 0b000011: "b", 0b001001: "c", 0b011001: "d", 0b010001: "e",
    0b001011: "f", 0b011011: "g", 0b010011: "h", 0b001010: "i", 0b011010: "j",
    0b000101: "k", 0b000111: "l", 0b001101: "m", 0b011101: "n", 0b010101: "o",
    0b001111: "p", 0b011111: "q", 0b010111: "r", 0b001110: "s", 0b011110: "t",
    0b100101: "u", 0b100111: "v", 0b111010: "w", 0b101101: "x", 0b111101: "y",
    0b110101: "z",
}
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def ioc(seq: list) -> float:
    n = len(seq)
    c = Counter(seq)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1)) if n > 1 else 0.0


def entropy(seq: list) -> float:
    n = len(seq)
    c = Counter(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values()) if n else 0.0


def main() -> None:
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))["records"]

    # Build dom_all for feature 'dom_Mcol_hit'
    dom_all = {}
    for c in COLS:
        for rw in ROWS:
            xy = c + rw
            dom_all[xy] = Counter(r["morse"][0] for r in records if r["visual"][:2] == xy).most_common(1)[0][0]

    features = {
        "Mcol_in_ACF": lambda r: 1 if r["morse"][0] in "ACF" else 0,
        "Vrow_in_145": lambda r: 1 if r["visual"][1] in "145" else 0,
        "Vcol_in_ABE": lambda r: 1 if r["visual"][0] in "ABE" else 0,
        "dom_Mcol_hit": lambda r: 1 if dom_all[r["visual"][:2]] == r["morse"][0] else 0,
        "Mclr_in_YGRB": lambda r: 1 if r["morse"][2] in "YGRB" else 0,
        "Vclr_1to7_lsb": lambda r: CLR_1[r["visual"][2]] & 1,
        "Mrow_ge4": lambda r: 1 if ROW_I[r["morse"][1]] >= 3 else 0,
        "Vrow_ge4": lambda r: 1 if ROW_I[r["visual"][1]] >= 3 else 0,
        "Mcol_geD": lambda r: 1 if COL_I[r["morse"][0]] >= 3 else 0,
        "Vcol_geD": lambda r: 1 if COL_I[r["visual"][0]] >= 3 else 0,
        "Vxy_inner4x4": lambda r: 1 if (1 <= COL_I[r["visual"][0]] <= 4 and 1 <= ROW_I[r["visual"][1]] <= 4) else 0,
        "Mxy_inner4x4": lambda r: 1 if (1 <= COL_I[r["morse"][0]] <= 4 and 1 <= ROW_I[r["morse"][1]] <= 4) else 0,
    }

    video_6bit_results = []
    for fname, fn in features.items():
        bits = [fn(r) for r in records]
        # Pack 6 bits per video (MSB first and LSB first)
        vals_msb = [sum(bits[v * 6 + p] << (5 - p) for p in range(6)) for v in range(96)]
        vals_lsb = [sum(bits[v * 6 + p] << p for p in range(6)) for v in range(96)]
        # Braille letters fraction
        br_msb = sum(1 for x in vals_msb if x in BRAILLE_AZ)
        br_lsb = sum(1 for x in vals_lsb if x in BRAILLE_AZ)
        # 8-bit ASCII across 8 phases on 576 bits
        best_asc = 0
        for off in range(8):
            chars = [sum(bits[i + k] << (7 - k) for k in range(8)) for i in range(off, 576 - 7, 8)]
            pr = sum(1 for c in chars if 32 <= c <= 126)
            if pr > best_asc:
                best_asc = pr
        video_6bit_results.append({
            "feature": fname,
            "ones_of_576": sum(bits),
            "uniq_6bit": len(set(vals_msb)),
            "H_6bit": round(entropy(vals_msb), 4),
            "IoC_6bit": round(ioc(vals_msb), 5),
            "braille_az_max": max(br_msb, br_lsb),
            "best_8bit_ascii_of_72": best_asc,
            "b64_msb_sample": "".join(B64[x] for x in vals_msb[:24]),
        })

    # 2. PRNG / Linear Recurrence mod 6 or 7: X[t] = (a*X[t-1] + b*X[t-2] + c) mod m
    recurrence_results = {}
    streams = {
        "Mcol": ([COL_I[r["morse"][0]] for r in records], 6),
        "Mrow": ([ROW_I[r["morse"][1]] for r in records], 6),
        "Vcol": ([COL_I[r["visual"][0]] for r in records], 6),
        "Vrow": ([ROW_I[r["visual"][1]] for r in records], 6),
        "Vclr": ([CLR_1[r["visual"][2]] - 1 for r in records], 7),
    }
    for sname, (seq, m) in streams.items():
        # Global recurrence
        best_g = (-1, None)
        best_w = (-1, None)
        for a in range(m):
            for b in range(m):
                for c in range(m):
                    hg = sum(1 for t in range(2, len(seq)) if (a * seq[t - 1] + b * seq[t - 2] + c) % m == seq[t])
                    if hg > best_g[0]:
                        best_g = (hg, (a, b, c))
                    hw = sum(1 for v in range(96) for p in range(2, 6) if (a * seq[v * 6 + p - 1] + b * seq[v * 6 + p - 2] + c) % m == seq[v * 6 + p])
                    if hw > best_w[0]:
                        best_w = (hw, (a, b, c))
        # Conditional entropy H(X[t] | X[t-1], X[t-2]) within videos
        triples = [(seq[v * 6 + p - 2], seq[v * 6 + p - 1], seq[v * 6 + p]) for v in range(96) for p in range(2, 6)]
        c_ctx = Counter((x0, x1) for x0, x1, _ in triples)
        c_all = Counter(triples)
        h_cond = -sum((cnt / len(triples)) * math.log2(cnt / c_ctx[(x0, x1)]) for (x0, x1, _), cnt in c_all.items())
        recurrence_results[sname] = {
            "m": m,
            "best_global_hits_of_574": best_g[0],
            "best_global_abc": best_g[1],
            "best_within_hits_of_384": best_w[0],
            "best_within_abc": best_w[1],
            "cond_H_order2_within": round(h_cond, 4),
            "uncond_H": round(entropy(seq), 4),
        }

    # 3. 6x6 Superposition heatmaps across blocks
    heatmaps = {}
    for label, lo, hi in [("V01_12", 1, 12), ("V01_24", 1, 24), ("V01_36", 1, 36), ("V37_96", 37, 96), ("V01_96", 1, 96)]:
        sub = [r for r in records if lo <= r["video"] <= hi]
        vc = Counter(r["visual"][:2] for r in sub)
        mc = Counter(r["morse"][:2] for r in sub)
        heatmaps[label] = {
            "Vxy_min_max": (min(vc.get(c + r, 0) for c in COLS for r in ROWS), max(vc.get(c + r, 0) for c in COLS for r in ROWS)),
            "Mxy_min_max": (min(mc.get(c + r, 0) for c in COLS for r in ROWS), max(mc.get(c + r, 0) for c in COLS for r in ROWS)),
            "Vxy_H": round(entropy([r["visual"][:2] for r in sub]), 4),
            "Mxy_H": round(entropy([r["morse"][:2] for r in sub]), 4),
        }

    res = {
        "seed": SEED,
        "video_6bit_streams": video_6bit_results,
        "prng_recurrence_mod_6_7": recurrence_results,
        "superposition_heatmaps": heatmaps,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    lines = [
        "",
        "======================================================================",
        "TRACK 5: VIDEO-LEVEL 6-BIT / BRAILLE / PRNG-REKURRENZ & SUPERPOSITION",
        "======================================================================",
        "1. Video-Level 6-Bit Streams (max IoC / ASCII / Braille):",
    ]
    for item in video_6bit_results:
        lines.append(
            f"   {item['feature']:15s}: H={item['H_6bit']:.3f}, IoC={item['IoC_6bit']:.4f}, "
            f"Braille={item['braille_az_max']}/96, ASCII={item['best_8bit_ascii_of_72']}/72, b64={item['b64_msb_sample']}"
        )
    lines += [
        f"2. Lineare Rekurrenz X[t]=(aX[t-1]+bX[t-2]+c) mod m: {recurrence_results}",
        f"3. 6x6 Superposition Entropie: {heatmaps}",
    ]
    prev = OUT_REPORT.read_text(encoding="utf-8") if OUT_REPORT.exists() else ""
    OUT_REPORT.write_text(prev + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} and appended Track 5 to {OUT_REPORT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bounded, predefined arithmetic checks for six literal repetition counts.

This program reads the saved specification before evaluating any output. It
does not search encodings, character permutations, offsets, or plaintexts.
Root persists these reproducible analysis artifacts with the wider work.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from functools import reduce
from operator import xor
from pathlib import Path


BASE = Path(__file__).resolve().parent
PREFIX = "arcus_digit5_repeat_"
COLORS = "ROYGBIV"
FORMULAS = ("S_M", "S_V", "D252", "D256", "W_XOR", "X_M", "X_V", "X_PAIR")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(token: str) -> int | None:
    if "?" in token:
        return None
    assert len(token) == 3 and token[0] in "ABCDEF" and token[1] in "123456"
    assert token[2] in COLORS
    return 7 * (6 * (int(token[1]) - 1) + ord(token[0]) - ord("A")) + COLORS.index(token[2])


def weighted_sum(weights: list[int], values: list[int | None]) -> int | None:
    result = 0
    for weight, value in zip(weights, values, strict=True):
        if weight == 0:
            continue
        if value is None:
            return None
        result += weight * value
    return result


def repeated_xor(weights: list[int], values: list[int | None]) -> int | None:
    result = 0
    for weight, value in zip(weights, values, strict=True):
        # Symbolic cancellation precedes the unknown-value check.
        if weight % 2 == 0:
            continue
        if value is None:
            return None
        result ^= value
    return result


def evaluate(weights: list[int], morse: list[int | None], visual: list[int]) -> dict:
    sm, sv = weighted_sum(weights, morse), weighted_sum(weights, visual)
    xm, xv = repeated_xor(weights, morse), repeated_xor(weights, visual)
    assert sv is not None and xv is not None
    return {
        "S_M": sm,
        "S_V": sv,
        "D252": None if sm is None else (sv - sm) % 252,
        "D256": None if sm is None else (sv - sm) % 256,
        "W_XOR": None if sm is None else sm ^ sv,
        "X_M": xm,
        "X_V": xv,
        "X_PAIR": None if xm is None else xm ^ xv,
    }


def ascii_class(value: int) -> str:
    if 32 <= value <= 126:
        return "printable_ASCII"
    if 0 <= value <= 31 or value == 127:
        return "ASCII_control"
    return "outside_7bit_ASCII"


def metrics(rows: list[dict], variant: str, formula: str) -> dict:
    known = [(row["video"], row[variant][formula]) for row in rows if row[variant][formula] is not None]
    unknown_videos = [row["video"] for row in rows if row[variant][formula] is None]
    bucket = Counter(ascii_class(value) for _, value in known)
    by_value = defaultdict(list)
    for video, value in known:
        by_value[value].append(video)
    collisions = [
        {"value": value, "videos": videos}
        for value, videos in sorted(by_value.items())
        if len(videos) > 1
    ]
    nonprintable = [
        {"video": video, "value": value, "class": ascii_class(value)}
        for video, value in known if ascii_class(value) != "printable_ASCII"
    ]
    status = (
        "excluded_by_known_nonprintable_value" if nonprintable else
        "unresolved_due_to_unknown_values" if unknown_videos else
        "all_96_values_printable_ASCII"
    )
    values = [value for _, value in known]
    return {
        "known": len(known),
        "unknown": len(unknown_videos),
        "unknown_videos": unknown_videos,
        "printable_ASCII": bucket["printable_ASCII"],
        "ASCII_controls": bucket["ASCII_control"],
        "outside_7bit_ASCII": bucket["outside_7bit_ASCII"],
        "distinct_known_values": len(set(values)),
        "minimum_known_value": min(values) if values else None,
        "maximum_known_value": max(values) if values else None,
        "known_value_collisions": collisions,
        "first_three_nonprintable_witnesses": nonprintable[:3],
        "complete_direct_printable_ASCII_reading": status,
    }


def main() -> None:
    spec_path = BASE / (PREFIX + "spec.json")
    spec = json.loads(spec_path.read_text())
    assert tuple(item["id"] for item in spec["formulas"]) == FORMULAS
    raw_source_path = BASE / "arcus_source.csv"
    raw_before = sha256(raw_source_path)
    input_path = BASE / spec["input"]
    data = json.loads(input_path.read_text())
    records = data["records"]
    assert len(records) == 576
    by_video = defaultdict(list)
    for record in records:
        by_video[record["video"]].append(record)
    assert sorted(by_video) == list(range(1, 97))
    counts = {
        "visual_triplets": len(records),
        "accepted_full_morse_triplets": sum(encode(r["morse"]) is not None for r in records),
        "strict_morse_triplets": sum(r["strictly_supported_for_constraint_tests"] for r in records),
        "ordinary_identified_morse_triplets": sum(all(s == "identified" for s in r["morse_character_statuses"]) for r in records),
    }
    assert counts == {
        "visual_triplets": 576, "accepted_full_morse_triplets": 570,
        "strict_morse_triplets": 563, "ordinary_identified_morse_triplets": 557,
    }
    rows = []
    for video in range(1, 97):
        events = sorted(by_video[video], key=lambda r: r["position"])
        assert [r["position"] for r in events] == list(range(1, 7))
        assert all(r["title_number"] == f"{video:06d}" for r in events)
        assert all(r["visual_matches_source"] for r in events)
        weights = [int(d) for d in f"{video:06d}"]
        assert weights[:4] == [0, 0, 0, 0]
        m_accepted = [encode(r["morse"]) for r in events]
        m_strict = [value if r["strictly_supported_for_constraint_tests"] else None
                    for r, value in zip(events, m_accepted, strict=True)]
        visual = [encode(r["visual"]) for r in events]
        assert all(value is not None for value in visual)
        row = {
            "video": video,
            "title": f"{video:06d}",
            "weights": weights,
            "positive_weight_positions": [p for p, d in enumerate(weights, 1) if d > 0],
            "odd_weight_positions": [p for p, d in enumerate(weights, 1) if d % 2],
            "accepted": evaluate(weights, m_accepted, visual),
            "strict": evaluate(weights, m_strict, visual),
            "position_5_6_evidence": [
                {
                    "position": r["position"],
                    "morse": r["morse"], "visual": r["visual"],
                    "morse_statuses": r["morse_character_statuses"],
                    "morse_strict": r["strictly_supported_for_constraint_tests"],
                    "z_morse_accepted": encode(r["morse"]),
                    "z_morse_strict": encode(r["morse"]) if r["strictly_supported_for_constraint_tests"] else None,
                    "z_visual": encode(r["visual"]),
                }
                for r in events if r["position"] in (5, 6)
            ],
        }
        # Check the literal repeated-XOR implementation on fully known inputs.
        for channel_values in (m_accepted, visual):
            active = [(d, v) for d, v in zip(weights, channel_values, strict=True) if d > 0]
            if all(v is not None for _, v in active):
                literal = reduce(xor, [v for d, v in active for _ in range(d)], 0)
                assert literal == repeated_xor(weights, channel_values)
        rows.append(row)

    even_videos = [row["video"] for row in rows if all(d % 2 == 0 for d in row["weights"])]
    assert len(even_videos) == 24
    for row in rows:
        if row["video"] in even_videos:
            assert all(row[variant][key] == 0 for variant in ("accepted", "strict") for key in ("X_M", "X_V", "X_PAIR"))
    # Selected interpretation checks are fixed in the specification, not cherry-picked text.
    for video, weights in ((1, [0,0,0,0,0,1]), (2, [0,0,0,0,0,2]),
                           (10, [0,0,0,0,1,0]), (12, [0,0,0,0,1,2])):
        assert rows[video - 1]["weights"] == weights
    assert rows[1]["accepted"]["S_M"] is None
    assert rows[1]["accepted"]["X_M"] == 0
    result = {
        "specification": spec,
        "provenance": {
            "input": input_path.name,
            "input_sha256": sha256(input_path),
            "specification_sha256": sha256(spec_path),
            "raw_source_sha256_before": raw_before,
            "raw_source_sha256_after": sha256(raw_source_path),
            "raw_source_changed": sha256(raw_source_path) != raw_before,
            "data_counts": counts,
        },
        "run_accounting": {
            "formula_definitions": len(FORMULAS),
            "videos_per_variant": 96,
            "data_qualification_variants": 2,
            "additional_formulas_or_encoding_scans": 0,
            "direct_ASCII_reading_only": True,
            "plaintext_search_performed": False,
        },
        "metrics": {
            variant: {formula: metrics(rows, variant, formula) for formula in FORMULAS}
            for variant in ("accepted", "strict")
        },
        "parity_invariant": {
            "proof": "x XOR x = 0; d equal copies reduce to x for odd d and 0 for even d. Thus six even repetition counts imply output 0 for each channel and their XOR, even when some x are unknown.",
            "count": len(even_videos),
            "videos": even_videos,
            "count_derivation": "Five even tens digits times five even units digits, minus 000000: 5*5-1=24. All remaining titles are at most 000088 and therefore within 000001..000096.",
            "codebook_limit": "For each repeated-XOR formula, these 24 videos share one result. Therefore at most 73 distinct labels across 96 videos are possible, even before any additional collisions.",
            "scope": "Independent of the numerical alphabet if each repeated copy of a token has the same value. Does not cover state-changing copies or another decoding stage."
        },
        "selected_illustrations": [rows[n - 1] for n in (1, 2, 10, 12)],
        "rows": rows,
    }
    assert result["provenance"]["raw_source_changed"] is False
    assert all(
        value["complete_direct_printable_ASCII_reading"] == "excluded_by_known_nonprintable_value"
        for variant in result["metrics"].values() for value in variant.values()
    )
    (BASE / (PREFIX + "results.json")).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "ARCUS GRID: sechs Dezimalziffern als Wiederholungszahlen",
        "",
        "Die Spezifikation lag vor der Auswertung separat als JSON vor.",
        "Genau acht Formeln, 96 Videos, zwei Datenqualifikationen; keine zusätzliche Umcodierung und keine Klartextsuche.",
        "Daten: 576 geprüfte Bildtripel; 570 akzeptierte Morsetripel, davon 563 streng verwendbar (557 gewöhnlich vollständig identifiziert).",
        "Die strenge Variante maskiert nur Morsewerte; alle 576 geprüften Bildwerte bleiben verwendbar.",
        "",
        "Deutung: 000001 = Ereignis 6 einmal; 000002 = Ereignis 6 zweimal; 000010 = Ereignis 5 einmal; 000012 = Ereignis 5 einmal und Ereignis 6 zweimal.",
        "Bei 000001..000096 sind die ersten vier Gewichte immer 0. Diese Deutung verwendet deshalb ausschließlich die letzten beiden Ereignisse.",
        "Numerische Konvention: z = 7*(6*(Zeile-1)+Spaltenindex) + Farbindex, A..F = 0..5, ROYGBIV = 0..6. Sie ist eine Annahme, kein rekonstruiertes Urheberalphabet.",
        "",
        "Formeln: S_M und S_V = gewichtete Summe; D252/D256 = (S_V-S_M) modulo 252/256; W_XOR = S_M XOR S_V; X_M und X_V = Wiederholungs-XOR; X_PAIR = X_M XOR X_V.",
        "Bei Summen ignoriert Gewicht 0 ein unbekanntes Token; ein unbekanntes Token mit positivem Gewicht ergibt eine unbekannte Summe. Bei XOR heben sich auch unbekannte Tokens mit geradem Gewicht paarweise auf.",
        "",
        "Direkte ASCII-Lesung: je Video ein Ergebnis, Reihenfolge 000001..000096; druckbar sind 32..126. 127 ist DEL und nicht druckbar. Keine zusätzliche Reduktion der Rohsummen oder des Summen-XOR.",
        "",
        "Variante/Formel | bekannt | druckbar | Steuerzeichen | außerhalb 7-bit | verschiedene bekannte Werte | Min..Max",
    ]
    for variant, label in (("accepted", "akzeptiert"), ("strict", "streng")):
        for formula in FORMULAS:
            m = result["metrics"][variant][formula]
            lines.append(f"{label}/{formula} | {m['known']} | {m['printable_ASCII']} | {m['ASCII_controls']} | {m['outside_7bit_ASCII']} | {m['distinct_known_values']} | {m['minimum_known_value']}..{m['maximum_known_value']}")
    lines += [
        "",
        "Alle acht festgelegten Ausgaben enthalten bereits bei bekannten Werten nicht druckbare Zeichen bzw. Werte außerhalb von 7-bit-ASCII. Daher ergibt keine die vollständige Nachricht aus 96 direkt druckbaren ASCII-Zeichen. Unsichere Enden können diese bekannten Gegenbeispiele nicht reparieren.",
        "Das ist keine Widerlegung von Gewichtungen als Zwischenstufe, anderer Alphabete, Codebüchern oder zustandsabhängigen Wiederholungen.",
        "",
        "XOR-Invariante: x XOR x = 0. Gerade Wiederholungszahl -> 0, ungerade -> x. Das gilt auch bei unbekanntem x und unabhängig von einer fest gewählten numerischen Symbolcodierung.",
        "24 Titel haben ausschließlich gerade Ziffern: " + ", ".join(f"{n:06d}" for n in even_videos) + ".",
        "Alle 24 ergeben X_M = X_V = X_PAIR = 0, in beiden Datenvarianten. Eine alleinige Wiederholungs-XOR-Ausgabe kann damit höchstens 73 verschiedene Labels für 96 Videos liefern, also keine eindeutige Zuordnung zu 96 Codebuchzeichen.",
        "Bei Video 000002 ist die letzte Morsefarbe unbekannt: S_M bleibt unbekannt, X_M ist trotzdem bewiesen 0.",
        "",
        "Alle 96 Einzelwerte, Status und Belege stehen im Ergebnis-JSON. Die ursprüngliche CSV blieb unverändert. Kein frischer Holdout: ausgewertet wurden die bekannten Daten.",
    ]
    (BASE / (PREFIX + "notes.txt")).write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "files": [PREFIX + "analysis.py", PREFIX + "spec.json", PREFIX + "results.json", PREFIX + "notes.txt"],
        "data_counts": counts,
        "metrics": {
            v: {f: {k: m[k] for k in ("known", "printable_ASCII", "ASCII_controls", "outside_7bit_ASCII", "distinct_known_values")}
                for f, m in fm.items()}
            for v, fm in result["metrics"].items()
        },
        "all_even_digit_videos": even_videos,
        "raw_source_unchanged": not result["provenance"]["raw_source_changed"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

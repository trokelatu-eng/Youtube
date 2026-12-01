#!/usr/bin/env python3
"""Bounded hash/merkle extraction; read the saved specification before running."""
from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
PREFIX = "arcus_bitcoin5_extract_"
COLORS = "ROYGBIV"
STRICT_STATUSES = {"identified", "identified_terminal_fragment"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def orient(r, c, reflection, turns):
    if reflection:
        c = 5-c
    for _ in range(turns):
        r, c = c, 5-r
    return 6*r+c


def possibilities(record, channel, mode, reflection, turns):
    token = record[channel]
    status = record["morse_character_statuses"] if channel == "morse" else ["identified"]*3
    domains = [list(range(6)), list(range(6)), list(range(7))]
    values = [None if token[0] == "?" else ord(token[0])-65,
              None if token[1] == "?" else int(token[1])-1,
              None if token[2] == "?" else COLORS.index(token[2])]
    for k in range(3):
        if values[k] is not None and (mode == "accepted" or status[k] in STRICT_STATUSES):
            domains[k] = [values[k]]
    return {(orient(r, c, reflection, turns), f)
            for c, r, f in itertools.product(*domains)}


def invariant(values):
    values = set(values)
    return next(iter(values)) if len(values) == 1 else None


def reorder(values, reverse):
    if not reverse:
        return values
    return [v for i in range(0, len(values), 6) for v in reversed(values[i:i+6])]


def pack(values, unit_bits):
    group = 8//unit_bits
    assert len(values) % group == 0
    output = []
    for start in range(0, len(values), group):
        units = values[start:start+group]
        if any(v is None for v in units):
            output.append(None)
        else:
            byte = 0
            for value in units:
                byte = (byte << unit_bits) | value
            output.append(byte)
    return output


def byte_class(v):
    if 32 <= v <= 126:
        return "printable_ASCII"
    if v in (9,10,13):
        return "ordinary_whitespace"
    if v < 128:
        return "other_ASCII_control"
    return "outside_7bit_ASCII"


def describe(units, unit_bits, reverse):
    sequence = reorder(units, reverse)
    data = pack(sequence, unit_bits)
    counts = Counter(byte_class(v) for v in data if v is not None)
    forbidden = [{"byte_index_zero_based": i, "value": v, "class": byte_class(v)}
                 for i,v in enumerate(data) if v is not None and byte_class(v) in
                 ("other_ASCII_control", "outside_7bit_ASCII")]
    unknown = sum(v is None for v in data)
    return {
        "bytes": len(data), "known_bytes": len(data)-unknown, "unknown_bytes": unknown,
        "known_units": sum(v is not None for v in units),
        **{key: counts[key] for key in ("printable_ASCII", "ordinary_whitespace", "other_ASCII_control", "outside_7bit_ASCII")},
        "first_forbidden_byte": forbidden[0] if forbidden else None,
        "status": "excluded_by_known_forbidden_byte" if forbidden else
                  "unresolved_unknown_bytes" if unknown else "all_bytes_direct_ASCII_or_whitespace",
        "hex_bytes_question_marks_unknown": "".join("??" if v is None else f"{v:02x}" for v in data),
    }


def relation_check(records, mbits, vbits, reflection, turns, layout, color_reverse, reverse):
    evidence = []
    for idx, record in enumerate(records):
        if not record["strictly_supported_for_constraint_tests"]:
            continue
        m, v = mbits[idx], vbits[idx]
        assert m is not None and v is not None
        evidence.append((idx, m ^ v))
    assert len(evidence) == 563
    by_value = {}
    by_position = defaultdict(dict)
    def witness(idx, x):
        r = records[idx]
        addresses = {}
        for channel in ("morse", "visual"):
            possibilities_here = possibilities(r, channel, "strict", reflection, turns)
            assert len(possibilities_here) == 1
            q, f = next(iter(possibilities_here))
            if color_reverse:
                f = 6-f
            addresses[channel] = 7*q+f if layout == "7q+f" else 36*f+q
        return {
            "video": r["video"], "original_position": r["position"],
            "output_position": 7-r["position"] if reverse else r["position"],
            "morse": r["morse"], "visual": r["visual"],
            "morse_bit": mbits[idx], "visual_bit": vbits[idx], "xor": x,
            "bit_indices": addresses,
        }
    for idx, x in evidence:
        by_value.setdefault(x, witness(idx, x))
        position = records[idx]["position"]
        by_position[position].setdefault(x, witness(idx, x))
    phase_conflicts = [p for p in sorted(by_position) if len(by_position[p]) > 1]
    first_phase = phase_conflicts[0] if phase_conflicts else None
    return {
        "strict_input_pairs_checked": len(evidence),
        "all_Mbit_equals_Vbit": 1 not in by_value,
        "equality_counterexample": by_value.get(1),
        "xor_globally_constant": len(by_value) == 1,
        "global_constant_counterexamples": list(by_value.values()) if len(by_value) > 1 else [],
        "xor_constant_at_each_position": not phase_conflicts,
        "phase_constant_counterexamples": list(by_position[first_phase].values()) if first_phase else [],
    }


def aggregate(models):
    by_stream = defaultdict(Counter)
    for model in models:
        for stream, output in model["streams"].items():
            by_stream[stream][output["status"]] += 1
    return {stream: dict(counts) for stream, counts in by_stream.items()}


def main():
    spec_path = BASE/(PREFIX+"spec.json")
    spec = json.loads(spec_path.read_text())
    validation_path, blocks_path = BASE/spec["data"], BASE/spec["block_data"]
    if not blocks_path.exists():
        raise SystemExit("Block data are not yet available; no extraction has been run.")
    raw_path = BASE/"arcus_source.csv"
    source_before = sha(raw_path)
    validation = json.loads(validation_path.read_text())
    records = sorted(validation["records"], key=lambda r:(r["video"],r["position"]))
    assert len(records) == 576
    assert [(r["video"],r["position"]) for r in records] == list(itertools.product(range(1,97),range(1,7)))
    accepted_full = sum("?" not in r["morse"] for r in records)
    strict_full = sum(r["strictly_supported_for_constraint_tests"] for r in records)
    strict_coordinates = sum(all(s in STRICT_STATUSES for s in r["morse_character_statuses"][:2]) for r in records)
    assert (accepted_full,strict_full,strict_coordinates) == (570,563,575)
    block_source = json.loads(blocks_path.read_text())
    blocks = {int(b["height"]): b for b in block_source["blocks"]}
    assert all(n in blocks for n in range(1,97))
    fields = spec["fields"]
    field_bytes = {}
    for field in fields:
        for reverse_bytes in (False, True):
            field_bytes[field,reverse_bytes] = {}
            for n in range(1,97):
                value = bytes.fromhex(blocks[n][field])
                assert len(value) == 32
                field_bytes[field,reverse_bytes][n] = value[::-1] if reverse_bytes else value
    orientation_permutations = [tuple(orient(r,c,f,t) for r in range(6) for c in range(6))
                                for f in (False,True) for t in range(4)]
    assert len(set(orientation_permutations)) == 8
    assert all(set(p) == set(range(36)) for p in orientation_permutations)
    candidates = {}
    for reflection,turns,channel,mode in itertools.product((False,True),range(4),("morse","visual"),("accepted","strict")):
        candidates[reflection,turns,channel,mode] = [possibilities(r,channel,mode,reflection,turns) for r in records]
    stream_inputs = [("morse_accepted","morse","accepted"),
                     ("morse_strict","morse","strict"),
                     ("visual","visual","strict")]

    nibble_models = []
    for field,reflection,turns,reverse_bytes,reverse in itertools.product(fields,(False,True),range(4),(False,True),(False,True)):
        streams = {}
        for name,channel,mode in stream_inputs:
            nibs = [invariant(int(field_bytes[field,reverse_bytes][record["video"]].hex()[q],16)
                              for q,_ in candidate)
                    for record,candidate in zip(records,candidates[reflection,turns,channel,mode],strict=True)]
            streams[name] = describe(nibs,4,reverse)
        nibble_models.append({
            "model_index": len(nibble_models),
            "parameters": {"field":field,"reflection":reflection,"quarter_turns_clockwise":turns,
                           "reverse_bytes":reverse_bytes,"reverse_events":reverse},
            "streams":streams,
        })

    bit_models = []
    for field,layout,color_reverse,reflection,turns,reverse_bytes,lsb_first,reverse in itertools.product(
        fields,("7q+f","36f+q"),(False,True),(False,True),range(4),(False,True),(False,True),(False,True)):
        extracted = {}
        for name,channel,mode in stream_inputs:
            values = []
            for record,candidate in zip(records,candidates[reflection,turns,channel,mode],strict=True):
                raw = field_bytes[field,reverse_bytes][record["video"]]
                possible_bits = set()
                for q,f in candidate:
                    if color_reverse:
                        f = 6-f
                    i = 7*q+f if layout == "7q+f" else 36*f+q
                    assert 0 <= i < 252
                    b,k = divmod(i,8)
                    possible_bits.add((raw[b] >> (k if lsb_first else 7-k)) & 1)
                values.append(invariant(possible_bits))
            extracted[name] = values
        for mode in ("accepted","strict"):
            extracted["xor_"+mode] = [None if m is None or v is None else m^v
                for m,v in zip(extracted["morse_"+mode],extracted["visual"],strict=True)]
        relations = relation_check(records,extracted["morse_strict"],extracted["visual"],
                                   reflection,turns,layout,color_reverse,reverse)
        bit_models.append({
            "model_index":len(bit_models),
            "parameters":{"field":field,"index_formula":layout,"reverse_color_order":color_reverse,
                          "reflection":reflection,"quarter_turns_clockwise":turns,
                          "reverse_bytes":reverse_bytes,"bits_within_byte_LSB_first":lsb_first,
                          "reverse_events":reverse},
            "streams":{name:describe(values,1,reverse) for name,values in extracted.items()},
            "relations":relations,
        })
    assert len(nibble_models) == 64 and len(bit_models) == 512

    byte_checks = []
    for reflection,turns in itertools.product((False,True),range(4)):
        for name,channel,mode in stream_inputs:
            categories = Counter()
            first_oob = None
            for record,candidate in zip(records,candidates[reflection,turns,channel,mode],strict=True):
                qs = sorted({q for q,_ in candidate})
                if all(q >= 32 for q in qs):
                    categories["guaranteed_out_of_bounds"] += 1
                    if first_oob is None:
                        first_oob = {"video":record["video"],"position":record["position"],
                                     "token":record[channel],"candidate_q":qs}
                elif all(q < 32 for q in qs):
                    categories["guaranteed_in_bounds"] += 1
                else:
                    categories["uncertain_in_or_out_of_bounds"] += 1
            byte_checks.append({"reflection":reflection,"quarter_turns_clockwise":turns,
                                "stream":name,"counts":dict(categories),"first_out_of_bounds":first_oob,
                                "complete_direct_byte_addressing_rejected":first_oob is not None})
    relation_summary = {
        key:sum(model["relations"][key] for model in bit_models)
        for key in ("all_Mbit_equals_Vbit","xor_globally_constant","xor_constant_at_each_position")
    }
    summary = {
        "nibble_configuration_count":len(nibble_models),
        "bit_configuration_count":len(bit_models),
        "nibble_stream_reports":sum(len(m["streams"]) for m in nibble_models),
        "bit_stream_reports":sum(len(m["streams"]) for m in bit_models),
        "stream_reports_are_not_independent_model_counts":True,
        "nibble_direct_character_results":aggregate(nibble_models),
        "bit_direct_character_results":aggregate(bit_models),
        "bit_relation_survivors_out_of_512":relation_summary,
        "byte_addressing_orientation_stream_checks":len(byte_checks),
        "byte_addressing_checks_rejected_by_observed_OOB":sum(c["complete_direct_byte_addressing_rejected"] for c in byte_checks),
        "Morse_component_qualification":{
            "accepted_full_triplets":accepted_full,"strict_full_triplets":strict_full,
            "strict_known_coordinates":strict_coordinates,"qualified_extra_coordinate":"Video 95 position 6: B2V, row 2 has timing distortion; accepted uses 2, strict checks all six rows.",
        },
    }
    output = {
        "specification":spec,"summary":summary,
        "provenance":{"validation_sha256":sha(validation_path),"block_data_sha256":sha(blocks_path),
                      "specification_sha256":sha(spec_path),"raw_source_sha256_before":source_before,
                      "raw_source_sha256_after":sha(raw_path),"raw_source_unchanged":source_before==sha(raw_path)},
        "byte_addressing_checks":byte_checks,"nibble_models":nibble_models,"bit_models":bit_models,
    }
    assert output["provenance"]["raw_source_unchanged"]
    (BASE/(PREFIX+"results.json")).write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
    lines = [
        "ARCUS GRID: vorab festgelegte Auslesung aus Bitcoin-Blockhash und Merkle-Wurzel",
        "",
        "Zuordnung: Video n -> Blockhöhe n, n=1..96. Genesisblock 0 wird nicht ausgelesen. Keine Offsetsuche.",
        "Die Spezifikation lag vor der Auswertung separat vor; keine Textbewertung oder Suche nach lesbaren Fragmenten.",
        "",
        "Hexpositionen: 64 Einstellungen = 2 Felder x 8 D4-Rasterorientierungen x 2 Ereignisrichtungen x 2 Byteordnungen.",
        "Jeweils 6 Hexstellen pro Video ergeben 288 Bytes je Kanal. Die Byteumkehr vertauscht vollständige Bytes, keine einzelnen Hexzeichen.",
        "Bitpositionen: 512 Einstellungen = 2 Felder x 2 Indexformeln x 2 Farbrichtungen x 8 D4 x 2 Byteordnungen x 2 Bitrichtungen x 2 Ereignisrichtungen.",
        "Jeweils 6 Bits pro Video ergeben 72 Bytes; zusätzlich wurde das positionsweise XOR von Morse- und Bildbit ausgewertet.",
        "",
        "Qualifikation: 570 akzeptierte bzw. 563 vollständig streng belegte Morsetripel. Bei unbekannten Farben werden alle sieben Werte geprüft; ein Extraktionswert gilt nur als bekannt, wenn alle Möglichkeiten übereinstimmen.",
        "Für die strenge Variante werden unsichere Komponenten einzeln variiert. Dadurch können auch Teilbeobachtungen ein sicheres Bit liefern. Video 95 Position 6 hat eine unsichere Zeilenziffer: akzeptiert wird 2 verwendet, streng werden alle sechs Zeilen geprüft. Die 576 Bildtripel bleiben verfügbar.",
        "",
        "Direkte Zeichenausgabe: druckbares ASCII 32..126 sowie Tab 9, LF 10 und CR 13 werden getrennt gezählt. Andere Steuerzeichen und Bytes 128..255 widersprechen dieser direkten Lesung.",
    ]
    for family,key in (("Hex", "nibble_direct_character_results"),("Bit","bit_direct_character_results")):
        for stream,counts in summary[key].items():
            lines.append(f"{family}/{stream}: {json.dumps(counts,ensure_ascii=False,sort_keys=True)}")
    lines += [
        "",
        "Notwendige Bild/Ton-Relationen, ausschließlich auf den 563 vollständig streng belegten Paaren:",
        *[f"{key}: {value} von 512 Einstellungen ohne Widerspruch." for key,value in relation_summary.items()],
        "Jedes gescheiterte Modell enthält genaue Gegenbeispiele im Ergebnis-JSON. Es gibt keine Rangliste der Trefferquoten.",
        "",
        f"Reine Byteadressierung: {summary['byte_addressing_checks_rejected_by_observed_OOB']} von {len(byte_checks)} Kombinationen aus D4 und Kanalqualifikation haben nachgewiesene Indizes außerhalb der 32 Bytes. q=32..35 wird nicht durch Modulo repariert.",
        "",
        "Die Interpretation jeder Sechserbitgruppe als Base64-Zeichen erzeugt konstruktionsbedingt 96 Alphabetzeichen. Das allein wäre kein Fund; dieselben 576 Bits werden hier direkt zu 72 Bytes gepackt.",
        "Diese Auslesetests schließen andere Blockzuordnungen, zusätzliche Decodierschritte oder andere Verbindungen zwischen Bild und Ton nicht aus. Sie sind keine kryptographische Lösung.",
        "Ausgewertet wurden bekannte Daten, kein frischer Holdout. Die ursprüngliche CSV blieb unverändert.",
    ]
    (BASE/(PREFIX+"notes.txt")).write_text("\n".join(lines)+"\n")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

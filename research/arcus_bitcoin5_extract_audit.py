"""Independent sample audit of the Bitcoin nibble/bit extraction.

No helpers from arcus_bitcoin5_extract_analysis.py are imported. We build
display hex and binary strings directly, use closed-form D4 coordinates,
and evaluate candidate characters symbolically before packing output bytes.
Only eight explicitly selected settings are replayed; no full enumeration.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
COLORS = "ROYGBIV"
SELECTED_BIT_MODEL_IDS = (0, 128, 256, 384, 239, 341, 511, 26)
ADMISSIBLE = {"identified", "identified_terminal_fragment"}


def read(name):
    return json.loads((ROOT / name).read_text())


def coord(token, parameters):
    r, c = int(token[1])-1, ord(token[0])-65
    reflected = parameters["reflection"]
    t = parameters["quarter_turns_clockwise"]
    closed_forms = {
        (False, 0): (r, c),
        (False, 1): (c, 5-r),
        (False, 2): (5-r, 5-c),
        (False, 3): (5-c, r),
        (True, 0): (r, 5-c),
        (True, 1): (5-c, 5-r),
        (True, 2): (5-r, c),
        (True, 3): (c, r),
    }
    row, column = closed_forms[reflected, t]
    return 6*row+column


def candidate_tokens(record, channel, mode):
    raw = record[channel]
    statuses = record["morse_character_statuses"] if channel == "morse" else ["identified"]*3
    full_domains = ("ABCDEF", "123456", COLORS)
    choices = []
    for i, alphabet in enumerate(full_domains):
        use_known = raw[i] in alphabet and (mode == "accepted" or statuses[i] in ADMISSIBLE)
        choices.append(raw[i] if use_known else alphabet)
    return ["".join(chars) for chars in product(*choices)]


def as_hex(block, parameters):
    original = block[parameters["field"]]
    assert len(original) == 64
    pairs = [original[i:i+2] for i in range(0, 64, 2)]
    if parameters["reverse_bytes"]:
        pairs.reverse()
    return "".join(pairs)


def as_bits(hexadecimal, parameters):
    # Reverse bit characters within each byte for LSB addressing, independently
    # of the preceding operation that reverses whole byte pairs.
    result = []
    for i in range(0, 64, 2):
        bit_chars = f"{int(hexadecimal[i:i+2],16):08b}"
        result.append(bit_chars[::-1] if parameters["bits_within_byte_LSB_first"] else bit_chars)
    return "".join(result)


def address(token, parameters):
    q = coord(token, parameters)
    f = COLORS.index(token[2])
    if parameters["reverse_color_order"]:
        f = 6-f
    return 7*q+f if parameters["index_formula"] == "7q+f" else 36*f+q


def single_value(candidates):
    values = frozenset(candidates)
    return tuple(values)[0] if len(values) == 1 else None


def classify(byte):
    if byte in (9, 10, 13):
        return "ordinary_whitespace"
    if 32 <= byte <= 126:
        return "printable_ASCII"
    return "outside_7bit_ASCII" if byte >= 128 else "other_ASCII_control"


def packed_report(values, bits_per_unit, reverse_events):
    # Reverse only the six observed events of a video, not their output bits.
    ordered = []
    for i in range(0, 576, 6):
        group = values[i:i+6]
        ordered.extend(reversed(group) if reverse_events else group)
    width = 8 // bits_per_unit
    packed = []
    for i in range(0, len(ordered), width):
        group = ordered[i:i+width]
        if None in group:
            packed.append(None)
        else:
            bit_string = "".join(format(value, f"0{bits_per_unit}b") for value in group)
            packed.append(int(bit_string, 2))
    counts = Counter(classify(byte) for byte in packed if byte is not None)
    forbidden = next(({"byte_index_zero_based": i, "value": byte, "class": classify(byte)}
        for i, byte in enumerate(packed) if byte is not None
        and classify(byte) in ("other_ASCII_control", "outside_7bit_ASCII")), None)
    unknown = packed.count(None)
    return {
        "bytes": len(packed), "known_bytes": len(packed)-unknown, "unknown_bytes": unknown,
        "known_units": len(values)-values.count(None),
        **{key: counts[key] for key in ("printable_ASCII", "ordinary_whitespace",
                                       "other_ASCII_control", "outside_7bit_ASCII")},
        "first_forbidden_byte": forbidden,
        "status": "excluded_by_known_forbidden_byte" if forbidden else
                  "unresolved_unknown_bytes" if unknown else "all_bytes_direct_ASCII_or_whitespace",
        "hex_bytes_question_marks_unknown": "".join("??" if byte is None else format(byte, "02x") for byte in packed),
    }


def sample_record_evidence(record, parameters, blocks, mode="strict"):
    hex_chars = as_hex(blocks[record["video"]], parameters)
    bit_chars = as_bits(hex_chars, parameters)
    output = {"video": record["video"], "position": record["position"],
              "morse": record["morse"], "visual": record["visual"], "channels": {}}
    for channel in ("morse", "visual"):
        candidates = candidate_tokens(record, channel, mode)
        details = []
        for token in candidates:
            q = coord(token, parameters)
            index = address(token, parameters)
            details.append({"token": token, "q": q,
                "nibble": int(hex_chars[q],16), "bit_index": index, "bit": int(bit_chars[index])})
        output["channels"][channel] = {
            "candidates": details,
            "known_nibble_or_null": single_value(x["nibble"] for x in details),
            "known_bit_or_null": single_value(x["bit"] for x in details),
        }
    return output


def main():
    records = sorted(read("recording_all_validation.json")["records"],
                     key=lambda record: (record["video"], record["position"]))
    assert [(r["video"], r["position"]) for r in records] == list(product(range(1,97), range(1,7)))
    blocks = {block["height"]: block for block in read("arcus_bitcoin5_blocks.json")["blocks"]}
    original = read("arcus_bitcoin5_extract_results.json")
    record_lookup = {(record["video"],record["position"]): record for record in records}
    checked_nibble_models = {}
    audit_cases = []
    for model_id in SELECTED_BIT_MODEL_IDS:
        model = original["bit_models"][model_id]
        assert model["model_index"] == model_id
        parameters = model["parameters"]
        nibble_parameters = {key: parameters[key] for key in (
            "field", "reflection", "quarter_turns_clockwise", "reverse_bytes", "reverse_events")}
        nibble_model = next(m for m in original["nibble_models"] if m["parameters"] == nibble_parameters)
        units, nibble_units = {}, {}
        for name, channel, mode in (("morse_accepted", "morse", "accepted"),
                                    ("morse_strict", "morse", "strict"),
                                    ("visual", "visual", "strict")):
            units[name], nibble_units[name] = [], []
            for record in records:
                candidates = candidate_tokens(record, channel, mode)
                hex_chars = as_hex(blocks[record["video"]], parameters)
                bit_chars = as_bits(hex_chars, parameters)
                bits = {int(bit_chars[address(token, parameters)]) for token in candidates}
                nibbles = {int(hex_chars[coord(token, parameters)],16) for token in candidates}
                units[name].append(single_value(bits))
                nibble_units[name].append(single_value(nibbles))
        for qualification in ("accepted", "strict"):
            units["xor_"+qualification] = [None if m is None else m ^ v
                for m, v in zip(units["morse_"+qualification], units["visual"])]
        bit_reports = {}
        for name, values in units.items():
            report = packed_report(values, 1, parameters["reverse_events"])
            assert report == model["streams"][name], (model_id, name)
            assert report["bytes"] == 72
            bit_reports[name] = report
        nibble_reports = {}
        for name, values in nibble_units.items():
            report = packed_report(values, 4, parameters["reverse_events"])
            assert report == nibble_model["streams"][name], (nibble_model["model_index"], name)
            assert report["bytes"] == 288
            nibble_reports[name] = report
        checked_nibble_models[nibble_model["model_index"]] = {
            "parameters": nibble_parameters, "streams": nibble_reports,
            "first_video_three_bytes": {name: report["hex_bytes_question_marks_unknown"][:6]
                                        for name, report in nibble_reports.items()},
        }

        # Recompute the limited bit-relation predicates, and directly verify
        # every witness saved for these selected cases against original records.
        evidence = []
        phases = defaultdict(set)
        for i, record in enumerate(records):
            if record["strictly_supported_for_constraint_tests"]:
                m, v = units["morse_strict"][i], units["visual"][i]
                assert m is not None and v is not None
                evidence.append(m ^ v)
                phases[record["position"]].add(m ^ v)
        assert len(evidence) == 563
        relations = {
            "all_Mbit_equals_Vbit": set(evidence) == {0},
            "xor_globally_constant": len(set(evidence)) == 1,
            "xor_constant_at_each_position": all(len(values) == 1 for values in phases.values()),
        }
        for key, value in relations.items():
            assert model["relations"][key] == value, (model_id, key)
        witnesses = []
        relations_saved = model["relations"]
        if relations_saved["equality_counterexample"]:
            witnesses.append(relations_saved["equality_counterexample"])
        witnesses.extend(relations_saved["global_constant_counterexamples"])
        witnesses.extend(relations_saved["phase_constant_counterexamples"])
        for witness in witnesses:
            record = record_lookup[witness["video"], witness["original_position"]]
            local = sample_record_evidence(record, parameters, blocks)
            for channel, field in (("morse", "morse_bit"), ("visual", "visual_bit")):
                candidates = local["channels"][channel]["candidates"]
                assert len(candidates) == 1
                assert candidates[0]["bit_index"] == witness["bit_indices"][channel]
                assert candidates[0]["bit"] == witness[field]
            assert witness["xor"] == witness["morse_bit"] ^ witness["visual_bit"]
            assert witness["output_position"] == (
                7-witness["original_position"] if parameters["reverse_events"] else witness["original_position"])

        unknown_color = sample_record_evidence(record_lookup[2,6], parameters, blocks)
        assert len(unknown_color["channels"]["morse"]["candidates"]) == 7
        uncertain_row = sample_record_evidence(record_lookup[95,6], parameters, blocks)
        assert len(uncertain_row["channels"]["morse"]["candidates"]) == 6
        v1 = [sample_record_evidence(record_lookup[1, p], parameters, blocks) for p in range(1,7)]
        audit_cases.append({
            "bit_model_index": model_id, "parameters": parameters,
            "nibble_model_index": nibble_model["model_index"],
            "all_stream_reports_match": True, "relations_recomputed": relations,
            "stored_relation_witnesses_verified": len(witnesses),
            "bit_streams": bit_reports,
            "first_video_events_in_chronological_order": v1,
            "unknown_color_V2P6_all_seven_candidates": unknown_color,
            "strict_uncertain_row_V95P6_all_six_candidates": uncertain_row,
        })

    output = {
        "method": "Independent displayed hex pairs and binary strings, closed-form D4 transforms, character-domain sets, then string-based byte packing. No extraction helper import.",
        "source_hashes": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            "recording_all_validation.json", "arcus_bitcoin5_blocks.json",
            "arcus_bitcoin5_extract_spec.json", "arcus_bitcoin5_extract_results.json")},
        "selected_bit_models": list(SELECTED_BIT_MODEL_IDS),
        "selected_bit_configuration_count": len(audit_cases),
        "distinct_nibble_configuration_count": len(checked_nibble_models),
        "bit_stream_reports_compared": 5*len(audit_cases),
        "distinct_nibble_stream_reports_compared": 3*len(checked_nibble_models),
        "all_reported_stream_bytes_masks_counts_and_statuses_match": True,
        "all_saved_relation_witnesses_for_selected_models_match": True,
        "limitations": [
            "A sample implementation audit, not a second enumeration of64 nibble or512 bit configurations.",
            "Only the already specified settings are checked. No new alphabet, index formula, offset, scoring or extraction family.",
            "ASCII exclusion concerns direct bytes; arbitrary downstream encodings are not excluded.",
            "Uncertainty is propagated per character exactly as specified; an unknown candidate set is collapsed only when every candidate yields the same unit.",
        ],
        "nibble_audits": checked_nibble_models,
        "bit_audits": audit_cases,
    }
    (ROOT/"arcus_bitcoin5_extract_audit.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps({key: value for key, value in output.items() if key not in ("nibble_audits", "bit_audits")},indent=2))
    for case in audit_cases:
        m = case["unknown_color_V2P6_all_seven_candidates"]["channels"]["morse"]
        print("V2P6",case["bit_model_index"],"indices",[x["bit_index"] for x in m["candidates"]],
              "candidate_bits",[x["bit"] for x in m["candidates"]],"known",m["known_bit_or_null"])


if __name__ == "__main__":
    main()

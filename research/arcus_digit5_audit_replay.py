"""Independent physical-token replay of selected digit/feedback models.

Does not import the feedback searcher's code or its permutation helpers.
That search stores original labels at current cells.  This audit instead
stores each original token's current (row, column), moves tokens forward,
and finds the token at an observed address by lookup.  This independently
checks inverse normalization after mixed row/column movement.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
COLORS = "ROYGBIV"
MODES = ("triplet_to_triplet", "coord_to_coord", "triplet_to_coord")


def load(name):
    return json.loads((ROOT / name).read_text())


def token_positions():
    return [(label // 6, label % 6) for label in range(36)]


def push_tokens(positions, axis, line, distance):
    """Move physical tokens forward; retain token identities as list indices."""
    moved = []
    for row, column in positions:
        if axis == "row" and row == line:
            column = (column + distance) % 6
        elif axis == "column" and column == line:
            row = (row + distance) % 6
        moved.append((row, column))
    assert len(set(moved)) == 36
    return moved


def parse(triplet):
    return int(triplet[1]) - 1, ord(triplet[0]) - ord("A"), COLORS.index(triplet[2])


def decode(code, full):
    if full:
        cell, color = divmod(code, 7)
    else:
        cell, color = code, None
    row, column = divmod(cell, 6)
    return chr(ord("A") + column) + str(row + 1) + (COLORS[color] if full else "")


def line_digits(video, order):
    written = [int(c) for c in f"{video:06d}"]
    indices = []
    for line in range(6):
        offset = (line + order["roll"]) % 6
        indices.append(5 - offset if order["reverse"] else offset)
    assert indices == order["order"]
    return [written[index] % 6 for index in indices]


def simulate(spec, order, records):
    """Return normalized full triplets, indexed by the original source index."""
    by_video = defaultdict(list)
    for index, record in enumerate(records):
        by_video[record["video"]].append((index, record))
    normalized = {}
    for video, events in sorted(by_video.items()):
        events.sort(key=lambda pair: pair[1]["position"])
        assert [r["position"] for _, r in events] == list(range(1, 7))
        digits = line_digits(video, order)
        sides = spec["moving_sides"]
        directions = {
            "M": 0 if sides == "V" else 1,
            "V": 0 if sides == "M" else (-1 if sides == "both_opposite" else 1),
        }
        positions = {channel: token_positions() for channel in ("M", "V")}
        for channel in positions:
            for line, digit in enumerate(digits):
                positions[channel] = push_tokens(
                    positions[channel], spec["initial_axis"], line,
                    directions[channel] * spec["seed_sign"] * digit,
                )
        for index, record in events:
            # Unknown sixth-event colors never affect a later state.
            if record["strictly_supported_for_constraint_tests"]:
                event = {"M": parse(record["morse"]), "V": parse(record["visual"])}
                values = {}
                for channel in positions:
                    row, column, color = event[channel]
                    label = positions[channel].index((row, column))
                    values[channel] = 7 * label + color
                normalized[index] = (values["M"], values["V"])
            if record["position"] == 6:
                continue
            assert record["morse_character_statuses"] == ["identified"] * 3
            event = {"M": parse(record["morse"]), "V": parse(record["visual"])}
            source_channel, source_component = spec["line_source"].split("_")
            line = event[source_channel][0 if source_component == "row" else 1]
            rule = spec["amount"]
            if rule == "one":
                distance = 1
            elif rule == "title_digit_on_line":
                distance = digits[line]
            else:
                color_channel, _, origin = rule.split("_")
                distance = event[color_channel][2] + (origin == "one")
            for channel in positions:
                positions[channel] = push_tokens(
                    positions[channel], spec["update_axis"], line,
                    directions[channel] * spec["update_sign"] * distance,
                )
    assert len(normalized) == 563
    return normalized


def projected(pair, mode):
    source, target = pair
    if mode == "coord_to_coord":
        source //= 7
    if mode != "triplet_to_triplet":
        target //= 7
    return source, target


def metrics(normalized, records, mode, predicate=lambda record: True):
    distributions = defaultdict(Counter)
    training = defaultdict(set)
    first_values = {}
    witness = None
    count = 0
    for index in sorted(normalized):
        record = records[index]
        if not predicate(record):
            continue
        source, target = projected(normalized[index], mode)
        distributions[source][target] += 1
        count += 1
        if record["video"] <= 48:
            training[source].add(target)
        if source not in first_values:
            first_values[source] = (target, index)
        elif witness is None and target != first_values[source][0]:
            original_target, original_index = first_values[source]
            witness = [source, original_target, target, original_index, index]
    conflicts = sum(len(targets) > 1 for targets in distributions.values())
    removals = sum(sum(targets.values()) - max(targets.values()) for targets in distributions.values())
    return [len(distributions), conflicts, removals,
            sum(len(targets) > 1 for targets in training.values()),
            *(witness if witness is not None else [None] * 5)], count


def select(specifications):
    # Fixed parameter-coverage rule, not selected for low residuals or text quality.
    ids = [194, 3267]
    for order_id in range(12):
        desired = {
            "order_id": order_id,
            "seed_sign": (-1, 1)[order_id % 2],
            "initial_axis": ("row", "column")[order_id % 2],
            "update_axis": ("column", "row")[order_id % 2],
            "line_source": ("M_column", "M_row", "V_column", "V_row")[order_id % 4],
            "amount": ("one", "title_digit_on_line", "M_color_zero", "M_color_one",
                       "V_color_zero", "V_color_one")[order_id % 6],
            "update_sign": (-1, 1)[(order_id // 2) % 2],
            "moving_sides": ("M", "V", "both_same", "both_opposite")[order_id % 4],
        }
        spec = next(s for s in specifications if all(s[key] == value for key, value in desired.items()))
        if spec["id"] not in ids:
            ids.append(spec["id"])
    return ids


def main():
    source_name = "recording_all_validation.json"
    records = load(source_name)["records"]
    plan = load("arcus_digit5_feedback_specification.json")
    reported = load("arcus_digit5_feedback_results.json")
    ids = select(plan["specifications"])
    audits = []
    for spec_id in ids:
        spec = plan["specifications"][spec_id]
        assert spec["id"] == spec_id
        order = plan["orders"][spec["order_id"]]
        normalized = simulate(spec, order, records)
        outcomes = {}
        for mode in MODES:
            calculated, count = metrics(normalized, records, mode)
            stored = reported["rows"][mode][spec_id]
            assert stored[0] == spec_id
            assert calculated == stored[2:], (spec_id, mode, calculated, stored)
            assert calculated[1] > 0
            ordinary, ordinary_count = metrics(normalized, records, mode,
                lambda record: record["morse_character_statuses"] == ["identified"] * 3)
            nonterminal, nonterminal_count = metrics(normalized, records, mode,
                lambda record: record["position"] < 6)
            assert ordinary[1] > 0 and nonterminal[1] > 0
            key, out1, out2, index1, index2 = calculated[4:]
            first, second = records[index1], records[index2]
            assert first["morse_character_statuses"] == second["morse_character_statuses"] == ["identified"] * 3
            outcomes[mode] = {
                "matches_reported_metrics_and_witness": True,
                "strict_record_count": count,
                "conflicting_keys": calculated[1],
                "minimum_record_removals": calculated[2],
                "ordinary_record_count": ordinary_count,
                "ordinary_conflicting_keys": ordinary[1],
                "nonterminal_record_count": nonterminal_count,
                "nonterminal_conflicting_keys": nonterminal[1],
                "witness": {
                    "input_code": key,
                    "input": decode(key, mode != "coord_to_coord"),
                    "output_codes": [out1, out2],
                    "outputs": [decode(value, mode == "triplet_to_triplet") for value in (out1, out2)],
                    "records": [{k: record[k] for k in ("video", "position", "morse", "visual",
                                "morse_character_statuses")} for record in (first, second)],
                },
            }
        audits.append({"specification": spec, "order": order, "outcomes": outcomes})
    output = {
        "method": "Independent forward token positions, then physical-address lookup; no imported feedback code.",
        "source": source_name,
        "source_sha256": hashlib.sha256((ROOT / source_name).read_bytes()).hexdigest(),
        "feedback_specification_sha256": hashlib.sha256((ROOT / "arcus_digit5_feedback_specification.json").read_bytes()).hexdigest(),
        "feedback_results_sha256": hashlib.sha256((ROOT / "arcus_digit5_feedback_results.json").read_bytes()).hexdigest(),
        "parameter_sets_replayed": len(ids),
        "parameter_projection_cases_checked": len(ids) * len(MODES),
        "all_reported_metrics_and_witnesses_match": True,
        "all_selected_models_fail_also_on_nonterminal_ordinary_data": True,
        "scope": "Sample implementation audit of 14 out of 18432 parameter combinations, with all 563 normalized observations per selected model; not an independent full enumeration.",
        "selection": "Twelve parameter-coverage cases plus supplied models194 and3267; all12 digit orders, all6 amount rules, all4 side rules, all4 line sources, both signs and both mixed-axis orders.",
        "audits": audits,
    }
    (ROOT / "arcus_digit5_audit_replay.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "audits"}, indent=2))


if __name__ == "__main__":
    main()

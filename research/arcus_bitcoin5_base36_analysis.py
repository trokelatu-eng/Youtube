"""Bounded test: six 6x6 coordinates as six base36 digits.

Exactly eight D4 orientations and forward/reverse temporal order are tested.
Colors, offsets, custom alphabets, plaintext scoring and blockchain data are
not used. Column-major numbering is already the transpose D4 orientation.
"""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "recording_all_validation.json"
BASE = 36
THRESHOLDS = (400_000, 1_000_000)
ORIENTATIONS = (
    ("identity", "(r,c)", lambda r, c: (r, c)),
    ("rotate90", "(c,5-r)", lambda r, c: (c, 5-r)),
    ("rotate180", "(5-r,5-c)", lambda r, c: (5-r, 5-c)),
    ("rotate270", "(5-c,r)", lambda r, c: (5-c, r)),
    ("mirror_left_right", "(r,5-c)", lambda r, c: (r, 5-c)),
    ("mirror_up_down", "(5-r,c)", lambda r, c: (5-r, c)),
    ("transpose_column_major", "(c,r)", lambda r, c: (c, r)),
    ("anti_transpose", "(5-c,5-r)", lambda r, c: (5-c, 5-r)),
)


def point(token):
    column = ord(token[0]) - ord("A")
    row = int(token[1]) - 1
    assert 0 <= row < 6 and 0 <= column < 6
    return row, column


def number(digits):
    value = 0
    for digit in digits:
        assert 0 <= digit < BASE
        value = BASE * value + digit
    return value


def describe(record):
    return {key: record[key] for key in (
        "video", "position", "morse", "visual", "morse_character_statuses"
    )}


def main():
    source = json.loads(SOURCE.read_text())
    records = source["records"]
    assert len(records) == 576
    by_video = defaultdict(list)
    for record in records:
        for channel in ("morse", "visual"):
            point(record[channel])
        by_video[record["video"]].append(record)
    for events in by_video.values():
        events.sort(key=lambda event: event["position"])
        assert [event["position"] for event in events] == list(range(1, 7))
    assert sorted(by_video) == list(range(1, 97))
    # Check the declared eight transforms are distinct permutations.
    transformed_grids = []
    for _, _, transform in ORIENTATIONS:
        transformed = tuple(transform(r, c) for r in range(6) for c in range(6))
        assert len(set(transformed)) == 36
        transformed_grids.append(transformed)
    assert len(set(transformed_grids)) == 8

    readings = []
    all_values = []
    for channel in ("morse", "visual"):
        for direction in ("forward", "reverse"):
            for orientation, formula, transform in ORIENTATIONS:
                values = []
                for video, chronological in sorted(by_video.items()):
                    events = chronological if direction == "forward" else list(reversed(chronological))
                    digits = []
                    for event in events:
                        row, column = transform(*point(event[channel]))
                        digits.append(6 * row + column)
                    value = number(digits)
                    result = {"video": video, "digits": digits, "value": value}
                    values.append(result)
                    all_values.append({"channel": channel, "direction": direction,
                        "orientation": orientation, **result})
                readings.append({"channel": channel, "direction": direction,
                    "orientation": orientation, "coordinate_transform": formula,
                    "minimum": min(values, key=lambda row: row["value"]),
                    "maximum": max(values, key=lambda row: row["value"]),
                    "counts_at_or_below": {str(limit): sum(row["value"] <= limit for row in values)
                                          for limit in THRESHOLDS},
                    "values": values})
    assert len(all_values) == 3072

    # For <=1,000,000 both leading base36 digits must be zero, since 36^4>1,000,000.
    # A D4 transform maps exactly one original corner to zero.
    corners = {"A1", "F1", "A6", "F6"}
    corner_prefixes = []
    for channel in ("morse", "visual"):
        for direction in ("forward", "reverse"):
            for video, events in sorted(by_video.items()):
                ordered = events if direction == "forward" else list(reversed(events))
                first, second = ordered[:2]
                if first[channel][:2] == second[channel][:2] and first[channel][:2] in corners:
                    candidates = [{**value, "first_three_digits_lower_bound": value["digits"][2] * BASE**3}
                        for value in all_values if value["channel"] == channel
                        and value["direction"] == direction and value["video"] == video
                        and value["digits"][:2] == [0, 0]]
                    corner_prefixes.append({"channel": channel, "direction": direction,
                        "video": video, "leading_raw_coordinates": [first[channel][:2], second[channel][:2]],
                        "leading_records": [describe(first), describe(second)],
                        "zero_prefix_candidates": candidates})

    witnesses = []
    for direction, video, position in (("forward", 2, 1), ("reverse", 4, 6)):
        record = by_video[video][position-1]
        assert record["morse_character_statuses"] == ["identified"] * 3
        for channel in ("morse", "visual"):
            leading_digits = {}
            for name, _, transform in ORIENTATIONS:
                row, column = transform(*point(record[channel]))
                leading_digits[name] = 6 * row + column
            assert min(leading_digits.values()) >= 1
            witnesses.append({"direction": direction, "channel": channel,
                "record": describe(record), "first_digit_by_orientation": leading_digits,
                "minimum_leading_digit": min(leading_digits.values()),
                "height_lower_bound_for_every_orientation": min(leading_digits.values()) * BASE**5})

    summary = {
        "parameter_readings_per_channel": 16,
        "videos_per_reading": 96,
        "total_height_values": len(all_values),
        "global_minimum": min(all_values, key=lambda row: row["value"]),
        "global_maximum": max(all_values, key=lambda row: row["value"]),
        "counts_at_or_below": {str(limit): sum(row["value"] <= limit for row in all_values)
                              for limit in THRESHOLDS},
        "per_channel": {},
    }
    for channel in ("morse", "visual"):
        selected = [value for value in all_values if value["channel"] == channel]
        summary["per_channel"][channel] = {
            "minimum": min(selected, key=lambda row: row["value"]),
            "maximum": max(selected, key=lambda row: row["value"]),
            "counts_at_or_below": {str(limit): sum(row["value"] <= limit for row in selected)
                                  for limit in THRESHOLDS},
        }
    qualifications = [describe(record) for record in records
        if record["morse_character_statuses"][:2] != ["identified", "identified"]]
    output = {
        "source": SOURCE.name, "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "definition": "For each oriented coordinate (r,c), q=6*r+c. H=sum(q[k]*36**(5-k),k=0..5).",
        "coordinates": "r=row-1; c=columnLetter-A; both 0..5.",
        "colors_used": False,
        "orders": "Chronological positions1..6 or positions6..1. No other permutation.",
        "orientations": [{"name": name, "formula": formula} for name, formula, _ in ORIENTATIONS],
        "column_major_note": "q=6*c+r is the transpose orientation and is not counted twice.",
        "data_quality": {
            "complete_coordinate_pairs": 576,
            "ordinary_morse_coordinate_pairs": 576-len(qualifications),
            "morse_coordinate_qualifications": qualifications,
            "unresolved_morse_colors": sum("?" in record["morse"] for record in records),
            "color_uncertainty_effect": "None: only first two token characters enter this test.",
            "qualified_row_scope": "V95P6 row2 is timing-qualified. Its columnB is identified and cannot be a corner for any row, so it cannot produce a zero reverse-leading digit.",
        },
        "leading_digit_bounds": {
            "36_power5": BASE**5, "36_power4": BASE**4,
            "maximum_six_digit_base36_value": BASE**6-1,
            "necessary_condition_at_most_one_million": "First two digits must both be0, hence first two read coordinates must coincide at a corner mapped to0.",
            "all_same_corner_prefixes": corner_prefixes,
            "ordinary_identified_counterexamples": witnesses,
        },
        "summary": summary,
        "readings": readings,
        "limits": [
            "These are numerical threshold checks; the script makes no calendar-date or blockchain-height claim.",
            "No colors, color shifts, raw title digits, offsets, modulo reduction, arbitrary alphabets or language scoring were used.",
            "Does not exclude six separate small heights: coordinate indices q=0..35 or full-token indices z=7*q+color=0..251 (or1..252).",
            "Six separate heights do not by themselves define a message or connect the videos to Bitcoin.",
            "For full-token z, unresolved colors would remain unresolved; they must not be filled by this coordinate-only calculation.",
        ],
    }
    (ROOT / "arcus_bitcoin5_base36_results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"summary": summary, "same_corner_prefixes": corner_prefixes,
                      "ordinary_witnesses": witnesses}, indent=2))


if __name__ == "__main__":
    main()

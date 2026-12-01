#!/usr/bin/env python3
"""Fixed forward tests of the Arcus column-mirror hypothesis.

Standard library only. Input and earlier results are never modified.
See mirror_prediction_notes.md for the plan fixed before computation.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "recording_all_validation.json"
OUT = HERE / "mirror_prediction_results.json"
BASE_COMMIT = "64f69cb5253b9aa8d401eb2971d708c7004159f1"
EXPECTED_SHA256 = "64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f"
COLS = "ABCDEF"
ROWS = "123456"
MASS = 6.0
STARTS = tuple(range(13, 86, 12))
MODELS = ("marginal", "row", "xy", "mirror_pool", "mirror_partner_prior", "training_selected_pool")
NATURAL = (("A", "F"), ("B", "E"), ("C", "D"))


def pairings(items):
    if not items:
        return [()]
    first = items[0]
    result = []
    for j in range(1, len(items)):
        rest = items[1:j] + items[j + 1:]
        for tail in pairings(rest):
            result.append(((first, items[j]),) + tail)
    return result


PAIRINGS = tuple(pairings(tuple(COLS)))


def key(pairs):
    return "/".join("".join(p) for p in pairs)


def partner_map(pairs):
    return {a: b for pair in pairs for a, b in (pair, pair[::-1])}


def smooth(counts, prior):
    n = sum(counts.values())
    return [(counts[c] + MASS * prior[i]) / (n + MASS) for i, c in enumerate(COLS)]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(
        sum(x * x for x in a) * sum(y * y for y in b))


def pairing_scores(xy):
    vectors = {}
    for c in COLS:
        for row in ROWS:
            counts = xy.get(c + row, Counter())
            n = sum(counts.values())
            vectors[c + row] = [counts[m] / n for m in COLS] if n else [1 / 6] * 6
    result = []
    for pairs in PAIRINGS:
        by_row = [sum(cosine(vectors[a + row], vectors[b + row])
                      for a, b in pairs) / 3 for row in ROWS]
        result.append({"pairing": key(pairs), "mean_cosine": sum(by_row) / 6,
                       "cosine_by_visual_row": by_row})
    return result


def fit(records):
    glob = Counter(r["morse"][0] for r in records)
    xy = defaultdict(Counter)
    row = defaultdict(Counter)
    for r in records:
        xy[r["visual"][:2]][r["morse"][0]] += 1
        row[r["visual"][1]][r["morse"][0]] += 1
    p0 = [(glob[c] + 1) / (len(records) + 6) for c in COLS]
    scores = pairing_scores(xy)
    best = max(s["mean_cosine"] for s in scores)
    selected = next(i for i, s in enumerate(scores) if s["mean_cosine"] >= best - 1e-12)
    return {"p0": p0, "xy": dict(xy), "row": dict(row),
            "pairing_scores": scores, "selected": selected,
            "selected_partner": partner_map(PAIRINGS[selected]),
            "natural_partner": partner_map(NATURAL)}


def predict(fitted, visual):
    cell = visual[:2]
    row = visual[1]
    own = fitted["xy"].get(cell, Counter())
    partner = fitted["natural_partner"][visual[0]] + row
    partner_counts = fitted["xy"].get(partner, Counter())
    selected_partner = fitted["selected_partner"][visual[0]] + row
    selected_counts = fitted["xy"].get(selected_partner, Counter())
    p0 = fitted["p0"]
    probabilities = {
        "marginal": p0,
        "row": smooth(fitted["row"].get(row, Counter()), p0),
        "xy": smooth(own, p0),
        "mirror_pool": smooth(own + partner_counts, p0),
        "mirror_partner_prior": smooth(own, smooth(partner_counts, p0)),
        "training_selected_pool": smooth(own + selected_counts, p0),
    }
    for probs in probabilities.values():
        assert all(p > 0 for p in probs)
        assert abs(sum(probs) - 1) < 1e-12
    return probabilities


def forward(records):
    events, folds = [], []
    for start in STARTS:
        train = [r for r in records if r["video"] < start]
        test = [r for r in records if start <= r["video"] < start + 12]
        assert max(r["video"] for r in train) < min(r["video"] for r in test)
        fitted = fit(train)
        seen_full = {r["visual"] for r in train}
        folds.append({"test_first": start, "test_last": start + 11,
                      "train_last": start - 1, "n_train": len(train), "n_test": len(test),
                      "selected_pairing": key(PAIRINGS[fitted["selected"]]),
                      "training_pairing_scores": fitted["pairing_scores"]})
        for r in test:
            events.append({"video": r["video"], "position": r["position"],
                           "global_index_1based": 6 * (r["video"] - 1) + r["position"],
                           "fold_start": start, "truth": COLS.index(r["morse"][0]),
                           "seen_xy": r["visual"][:2] in fitted["xy"],
                           "seen_full_visual": r["visual"] in seen_full,
                           "probabilities": predict(fitted, r["visual"])})
    return events, folds


def summarize(events):
    scores = {}
    for name in MODELS:
        hits = 0
        loss = 0.0
        for e in events:
            p = e["probabilities"][name]
            hits += max(range(6), key=p.__getitem__) == e["truth"]
            loss -= math.log2(p[e["truth"]])
        scores[name] = {"n": len(events), "correct": hits,
                        "accuracy": hits / len(events) if events else None,
                        "logloss_bits": loss / len(events) if events else None}
    if events:
        for name in MODELS:
            scores[name]["gain_over_xy_bits"] = scores["xy"]["logloss_bits"] - scores[name]["logloss_bits"]
            scores[name]["correct_minus_xy"] = scores[name]["correct"] - scores["xy"]["correct"]
    return scores


def run(records):
    events, folds = forward(records)
    global_fit = fit(records)
    scores = global_fit["pairing_scores"]
    natural = next(s for s in scores if s["pairing"] == key(NATURAL))
    bigger = sum(s["mean_cosine"] > natural["mean_cosine"] + 1e-12 for s in scores)
    at_least = sum(s["mean_cosine"] >= natural["mean_cosine"] - 1e-12 for s in scores)
    return {"n_input": len(records),
            "descriptive_coherent_column_relabeling": {
                "natural_pairing": key(NATURAL), "natural_mean_cosine": natural["mean_cosine"],
                "number_of_distinct_pairings": len(PAIRINGS), "strictly_better": bigger,
                "tied_including_natural": at_least - bigger,
                "conditional_rank_tail": at_least / len(PAIRINGS),
                "interpretation": "Exploratory conditional rank among15 coherent pairings; not adjusted for historical geometry searches.",
                "scores": sorted(scores, key=lambda x: (-x["mean_cosine"], x["pairing"]))},
            "overall": summarize(events),
            "folds": [{**f, "scores": summarize([e for e in events if e["fold_start"] == f["test_first"]])}
                      for f in folds],
            "unseen_xy": summarize([e for e in events if not e["seen_xy"]]),
            "seen_xy": summarize([e for e in events if e["seen_xy"]]),
            "unseen_full_visual": summarize([e for e in events if not e["seen_full_visual"]]),
            "seen_full_visual": summarize([e for e in events if e["seen_full_visual"]]),
            "per_video": [{"video": v, "scores": summarize([e for e in events if e["video"] == v])}
                          for v in range(13, 97)]}


def checks(records):
    assert len(records) == 576
    assert [(r["video"], r["position"]) for r in records] == [(v, p) for v in range(1, 97) for p in range(1, 7)]
    assert all(r["morse_character_statuses"][0] == "identified" for r in records)
    assert len(PAIRINGS) == 15 and len(set(map(key, PAIRINGS))) == 15
    for pairs in PAIRINGS:
        assert sorted(c for pair in pairs for c in pair) == list(COLS)
    before, folds = forward(records)
    changed = [{**r, "morse": "F" + r["morse"][1:]} if r["video"] >= 61 else r.copy() for r in records]
    after, changed_folds = forward(changed)
    checked = 0
    for a, b in zip(before, after):
        if a["video"] <= 72:
            assert a["probabilities"] == b["probabilities"]
            checked += 1
    assert [f["selected_pairing"] for f in folds if f["test_first"] <= 61] == [
        f["selected_pairing"] for f in changed_folds if f["test_first"] <= 61]
    # A fully symmetric training table must produce identical probabilities for
    # each side of its corresponding mirror pair, under every fixed candidate.
    synthetic = [{"visual": c + "1R", "morse": m + "1R"}
                 for c, m in (("A", "B"), ("F", "B"), ("B", "C"), ("E", "C"), ("C", "D"), ("D", "D"))]
    fitted = fit(synthetic)
    for a, b in NATURAL:
        pa, pb = predict(fitted, a + "1R"), predict(fitted, b + "1R")
        for name in MODELS[:5]:
            assert pa[name] == pb[name]
    empty = fit([])
    assert all(all(abs(p - 1 / 6) < 1e-12 for p in probs) for probs in predict(empty, "A1R").values())
    return {"input_order_and_mcol_status": "passed", "all15_distinct_pairings": "passed",
            "probability_normalization": "passed", "symmetric_synthetic_training": "passed",
            "empty_training_uniform_backoff": "passed", "future_perturbation_video_first": 61,
            "unchanged_predictions_through_video": 72, "n_unchanged_predictions": checked,
            "training_pairing_selection_also_unchanged": True}


def main():
    raw = DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Input changed: {digest}")
    records = json.loads(raw)["records"]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]
    assert len(strict) == 563
    result = {"base_commit": BASE_COMMIT, "input_sha256": digest,
              "python": platform.python_version(),
              "protocol": {"test_starts": list(STARTS), "block_length_videos": 12,
                           "training": "all and only earlier videos; frozen throughout each block",
                           "global_dirichlet_alpha_each": 1, "conditional_prior_mass": MASS,
                           "models": list(MODELS), "nature": "exploratory forward assessment of historically selected hypotheses"},
              "checks": checks(records), "all_mcol_identified_576": run(records),
              "strict_full_pair_563": run(strict)}
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "scores": result["all_mcol_identified_576"]["overall"],
                      "natural_rank_tail": result["all_mcol_identified_576"]["descriptive_coherent_column_relabeling"]["conditional_rank_tail"]}, indent=2))


if __name__ == "__main__":
    main()

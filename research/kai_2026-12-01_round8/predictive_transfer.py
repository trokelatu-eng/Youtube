#!/usr/bin/env python3
"""Past-only prediction of the Arcus Morse column (standard library only).

Exploratory fixed protocol: see predictive_notes.md. This predicts observed
Morse columns, NOT plaintext. It never writes the validated source data.

Run from any directory:
    python3 research/kai_2026-12-01_round8/predictive_transfer.py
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
OUT = HERE / "predictive_results.json"
BASE_COMMIT = "75288bc6259723c51969d768b1e4c5715d11cdf7"
EXPECTED_INPUT_GIT_BLOB = "7057ea078ad304d7dabf4018ac5fbd8e25eee8dd"
ALPHABET = "ABCDEF"
ALPHA_MARGINAL = 1.0
CONDITIONAL_MASS = 6.0
MODELS = ("marginal", "xy", "xy_color")
TEST_STARTS = tuple(range(13, 86, 12))


def fit(train: list[dict]) -> dict:
    """All learned quantities are functions of this argument alone."""
    marginal = Counter(r["morse"][0] for r in train)
    xy = defaultdict(Counter)
    full = defaultdict(Counter)
    for r in train:
        xy[r["visual"][:2]][r["morse"][0]] += 1
        full[r["visual"]][r["morse"][0]] += 1
    n = len(train)
    p0 = [(marginal[c] + ALPHA_MARGINAL) /
          (n + 6 * ALPHA_MARGINAL) for c in ALPHABET]
    return {"p0": p0, "xy": dict(xy), "full": dict(full)}


def predict(model: dict, visual: str) -> dict:
    p0 = model["p0"]
    xy_counts = model["xy"].get(visual[:2], Counter())
    nxy = sum(xy_counts.values())
    pxy = ([(xy_counts[c] + CONDITIONAL_MASS * p0[i]) /
            (nxy + CONDITIONAL_MASS) for i, c in enumerate(ALPHABET)]
           if nxy else list(p0))
    full_counts = model["full"].get(visual, Counter())
    nfull = sum(full_counts.values())
    pfull = ([(full_counts[c] + CONDITIONAL_MASS * pxy[i]) /
              (nfull + CONDITIONAL_MASS) for i, c in enumerate(ALPHABET)]
             if nfull else list(pxy))
    result = dict(zip(MODELS, (p0, pxy, pfull)))
    for probs in result.values():
        assert all(p > 0 for p in probs)
        assert abs(sum(probs) - 1) < 1e-12
    return result


def score(events: list[dict], name: str) -> dict:
    n = len(events)
    if not n:
        return {"n": 0, "correct": 0, "accuracy": None,
                "logloss_bits": None, "brier": None}
    correct = 0
    logloss = brier = 0.0
    for e in events:
        probs = e["probs"][name]
        truth = e["truth"]
        pred = max(range(6), key=probs.__getitem__)
        correct += pred == truth
        logloss -= math.log2(probs[truth])
        brier += sum((p - (i == truth)) ** 2 for i, p in enumerate(probs))
    return {"n": n, "correct": correct, "accuracy": correct / n,
            "logloss_bits": logloss / n, "brier": brier / n}


def summarise(events: list[dict]) -> dict:
    models = {name: score(events, name) for name in MODELS}
    result = {"models": models}
    if events:
        result["color_minus_xy_correct"] = (
            models["xy_color"]["correct"] - models["xy"]["correct"])
        result["color_gain_bits_per_event"] = (
            models["xy"]["logloss_bits"] - models["xy_color"]["logloss_bits"])
        result["xy_gain_vs_marginal_bits_per_event"] = (
            models["marginal"]["logloss_bits"] - models["xy"]["logloss_bits"])
    return result


def forward_events(records: list[dict], window: str) -> tuple[list[dict], list[dict]]:
    events = []
    fold_info = []
    for start in TEST_STARTS:
        end = start + 11
        lo = 1 if window == "all_past" else max(1, start - 24)
        train = [r for r in records if lo <= r["video"] < start]
        test = [r for r in records if start <= r["video"] <= end]
        assert train and test
        assert max(r["video"] for r in train) < min(r["video"] for r in test)
        model = fit(train)
        fold_info.append({"test_video_first": start, "test_video_last": end,
                          "train_video_first": lo, "train_video_last": start - 1,
                          "n_train": len(train), "n_test": len(test),
                          "xy_cells_in_train": len(model["xy"]),
                          "full_visual_tokens_in_train": len(model["full"])})
        for r in test:
            events.append({"video": r["video"], "position": r["position"],
                           "fold_start": start, "truth": ALPHABET.index(r["morse"][0]),
                           "probs": predict(model, r["visual"]),
                           "seen_xy_in_train": r["visual"][:2] in model["xy"],
                           "seen_visual_in_train": r["visual"] in model["full"]})
    assert len({(e["video"], e["position"]) for e in events}) == len(events)
    return events, fold_info


def run_forward(records: list[dict], window: str) -> dict:
    events, folds = forward_events(records, window)
    out = {"window": window, "overall": summarise(events),
           "from_video_25": summarise([e for e in events if e["video"] >= 25]),
           "from_video_37": summarise([e for e in events if e["video"] >= 37]),
           "folds": [], "visual_token_strata": {}, "per_video": []}
    for f in folds:
        ev = [e for e in events if e["fold_start"] == f["test_video_first"]]
        out["folds"].append({**f, **summarise(ev),
                             "n_unseen_xy": sum(not e["seen_xy_in_train"] for e in ev),
                             "n_seen_visual": sum(e["seen_visual_in_train"] for e in ev)})
    for seen in (False, True):
        ev = [e for e in events if e["seen_visual_in_train"] == seen]
        out["visual_token_strata"]["seen" if seen else "unseen"] = summarise(ev)
        if not seen:
            assert all(e["probs"]["xy"] == e["probs"]["xy_color"] for e in ev)
    for video in range(13, 97):
        rows = [e for e in events if e["video"] == video]
        scores = [score(rows, name) for name in MODELS]
        out["per_video"].append({"video": video, "n": len(rows),
                                 "correct": [s["correct"] for s in scores],
                                 "logloss_bits": [s["logloss_bits"] for s in scores]})
    return out


def majority_audit(records: list[dict], endpoint: int) -> dict:
    """Exactly reproduce R7 chronological first-occurrence Counter tie rule."""
    train = [r for r in records if r["video"] <= endpoint]
    test = [r for r in records if r["video"] > endpoint]
    train_global = Counter(r["morse"][0] for r in train).most_common(1)[0][0]
    all_cells = sorted({r["visual"][:2] for r in records})
    clean, r7, missing, tied = {}, {}, [], []
    for cell in all_cells:
        counts = Counter(r["morse"][0] for r in train if r["visual"][:2] == cell)
        all_counts = Counter(r["morse"][0] for r in records if r["visual"][:2] == cell)
        if counts:
            clean[cell] = counts.most_common(1)[0][0]
            r7[cell] = clean[cell]
            if sum(v == max(counts.values()) for v in counts.values()) > 1:
                tied.append({"cell": cell, "counts": dict(counts), "chosen": clean[cell]})
        else:
            missing.append(cell)
            clean[cell] = train_global
            r7[cell] = all_counts.most_common(1)[0][0]

    def hits(rows: list[dict], mapping: dict) -> dict:
        n = len(rows)
        correct = sum(mapping[r["visual"][:2]] == r["morse"][0] for r in rows)
        return {"n": n, "correct": correct, "accuracy": correct / n if n else None}

    affected = [r for r in test if r["visual"][:2] in missing]
    changed = [r for r in affected if clean[r["visual"][:2]] != r7[r["visual"][:2]]]
    result = {"train_through_video": endpoint, "train_global_majority": train_global,
              "missing_cells": missing, "tied_cells": tied,
              "future_events_using_r7_global_fallback": len(affected),
              "future_events_with_changed_prediction": len(changed),
              "fitted_training_score": hits(train, clean),
              "r7_future_score": hits(test, r7),
              "past_only_future_score": hits(test, clean),
              "fallback_cells_future": [], "future_12video_blocks": [],
              "last_12_r7": hits([r for r in records if r["video"] >= 85], r7),
              "last_12_past_only": hits([r for r in records if r["video"] >= 85], clean)}
    for cell in missing:
        rows = [r for r in test if r["visual"][:2] == cell]
        result["fallback_cells_future"].append({"cell": cell,
            "r7_prediction_from_all_records": r7[cell],
            "past_only_prediction": clean[cell],
            "r7_score": hits(rows, r7), "past_only_score": hits(rows, clean),
            "events": [{"video": r["video"], "position": r["position"],
                        "morse_column": r["morse"][0]} for r in rows]})
    for start in range(endpoint + 1, 97, 12):
        rows = [r for r in records if start <= r["video"] < start + 12]
        result["future_12video_blocks"].append({"start": start, "end": min(96, start + 11),
            "past_only": hits(rows, clean), "r7": hits(rows, r7)})
    return result


def invariants(records: list[dict]) -> dict:
    """Checks directly relevant to masks, fallback and time leakage."""
    assert len(records) == 576
    assert [(r["video"], r["position"]) for r in records] == [
        (v, p) for v in range(1, 97) for p in range(1, 7)]
    assert all(r["morse_character_statuses"][0] == "identified" for r in records)
    assert sum(r["strictly_supported_for_constraint_tests"] for r in records) == 563
    assert sum(r["position"] <= 5 for r in records) == 480
    synthetic = [{"video": 1, "position": 1, "morse": "C1R", "visual": "A1R"}]
    m = fit(synthetic)
    p = predict(m, "F6V")
    assert p["marginal"] == p["xy"] == p["xy_color"]
    before, _ = forward_events(records, "all_past")
    changed = [{**r, "morse": "F" + r["morse"][1:]} if r["video"] >= 61
               else r.copy() for r in records]
    after, _ = forward_events(changed, "all_past")
    checked = 0
    for a, b in zip(before, after):
        if a["video"] <= 72:
            # V61-72 is scored with a model frozen before V61; changing its
            # target may change accuracy but cannot change its probabilities.
            assert a["probs"] == b["probs"]
            checked += 1
    return {"all_columns_individually_identified": True,
            "original_96_by_6_order_preserved": True,
            "unseen_cell_backoff_matches_training_prior": True,
            "future_target_perturbation_predictions_unchanged_through_video": 72,
            "future_target_perturbation_n_predictions_checked": checked,
            "every_fold_train_max_strictly_before_test_min": True,
            "all_prediction_probabilities_normalized_and_positive": True}


def main() -> None:
    raw = DATA.read_bytes()
    git_blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if git_blob != EXPECTED_INPUT_GIT_BLOB:
        raise ValueError(f"Input changed: expected {EXPECTED_INPUT_GIT_BLOB}, got {git_blob}")
    records = json.loads(raw)["records"]
    checks = invariants(records)
    datasets = {"all_mcol_identified_576": records,
                "strict_full_pair_563": [r for r in records if r["strictly_supported_for_constraint_tests"]],
                "positions_1_to_5_480": [r for r in records if r["position"] <= 5]}
    results = {
        "module": "Past-only Morse-column prediction, exploratory round 8",
        "base_commit": BASE_COMMIT,
        "input": {"path": "research/recording_all_validation.json",
                  "sha256": hashlib.sha256(raw).hexdigest(), "git_blob_sha1": git_blob},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python_version": platform.python_version(),
        "settings": {"test_starts": TEST_STARTS, "test_block_videos": 12,
                     "marginal_pseudocount_per_class": ALPHA_MARGINAL,
                     "conditional_prior_total_mass": CONDITIONAL_MASS,
                     "per_video_array_model_order": MODELS,
                     "training_windows": ["all_past", "last_24_videos"],
                     "probability_tie_rule": "alphabetic A..F",
                     "majority_audit_tie_rule": "chronological first occurrence, as R7",
                     "seed": None, "random_operations": 0},
        "checks": checks,
        "round7_fallback_audit": {f"train_1_{k}": majority_audit(records, k) for k in (24, 72)},
        "forward_results": {
            name: {window: run_forward(rows, window)
                   for window in ("all_past", "last_24_videos")}
            for name, rows in datasets.items()},
        "interpretation_limits": [
            "Data and R7 patterns were already inspected; chronological scoring is not an independent dataset.",
            "Predicts Morse-column observations, not plaintext or a solved cipher.",
            "Conditional probabilities use fixed empirical-Bayes backoff; settings were not tuned.",
            "Colour model is identical to XY for previously unseen full visual tokens by construction.",
            "Training-window comparisons change sample size and recency together.",
            "Exact repeated full pairs can help prediction; performance alone does not isolate a colour mechanism.",
            "Event scores are dependent; no iid significance tests or unadjusted confidence claims are made."
        ]}
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    for name, audits in results["round7_fallback_audit"].items():
        print(name, "missing", audits["missing_cells"], "affected", audits["future_events_using_r7_global_fallback"],
              "R7", audits["r7_future_score"], "past-only", audits["past_only_future_score"])
    for dataset, windows in results["forward_results"].items():
        for window, outcome in windows.items():
            print(dataset, window, json.dumps(outcome["overall"]))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

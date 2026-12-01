#!/usr/bin/env python3
"""Visual color pair audit and past-only one-step prediction; not a decoder.

Run from any directory. Reads the validated input without modifying it.
See color_sequence_notes.md for the protocol fixed before this computation.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import platform
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "recording_all_validation.json"
OUTPUT = HERE / "color_sequence_results.json"
COLORS = "ROYGBIV"
SOURCE_SHA256 = "64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f"
BASE_COMMIT = "64f69cb5253b9aa8d401eb2971d708c7004159f1"
SEED = 2026120109
N_PERMUTATIONS = 9999
CONDITIONAL_MASS = 7.0
RIDGE_PRECISION = 1.0
MODEL_NAMES = ("marginal", "markov", "fixed_pair", "training_selected_pair")
TEST_STARTS = tuple(range(13, 86, 12))


def perfect_matchings(items: tuple[int, ...]):
    if not items:
        yield ()
        return
    first = items[0]
    for j in range(1, len(items)):
        remaining = items[1:j] + items[j + 1:]
        for tail in perfect_matchings(remaining):
            yield ((first, items[j]),) + tail


def all_matchings() -> list[tuple[int, tuple[tuple[int, int], ...]]]:
    return [(unpaired, pairs) for unpaired in range(7)
            for pairs in perfect_matchings(tuple(i for i in range(7) if i != unpaired))]


MATCHINGS = all_matchings()
CANONICAL = (0, ((1, 2), (3, 4), (5, 6)))
CANONICAL_INDEX = MATCHINGS.index(CANONICAL)


def describe_matching(matching) -> dict:
    unpaired, pairs = matching
    return {"unpaired": COLORS[unpaired],
            "pairs": [COLORS[a] + COLORS[b] for a, b in pairs]}


def matching_mask(matching) -> np.ndarray:
    result = np.zeros((7, 7), dtype=int)
    for a, b in matching[1]:
        result[a, b] = result[b, a] = 1
    return result


MASKS = np.array([matching_mask(m) for m in MATCHINGS])


def transitions(records: list[dict]) -> list[dict]:
    events = []
    for a, b in zip(records[:-1], records[1:]):
        if a["video"] != b["video"]:
            continue
        assert b["position"] == a["position"] + 1
        events.append({"video": a["video"], "from_position": a["position"],
                       "to_position": b["position"],
                       "from_index_1based": 6 * (a["video"] - 1) + a["position"],
                       "to_index_1based": 6 * (b["video"] - 1) + b["position"],
                       "a": COLORS.index(a["visual"][2]),
                       "b": COLORS.index(b["visual"][2])})
    return events


def counts_of(events: list[dict]) -> np.ndarray:
    return np.bincount([e["a"] * 7 + e["b"] for e in events], minlength=49).reshape(7, 7)


def enumerate_labelings(counts: np.ndarray) -> dict:
    multiplicity = Counter()
    scores = []
    ranked_labels = []
    for codes in itertools.permutations(range(1, 8)):
        unpaired = codes.index(1)
        pairs = tuple(sorted(tuple(sorted((codes.index(a), codes.index(a + 1))))
                             for a in (2, 4, 6)))
        matching = (unpaired, pairs)
        multiplicity[matching] += 1
        score = sum(int(counts[a, b] + counts[b, a]) for a, b in pairs)
        scores.append(score)
        ranked_labels.append((score, "".join(COLORS[codes.index(v)] for v in range(1, 8))))
    assert len(MATCHINGS) == len(set(MATCHINGS)) == len(multiplicity) == 105
    assert set(multiplicity) == set(MATCHINGS)
    assert set(multiplicity.values()) == {48}
    pair_scores = np.sum(MASKS * counts, axis=(1, 2))
    canonical_score = int(pair_scores[CANONICAL_INDEX])
    ranked_labels.sort(reverse=True)
    return {
        "number_of_code_assignments": len(scores),
        "distinct_unordered_pairings": len(multiplicity),
        "encodings_per_pairing": 48,
        "combinatorial_count": "7 * 15 = 105 matchings; 3! * 2^3 = 48 encodings each",
        "canonical_matching": describe_matching(CANONICAL),
        "canonical_score": canonical_score,
        "canonical_strictly_better_encodings": sum(s > canonical_score for s in scores),
        "canonical_tied_encodings": sum(s == canonical_score for s in scores),
        "canonical_competition_rank": 1 + sum(s > canonical_score for s in scores),
        "canonical_lexicographic_position_as_in_gemini": next(
            i + 1 for i, (_, label) in enumerate(ranked_labels) if label == COLORS),
        "maximum_score": int(pair_scores.max()),
        "number_of_best_matchings": int(np.sum(pair_scores == pair_scores.max())),
        "best_matchings": [describe_matching(MATCHINGS[i]) for i in
                           np.flatnonzero(pair_scores == pair_scores.max())],
        "all_105_matching_scores": [{**describe_matching(m), "score": int(s)}
                                    for m, s in zip(MATCHINGS, pair_scores)],
        "score_multiplicity_among_5040": dict(sorted(Counter(scores).items())),
    }


def summary_null(values: np.ndarray, observed: int) -> dict:
    count = int(np.sum(values >= observed))
    return {"observed": observed, "mean": float(values.mean()),
            "sd_population": float(values.std()), "min": int(values.min()),
            "max": int(values.max()), "n_at_least_observed": count,
            "n_permutations": len(values), "p_plus_one": (count + 1) / (len(values) + 1),
            "histogram": dict(sorted(Counter(map(int, values)).items()))}


def permutation_recheck(colors: np.ndarray, observed_counts: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    six_permutations = np.array(list(itertools.permutations(range(6))), dtype=int)
    assert six_permutations.shape == (720, 6)
    known, maximum = [], []
    for start in range(0, N_PERMUTATIONS, 256):
        n = min(256, N_PERMUTATIONS - start)
        indices = six_permutations[rng.integers(720, size=(n, 96))]
        shuffled = np.take_along_axis(np.broadcast_to(colors, (n, 96, 6)), indices, axis=2)
        assert np.array_equal(np.sort(shuffled, axis=2),
                              np.broadcast_to(np.sort(colors, axis=1), (n, 96, 6)))
        edges = shuffled[:, :, :-1] * 7 + shuffled[:, :, 1:]
        edges = edges.reshape(n, 480) + 49 * np.arange(n)[:, None]
        counts = np.bincount(edges.ravel(), minlength=n * 49).reshape(n, 49)
        assert np.all(counts.sum(axis=1) == 480)
        scores = counts @ MASKS.reshape(105, 49).T
        known.extend(scores[:, CANONICAL_INDEX].tolist())
        maximum.extend(scores.max(axis=1).tolist())
    inventory = np.array([np.bincount(row, minlength=7) for row in colors])
    expected = sum((np.outer(row, row) - np.diag(row)) / 6 for row in inventory)
    assert abs(expected.sum() - 480) < 1e-10
    observed_score = int(np.sum(observed_counts * MASKS[CANONICAL_INDEX]))
    observed_maximum = int(np.sum(MASKS * observed_counts, axis=(1, 2)).max())
    return {"seed": SEED, "generator": "numpy.default_rng / PCG64",
            "sampling": "independent uniform integer among all 720 permutations for each video",
            "n_permutations": N_PERMUTATIONS,
            "known_matching_exact_inventory_expectation": float(np.sum(expected * MASKS[CANONICAL_INDEX])),
            "known_matching": summary_null(np.array(known), observed_score),
            "maximum_over_105": summary_null(np.array(maximum), observed_maximum),
            "exact_inventory_expected_transition_counts": expected.tolist(),
            "every_sample_preserved_each_video_multiset": True,
            "status": "replication of Round 3 on validated source, not a new independent finding"}


def fit_pair(counts: np.ndarray, q: np.ndarray, matching) -> tuple[np.ndarray, float, float]:
    """One shared nonnegative logboost; fixed unit ridge, training only.

    Holding q fixed, the penalized objective is concave in beta. Its derivative
    is hits - sum_a n(a) P(partner(a)|a) - beta. The unique optimum is zero if
    the derivative at zero is nonpositive, else it is found by bisection.
    """
    partner = {}
    for a, b in matching[1]:
        partner[a], partner[b] = b, a
    sources = sorted(partner)
    src_counts = counts.sum(axis=1)[sources]
    partner_probs = np.array([q[partner[a]] for a in sources])
    hits = sum(int(counts[a, partner[a]]) for a in sources)

    def derivative(beta):
        weight = math.exp(beta)
        boosted = weight * partner_probs / (1 + (weight - 1) * partner_probs)
        return float(hits - src_counts @ boosted - RIDGE_PRECISION * beta)

    beta = 0.0
    if derivative(0) > 0:
        low, high = 0.0, 16.0
        assert derivative(high) < 0
        for _ in range(56):
            middle = (low + high) / 2
            if derivative(middle) > 0:
                low = middle
            else:
                high = middle
        beta = (low + high) / 2
    probs = np.tile(q, (7, 1))
    for a in sources:
        probs[a, partner[a]] *= math.exp(beta)
    probs /= probs.sum(axis=1)[:, None]
    objective = float(np.sum(counts * np.log(probs)) - 0.5 * RIDGE_PRECISION * beta * beta)
    return probs, beta, objective


def fit_models(train: list[dict]) -> tuple[dict[str, np.ndarray], dict]:
    counts = counts_of(train)
    q = (counts.sum(axis=0) + 1.0) / (len(train) + 7.0)
    marginal = np.tile(q, (7, 1))
    markov = (counts + CONDITIONAL_MASS * q) / (counts.sum(axis=1)[:, None] + CONDITIONAL_MASS)
    fixed_probs, fixed_beta, fixed_objective = fit_pair(counts, q, CANONICAL)
    candidates = [fit_pair(counts, q, matching) for matching in MATCHINGS]
    # Deterministic first entry for an exact tie in training objective.
    best = max(range(105), key=lambda i: candidates[i][2])
    best_probs, best_beta, best_objective = candidates[best]
    models = dict(zip(MODEL_NAMES, (marginal, markov, fixed_probs, best_probs)))
    for probs in models.values():
        assert np.all(probs > 0) and np.allclose(probs.sum(axis=1), 1, atol=1e-13, rtol=0)
    details = {"training_transition_counts": counts.tolist(),
               "training_destination_prior": q.tolist(),
               "fixed_pair_beta": fixed_beta, "fixed_pair_training_objective": fixed_objective,
               "selected_pair_beta": best_beta, "selected_pair_training_objective": best_objective,
               "selected_matching_index": best, "selected_matching": describe_matching(MATCHINGS[best]),
               "fitted_prediction_matrices": {name: p.tolist() for name, p in models.items()}}
    return models, details


def scores(events: list[dict]) -> dict:
    out = {}
    for name in MODEL_NAMES:
        losses, briers, hits = [], [], 0
        for e in events:
            p = e["probabilities"][name]
            b = e["b"]
            losses.append(-math.log2(p[b]))
            briers.append(sum((float(x) - (i == b)) ** 2 for i, x in enumerate(p)))
            hits += int(np.argmax(p)) == b
        out[name] = {"n": len(events), "correct": hits, "accuracy": hits / len(events),
                     "logloss_bits": sum(losses) / len(events), "brier": sum(briers) / len(events)}
    for name in MODEL_NAMES[1:]:
        out[name]["gain_over_marginal_bits"] = out["marginal"]["logloss_bits"] - out[name]["logloss_bits"]
    return out


def forward(events: list[dict]) -> tuple[dict, list[dict]]:
    predicted, folds = [], []
    for start in TEST_STARTS:
        train = [e for e in events if e["video"] < start]
        test = [e for e in events if start <= e["video"] < start + 12]
        assert max(e["video"] for e in train) < min(e["video"] for e in test)
        models, fit_details = fit_models(train)
        block_events = [{**e, "test_block_start": start,
                         "probabilities": {name: p[e["a"]].tolist() for name, p in models.items()}}
                        for e in test]
        predicted.extend(block_events)
        folds.append({"train_video_first": 1, "train_video_last": start - 1,
                      "test_video_first": start, "test_video_last": start + 11,
                      "n_train_transitions": len(train), "n_test_transitions": len(test),
                      **fit_details, "scores": scores(block_events)})
    assert len(predicted) == 420
    assert len({(e["video"], e["from_position"]) for e in predicted}) == 420
    return {"overall": scores(predicted), "folds": folds,
            "from_video_25": scores([e for e in predicted if e["video"] >= 25]),
            "from_video_49": scores([e for e in predicted if e["video"] >= 49]),
            "per_video": [{"video": v, "scores": scores([e for e in predicted if e["video"] == v])}
                          for v in range(13, 97)]}, predicted


def leakage_check(events: list[dict], original: list[dict]) -> dict:
    # Deliberately perturb future scoring targets only, keeping predictor inputs
    # fixed. This is a software leakage check, not an alternative color sequence.
    changed = [{**e, "b": (e["b"] + 1) % 7} if e["video"] >= 61 else dict(e)
               for e in events]
    _, alternative = forward(changed)
    checked = 0
    for before, after in zip(original, alternative):
        if before["video"] <= 72:
            assert before["probabilities"] == after["probabilities"]
            checked += 1
    return {"future_targets_modified_from_video": 61,
            "predictor_inputs_held_fixed": True,
            "all_prediction_matrices_and_probabilities_unchanged_through_video": 72,
            "n_one_step_forecasts_checked": checked,
            "reason": "Video61-72 models are frozen after Video60; only later block fits may change"}


def main() -> None:
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA256
    records = json.loads(raw)["records"]
    assert [(r["video"], r["position"]) for r in records] == [
        (v, p) for v in range(1, 97) for p in range(1, 7)]
    assert all(r["visual"][2] in COLORS for r in records)
    events = transitions(records)
    assert len(events) == 480
    counts = counts_of(events)
    colors = np.array([COLORS.index(r["visual"][2]) for r in records]).reshape(96, 6)
    enumeration = enumerate_labelings(counts)
    recheck = permutation_recheck(colors, counts)
    prediction, predicted_events = forward(events)
    invariance = leakage_check(events, predicted_events)
    pair_descriptions = []
    expected = np.array(recheck["exact_inventory_expected_transition_counts"])
    for a, b in CANONICAL[1]:
        pair_descriptions.append({"pair": COLORS[a] + COLORS[b],
                                  "forward": int(counts[a, b]), "reverse": int(counts[b, a]),
                                  "observed_total": int(counts[a, b] + counts[b, a]),
                                  "inventory_expected_total": float(expected[a, b] + expected[b, a])})
    result = {
        "protocol": "See color_sequence_notes.md; exploratory, fixed before this computation",
        "base_commit": BASE_COMMIT, "source_sha256": SOURCE_SHA256,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "data": {"videos": 96, "events": 576, "within_video_transitions": 480,
                 "color_order": COLORS, "all_visual_colors_known": True,
                 "source_selection": "all visual colors; no Morse quantities or masks needed"},
        "directional_transition_counts": counts.tolist(),
        "canonical_pair_details": pair_descriptions,
        "encoding_audit": enumeration, "permutation_recheck": recheck,
        "forward_prediction": prediction,
        "validation": {"source_hash_checked": True, "video_position_order_checked": True,
                       "all_probability_rows_positive_and_normalized": True,
                       "all_folds_frozen_with_training_strictly_before_test": True,
                       "no_cross_video_transitions": True, "future_target_perturbation": invariance},
        "limitations": [
            "The OY/GB/IV pairing and max105 null were already known in Round3; this is replication.",
            "Within-video permutation assumes exchangeable positions and does not preserve position-specific color counts.",
            "Family maximum adjusts only the 105-matchings search, not all historical hypotheses.",
            "Chronological parameter fitting uses an already explored dataset, not untouched new observations.",
            "One-step prediction observes the preceding color; it does not forecast a full unseen sequence.",
            "XOR1-equivalent labelings cannot identify bit significance, numbering, or a decoding rule.",
            "No plaintext or validated puzzle solution follows from these statistics."]}
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "canonical_score": enumeration["canonical_score"],
                      "best_matchings": enumeration["best_matchings"],
                      "null_max105": {k: v for k, v in recheck["maximum_over_105"].items() if k != "histogram"},
                      "prediction": prediction["overall"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Independent, deterministic numerical checks for Kai round 9.

This file deliberately does not import the authors' research implementations.
It reads the unchanged validated source and writes only reviewer_checks.json.
The source audit reproduces selected Gemini round-8 claims, not its costly
historical Monte Carlo runs or any unobserved decipherment.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "recording_all_validation.json"
COLORS = "ROYGBIV"
COLS = "ABCDEF"
EXPECTED_SHA256 = "64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f"


def pairings(items):
    if not items:
        yield ()
        return
    first = items[0]
    for i, second in enumerate(items[1:], 1):
        for rest in pairings(items[1:i] + items[i + 1:]):
            yield ((first, second),) + rest


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(
        sum(x * x for x in a) * sum(y * y for y in b))


def source_audit(records):
    # Independent exhaustive enumeration of all global affine matrices. The
    # row-swap option in the old script adds no functions to this full family.
    points = [(COLS.index(r["morse"][0]), int(r["morse"][1]) - 1,
               COLS.index(r["visual"][0]), int(r["visual"][1]) - 1)
              for r in records]
    best = -1
    winners = []
    for a, b, c, d in itertools.product(range(6), repeat=4):
        counts = Counter(((vx - a * mx - b * my) % 6,
                          (vy - c * mx - d * my) % 6)
                         for mx, my, vx, vy in points)
        score = max(counts.values())
        if score > best:
            best, winners = score, []
        if score == best:
            winners.append({"matrix": [[a, b], [c, d]], "hits": score,
                            "translations_0based": [list(k) for k, v in counts.items()
                                                    if v == score]})
    residuals = Counter(((vx - 2 * mx) % 6, (vy - mx) % 6)
                        for mx, my, vx, vy in points)
    translation, hits = residuals.most_common(1)[0]
    hill_map = []
    for mc in range(6):
        expected = COLS[(2 * mc + translation[0]) % 6] + str(
            1 + (mc + translation[1]) % 6)
        hill_map.append({"morse_column": COLS[mc], "visual_xy": expected,
                         "n": sum(r["morse"][0] == COLS[mc] for r in records),
                         "hits": sum(r["morse"][0] == COLS[mc]
                                     and r["visual"][:2] == expected for r in records)})
    assert best == hits == 73

    # Each common relabeling of six columns leaves their six row-vectors
    # together, producing exactly 15 different undirected column pairings.
    vectors = {}
    for col in COLS:
        for row in "123456":
            counts = Counter(r["morse"][0] for r in records
                             if r["visual"][:2] == col + row)
            vectors[col + row] = [counts[c] for c in COLS]
    mirror_scores = []
    for pairs in pairings(tuple(COLS)):
        score = sum(cosine(vectors[a + row], vectors[b + row])
                    for a, b in pairs for row in "123456") / 18
        mirror_scores.append({"pairs": [list(p) for p in pairs], "mean_cosine": score})
    natural = {frozenset(p) for p in ("AF", "BE", "CD")}
    observed = next(x["mean_cosine"] for x in mirror_scores
                    if {frozenset(p) for p in x["pairs"]} == natural)
    assert len(mirror_scores) == 15

    # Directly enumerate all labelings, independently of a 105-matching
    # implementation, and count the induced equivalence classes.
    transitions = Counter((a["visual"][2], b["visual"][2])
                          for a, b in zip(records, records[1:])
                          if a["video"] == b["video"])
    multiplicities = Counter()
    scores = []
    canonical_score = None
    for values in itertools.permutations(range(1, 8)):
        coding = dict(zip(COLORS, values))
        inverse = {v: k for k, v in coding.items()}
        matching = tuple(sorted(tuple(sorted((inverse[i], inverse[i + 1])))
                                for i in (2, 4, 6)))
        key = (inverse[1], matching)
        multiplicities[key] += 1
        score = sum(count for (a, b), count in transitions.items()
                    if coding[a] ^ coding[b] == 1)
        scores.append(score)
        if values == tuple(range(1, 8)):
            canonical_score = score
    assert sum(transitions.values()) == 480
    assert len(multiplicities) == 105
    assert set(multiplicities.values()) == {48}
    better = sum(s > canonical_score for s in scores)
    tied = sum(s == canonical_score for s in scores)

    return {
        "hill_global_full_1296_matrix_search": {
            "max_hits": best, "n": len(records), "winning_matrices": winners,
            "reported_winner_determinant_mod6": 0,
            "reported_winner_ignores_morse_row": True,
            "reported_winner_translation_0based": list(translation),
            "reported_winner_column_map": hill_map,
            "original_null_source_review": {
                "repeats_matrix_and_translation_search": True,
                "n_shuffles_in_code": 30,
                "flip_v_adds_no_distinct_functions": True,
                "null_shuffles_complete_visual_xy_globally": True,
                "original_monte_carlo_not_rerun": True}},
        "coherent_column_relabeling": {
            "n_distinct_pairings": len(mirror_scores), "natural_mean_cosine": observed,
            "pairings_at_least_as_high": sum(x["mean_cosine"] >= observed - 1e-14
                                             for x in mirror_scores),
            "conditional_tail_given_fixed_geometry": sum(
                x["mean_cosine"] >= observed - 1e-14 for x in mirror_scores) / 15,
            "all_pairings": sorted(mirror_scores, key=lambda x: -x["mean_cosine"])},
        "xor1_labeling_equivalence": {
            "n_within_video_transitions": sum(transitions.values()),
            "n_labelings": len(scores), "n_matching_classes": len(multiplicities),
            "labelings_per_matching": sorted(set(multiplicities.values())),
            "canonical_score": canonical_score, "max_score": max(scores),
            "strictly_better_labelings": better, "tied_labelings": tied,
            "canonical_tie_rank_interval": [better + 1, better + tied],
            "canonical_pairs": [["O", "Y"], ["G", "B"], ["I", "V"]],
            "canonical_unpaired": "R"}}


def probability_score(examples):
    n = len(examples)
    correct = sum(max(range(len(p)), key=p.__getitem__) == truth for truth, p in examples)
    return {"n": n,
            "correct": correct, "accuracy": correct / n,
            "logloss_bits": sum(-math.log2(p[truth]) for truth, p in examples) / n,
            "brier": sum(sum((x - (i == truth)) ** 2 for i, x in enumerate(p))
                         for truth, p in examples) / n}


def check_score(actual, expected):
    assert actual["n"] == expected["n"]
    assert actual["correct"] == expected["correct"]
    assert abs(actual["logloss_bits"] - expected["logloss_bits"]) < 1e-12
    for metric in ("accuracy", "brier"):
        if metric in expected:
            assert abs(actual[metric] - expected[metric]) < 1e-12


def mirror_check(records):
    """Rebuild each training table and all six forecasts without author imports."""
    saved = json.loads((HERE / "mirror_prediction_results.json").read_text())
    names = ("marginal", "row", "xy", "mirror_pool", "mirror_partner_prior",
             "training_selected_pool")
    output = {}
    for label, rows in (("all_mcol_identified_576", records),
                        ("strict_full_pair_563", [r for r in records
                                                 if r["strictly_supported_for_constraint_tests"]])):
        examples = {name: [] for name in names}
        per_video = {v: {name: [] for name in names} for v in range(13, 97)}
        selected_pairings = []
        for fold_index, start in enumerate(range(13, 86, 12)):
            training = [r for r in rows if r["video"] < start]
            testing = [r for r in rows if start <= r["video"] < start + 12]
            mc = Counter(r["morse"][0] for r in training)
            cells = {c + y: [sum(r["visual"][:2] == c + y and r["morse"][0] == m
                                 for r in training) for m in COLS]
                     for c in COLS for y in "123456"}
            row_counts = {y: [sum(r["visual"][1] == y and r["morse"][0] == m
                                 for r in training) for m in COLS] for y in "123456"}
            prior = [(mc[c] + 1) / (len(training) + 6) for c in COLS]
            vectors = {k: v if sum(v) else [1] * 6 for k, v in cells.items()}
            scores = [(sum(cosine(vectors[a + y], vectors[b + y])
                           for a, b in pairs for y in "123456") / 18, pairs)
                      for pairs in pairings(tuple(COLS))]
            highest = max(x[0] for x in scores)
            selected = next(p for s, p in scores if s >= highest - 1e-12)
            selected_key = "/".join("".join(pair) for pair in selected)
            expected_fold = saved[label]["folds"][fold_index]
            assert selected_key == expected_fold["selected_pairing"]
            selected_pairings.append(selected_key)
            partner = {a: b for a, b in selected} | {b: a for a, b in selected}
            natural = dict(zip(COLS, COLS[::-1]))
            fold_examples = {name: [] for name in names}

            def smooth(counts, base):
                denominator = sum(counts) + 6
                return [(counts[i] + 6 * base[i]) / denominator for i in range(6)]

            for r in testing:
                col, row = r["visual"][:2]
                own = cells[col + row]
                mirrored = cells[natural[col] + row]
                picked = cells[partner[col] + row]
                predictions = [prior, smooth(row_counts[row], prior), smooth(own, prior),
                               smooth([a + b for a, b in zip(own, mirrored)], prior),
                               smooth(own, smooth(mirrored, prior)),
                               smooth([a + b for a, b in zip(own, picked)], prior)]
                for name, p in zip(names, predictions):
                    assert min(p) > 0 and abs(sum(p) - 1) < 1e-12
                    example = (COLS.index(r["morse"][0]), p)
                    examples[name].append(example)
                    fold_examples[name].append(example)
                    per_video[r["video"]][name].append(example)
            for name in names:
                check_score(probability_score(fold_examples[name]), expected_fold["scores"][name])
        reproduced = {name: probability_score(examples[name]) for name in names}
        for name in names:
            check_score(reproduced[name], saved[label]["overall"][name])
        for expected_video in saved[label]["per_video"]:
            for name in names:
                check_score(probability_score(per_video[expected_video["video"]][name]),
                            expected_video["scores"][name])
        output[label] = {"all_overall_fold_and_video_scores_match": True,
                         "all_training_selected_pairings_match": True,
                         "selected_pairings": selected_pairings,
                         "independently_recomputed_scores": reproduced}
    return output


def latent_check(records):
    """Independently score saved factors; check all restart/inner decisions."""
    saved = json.loads((HERE / "latent_prediction_results.json").read_text())
    ks = saved["protocol"]["k_candidates"]
    fits = {(f["train_through_video"], f["k"]): f for f in saved["fits"]}
    conditional_tables = {}
    largest_objective_error = 0.0
    nonconverged_selected = []
    for (cutoff, k), f in fits.items():
        params = f["parameters"]
        pi, em, ev = params["pi"], params["mcol"], params["vxy"]
        assert len(pi) == k and len(em) == len(ev) == k
        for vector in [pi] + em + ev:
            assert min(vector) > 0 and abs(sum(vector) - 1) < 1e-12
        joint = [[sum(pi[j] * em[j][m] * ev[j][v] for j in range(k))
                  for m in range(6)] for v in range(36)]
        conditional_tables[cutoff, k] = [[x / sum(row) for x in row] for row in joint]
        training = [r for r in records if r["video"] <= cutoff]
        ll = sum(math.log(joint[6 * COLS.index(r["visual"][0]) + int(r["visual"][1]) - 1]
                              [COLS.index(r["morse"][0])]) for r in training)
        objective = ll + 0.5 * sum(math.log(x) for vector in [pi] + em + ev for x in vector)
        chosen = f["restarts"][f["selected_restart"]]
        error = abs(objective - chosen["train_map_objective"])
        largest_objective_error = max(largest_objective_error, error)
        assert error < 1e-8
        assert abs(ll - chosen["train_joint_loglikelihood"]) < 1e-8
        assert f["selected_restart"] == max(
            range(len(f["restarts"])), key=lambda i: f["restarts"][i]["train_map_objective"])
        if not chosen["converged_at_fixed_tolerance"]:
            nonconverged_selected.append([cutoff, k])

    names = tuple(saved["overall"])
    examples = {name: [] for name in names}
    per_video = {v: {name: [] for name in names} for v in range(13, 97)}
    choices = []
    for fold in saved["folds"]:
        cutoff = fold["train_through_video"]
        train = [r for r in records if r["video"] <= cutoff]
        test = [r for r in records if cutoff < r["video"] <= cutoff + 12]
        assert max(r["video"] for r in train) < min(r["video"] for r in test)
        mc = Counter(r["morse"][0] for r in train)
        prior = [(mc[c] + 1) / (len(train) + 6) for c in COLS]
        cell_counts = {c + y: [sum(r["visual"][:2] == c + y and r["morse"][0] == m
                                 for r in train) for m in COLS]
                       for c in COLS for y in "123456"}
        if cutoff == 12:
            chosen_k = 1
        else:
            previous = cutoff - 12
            validation = [r for r in records if previous < r["video"] <= cutoff]
            candidate_scores = []
            for k in ks:
                scored = probability_score([
                    (COLS.index(r["morse"][0]), conditional_tables[previous, k][
                        6 * COLS.index(r["visual"][0]) + int(r["visual"][1]) - 1])
                    for r in validation])
                candidate_scores.append((scored["logloss_bits"], k))
                expected = next(x for x in fold["nested_selection"]["candidate_scores"] if x["k"] == k)
                check_score(scored, expected)
            chosen_k = min(candidate_scores)[1]
        assert chosen_k == fold["nested_selection"]["selected_k"]
        choices.append(chosen_k)
        fold_examples = {name: [] for name in names}
        for r in test:
            counts = cell_counts[r["visual"][:2]]
            v = 6 * COLS.index(r["visual"][0]) + int(r["visual"][1]) - 1
            probs = {"marginal": prior,
                     "xy": [(counts[i] + 6 * prior[i]) / (sum(counts) + 6) for i in range(6)]}
            probs.update({f"mixture_k{k}": conditional_tables[cutoff, k][v] for k in ks})
            probs["mixture_nested_k"] = conditional_tables[cutoff, chosen_k][v]
            for name in names:
                p = probs[name]
                assert min(p) > 0 and abs(sum(p) - 1) < 1e-12
                example = (COLS.index(r["morse"][0]), p)
                examples[name].append(example)
                fold_examples[name].append(example)
                per_video[r["video"]][name].append(example)
        for name in names:
            check_score(probability_score(fold_examples[name]), fold["scores"][name])
    reproduced = {name: probability_score(examples[name]) for name in names}
    for name in names:
        check_score(reproduced[name], saved["overall"][name])
    for row in saved["per_video"]:
        for name in names:
            check_score(probability_score(per_video[row["video"]][name]), row["scores"][name])
    for label, scores in saved.get("descriptive_later_subsets", {}).items():
        first = int(label.removeprefix("from_video_"))
        for name in names:
            subset = [example for video in range(first, 97) for example in per_video[video][name]]
            check_score(probability_score(subset), scores[name])
    return {"n_saved_fits_checked": len(fits),
            "all_training_objectives_and_restart_choices_match": True,
            "largest_training_objective_absolute_error": largest_objective_error,
            "all_inner_scores_and_k_selections_match": True,
            "all_overall_fold_and_video_scores_match": True,
            "later_descriptive_subset_scores_match": True,
            "nested_k_choices": choices,
            "selected_fits_not_converged_at_fixed_tolerance": nonconverged_selected,
            "independently_recomputed_scores": reproduced,
            "em_optimization_not_independently_reimplemented": True}


def color_check(records):
    """Re-fit every beta and training matching, then rebuild all 420 forecasts."""
    saved = json.loads((HERE / "color_sequence_results.json").read_text())
    predicted = saved["forward_prediction"]
    edges = [(a["video"], COLORS.index(a["visual"][2]), COLORS.index(b["visual"][2]))
             for a, b in zip(records, records[1:]) if a["video"] == b["video"]]
    assert len(edges) == 480
    all_matchings = [(u, p) for u in range(7) for p in pairings(tuple(i for i in range(7) if i != u))]
    canonical = (0, ((1, 2), (3, 4), (5, 6)))
    names = ("marginal", "markov", "fixed_pair", "training_selected_pair")
    examples = {name: [] for name in names}
    per_video = {v: {name: [] for name in names} for v in range(13, 97)}
    maximum_probability_difference = 0.0
    maximum_beta_difference = 0.0
    selections = []

    def paired_fit(counts, q, matching):
        partner = {a: b for a, b in matching[1]} | {b: a for a, b in matching[1]}
        n = [sum(counts[a]) for a in range(7)]
        hits = sum(counts[a][b] for a, b in partner.items())

        def slope(beta):
            return hits - sum(n[a] * math.exp(beta) * q[b] /
                              (1 + math.expm1(beta) * q[b]) for a, b in partner.items()) - beta

        if slope(0) <= 0:
            beta = 0.0
        else:
            low, high = 0.0, 16.0
            assert slope(high) < 0
            for _ in range(80):
                mid = (low + high) / 2
                if slope(mid) > 0:
                    low = mid
                else:
                    high = mid
            beta = (low + high) / 2
            assert abs(slope(beta)) < 1e-10
        matrix = []
        for a in range(7):
            denom = 1 + math.expm1(beta) * q[partner[a]] if a in partner else 1
            matrix.append([q[b] * (math.exp(beta) if partner.get(a) == b else 1) / denom
                           for b in range(7)])
        likelihood = sum(counts[a][b] * math.log(matrix[a][b])
                         for a in range(7) for b in range(7)) - beta * beta / 2
        return matrix, beta, likelihood

    for fold in predicted["folds"]:
        cutoff = fold["train_video_last"]
        training = [(a, b) for video, a, b in edges if video <= cutoff]
        test = [(video, a, b) for video, a, b in edges if cutoff < video <= cutoff + 12]
        counted = Counter(training)
        counts = [[counted[a, b] for b in range(7)] for a in range(7)]
        assert counts == fold["training_transition_counts"]
        q = [(sum(counts[a][b] for a in range(7)) + 1) / (len(training) + 7)
             for b in range(7)]
        assert all(abs(q[b] - fold["training_destination_prior"][b]) < 1e-14 for b in range(7))
        candidates = [paired_fit(counts, q, matching) for matching in all_matchings]
        best_index = max(range(105), key=lambda i: candidates[i][2])
        assert best_index == fold["selected_matching_index"]
        best_matrix, best_beta, best_obj = candidates[best_index]
        fixed_matrix, fixed_beta, fixed_obj = candidates[all_matchings.index(canonical)]
        maximum_beta_difference = max(maximum_beta_difference,
                                      abs(best_beta - fold["selected_pair_beta"]),
                                      abs(fixed_beta - fold["fixed_pair_beta"]))
        assert abs(best_obj - fold["selected_pair_training_objective"]) < 1e-10
        assert abs(fixed_obj - fold["fixed_pair_training_objective"]) < 1e-10
        assert maximum_beta_difference < 1e-12
        selections.append(fold["selected_matching"])
        matrices = {"marginal": [q for _ in range(7)],
                    "markov": [[(counts[a][b] + 7 * q[b]) / (sum(counts[a]) + 7)
                                for b in range(7)] for a in range(7)],
                    "fixed_pair": fixed_matrix, "training_selected_pair": best_matrix}
        fold_examples = {name: [] for name in names}
        for name, matrix in matrices.items():
            for a in range(7):
                assert min(matrix[a]) > 0 and abs(sum(matrix[a]) - 1) < 1e-12
                for b in range(7):
                    maximum_probability_difference = max(maximum_probability_difference,
                        abs(matrix[a][b] - fold["fitted_prediction_matrices"][name][a][b]))
            for video, a, b in test:
                example = (b, matrix[a])
                examples[name].append(example)
                fold_examples[name].append(example)
                per_video[video][name].append(example)
            check_score(probability_score(fold_examples[name]), fold["scores"][name])
    assert maximum_probability_difference < 1e-12
    reproduced = {name: probability_score(examples[name]) for name in names}
    for name in names:
        check_score(reproduced[name], predicted["overall"][name])
    for row in predicted["per_video"]:
        for name in names:
            check_score(probability_score(per_video[row["video"]][name]), row["scores"][name])
    for first in (25, 49):
        for name in names:
            subset = [example for video in range(first, 97) for example in per_video[video][name]]
            check_score(probability_score(subset), predicted[f"from_video_{first}"][name])
    return {"all_training_counts_and_destination_priors_match": True,
            "all_735_pairing_fits_and_seven_selections_recomputed": True,
            "maximum_beta_absolute_difference": maximum_beta_difference,
            "maximum_prediction_probability_absolute_difference": maximum_probability_difference,
            "all_overall_fold_and_video_scores_match": True,
            "later_descriptive_subset_scores_match": True,
            "selected_matchings": selections,
            "independently_recomputed_scores": reproduced,
            "monte_carlo_not_independently_rerun": True}


def main():
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_SHA256
    records = json.loads(raw)["records"]
    assert [(r["video"], r["position"]) for r in records] == [
        (v, p) for v in range(1, 97) for p in range(1, 7)]
    output = {"input_sha256": EXPECTED_SHA256,
              "masks": {"records": len(records),
                        "strict_full_pairs": sum(r["strictly_supported_for_constraint_tests"]
                                                 for r in records),
                        "morse_column_statuses": dict(Counter(
                            r["morse_character_statuses"][0] for r in records)),
                        "morse_row_statuses": dict(Counter(
                            r["morse_character_statuses"][1] for r in records))},
              "source_audit": source_audit(records),
              "mirror_prediction_independent_recalculation": mirror_check(records),
              "latent_prediction_independent_recalculation": latent_check(records),
              "color_prediction_independent_recalculation": color_check(records)}
    output["checked_analysis_files_sha256"] = {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        for name in ("mirror_prediction.py", "mirror_prediction_results.json",
                     "latent_prediction.py", "latent_prediction_results.json",
                     "color_sequence.py", "color_sequence_results.json")}
    (HERE / "reviewer_checks.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"written": "reviewer_checks.json",
                      "hill_hits": output["source_audit"]["hill_global_full_1296_matrix_search"]["max_hits"],
                      "xor_audit": output["source_audit"]["xor1_labeling_equivalence"]}))


if __name__ == "__main__":
    main()

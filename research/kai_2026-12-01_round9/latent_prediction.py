#!/usr/bin/env python3
"""Past-only categorical-mixture predictions; see latent_prediction_notes.md.

No plaintext is decoded. The validated input is never modified. The model
uses only Morse columns and visual XY, so all 576 records are eligible.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "recording_all_validation.json"
OUTPUT = HERE / "latent_prediction_results.json"
BASE_COMMIT = "64f69cb5253b9aa8d401eb2971d708c7004159f1"
INPUT_SHA256 = "64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f"
COLS = "ABCDEF"
KS = (1, 2, 4, 6, 8, 12)
TEST_STARTS = tuple(range(13, 86, 12))
ALPHA = 0.5
RESTARTS = 4
MAX_ITER = 200
RELATIVE_TOL = 1e-8
SEED = 2026120109


def encoded(records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    m = np.array([COLS.index(r["morse"][0]) for r in records], dtype=int)
    v = np.array([6 * COLS.index(r["visual"][0]) + int(r["visual"][1]) - 1
                  for r in records], dtype=int)
    return m, v


def count_table(records: list[dict]) -> np.ndarray:
    m, v = encoded(records)
    return np.bincount(m * 36 + v, minlength=216).reshape(6, 36).astype(float)


def objective(counts: np.ndarray, model: dict) -> tuple[float, float]:
    """Log posterior excluding constants, plus unsmoothed training LL."""
    pi, em, ev = model["pi"], model["mcol"], model["vxy"]
    joint = np.einsum("k,km,kv->mv", pi, em, ev, optimize=False)
    ll = float(np.sum(counts * np.log(joint)))
    prior = ALPHA * float(np.log(pi).sum() + np.log(em).sum() + np.log(ev).sum())
    return ll + prior, ll


def em_step(counts: np.ndarray, model: dict) -> dict:
    pi, em, ev = model["pi"], model["mcol"], model["vxy"]
    component_mass = pi[:, None, None] * em[:, :, None] * ev[:, None, :]
    responsibility_counts = counts[None, :, :] * component_mass / component_mass.sum(axis=0)
    nk = responsibility_counts.sum(axis=(1, 2))
    return {
        "pi": (nk + ALPHA) / (counts.sum() + len(pi) * ALPHA),
        "mcol": (responsibility_counts.sum(axis=2) + ALPHA) / (nk[:, None] + 6 * ALPHA),
        "vxy": (responsibility_counts.sum(axis=1) + ALPHA) / (nk[:, None] + 36 * ALPHA),
    }


def fit_mixture(counts: np.ndarray, k: int, train_end_video: int) -> tuple[dict, dict]:
    """No validation argument: all fit and restart decisions use counts alone."""
    best_model, best_obj, best_restart = None, -math.inf, None
    diagnostics = []
    for restart in range(RESTARTS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, train_end_video, k, restart]))
        model = {"pi": np.full(k, 1.0 / k),
                 "mcol": rng.dirichlet(np.ones(6), size=k),
                 "vxy": rng.dirichlet(np.ones(36), size=k)}
        previous, _ = objective(counts, model)
        min_step = math.inf
        converged = False
        for iteration in range(1, MAX_ITER + 1):
            model = em_step(counts, model)
            current, ll = objective(counts, model)
            delta = current - previous
            # Numerical tolerance only; MAP-EM must not genuinely decrease.
            if delta < -1e-8:
                raise AssertionError(f"MAP objective fell by {delta}")
            min_step = min(min_step, delta)
            converged = delta <= RELATIVE_TOL * (1.0 + abs(previous))
            previous = current
            if converged:
                break
        diagnostics.append({"restart": restart, "iterations": iteration,
                            "converged_at_fixed_tolerance": converged,
                            "train_map_objective": current,
                            "train_joint_loglikelihood": ll,
                            "minimum_map_step_gain": min_step})
        if current > best_obj:
            best_model, best_obj, best_restart = model, current, restart
    assert best_model is not None
    return best_model, {"selected_restart": best_restart,
                        "selection_criterion": "maximum training MAP objective within K",
                        "restarts": diagnostics}


def conditional_matrix(model: dict) -> np.ndarray:
    """Rows are visual XY, columns are Morse columns: P(Mcol | Vxy)."""
    joint = np.einsum("k,km,kv->mv", model["pi"], model["mcol"], model["vxy"], optimize=False)
    result = (joint / joint.sum(axis=0)[None, :]).T
    assert np.all(result > 0) and np.allclose(result.sum(axis=1), 1.0, atol=1e-13, rtol=0)
    return result


def baselines(counts: np.ndarray) -> dict[str, np.ndarray]:
    prior = (counts.sum(axis=1) + 1.0) / (counts.sum() + 6.0)
    xy = ((counts + 6.0 * prior[:, None]) / (counts.sum(axis=0)[None, :] + 6.0)).T
    return {"marginal": np.broadcast_to(prior, (36, 6)).copy(), "xy": xy}


def score(probs: np.ndarray, truth: np.ndarray) -> dict:
    n = len(truth)
    assert probs.shape == (n, 6)
    assert np.all(probs > 0) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    hits = int(np.count_nonzero(probs.argmax(axis=1) == truth))
    loss = float(-np.log2(probs[np.arange(n), truth]).mean())
    return {"n": n, "correct": hits, "accuracy": hits / n, "logloss_bits": loss}


def serial_model(model: dict) -> dict:
    return {name: values.tolist() for name, values in model.items()}


def forward(records: list[dict], test_starts: tuple[int, ...] = TEST_STARTS) -> tuple[dict, dict[str, np.ndarray]]:
    """Fit once per earlier cutoff; inner choices use the preceding cutoff."""
    cache: dict[tuple[int, int], tuple[dict, dict]] = {}
    for start in test_starts:
        cutoff = start - 1
        train = [r for r in records if r["video"] <= cutoff]
        counts = count_table(train)
        for k in KS:
            cache[cutoff, k] = fit_mixture(counts, k, cutoff)

    output = {"folds": [], "fits": [], "per_video": []}
    all_probs: dict[str, list[np.ndarray]] = {name: [] for name in
        ("marginal", "xy", *(f"mixture_k{k}" for k in KS), "mixture_nested_k")}
    all_truth = []
    all_videos = []
    for start in test_starts:
        cutoff = start - 1
        train = [r for r in records if r["video"] <= cutoff]
        test = [r for r in records if start <= r["video"] < start + 12]
        assert train and test and max(r["video"] for r in train) < min(r["video"] for r in test)
        truth, v = encoded(test)
        tables = baselines(count_table(train))
        for k in KS:
            model, diagnostics = cache[cutoff, k]
            tables[f"mixture_k{k}"] = conditional_matrix(model)
            output["fits"].append({"train_through_video": cutoff, "n_train": len(train),
                                   "k": k, "parameters": serial_model(model), **diagnostics})
        if cutoff == 12:
            selected_k = 1
            inner = {"rule": "first-block fallback", "selected_k": selected_k}
        else:
            inner_cutoff = cutoff - 12
            inner_test = [r for r in records if inner_cutoff < r["video"] <= cutoff]
            im, iv = encoded(inner_test)
            candidates = []
            for k in KS:
                table = conditional_matrix(cache[inner_cutoff, k][0])
                candidates.append({"k": k, **score(table[iv], im)})
            selected_k = min(candidates, key=lambda x: (x["logloss_bits"], x["k"]))["k"]
            inner = {"train_through_video": inner_cutoff,
                     "validate_video_first": inner_cutoff + 1,
                     "validate_video_last": cutoff, "candidate_scores": candidates,
                     "selected_k": selected_k}
        tables["mixture_nested_k"] = tables[f"mixture_k{selected_k}"]
        probs = {name: table[v] for name, table in tables.items()}
        scores = {name: score(p, truth) for name, p in probs.items()}
        output["folds"].append({"train_through_video": cutoff, "n_train": len(train),
                                "test_video_first": start, "test_video_last": start + 11,
                                "n_test": len(test), "nested_selection": inner, "scores": scores})
        for name, p in probs.items():
            all_probs[name].append(p)
        all_truth.append(truth)
        all_videos.append(np.array([r["video"] for r in test]))
        for video in range(start, start + 12):
            mask = np.array([r["video"] == video for r in test])
            output["per_video"].append({"video": video, "scores": {
                name: score(p[mask], truth[mask]) for name, p in probs.items()}})
    combined = {name: np.concatenate(parts) for name, parts in all_probs.items()}
    truth = np.concatenate(all_truth)
    videos = np.concatenate(all_videos)
    output["overall"] = {name: score(p, truth) for name, p in combined.items()}
    output["descriptive_later_subsets"] = {
        f"from_video_{first}": {name: score(p[videos >= first], truth[videos >= first])
                                for name, p in combined.items()}
        for first in (25, 37) if np.any(videos >= first)}
    output["prediction_sha256_float64_little_endian"] = {
        name: hashlib.sha256(p.astype("<f8").tobytes()).hexdigest() for name, p in combined.items()}
    return output, combined


def checks(records: list[dict], results: dict, probabilities: dict) -> dict:
    assert [(r["video"], r["position"]) for r in records] == [
        (v, p) for v in range(1, 97) for p in range(1, 7)]
    assert all(r["morse_character_statuses"][0] == "identified" for r in records)
    assert sum(r["strictly_supported_for_constraint_tests"] for r in records) == 563
    assert results["overall"]["xy"]["correct"] == 258
    assert abs(results["overall"]["xy"]["logloss_bits"] - 2.114700241) < 1e-9

    for fitted in results["fits"]:
        if fitted["k"] != 1:
            continue
        counts = count_table([r for r in records if r["video"] <= fitted["train_through_video"]])
        params = {name: np.array(values) for name, values in fitted["parameters"].items()}
        closed = (counts.sum(axis=1) + ALPHA) / (counts.sum() + 6 * ALPHA)
        assert np.allclose(conditional_matrix(params), closed[None, :], atol=1e-13, rtol=0)

    # Independent scalar conditional formula at arbitrary positive parameters.
    synthetic = {"pi": np.array([0.3, 0.7]),
                 "mcol": np.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=float) / 21,
                 "vxy": np.array([np.arange(1, 37), np.arange(36, 0, -1)], dtype=float) / 666}
    table = conditional_matrix(synthetic)
    for v in range(36):
        denominator = sum(float(synthetic["pi"][k] * synthetic["vxy"][k, v]) for k in range(2))
        for m in range(6):
            numerator = sum(float(synthetic["pi"][k] * synthetic["mcol"][k, m] *
                                  synthetic["vxy"][k, v]) for k in range(2))
            assert abs(table[v, m] - numerator / denominator) < 1e-13

    changed = [{**r, "morse": "F" + r["morse"][1:]} if r["video"] >= 61
               else dict(r) for r in records]
    _, changed_predictions = forward(changed, tuple(start for start in TEST_STARTS if start <= 61))
    for name in probabilities:
        assert np.array_equal(probabilities[name][:360], changed_predictions[name])
    return {"source_order_96_by_6": True, "all_mcol_identified": True,
            "all_prediction_probabilities_positive_and_normalized": True,
            "map_objective_monotone_in_every_restart": True,
            "k1_matches_closed_form": True,
            "scalar_conditional_formula_matches": True,
            "previous_xy_reference_reproduced": True,
            "future_target_perturbation": {"change_from_video": 61,
                "unchanged_predictions_through_video": 72, "n_events": 360,
                "n_models": len(probabilities), "bitwise_identical": True}}


def main() -> None:
    raw = DATA.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INPUT_SHA256
    records = json.loads(raw)["records"]
    results, probabilities = forward(records)
    validations = checks(records, results, probabilities)
    r8 = json.loads((HERE.parent / "round8" / "arcus_r8_track3_results.json").read_text())
    output = {
        "base_commit": BASE_COMMIT, "input_sha256": INPUT_SHA256,
        "scope": "Exploratory past-only prediction of Morse column, not plaintext or proof of real latent states",
        "n_input": len(records), "n_scored": 504,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "protocol": {"features": ["Mcol", "Vxy"], "cardinalities": [6, 36],
            "k_candidates": list(KS), "test_starts": list(TEST_STARTS),
            "train_window": "all earlier videos", "seed": SEED,
            "rng": "NumPy PCG64, SeedSequence([seed,train_end_video,K,restart])",
            "restarts": RESTARTS, "max_iterations": MAX_ITER, "relative_map_tolerance": RELATIVE_TOL,
            "pseudo_count_alpha": ALPHA, "dirichlet_map_parameter": ALPHA + 1,
            "restart_objective": "training_joint_LL + alpha*(sum log pi + sum log both emissions)",
            "nested_k_rule": "last 12 training videos as inner conditional-logloss validation; refit all training; K1 at first block",
            "baseline": "marginal Laplace1; XY prior mass6 centered on marginal"},
        "source_audit": {
            "r8_restart_selection_uses_validation_likelihood": True,
            "r8_best_k_2features_Mxy_Vxy": int(max(r8["cv_4fold_nb_mixture_2features_Mxy_Vxy"],
                key=r8["cv_4fold_nb_mixture_2features_Mxy_Vxy"].get)),
            "r8_best_k_6features": int(max(r8["cv_4fold_nb_mixture_6features_strict"],
                key=r8["cv_4fold_nb_mixture_6features_strict"].get)),
            "r8_displayed_k6_profiles_fit_6features": True,
            "r8_hmm_comparison": {"mixture_restarts": 2, "mixture_iterations": 20,
                "hmm_restarts": 1, "hmm_iterations": 15},
            "r8_results_not_rerun_here": True},
        "checks": validations,
        **results,
    }
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(OUTPUT), "overall": output["overall"],
                      "selected_k_per_block": [f["nested_selection"]["selected_k"] for f in output["folds"]],
                      "checks": validations}, indent=2))


if __name__ == "__main__":
    main()

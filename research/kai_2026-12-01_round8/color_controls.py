"""Arcus round 8: visual-color controls conditional on XY and chronology.

Plan fixed before this new computation, after reading exploratory round-7 results:
  * Primary sample: the 563 fully strict records, no filling uncertain symbols.
  * Two targets: Morse column and Morse row.
  * Three strata: visual XY alone; XY x fixed 24-video bin; XY x 12-video bin.
  * Statistic: plug-in conditional mutual information I(Vcolor; target | stratum).
  * Null: permute Vcolor within each stratum, preserving its color marginals,
    target marginals, and observations' original video/position indexes.
  * 4,999 shuffles per sample/stratification, shared across the two targets;
    Monte Carlo upper-tail p=(1+#null >= observed)/(1+B), Holm over six primary
    tests. An exact-full-pair first-occurrence deduplication (506) is a sensitivity
    analysis with a DIFFERENT, outcome-selected estimand; its tails are descriptive.

These are additional exploratory tests of an already explored dataset, not an
independent confirmation. Conditional event exchangeability within each stratum
is assumed. Coarse bins do not remove all temporal or within-video dependence;
the shuffles do not preserve exact-pair clusters. Deduplication does not fix that
null's exchangeability because it selects on both channels. A small or degenerate
stratified null is not evidence that color contains no information.

Run from any directory: python research/kai_2026-12-01_round8/color_controls.py
Only writes color_results.json adjacent to this script. Requires numpy.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "recording_all_validation.json"
OUTPUT = ROOT / "color_results.json"
BASE_COMMIT = "75288bc6259723c51969d768b1e4c5715d11cdf7"
SEED = 2026120101
PERMUTATIONS = 4999
TARGETS = ("Mcol", "Mrow")
BIN_WIDTHS = (96, 24, 12)


def slow_cmi(groups, colors, targets):
    """Independent Counter implementation used for a numerical identity check."""
    n = len(groups)
    sg, sc, sy, scy = Counter(groups), Counter(zip(groups, colors)), Counter(zip(groups, targets)), Counter(zip(groups, colors, targets))
    return sum(k / n * math.log2(k * sg[g] / (sc[g, c] * sy[g, y]))
               for (g, c, y), k in scy.items())


def holm(pvalues):
    order = np.argsort(pvalues, kind="stable")
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[i])
        adjusted[int(i)] = min(1.0, running)
    return adjusted


def input_arrays(rows, width):
    raw_groups = np.array([((r["video"] - 1) // width) * 36 +
                           (ord(r["visual"][0]) - ord("A")) * 6 +
                           int(r["visual"][1]) - 1 for r in rows])
    _, groups = np.unique(raw_groups, return_inverse=True)
    colors = np.array(["ROYGBIV".index(r["visual"][2]) for r in rows])
    targets = np.array([[ord(r["morse"][0]) - ord("A") for r in rows],
                        [int(r["morse"][1]) - 1 for r in rows]])
    return groups, colors, targets


def analyze(rows, width, rng, permutations):
    groups, colors, targets = input_arrays(rows, width)
    n, ng = len(rows), int(groups.max()) + 1
    members = [np.flatnonzero(groups == g) for g in range(ng)]
    group_counts = np.bincount(groups, minlength=ng)
    color_counts = np.bincount(groups * 7 + colors, minlength=ng * 7).reshape(ng, 7)
    # A lookup rather than repeated logarithms also makes equality ties stable.
    xlogx = np.zeros(n + 1)
    xlogx[1:] = np.arange(1, n + 1) * np.log2(np.arange(1, n + 1))
    constants = []
    for y in targets:
        target_counts = np.bincount(groups * 6 + y, minlength=ng * 6)
        constants.append(float(xlogx[group_counts].sum() - xlogx[color_counts].sum() - xlogx[target_counts].sum()))

    def statistic(permuted_colors):
        out = []
        for y, constant in zip(targets, constants):
            joint = np.bincount((groups * 7 + permuted_colors) * 6 + y,
                                minlength=ng * 7 * 6)
            out.append((float(xlogx[joint].sum()) + constant) / n)
        return np.array(out)

    observed = statistic(colors)
    for i, y in enumerate(targets):
        assert abs(observed[i] - slow_cmi(groups.tolist(), colors.tolist(), y.tolist())) < 1e-12

    movable = [idx for idx in members if len(set(colors[idx])) > 1]
    null = np.empty((permutations, 2))
    for b in range(permutations):
        pc = colors.copy()
        for idx in movable:
            pc[idx] = rng.permutation(colors[idx])
        if b == 0:
            assert np.array_equal(np.bincount(groups * 7 + pc, minlength=ng * 7), color_counts.ravel())
        null[b] = statistic(pc)

    target_results = {}
    for i, name in enumerate(TARGETS):
        ns = null[:, i]
        # Tolerance includes exact mathematical ties obscured by floating sums.
        n_ge = int(np.count_nonzero(ns >= observed[i] - 1e-12))
        sd = float(ns.std(ddof=0))
        informative = [idx for idx in movable if len(set(targets[i, idx])) > 1]
        both_repeated = [idx for idx in informative
                         if len(set(colors[idx])) < len(idx) and
                         len(set(targets[i, idx])) < len(idx)]
        target_results[name] = {
            "observed_cmi_bits": float(observed[i]),
            "null_mean_bits": float(ns.mean()),
            "excess_over_null_mean_bits": float(observed[i] - ns.mean()),
            "null_sd_bits": sd,
            "standardized_excess_descriptive": float((observed[i] - ns.mean()) / sd) if sd > 1e-14 else None,
            "null_quantiles_bits": {str(q): float(np.quantile(ns, q)) for q in (0.025, 0.5, 0.95, 0.975, 0.99)},
            "null_min_bits": float(ns.min()),
            "null_max_bits": float(ns.max()),
            "null_at_least_observed": n_ge,
            "monte_carlo_upper_tail": (n_ge + 1) / (permutations + 1),
            "strata_with_color_and_target_variation": len(informative),
            "events_in_jointly_varying_strata": sum(len(idx) for idx in informative),
            "strata_with_repeated_colors_and_repeated_targets": len(both_repeated),
            "events_in_repeated_both_strata": sum(len(idx) for idx in both_repeated),
            "support_caveat": "Joint variation alone does not ensure the CMI can vary: if either variable is unique per event, its stratum contribution is fixed; even repeated margins may give a fixed entropy.",
        }

    singleton = [idx for idx in members if len(idx) == 1]
    return {
        "n_events": n,
        "bin_width_videos": width,
        "n_fixed_time_bins": 96 // width,
        "n_observed_xy_time_strata": ng,
        "stratum_size_histogram": dict(sorted(Counter(int(x) for x in group_counts).items())),
        "singleton_strata": len(singleton),
        "events_in_singleton_strata": len(singleton),
        "strata_with_multiple_colors": len(movable),
        "events_in_strata_with_multiple_colors": sum(len(idx) for idx in movable),
        "expected_event_color_changes_per_shuffle": float(sum(len(idx) - sum(v * v for v in Counter(colors[idx]).values()) / len(idx) for idx in members)),
        "targets": target_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("--permutations must be positive")
    raw = DATA.read_bytes()
    records = sorted(json.loads(raw)["records"], key=lambda r: (r["video"], r["position"]))
    assert len(records) == 576
    assert [(r["video"], r["position"]) for r in records] == [(v, p) for v in range(1, 97) for p in range(1, 7)]
    strict = [r for r in records if r["strictly_supported_for_constraint_tests"]]
    assert len(strict) == 563
    assert all("?" not in r["morse"] + r["visual"] for r in strict)
    seen = set()
    dedup = []
    for r in strict:
        key = r["morse"], r["visual"]
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    assert len(dedup) == 506
    seeds = np.random.SeedSequence(SEED).spawn(6)
    results = {}
    for j, (name, rows) in enumerate((("strict_563_primary", strict), ("unique_full_pairs_506_first_occurrence_sensitivity", dedup))):
        tests = []
        for i, width in enumerate(BIN_WIDTHS):
            tests.append(analyze(rows, width, np.random.default_rng(seeds[3 * j + i]), args.permutations))
        pvalues = [t["targets"][target]["monte_carlo_upper_tail"] for t in tests for target in TARGETS]
        adjusted = holm(pvalues)
        for k, (t, target) in enumerate((t, target) for t in tests for target in TARGETS):
            t["targets"][target]["holm_six_tests_adjusted_tail"] = adjusted[k]
        results[name] = tests

    output = {
        "analysis": "I(Vcolor; Morse component | Vxy, fixed time bin)",
        "source_base_commit": BASE_COMMIT,
        "data_path": "research/recording_all_validation.json",
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "source_git_blob_sha": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
        "seed": SEED,
        "rng": "numpy PCG64; SeedSequence(SEED).spawn(6) in sample-major/bin-width order",
        "permutations_per_sample_and_bin": args.permutations,
        "permutation_tie_tolerance_bits": 1e-12,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "primary_family": "6 tests: 2 targets times 3 fixed stratifications, Holm adjustment; exploratory on reused data",
        "dedup_caveat": "First-occurrence selection uses both full Morse and full visual triples. This changes event frequencies and chronology. Dedup tails/adjustments are descriptive sensitivity quantities, not calibrated confirmation of conditional independence after selection.",
        "null_caveat": "Assumes exchangeable color labels within each (Vxy,time-bin). Retains coarse chronology but not within-bin order, video clusters, or repeated-pair clusters. It cannot rule out finer temporal confounding.",
        "support_caveat": "Short bins have small, often fixed-margin strata. Failure to reject such a low-power null does not show that color is irrelevant.",
        "unchanged_source": hashlib.sha256(DATA.read_bytes()).hexdigest() == hashlib.sha256(raw).hexdigest(),
        "analyses": results,
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    for name, tests in results.items():
        for t in tests:
            print(name, "bin", t["bin_width_videos"], "singletons", t["singleton_strata"],
                  {target: {k: round(t["targets"][target][k], 6) for k in ("observed_cmi_bits", "excess_over_null_mean_bits", "monte_carlo_upper_tail", "holm_six_tests_adjusted_tail")} for target in TARGETS})


if __name__ == "__main__":
    main()

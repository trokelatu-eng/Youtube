#!/usr/bin/env python3
"""Arcus: scan-adjusted temporal distribution tests, not a decipherment.

Plan fixed before this script's first run, after reading the exploratory R7
report: use the common 563 strict events; scan the 73 boundaries after videos
12..84 for six marginal channels and three conditional distributions M|Vxy.
The statistic is twice the multinomial log likelihood improvement. Reorder
whole videos under the primary exchangeability null; repeat with contiguous
4- and 8-video blocks. For every permutation repeat the complete boundary
search. Holm correct the nine within-script hypotheses separately per null.

These are exploratory checks of an already examined data set. Permutations
assume exchangeability of the chosen units and do not rule out smooth drift.
Conditional-distribution changes can also reflect changing marginal symbol
frequencies: they do NOT identify a table/key/mechanism switch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "recording_all_validation.json"
SOURCE_COMMIT = "75288bc6259723c51969d768b1e4c5715d11cdf7"
EXPECTED_SHA256 = "64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f"
COLS, ROWS, COLORS = "ABCDEF", "123456", "ROYGBIV"
CUTS = np.arange(12, 85)
SEED = 2026120108


def xlogx_lookup(n: int) -> np.ndarray:
    out = np.zeros(n + 1)
    out[1:] = np.arange(1, n + 1) * np.log(np.arange(1, n + 1))
    return out


def conditional_ll(counts: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Sum n_xy log(n_xy / n_x); last two axes are context and outcome."""
    return lookup[counts].sum(axis=(-2, -1)) - lookup[counts.sum(axis=-1)].sum(axis=-1)


def scan(counts: np.ndarray, lookup: np.ndarray, order: np.ndarray | None = None) -> np.ndarray:
    """Counts have shape [96 videos, context cardinality, outcome cardinality]."""
    seq = counts if order is None else counts[order]
    prefix = seq.cumsum(axis=0)
    left = prefix[CUTS - 1]
    total = prefix[-1]
    values = 2 * (conditional_ll(left, lookup) + conditional_ll(total - left, lookup)
                  - conditional_ll(total, lookup))
    if values.min() < -1e-8:
        raise AssertionError("Nested model likelihood decreased")
    return np.maximum(values, 0)


def make_counts(records: list[dict], side: str, component: int, alphabet: str,
                conditioned: bool) -> np.ndarray:
    counts = np.zeros((96, 36 if conditioned else 1, len(alphabet)), dtype=np.int64)
    for r in records:
        v = r["visual"]
        context = 6 * COLS.index(v[0]) + ROWS.index(v[1]) if conditioned else 0
        outcome = alphabet.index(r[side][component])
        counts[r["video"] - 1, context, outcome] += 1
    return counts


def definitions(records: list[dict]) -> dict[str, np.ndarray]:
    answer = {}
    for side, prefix in (("morse", "M"), ("visual", "V")):
        for component, suffix, alphabet in ((0, "col", COLS), (1, "row", ROWS), (2, "clr", COLORS)):
            answer[prefix + suffix] = make_counts(records, side, component, alphabet, False)
    for component, suffix, alphabet in ((0, "col", COLS), (1, "row", ROWS), (2, "clr", COLORS)):
        answer["M" + suffix + "_given_Vxy"] = make_counts(records, "morse", component, alphabet, True)
    return answer


def holm(p: np.ndarray) -> np.ndarray:
    indices = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[indices])
    result = np.empty_like(p)
    result[indices] = np.minimum(adjusted, 1)
    return result


def numerical_checks() -> dict:
    """Independent tiny likelihood calculation and degenerate/perfect examples."""
    lut = xlogx_lookup(576)
    toy = np.zeros((96, 1, 2), dtype=np.int64)
    toy[:48, 0, 0] = 6
    toy[48:, 0, 1] = 6
    values = scan(toy, lut)
    assert int(CUTS[values.argmax()]) == 48
    assert math.isclose(float(values.max()), 2 * 576 * math.log(2), abs_tol=1e-9)
    constant = np.ones((96, 1, 2), dtype=np.int64) * 3
    assert float(scan(constant, lut).max()) < 1e-9
    example = np.array([[[3, 1], [1, 5]]], dtype=np.int64)
    direct = 3 * math.log(3 / 4) + math.log(1 / 4) + math.log(1 / 6) + 5 * math.log(5 / 6)
    assert math.isclose(float(conditional_ll(example, lut)[0]), direct, abs_tol=1e-12)
    assert np.allclose(holm(np.array([.01, .04, .03])), [.03, .06, .06])
    return {"perfect_step_cut": 48, "perfect_step_G2": float(values.max()),
            "constant_profile_G2_below": 1e-9, "direct_log_likelihood_agrees": True,
            "holm_known_example_agrees": True}


def permutation_run(matrices: dict[str, np.ndarray], lookup: np.ndarray, block_size: int,
                    reps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    names = list(matrices)
    observed = np.array([scan(matrices[name], lookup).max() for name in names])
    null_max = np.empty((reps, len(names)))
    blocks = np.arange(96).reshape(-1, block_size)
    for b in range(reps):
        order = blocks[rng.permutation(len(blocks))].ravel()
        for j, name in enumerate(names):
            null_max[b, j] = scan(matrices[name], lookup, order).max()
        if (b + 1) % 500 == 0:
            print(f"block {block_size}: {b + 1}/{reps}", flush=True)
    exceed = (null_max >= observed[None, :] - 1e-9).sum(axis=0)
    p = (exceed + 1) / (reps + 1)
    adjusted = holm(p)
    return {
        "block_size_videos": block_size, "number_of_blocks": len(blocks),
        "permutations": reps, "seed": seed,
        "null": "Exchangeable order of intact, nonoverlapping blocks starting at video 1; within-block order unchanged",
        "p_formula": "(1 + null maxima >= observed maximum - 1e-9) / (B + 1)",
        "family": "nine marginal/conditional series; maximum over all 73 cuts within each; Holm across nine",
        "tests": {name: {"observed_max_G2": float(observed[j]),
                         "null_mean": float(null_max[:, j].mean()),
                         "null_sd": float(null_max[:, j].std(ddof=1)),
                         "null_quantile_95": float(np.quantile(null_max[:, j], .95)),
                         "null_quantile_99": float(np.quantile(null_max[:, j], .99)),
                         "null_exceedances": int(exceed[j]), "p_scan": float(p[j]),
                         "p_holm_nine": float(adjusted[j])}
                  for j, name in enumerate(names)}
    }


def descriptive_scan(counts: np.ndarray, lookup: np.ndarray) -> dict:
    profile = scan(counts, lookup)
    order = np.argsort(-profile, kind="stable")
    best_cut = int(CUTS[order[0]])
    before = counts[:best_cut].sum(axis=(0, 1))
    after = counts[best_cut:].sum(axis=(0, 1))
    return {
        "n": int(counts.sum()), "best_cut_after_video": best_cut,
        "best_right_first_video": best_cut + 1, "max_G2": float(profile.max()),
        "top_five_cuts": [{"after_video": int(CUTS[i]), "G2": float(profile[i])} for i in order[:5]],
        "profile": [{"after_video": int(c), "G2": float(v)} for c, v in zip(CUTS, profile)],
        "outcome_counts_before_best_cut": before.tolist(),
        "outcome_counts_after_best_cut": after.tolist(),
        "fixed_12_video_counts": [counts[v:v + 12].sum(axis=(0, 1)).tolist() for v in range(0, 96, 12)],
    }


def make_figure(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "arcus-kai-round8", "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), constrained_layout=True)
    for name in ["Mcol", "Mrow", "Mclr", "Vcol", "Vrow", "Vclr"]:
        vals = results["strict_scan_profiles"][name]["profile"]
        axes[0].plot([v["after_video"] for v in vals], [v["G2"] for v in vals], label=name)
    axes[0].set(xlabel="Boundary after video", ylabel="2 × log likelihood improvement",
                title="One-boundary scan: marginal distributions (563 strict events)")
    axes[0].legend(ncol=3, fontsize=9)
    axes[0].grid(alpha=.2)
    mrow = np.asarray(results["strict_scan_profiles"]["Mrow"]["fixed_12_video_counts"])
    totals = mrow.sum(axis=1)
    start = np.zeros(8)
    palette = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#B279A2"]
    for i, color in enumerate(palette):
        height = mrow[:, i] / totals
        axes[1].bar(np.arange(8), height, bottom=start, label=str(i + 1), color=color, width=.8)
        start += height
    axes[1].set(xticks=np.arange(8), xticklabels=[f"{v}–{v+11}" for v in range(1, 97, 12)],
                xlabel="Video group (fixed windows for display)", ylabel="Share of Morse row",
                title="Morse row frequencies: descriptive windows, not decoded chapters", ylim=(0, 1))
    axes[1].legend(title="Morse row", ncol=6, loc="upper center", bbox_to_anchor=(.5, -.18), fontsize=8, frameon=False)
    fig.suptitle("Arcus Grid: temporal distribution changes ≠ a verified cipher switch", fontsize=12)
    svg_path = HERE / "temporal_changes.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    # Matplotlib emits trailing spaces inside path data; normalize text for git.
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=4999)
    parser.add_argument("--sensitivity-permutations", type=int, default=1999)
    parser.add_argument("--output", type=Path, default=HERE / "temporal_results.json")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    if min(args.permutations, args.sensitivity_permutations) < 2:
        raise ValueError("At least two permutations required")
    raw = DATA.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Source dataset changed; review its provenance before rerunning")
    rows = json.loads(raw)["records"]
    assert [(r["video"], r["position"]) for r in rows] == [(v, p) for v in range(1, 97) for p in range(1, 7)]
    strict = [r for r in rows if r["strictly_supported_for_constraint_tests"]]
    assert len(rows) == 576 and len(strict) == 563
    assert all("?" not in r["morse"] + r["visual"] for r in strict)
    lookup = xlogx_lookup(len(rows))
    matrices = definitions(strict)
    output = {
        "question": "Do marginal or conditional symbol distributions vary with time under the specified exchangeability nulls?",
        "source": {"repository": "trokelatu-eng/Youtube", "commit": SOURCE_COMMIT,
                   "path": "research/recording_all_validation.json", "sha256": digest,
                   "git_blob_sha": "7057ea078ad304d7dabf4018ac5fbd8e25eee8dd"},
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "primary_selection": "Common strict563 mask for all nine series, preserving video/position indexes",
        "cuts_after_video": CUTS.tolist(), "numerical_checks": numerical_checks(),
        "strict_scan_profiles": {k: descriptive_scan(v, lookup) for k, v in matrices.items()},
        "permutation_tests": [],
        "limitations": ["Exploratory follow-up on previously examined data; Holm does not cover historical searches.",
                        "Exchangeability assumptions differ for 1,4,8-video blocks; larger blocks preserve local dependence but reduce power.",
                        "A maximum split does not prove a discontinuity; smooth drift can maximize the same statistic.",
                        "Conditional M|Vxy distribution changes can result from marginal M drift; no isolated interaction/causal/mechanism test.",
                        "Original recordings were not re-extracted in this round; validated derived observations are the input."]
    }
    for block, reps in ((1, args.permutations), (4, args.sensitivity_permutations), (8, args.sensitivity_permutations)):
        output["permutation_tests"].append(permutation_run(matrices, lookup, block, reps, SEED + block))
    # Descriptive mask sensitivity: no third-party replacement of uncertain readings.
    sensitivity = {}
    for label, selection in (("Mcol_all_identified576", rows),
                             ("Mrow_identified575", [r for r in rows if r["morse_character_statuses"][1] == "identified"]),
                             ("all_components_positions1_to5", [r for r in rows if r["position"] < 6])):
        if label == "Mcol_all_identified576":
            sensitivity[label] = descriptive_scan(make_counts(selection, "morse", 0, COLS, False), lookup)
        elif label == "Mrow_identified575":
            sensitivity[label] = descriptive_scan(make_counts(selection, "morse", 1, ROWS, False), lookup)
        else:
            sensitivity[label] = {k: descriptive_scan(v, lookup) for k, v in definitions(selection).items()}
    output["mask_sensitivity_descriptive_only"] = sensitivity
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if not args.no_figure:
        make_figure(output)
    print(json.dumps({"output": str(args.output), "strict_best_cuts": {k: v["best_cut_after_video"] for k, v in output["strict_scan_profiles"].items()},
                      "primary_p_holm": {k: v["p_holm_nine"] for k, v in output["permutation_tests"][0]["tests"].items()}}, indent=2))


if __name__ == "__main__":
    main()

# Forward prediction of the Morse column

## Analysis plan, fixed before the new script was run

This is an exploratory follow-up on the already inspected Arcus Grid dataset,
not a preregistered or independent confirmation. The target is the observed
Morse column, not a plaintext character.

1. Audit round 7's use of the all-data majority as a fallback for visual XY
   cells absent in videos 1–24 or 1–72. Count actual affected cells and events;
   distinguish a potentially unsafe code path from an exercised leak.
2. Train a fixed majority map on videos 1–24. For unseen cells use only that
   training set's global Morse-column majority. Report training accuracy
   separately from forward accuracy on 25–96 and fixed 12-video blocks.
   Preserve round 7's chronological first-occurrence tie rule in this audit.
3. Use seven forward test blocks, 13–24, 25–36, ..., 85–96. No observation in a
   test block may train that block's model. Compare all past videos with the
   preceding 24 videos. All model settings below are fixed, not selected by
   test performance.
4. Fit three nested categorical predictors: a marginal Laplace prior (one
   pseudocount for each of A–F); XY conditional probabilities with total prior
   mass 6 centred on the training marginal; full visual-token conditional
   probabilities with total prior mass 6 centred on the XY predictor. The last
   model adds observed visual colour. Deterministic maximum-probability ties
   use alphabetic A–F order. No future-derived fallback is allowed.
5. Report correct/n, mean negative log2 probability, mean Brier score, and
   block-level paired changes. Break down by visual full tokens seen/not seen
   in training. Exact full-pair recurrence may still help a real predictor;
   this test does not identify a colour mechanism independent of repetition.
6. Primary input uses all 576 records: all Morse columns are individually
   identified. Repeat the fixed protocol on the 563 fully strict records and
   the 480 records at positions 1–5. Subsets preserve original video/position
   labels. Do not equate any accuracy above baseline with decipherment.

No permutation p-values or claims about a uniquely determined cipher are part
of this module. The seven 12-video test blocks are not seven new independent
datasets, and overlapping training sets imply correlated predictions.

## Results

Machine-readable evidence is `predictive_results.json`; implementation is
`predictive_transfer.py`. Input is the unchanged validated source at repository
commit `75288bc6259723c51969d768b1e4c5715d11cdf7`, Git blob
`7057ea078ad304d7dabf4018ac5fbd8e25eee8dd`, SHA-256
`64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`.

### 1. The round-7 future fallback is actually exercised

Videos 1–24 contain **33 of the 36 visual XY cells**. `E4`, `F4`, and `F6`
are absent. The code in `research/round7/arcus_r7_anatomy.py` nevertheless
assigns them their Morse-column majority from all 96 videos. This uses future
target information for 23 of the 432 events in videos 25–96. This is a
quantified issue, not just a hypothetical unsafe code path.

Keeping everything else—including chronological first-occurrence ties—the
same, and replacing only that fallback with the training-set global majority
`A`, changes future accuracy as follows:

| Evaluation | Original round-7 map | Past-only fallback |
|---|---:|---:|
| Videos 1–24, fitted training score | 111/144 (77.08%) | 111/144 (77.08%) |
| Videos 25–96, future score | 196/432 (45.37%) | **188/432 (43.52%)** |
| The 23 affected future events | 11/23 | 3/23 |
| Videos 85–96 only | 16/72 | 16/72 |

The V1–72 map already covers all 36 cells, so its analogous fallback is not
exercised. It would be wrong to say that all round-7 mapping results leak.
The raw training/future accuracy gap does not by itself prove a changing
cipher: it includes ordinary fitting optimism and sparse training coverage.

With the early map frozen, the six future 12-video blocks have clean hits
**34, 29, 38, 40, 31, 16 out of 72**. The late deterioration remains visible,
but there is no smooth monotonic decay in these scores.

### 2. XY structure transfers forward after removing future leakage

The fixed chronological protocol uses the first 12 videos for initial
training and tests videos 13–96: 504 primary events in seven 12-video blocks.
The model is frozen within each block, then refitted on earlier blocks only.
Log loss is the mean negative log2 probability of the observed column;
smaller is better. These are descriptive predictive scores, not p-values.

| Training window | Predictor | Correct / 504 | Accuracy | Log loss, bits/event |
|---|---|---:|---:|---:|
| All earlier videos | Marginal column frequencies | 102 | 20.24% | 2.59216 |
| All earlier videos | Visual XY | **258** | **51.19%** | 2.11470 |
| All earlier videos | Visual XY + colour | 253 | 50.20% | **2.09021** |
| Previous 24 videos | Marginal column frequencies | 102 | 20.24% | 2.60354 |
| Previous 24 videos | Visual XY | 249 | 49.40% | 2.20632 |
| Previous 24 videos | Visual XY + colour | 256 | 50.79% | 2.17713 |

Thus the XY association is not merely an artefact of round 7's future
fallback: a model trained only on preceding videos predicts the observed
Morse column substantially better than a preceding-data frequency baseline.
This gives no plaintext, key, or full deterministic mapping.

Discarding observations older than 24 videos does not improve the primary
XY model's accuracy or probability score in this fixed comparison. That is
evidence against this particular naive adaptation strategy, not a proof of
stationarity: recent training also uses fewer samples.

### 3. Colour has a small and mixed forward benefit here

For all-past training, adding colour saves **0.02449 bits/event** overall,
while losing five maximum-probability hits. These are compatible results:
probability calibration and top-one classification measure different things.
The log-loss gain is not uniform across the series:

| Test videos | XY hits | XY+colour hits | Colour gain, bits/event |
|---|---:|---:|---:|
| 13–24 | 43/72 | 44/72 | +0.14866 |
| 25–36 | 34/72 | 34/72 | +0.01858 |
| 37–48 | 31/72 | 34/72 | −0.02487 |
| 49–60 | 43/72 | 42/72 | +0.04749 |
| 61–72 | 42/72 | 38/72 | −0.02221 |
| 73–84 | 38/72 | 37/72 | +0.00333 |
| 85–96 | 27/72 | 24/72 | +0.00049 |

On videos 25–96 alone, the all-past colour gain is just **0.00380 bits/event**
(XY 215/432, colour 209/432). From video 37 onward it is 0.00084 bits/event.
These fixed summaries describe where the gain occurs; they are not new
breakpoints selected by a significance search.

Of the 504 all-past test events, **337** have a full visual token already
seen in their training set and **167** have an unseen one. On unseen tokens,
the colour predictor is exactly equal to XY **by construction**, so this
model cannot demonstrate generalisation of a colour rule to novel visual
tokens. On seen tokens, the colour gain is 0.03663 bits/event, with 182 vs
187 hits. Repeated full pairs may contribute; this module does not separate
such recurrence from an independent generative colour mechanism.

### 4. Sensitivity to uncertain terminal observations

The same fixed models and folds were run without any parameter changes:

| Input mask | Forward test events | All-past XY hits | All-past colour hits | Colour gain, bits/event |
|---|---:|---:|---:|---:|
| Individually identified Morse columns | 504 | 258 | 253 | +0.02449 |
| Fully strict pairs only | 492 | 255 | 250 | +0.02295 |
| Positions 1–5 only | 420 | 217 | 213 | +0.01689 |

The main qualitative results survive these masks. The differing sample sizes
are intentional: exclusion applies to training and test data and never
renumbers videos or positions.

## Reproduction and meaningful checks

```bash
python3 research/kai_2026-12-01_round8/predictive_transfer.py
```

Only Python's standard library is needed. There are no random operations.
The script refuses a different source blob, asserts all 576 Morse columns
are individually identified, verifies the original 96×6 ordering and the
563/480 masks, and checks strict temporal separation in every fold. It also
changes every target from video 61 onward and verifies that all probabilities
through video 72 remain identical: the model for videos 61–72 was already
frozen at video 60. Unseen-cell fallback and probability normalisation are
checked explicitly. Source data and round-7 files are not modified.

The result JSON includes script and input hashes, settings, per-block scores,
per-video compact scores, fallback-cell event locations, and both sensitivity
analyses. In compact per-video arrays the order is marginal, XY, XY+colour.

## What this changes for further research

The defensible next target is a mechanism that explains the remaining
within-cell variation while making forward predictions. A model should beat
the simple all-past XY baseline on fixed future blocks and explain which
observed tokens or states drive its improvement. Raw in-sample colour mutual
information and training-set hit rates are not enough to establish that.

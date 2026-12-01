# Independent methods and code review

Reviewed on 2026-12-01 against source commit
`75288bc6259723c51969d768b1e4c5715d11cdf7` and validated input SHA-256
`64e07582d15a85b095e4e04a7041617cd098e117655c3c749291104d2773b98f`.

## Scope and conclusion

The three new analysis modules implement their stated exploratory protocols.
No blocking numerical or time-leakage issue was found in the reviewed new
code. The observed Morse-column relationship with visual XY has useful forward
predictive performance. Temporal frequency changes and small colour-dependent
probability gains do not establish a decipherment or a change in encryption
rules.

This review read the original round-7 scripts, the new scripts, their stored
results, and the input masks. Independent standard-library calculations
reproduced the historical fallback error, all nine temporal scan maxima, and
the primary forward-prediction totals. The review did not independently repeat
all random permutation draws or re-extract the original recordings. Agreement
between implementations on the same observations is a computation check, not
an independent data replication.

## Input and previous-round checks

- All 576 Morse columns are individually identified. One Morse row, video
  95 position 6, is timing-qualified, leaving 575 individually strict rows.
  The shared full-pair mask contains 563 records. All 13 exclusions occur at
  position 6; the 480 records at positions 1–5 have no such exclusions.
- Round 7's map fitted to videos 1–24 lacks visual XY cells `E4`, `F4`, and
  `F6`. Its fallback to a map computed from all 96 videos is exercised for
  23 later records. Those fallback predictions obtain 11 hits; the
  training-only global majority `A` obtains 3. Replacing only this fallback,
  preserving round 7's chronological first-occurrence tie rule, changes
  future performance from **196/432 to 188/432**. This is a real but limited
  inflation, not an explanation of every apparent temporal change. The map
  fitted through video 72 covers all 36 cells and exercises no such fallback.
- Round 7's visual-token-only deduplication produces one event for each
  `(Vxy,Vcolour)` token. Its refined groups are then singletons. Permuting
  colours within XY leaves their refined conditional entropy zero, so this
  test's constant null and p=1 are a mathematical degeneracy, not evidence
  against a colour effect. The new colour module does not use this test.
- Round 7's best Morse-row split at the start of video 37 is a marginal
  frequency split. It does not by itself locate a table, key, or mechanism
  change.

## Temporal scan

The code correctly uses a common 563-record mask, video-indexed count arrays,
and the multinomial conditional log-likelihood. Prefix index `cut-1` means
the boundary is **after** the numbered video. Every permutation repeats the
full 73-cut search; Holm adjustment covers the nine specified series within
each null. The 1-, 4-, and 8-video permutations preserve the chosen intact
blocks. The direct likelihood and synthetic step checks cover the core
arithmetic and cut semantics.

Independent Counter-based log-likelihood calculations reproduced all nine
observed maxima and their cuts to within `1e-8`. Selected results:

| Series | Best boundary after video | Maximum G² | Holm tail: 1 / 4 / 8-video units |
|---|---:|---:|---|
| Morse row | 36 | 60.723900898 | 0.0018 / 0.0045 / 0.0045 |
| Visual column | 36 | 23.538594454 | 0.014 / 0.0175 / 0.036 |
| Morse row conditional on visual XY | 39 | 293.194051869 | 0.0032 / 0.0045 / 0.028 |
| Morse column conditional on visual XY | 73 | 180.067384408 | 0.3648 / 0.562 / 1.0 |

The individually strict 575-row descriptive sensitivity also maximizes
after video 36. Restricting to positions 1–5 moves the Morse-row maximum
to after video 34. Thus the exact location is not established by these scans.
Nor does a preferred two-segment split distinguish an abrupt discontinuity
from a gradual trend. Conditional distribution changes can be driven by
marginal frequency changes. Conversely, a nonsignificant conditional
Morse-column scan does not prove that this conditional relationship is exactly
constant.

The visual-colour marginal has primary adjusted tail 0.126, versus 0.039 and
0.028 under the two block sensitivities. These should be reported together;
choosing only the latter would overstate robustness. The fixed blocks are
exchangeability assumptions, not discovered chapters.

## Colour controls

The conditional-MI count formula, within-stratum colour permutations,
shared shuffles for the two targets, inclusive Monte Carlo tails, and
six-test Holm adjustment agree with the documented protocol. The independent
Counter identity check in the script is appropriate. Joint-variation and
repeated-margin support counts expose the reduced effective support of
shorter bins.

On the event-weighted strict sample, coarse chronological conditioning does
not remove all colour association: with 24-video bins the adjusted tails
are 0.0024 for Morse column and 0.0012 for Morse row. With 12-video bins
they are 0.0384 and 0.0012. These reference distributions assume colour-label
exchangeability inside each XY/time stratum and do not preserve full video
or repeated-pair clusters.

The 506 first-occurrence full-pair sensitivity is appropriately labelled
descriptive. Its selection depends on both channels and changes frequency
weights and chronology. Weakening after that operation neither establishes
an independent colour mechanism nor proves that all colour information is
caused by repeats. Shorter-bin non-rejection is additionally limited by
smaller, often fixed-margin strata.

## Forward prediction

The model for each 12-video test block is trained solely on earlier videos.
The full-visual-token predictor backs off exactly to XY when that token has
not appeared in training. The input masks, training windows, deterministic
tie rules, positive normalized probabilities, and target-perturbation leakage
check are consistent with the stated protocol.

A separate Counter-based implementation reproduced the following primary
totals on 504 predictions from videos 13–96:

| Training window | Marginal hits | XY hits | XY + colour hits | Log loss: marginal / XY / XY + colour, bits |
|---|---:|---:|---:|---|
| All earlier videos | 102 | 258 | 253 | 2.592157688 / 2.114700241 / 2.090207216 |
| Previous 24 videos | 102 | 249 | 256 | 2.603538445 / 2.206316455 / 2.177127096 |

Colour slightly improves mean probability scores in these fixed models;
its effect on top-choice accuracy is mixed. The recent-only window is not
a clear improvement over all earlier data. These are predictions of an
observed Morse component, not plaintext. They can benefit from repeated
tokens and remain dependent observations from an already explored dataset.
The new results do not isolate an intended cipher mechanism.

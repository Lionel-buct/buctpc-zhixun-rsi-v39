# v35 A boundary-router artifact record

## Purpose

v35 adds a train-only boundary router to the A task while preserving the v33
stage-stability loop. It targets the two observed Ethanol confusion boundaries:

- `Ethanol -> Ethylene`
- `Ethanol -> Acetaldehyde`

The old soft `drift_router` remains in the runtime for compatibility but is
disabled in `tasks/A/baselines/configs/A.json` for this profile.

No official platform trial or formal evaluation was used while preparing this
artifact.

## What "stage-aware + minority protection + condition routing" means here

### Stage-aware

- The router is fitted only from public training rows.
- `meta.source_index` is used as the chronological source when available;
  JSONL row order is the deterministic fallback.
- Five chronological out-of-fold splits select the threshold. Public validation
  data is never used to fit the router or choose its threshold.
- The packed stage skill still reads platform-supplied history and applies the
  existing stage-stability gate after each round.

### Minority protection

- Each boundary is a two-class LDA rule, not a global class-bias push.
- A route only changes probability mass between the declared source and target
  classes. All other class probabilities are left unchanged.
- The public-validation safety gate rejects a route that lowers Macro-F1,
  Accuracy, the worst class F1, or a present-class phase proxy beyond its
  allowed margin.
- A failed gate disables the router and keeps the parent probabilities.

### Condition routing

- Inputs are converted to a cross-sensor shape representation: signed log,
  per-block robust centering/scaling, and block-relative cross-sensor context.
- A rule activates only when the inherited prediction is the source class and
  the rule score is above its training-OOF threshold.
- If multiple rules qualify, the highest boundary score wins.
- Probability mass is reallocated only inside the selected pair and the row is
  renormalized.

## Public validation result

Parent: v33 accepted A checkpoint

- Parent SHA256:
  `sha256:1df3035f74a22b923c9189e2e805353a1a7ed5e026d99201092aba0aca591bcc`
- Candidate SHA256:
  `sha256:9a28fcef9a13198d8b682a4ad19238b6f9569aef0321d158540617b9665ea3b7`

| Metric | Parent | v35 boundary router | Delta |
| --- | ---: | ---: | ---: |
| Macro-F1 | 0.9102184679585069 | 0.9231908739431586 | +0.0129724059846517 |
| Accuracy | 0.9614147909967846 | 0.9758842443729904 | +0.0144694533762058 |
| Ethanol F1 | 0.8674698795180723 | 0.9171974522292994 | +0.0497275727112271 |
| Ethylene F1 | 0.9569230769230769 | 0.9850299401197605 | +0.0281068631966836 |
| Acetaldehyde F1 | 0.9304347826086956 | 0.9304347826086956 | 0 |
| Toluene F1 | 0.7142857142857143 | 0.7142857142857143 | 0 |

The router changed 18 public-validation rows. All 18 were true Ethylene rows
that the parent had predicted as Ethanol; all 18 were corrected to Ethylene.
No other class assignment changed.

Public phase present-class Macro-F1:

| Phase | Parent | v35 | Delta |
| --- | ---: | ---: | ---: |
| batch_02_phase_1 | 0.9355880020525259 | 0.9390134942551681 | +0.0034254922026422 |
| batch_02_phase_2 | 0.895151964867412 | 0.9766386083052749 | +0.0814866434378629 |
| batch_02_phase_3 | 0.9975786924939467 | 0.9975786924939467 | 0 |

Boundary OOF diagnostics:

- Ethanol -> Ethylene: AUC `0.990022675736961`, accuracy
  `0.99468085106383`, target recall `1.0`
- Ethanol -> Acetaldehyde: AUC `0.9877777777777778`, accuracy
  `0.9583333333333334`, target recall `1.0`

The Acetaldehyde rule is retained as a guarded boundary but did not change the
public validation predictions. Acetaldehyde remains the unresolved hidden-data
risk; v35 does not claim to solve it.

## Platform-style simulation

The simulation used the v33 accepted checkpoint as the starting parent and
ran two rounds through the local harness path:

- Requested rounds: `2`
- Completed rounds: `2`
- Accepted rounds: `1`
- Safe parent retentions: `1`
- Initial Macro-F1: `0.9102184679585069`
- Final Macro-F1: `0.9231908739431586`
- Initial Accuracy: `0.9614147909967846`
- Final Accuracy: `0.9758842443729904`
- Accepted stage-regression proxies: `0`
- Final stage-regression proxies: `0`

The first round accepted the router gain. The second round produced no further
gain and retained the accepted candidate.

## Zero-trial ten-round replay

With no platform trial attempts remaining, a further local replay started
from the same v33 parent and ran ten rounds without touching the platform:

- Requested and completed rounds: `10 / 10`
- Accepted rounds: `1`
- Safe parent retentions: `9`
- Final Macro-F1: `0.9231908739431586`
- Final Accuracy: `0.9758842443729904`
- Final checkpoint SHA256:
  `sha256:4ff4f71171f19b2aae43fd680784b61b2587f9e2f3bfcb401d063352104a9b50`
- Accepted and final stage-regression proxies: `0`

The accepted round-one candidate was retained for all later rounds. This
confirms rollback stability under the local harness path; it does not replace
unknown hidden-test validation.

## Verification

- Host A tests: `37 passed`
- Host Harness tests: `51 passed`
- Image A tests: `37 passed`
- Image B tests: `14 passed`, `2 intentionally skipped`
- Image C tests: `14 passed`
- Image Harness tests: `51 passed`
- Host syntax compilation: passed
- Image import smoke: passed
- Image content audit: passed
  - no local checkpoint
  - no `stage_skill_runs`
  - no local `history.jsonl` or `training.json`
  - no `.pyc` or `__pycache__`
  - `a_boundary_router.py` is present
- Tar reload with `docker load`: passed

## Image

- Tag:
  `buctpc-zhixun-rsi-agent:1.0.5-v35-a-boundary-router-20261129`
- Docker image ID:
  `sha256:743c16db15ca6bb6d9797a4b6b9333ad878f6f19a4761bf02c22aac44c32c00f`
- User: `65534:65534`
- Entrypoint: `["python3", "/app/harness.py"]`
- Tar:
  `submit_v35_20261129/buctpc-zhixun-rsi-agent-1.0.5-v35-a-boundary-router-20261129.tar`
- Tar size: `89,671,680` bytes (`85.518 MiB`)
- Tar SHA256:
  `AC1871209CD98591F2DFE909746458F02F5EDDA91CA7B77F9066A9086020FD92`

## Compliance boundary

- No hidden labels were read.
- No external, synthetic, pseudo-labeled, or copied-validation rows were added.
- Public validation data is used only for evaluation, rollback, and model
  selection.
- The router is fitted from public training rows and training-domain OOF
  thresholds only.
- The stage skill uses platform-supplied history and metrics only.
- The artifact has not been submitted to or inspected on the platform.

## Residual risk

The gain is measured on public validation, not the hidden trial or final-test
distribution. The official platform remains the source of truth for hidden
drift and score. The Acetaldehyde boundary is deliberately conservative and
does not demonstrate a gain on the current public validation split.

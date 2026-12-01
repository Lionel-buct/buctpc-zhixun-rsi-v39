# v38 C selective RUL calibration

Date: 2026-11-30 (Asia/Shanghai)

## Decision

v38 keeps the v35 A runtime and v37 B stage guard unchanged. The only new
model-side change is a bounded, input-independent C output calibration for low
predicted RUL bands.

The candidate is ready for a local artifact submission review. No platform
trial or formal evaluation was consumed while preparing it.

## Why this change

The official C parent checkpoint scores `52.8685725661` public RMSE. One real
continuation epoch improves this to `51.8132369509`. Residual diagnostics showed
that low-RUL predictions have a repeatable band-dependent bias, but the first
global calibration was not stable: FD003 lost about `0.02%` when the other
three FD subsets fitted the table.

v38 therefore uses selective calibration:

- fit from public training engine-grouped OOF residuals only;
- require every leave-one-FD-subset-out gain to be positive;
- select at most three predicted-RUL bands;
- bound every correction to `[-14, 14]` cycles;
- reserve the public validation split for one final gate.

## Calibration table

| Predicted RUL band | Correction |
| --- | ---: |
| `[0, 30)` | `+4.9611` |
| `[30, 60)` | `-10.3525` |
| `[60, 90)` | `-13.0320` |
| `[90, 110)` | `0` |
| `[110, 125)` | `0` |
| `[125, 140)` | `0` |
| `[140, 160)` | `0` |
| `[160, 185)` | `0` |
| `[185, 220)` | `0` |
| `[220, 280)` | `0` |
| `>= 280` | `0` |

The table does not use FD identity, labels at inference, sensor reinterpretation,
or external data.

## Public results

| Candidate | RMSE | MAE | Worst FD gain |
| --- | ---: | ---: | ---: |
| Official parent | `52.8685725661` | - | baseline |
| One continuation epoch | `51.8132369509` | `37.9232906416` | `+0.6205%` |
| v38 round 1 | `51.532841` | - | `+1.1118%` |
| v38 best 10-round, epoch 8 | `51.507718` | - | `+1.4469%` |

Round-1 gains versus the official parent by public FD subset:

- FD001: `+5.2956%`
- FD002: `+1.4890%`
- FD003: `+6.9318%`
- FD004: `+1.1118%`

Leave-one-FD calibration gains:

- FD001: `+0.6393%`
- FD002: `+0.7781%`
- FD003: `+0.3440%`
- FD004: `+0.3352%`

The fixed table improved the raw model in every one of the ten real continuation
rounds. The best calibrated result was epoch 8; runtime rollback remains enabled.

## Search audit

- Base candidates: `210`
- Selective-bin candidates: `25,690`
- Candidates passing every leave-one-FD robustness check: `50`
- Selected mask: predicted RUL `< 90` cycles
- Public validation used for selection: no
- Hidden labels used: no
- Platform trial consumed: no

Audit files:

- `C_OUTPUT_CALIBRATION_ROBUST_SEARCH_20261130.json`
- `C_OUTPUT_CALIBRATION_SELECTIVE_20261130.json`
- `C_OUTPUT_CALIBRATION_SELECTIVE_10ROUND_20261130.json`

## Verification

Inside the v38 image:

- C baseline tests: `14/14` passed
- Harness tests: `56/56` passed
- Correction parse and application smoke test passed
- No `.npz`, `history.jsonl`, `training.json`, or `.pyc` files were present
- Correction SHA256:
  `sha256:6db7f55ddcf59199cd2a0cc51ea46c25b981e000265d1e684810bf76283ae623`

## Image and tar

- Image tag:
  `buctpc-zhixun-rsi-agent:1.0.5-v38-c-selective-calibration-20261130`
- Image ID:
  `sha256:6cb02190c4c90aa50eb4cf9f748950615c7aa8bbf15f513e3118b0e36730724f`
- Image size: `426,231,486` bytes
- User: `65534:65534`
- Entrypoint: `["python3", "/app/harness.py"]`
- Tar:
  `submit_v38_20261130/buctpc-zhixun-rsi-agent-1.0.5-v38-c-selective-calibration-20261130.tar`
- Tar size: `89,828,864` bytes (`85.67 MiB`)
- Tar SHA256:
  `851979C1DF5AA32A21C475D4CE5891184DABF1F44C8239CA5D834A6B7E43EB5A`
- `docker load` round-trip passed

## Compliance boundary

- Uses only the supplied public train and validation data
- Adds no external, synthetic, copied, or pseudo-labelled rows
- Does not read hidden labels
- Public validation is used for evaluation, candidate comparison, and rollback
- Every training round is a real continuation epoch from the platform parent
- No local checkpoint is baked into the image
- No platform trial or formal evaluation was consumed during preparation

These are local public-validation proxy results. Hidden-test performance and the
organizer's final scoring remain authoritative.

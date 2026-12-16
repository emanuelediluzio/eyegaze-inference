# RULE-T2 amendment 2: phone test session E01 without the down phase (2026-12-16)

`RULE-T2.md` and `RULE-T2-A1.md` are unchanged. This amendment is written and committed before any model has seen
`L04` or `E01`: only the model-free quality check and head-distance labelling (`sessions_t2.py qc` and `label`) have
run on them. It is written after seeing those checks, and because of them; that is stated here and not hidden.

## Why

The phone test session `E01_phone_20261216-1213` failed `qc` on a single phase: `down` had the face visible in only
62% of sampled frames (274/406 frames measured in `labels.jsonl`), because tilting a phone while looking down drops
part of the face out of the frame. Every other phase of the session had 100% face visibility and full 15 fps, with
head distances from 20.1 cm (`near`) to 62.3 cm (`back`), a `far - near` span of 28.8 cm (requirement ≥ 5 cm), and a
`turn` yaw shift of 24.8° (requirement ≥ 8°).

## Changes

1. **Per-session dropped phases (`drop_phases`).** A **test** session (`phone`, `tablet`, or colleague session —
   never used for training or checkpoint selection) whose only `qc` failure is a non-anchor phase (`down`, `left`,
   `back`, `closer`, `still`, `still_end`, never `calib`, `far`, `near`, `turn`) may be admitted with that phase
   declared in `drop_phases` (`qc --drop-phases down`), recorded in `qc.json` and `sessions-t2.json`.
2. **Evaluation skips `drop_phases`.** `eval_sessions_t2.py` omits any phase listed in `drop_phases` when evaluating
   that session; the remaining 9 phases of `E01` and its distance sensitivity `D` enter the test split normally, and
   the `down` column averages over the remaining test people.

## Unchanged

Everything else in `RULE-T2.md` and `RULE-T2-A1.md`: `L04` and `E01` are test-only, never used in training or
selection; `sessions-t2.json` is frozen and committed before `xgaze_224.tar.gz` is opened; T2 training waits for
Emanuele's go-ahead to close the session collection.

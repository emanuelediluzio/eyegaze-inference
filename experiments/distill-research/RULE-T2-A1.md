# RULE-T2 amendment 1: sessions as recorded (2026-12-16)

`RULE-T2.md` is unchanged. This amendment is committed before any model has seen a new session: up to now only the
model-free quality check of `sessions_t2.py qc` has run on them. It is written after seeing the head movements
measured by that check, and because of them; that is stated here and not hidden.

## Why

The first three sessions (P01 A, P02 A, P07 A, 15 Dec) failed only the far/near check: everyone moved less than they
felt they did, and P02 sat at 32 cm in calibration, with no room to come 8 cm closer. They were recorded with the web
recorder, not `record_session.py`. They will not be recorded again: Emanuele decided to keep them, with the movements
measured and written down.

## Changes

1. **Far/near check.** Instead of "far at least 8 cm farther than calib, near at least 8 cm nearer", a session needs
   **far − near ≥ 5 cm** (median measured distances). Criterion 5 compares T2 with the current teacher on the same
   frames, so a smaller movement makes D noisier, not biased toward either model. Spans of the first three sessions:
   P01 12.2 cm, P02 6.0 cm, P07 24.7 cm.
2. **Measured distances are recorded.** `sessions_t2.py label` measures head distance and yaw on every frame
   (`labels.jsonl`, `distances.json` in each session); `sessions-t2.json` carries each session's median distance per
   phase and its far − near span. The distance assumes an average face (10–15% off between people); the shifts
   within a session are what matter.
3. **Web recorder admitted.** Sessions of `gaze-recorder-web` (same phases, targets and 3 s timing as
   `record_session.py`; frames kept at up to 15 per second, browser capture, target positions in CSS px) count like
   the others. Each entry of `sessions-t2.json` names its recorder.
4. **Missing configurations allowed.** A core person (P01, P02) may lack B, C or B′; the freeze lists what is missing
   and splits what exists as in `RULE-T2.md` (A, B: selection; C, B′: test). Phone and tablet sessions and other
   sessions of a core person go to test, like colleagues' sessions. The selection then rests on fewer sessions
   (at least P01 A, P02 A and the sessions 2 and 3 of 2026-11-07), and the test on colleagues' sessions and phone
   sessions: criteria 4 and 5 rest on fewer people still (see the limits of `RULE-T2.md`).

## Unchanged

Everything else of `RULE-T2.md`: the face (90%), frame rate (10 fps), turn (8°) and C (1.25× A) checks, the split
rules above, the five criteria, the selection, ETH-XGaze and the order of steps (freeze and commit `sessions-t2.json`,
then ETH-XGaze). The sessions are never used for training.

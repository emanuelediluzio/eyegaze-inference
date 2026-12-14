# Rule T2: a teacher fine-tuned with ETH-XGaze, and when it beats the current teacher

Written 2026-12-14. It is committed before any ETH-XGaze file is opened and before the new sessions are recorded. After the commit this file does not change. A change is a new rule, committed before the work it governs.

T2 follows T1, which failed `RULE-T1.md`. T1 lost on the recorded sessions:

- its angles were narrower;
- its output moved more when only the distance to the camera changed;
- the off-axis camera of session 3 made both effects larger.

The analysis is in `README.md`, "T1 on the recorded sessions". T2 keeps T1's recipe and adds two things:

- ETH-XGaze, which has many more people, head poses and lights;
- a jitter of the face box scale, against the distance sensitivity.

This rule also adds more recorded sessions and a criterion on that sensitivity.

## Models

- **Current teacher:** `best_run3_3.24deg.pt` (sha256 `b68131063b6475f8…`), as in `RULE-T1.md`. It is the reference for every criterion.
- **T2:** the same architecture, fine-tuned from the current teacher, not from T1.
- **T1** (epoch 27) is reported next to them and is not part of any criterion.

## Recorded sessions

### Protocol

**Recorder.** `../sessions/record_session.py`, run with `uv run`; opencv-python is pinned at 4.14.0.94 in the file. Instructions are in `../sessions/README.md`.

- Every session stores the recorder version and the platform in `session.json`.
- Later fixes (for example for Windows) are allowed only if they do not change the phases, the targets or their timing.

**Session layout.**

- 16 calibration targets (4×4);
- then 9 check targets (3×3) per phase, 3 s each.

| Phase | What the person does |
|---|---|
| still | stays in the calibration position |
| back, left, closer, down | as in the 2026-11-07 sessions |
| far | about 15 cm farther than at calibration, estimated by eye |
| near | about 15 cm nearer than at calibration, estimated by eye |
| turn | head turned right until the nose points at a mark on the right screen edge; only the eyes move |
| still_end | back to the calibration position, to measure drift |

**No tape measure.** People estimate the movements by eye. The real distance and head turn of every phase are measured afterwards from the frames: the tracking FaceLandmarker's head matrix, as in `session_t1.py` (distance from its translation, yaw from its rotation).

**People and configurations.** Two people, P1 and P2, with 4 sessions each, 8 in all:

| Code | Configuration |
|---|---|
| A | laptop, the laptop's camera (on the screen axis), at the usual distance |
| B | external monitor, camera off the screen axis |
| C | far from the screen, about an outstretched arm (65–70 cm) |
| B′ | configuration B again, on another day (at least one day later) |

### Split

The split is fixed now, before anything is recorded.

| Use | Sessions |
|---|---|
| **Selection** (choose the epoch) | A and B of each person; sessions 2 and 3 of 2026-11-07 |
| **Test** (final test only) | C and B′ of each person; the sessions of other people (below) |

- The test holds one configuration never used for selection (C) and a repeat of the hardest one on another day (B′).
- Sessions 2 and 3 were already examined for T1, so they serve selection only.

**Other people (colleagues).** They record one or more sessions with the same recorder, on their own computer. They are pseudonymous codes, with no names.

- Their sessions are test sessions.
- Each person weighs the same as P1 and P2: a person's value is the mean of their sessions.

### Quality check and freeze

Before any model sees them, every new session must pass this check. It is computed from the frames and the log only, with no model:

- in every phase, the face is found by the tracking FaceLandmarker in at least 90% of the settled frames (t ≥ 0.7 s);
- in every phase there are at least 10 frames per second;
- the measured median distance is at least 8 cm larger in "far" than in "calib", and at least 8 cm smaller in "near";
- the measured median head yaw in "turn" differs from "calib" by at least 8°;
- for configuration C, the measured median distance in "calib" is at least 1.25 times that of the same person's configuration A. The check is relative because the distance from the head pose assumes an average face and can be off by 10–15% between people. A colleague's session labelled C without an A of the same person is kept as "other".

A session that fails is recorded again in the same configuration. The failure is noted.

**Storage.** The session zips contain face images.

- They stay only on the Mac mini HARD DISK, in `/Volumes/HARD DISK/gaze_sessions_t2/`.
- The recorder's local copies are deleted once the zip is there.
- No session, frame or zip ever goes into git; `../sessions/.gitignore` excludes them.

After that, the list of sessions (code, person, configuration, split, sha256 of `log.jsonl` and of `session.json`) is committed as `sessions-t2.json`. Only after this commit:

- ETH-XGaze is opened;
- training starts.

A session recorded later is not part of T2.

## Data

| Group | People | Use in T2 |
|---|---|---|
| GazeGene | the teacher's 50 subjects and split | training and validation, as in T1 |
| MPIIFaceGaze | p00–p09 | training, as in T1 |
| RT-GENE | s000, s002 (with s014), s007, s008, s010 | training, as in T1 |
| RT-GENE | s001, s013 | selection, as in T1 |
| ETH-XGaze | training people minus the 15 below | training |
| ETH-XGaze | 5 people | selection |
| ETH-XGaze | 10 people | test |
| **Test** | MPII p10–p14, the 8 RT-GENE test people, the 10 ETH-XGaze test people | final test only |

**ETH-XGaze people.**

- Only the people of the 224 release that come with gaze labels (the training part) are used. The official test people, whose labels are not released, are not used.
- The people with labels are sorted by sha256 of `eyegaze-t2:` plus the ID: the first 10 are the test people, the next 5 are the selection people, and the rest are training people.

**ETH-XGaze frames.** Every frame of every camera is a candidate, drawn once with seed 42:

- training: at most 1,200 per person;
- selection and test: at most 600 per person.

**Reading the archive.** `/Volumes/ETH-XGaze-data/xgaze_224.tar.gz` is never extracted whole.

- It is read in one sequential pass.
- Each person's file is written to a temporary folder, its drawn frames are cut, and the file is deleted.
- Before the pass, the free space is checked on the volume used. If it is under the largest person file × 3 + 20 GB, nothing starts.

**Faces.** Faces are cut as Iride cuts them: the tracking landmarks run on each 224 patch, and Iride's box is cut from them. The images dropped are counted, as in R1.

## Labels

ETH-XGaze `face_gaze` (pitch, yaw) in the normalized camera is turned into a unit vector (−cos p · sin y, −sin p, −cos p · cos y). From the vector, (yaw, pitch) are computed as in `RULE-T1.md`.

**The check of `RULE-T1.md` applies, on 5 ETH-XGaze training people, before any training:**

- the same sign on both axes;
- a calibration slope per axis between 0.5 and 2;
- an uncalibrated median error under 20°.

Its numbers go in `README.md` before training.

## Training

The recipe is T1's (`RULE-T1.md`, `train_t1.py`): learning rate 5e-6, all layers, at most 30 epochs, patience 8 counted from the first eligible epoch. Two changes:

- **Balance of the real half.** Each batch is half GazeGene and half real faces. The real half gives a third of its weight to each of MPIIFaceGaze, RT-GENE and ETH-XGaze. Within a dataset, every person weighs the same.
- **Box scale jitter.** For every training image, the face box is scaled by a random factor between 0.80 and 1.25 (uniform in log scale) and shifted by up to ±5% of its size, before the resize to 224. The label stays the same. Validation, selection and test use the plain box.

**Sessions during training.**

- The selection sessions are evaluated at every epoch on every 3rd settled frame.
- Their face crops are cut once before training.
- The test sessions are not evaluated until the final test.

### Checkpoint selection

An epoch is **eligible** only if all three hold:

1. its GazeGene validation error is at most 0.3° above the current teacher's error measured on the same split and code at the start of the run (2.23° in T1, so 2.53°);
2. on the selection sessions, no column (cv and the phases present) has a ratio above 1.10 against the current teacher, aggregated over the selection sessions as below;
3. on the new selection sessions (A and B), the ratio of the distance shift D (below) against the current teacher is at most 1.

Among eligible epochs, the one kept has the lowest mean calibrated error over the selection people: s001, s013 and the 5 ETH-XGaze selection people, each person weighing the same. A tie goes to the earlier epoch.

If no epoch is eligible, T2 fails and is not tested.

## Session measures

The screen calibration is the one of `compare_models.py`: N2uCore ScreenCalibration, 16 targets. Errors are measured on the 9 check targets of each phase.

**Error in px**, on the session's screen, as in T1. Screens differ in size, so sessions are never pooled in px: each comparison is a ratio between two models on the same session, where the unit cancels.

**Distance shift D.**

1. For each of the 9 check targets, take the median predicted screen point in "far" and the median predicted screen point in "near".
2. D is the mean over the 9 targets of the distance between those two points, in px.

A model that ignores the distance has D near 0. T1's defect would show as a large D.

**Aggregation.** For each session and column, the ratio model / current teacher. A person's ratio is the geometric mean over their sessions; a column's ratio is the geometric mean over people. "10% worse" means a ratio above 1.10.

## Criterion: T2 is better than the current teacher only if all five hold

1. **Main:** over the test people of MPIIFaceGaze, RT-GENE and ETH-XGaze together, each person weighing the same, the 95% bootstrap interval of the mean per-person difference T2 − current teacher in calibrated angular error is entirely below 0. The bootstrap, draws and seeds are those of `RULE-R1.md`.
2. **No dataset worse:** on each of the three test sets alone, the mean difference T2 − current teacher is at most +0.1°.
3. **Synthetic data:** T2's GazeGene validation error is within 0.3° of the current teacher's error measured as in selection.
4. **No regression on the recorded sessions:** on the test sessions, no column has a ratio T2 / current teacher above 1.10. The columns are cv, still, back, left, closer, down, far, near, turn and still_end.
5. **Distance sensitivity:** on the test sessions, the ratio of T2's distance shift D to the current teacher's is at most 1. Unlike criterion 4, there is no 10% margin.

## Also reported, not part of the criterion

- T1 on everything above, including D;
- every session and person separately, in px and as ratios;
- the measured distance and head yaw of every phase, and D per cm of measured far–near movement;
- **day-to-day variability:** the current teacher's and T2's change from B to B′ per column. It shows whether the 10% margin of criterion 4 is above or below the noise of a repeat;
- sessions 2 and 3 with the final T2;
- the uncalibrated error on the three test sets;
- the error per head-pose band on the ETH-XGaze and RT-GENE test people;
- the faces dropped per dataset and per session.

## Limits

- **The session veto rests on few people.** At least 2 people (more if colleagues record) and 4 core test sessions. A single person's posture or setup can decide criteria 4 and 5. These criteria are a safeguard for the use that matters, not a measure that generalizes over people.
- **Movements by eye.** The movements are estimated by eye, so far/near and turn differ in size between sessions. They are measured afterwards from the head pose, whose distance is approximate (it assumes an average face) but consistent within a session; the quality check discards sessions where the movement did not happen. Since D is compared between models on the same session, the size of the movement mostly cancels.
- **The 10% margin is not calibrated against noise.** The day-to-day repeat (B′) measures that noise only at the final test, too late to set the margin. The margin stays 10%, as in T1.
- **Different input from Iride's.** ETH-XGaze patches are normalized: the face is shown as if at a fixed distance. The webcam crop in Iride is not normalized. The scale jitter is there for this reason.
- **Two changes at once.** T2 adds ETH-XGaze and the scale jitter together. If T2 passes, the rule does not say which of the two helped.

## Order

1. Record the sessions, run the quality check, commit `sessions-t2.json`.
2. Read ETH-XGaze, check the labels, put the numbers in `README.md`.
3. Train and select on the Mac mini, one job at a time.
4. Run the final test.

Nothing runs before step 1 is committed.

## After T2

If T2 is better, a student (R2) is distilled from it and compared with v3. Its own short rule is committed before it is trained.

**Licenses:** ETH-XGaze, like MPIIFaceGaze and RT-GENE, is for non-commercial research only. The recorded sessions of people other than Emanuele are kept on the Mac mini like the other data, and only with their consent. Use in N2uCore is decided apart from this rule.

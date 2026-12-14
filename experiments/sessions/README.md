# Recording gaze sessions

`record_session.py` records one gaze calibration session: fullscreen targets plus webcam frames with timestamps. It is one file and needs only Python 3.8+, `opencv-python` and `numpy`. It runs on macOS, Windows and Linux. The protocol and the use of the sessions are in `../distill-research/RULE-T2.md`.

## Install and check (2 minutes)

```
python -m pip install opencv-python numpy
python record_session.py --check
```

`--check` opens the camera and the fullscreen window for 5 seconds and records nothing. It prints the camera's frame rate and the screen size, and, with OpenCV 4, whether the face is found. It should end with `OK`.

| If | Do this |
|---|---|
| The wrong camera opens | Use `--camera 1` (or 2) |
| The screen size is wrong (for example on Windows with display scaling) | Pass it, for example `--screen 1920x1080` |
| macOS refuses the camera | Allow the terminal under System Settings > Privacy & Security > Camera |

## What is needed

- A chair without wheels, if possible.
- Even light on the face, with no window behind the person.
- Glasses: either kept on or taken off for the whole session.
- About 12 minutes: 1 for the questions, about 10 for the recording.

No tape measure is needed. The movements are estimated by eye. The real distance and head turn of each phase are measured afterwards from the frames.

## Movements

| Phase | What to do |
|---|---|
| far | move about 15 cm (a hand span) farther from the screen than at calibration |
| near | move about 15 cm nearer than at calibration |
| back, left, closer, down | as the screen says; these are approximate too |
| turn | return to the calibration position and turn the head right until the nose points at the red mark on the right edge; then follow the targets with the eyes only |

## Configurations (RULE-T2)

| Code | Setup |
|---|---|
| 1 `laptop` | the laptop's own screen and camera, at the usual distance |
| 2 `external` | an external monitor, with the camera off its axis (for example the laptop's camera beside the monitor) |
| 3 `far65` | far from the screen, about an outstretched arm (65–70 cm) |
| 4 `other` | anything else, described in the note |

## Running

```
python record_session.py
```

1. Answer the questions: consent, a person code such as P03 (no names), the configuration, where the camera is, and notes.
2. Each phase starts with a camera preview and an instruction. Press **Space** when in position. **Esc** aborts, at the pauses only.
3. During the targets, keep the head still and look at the centre of each target.

At the end the script prints the frames per phase and the path of a `.zip`. That zip is what is sent back.

If it prints a warning about fewer than 10 frames per second, record the session again.

## Output

Each session is written to `gaze_sessions/<person>_<config>_<date-time>/`. It holds:

- `frames/NNNNNN.jpg`: 640×480 frames;
- `log.jsonl`: one line per frame, with time, phase, target and target position in px;
- `session.json`: the answers, the screen size, the camera, platform and OpenCV version, and the face width per phase.

The files contain images of the face. They go only to the Mac mini, like the other data.

## Tested

- `--test`: a video file as the camera, no window, short targets.
  - macOS, OpenCV 5.1.0, Python 3.15.
  - Linux (Ubuntu, x86_64), OpenCV 5.1.0 and 4.14.0, Python 3.14.
- Not yet run: the fullscreen window and a real camera, which need a real session. Windows has not been run at all; its camera uses the DirectShow backend.

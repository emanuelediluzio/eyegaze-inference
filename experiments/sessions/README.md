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

- A tape measure or a 1 m ruler.
- A chair without wheels, if possible.
- Even light on the face, with no window behind the person.
- Glasses: either kept on or taken off for the whole session.
- For the "turn" phase, a sticky note, only if the script asks for one. It does so when the mark would fall off the screen.
- About 12 minutes: 2 for the questions, about 10 for the recording.
- Ideally a second person, who reads the tape while the recorded person keeps still.

## Distances

The distance is measured **from the outer corner of the eye to the screen glass**, horizontally.

- **Calibration.** Before starting, sit as you will stay and measure. The script asks for this number. Also measure the width of the lit part of the screen, without the frame.
- **far and near.** The script asks for the calibration distance + 15 cm and − 15 cm.
  - Lean back or forward until the tape reads that value.
  - With OpenCV 4 the screen also shows a distance estimated from the size of the face. It is only a guide; the tape decides.
- **back, left, closer, down.** These are approximate, as in the earlier sessions.
- **turn.** Return to the calibration distance and turn the head right until the nose points at the red mark: about 15°. Then follow the targets with the eyes only.

## Configurations (RULE-T2)

| Code | Setup |
|---|---|
| 1 `laptop` | the laptop's own screen and camera, at the usual distance |
| 2 `external` | an external monitor, with the camera off its axis (for example the laptop's camera beside the monitor) |
| 3 `far65` | 65–70 cm from the screen |
| 4 `other` | anything else, described in the note |

## Running

```
python record_session.py
```

1. Answer the questions: consent, a person code such as P03 (no names), the configuration, the distance, the screen width, where the camera is, and notes.
2. Each phase starts with a camera preview and an instruction. Press **Space** when in position. **Esc** aborts, at the pauses only.
3. During the targets, keep the head still and look at the centre of each target.

At the end the script prints the frames per phase and the path of a `.zip`. That zip is what is sent back.

If it prints a warning about fewer than 10 frames per second, record the session again.

## Output

Each session is written to `gaze_sessions/<person>_<config>_<date-time>/`. It holds:

- `frames/NNNNNN.jpg`: 640×480 frames;
- `log.jsonl`: one line per frame, with time, phase, target and target position in px;
- `session.json`: the answers, the screen size and px per cm, the camera, platform and OpenCV version, and the face width per phase.

The files contain images of the face. They go only to the Mac mini, like the other data.

## Tested

- `--test`: a video file as the camera, no window, short targets.
  - macOS, OpenCV 5.1.0, Python 3.15.
  - Linux (Ubuntu, x86_64), OpenCV 5.1.0 and 4.14.0, Python 3.14.
- Not yet run: the fullscreen window and a real camera, which need a real session. Windows has not been run at all; its camera uses the DirectShow backend.

# Recording gaze sessions

`record_session.py` records one gaze calibration session: fullscreen targets plus webcam frames with timestamps. It is one file and runs on macOS, Windows and Linux. Its dependencies (opencv-python 4.14, numpy) are declared at the top of the file (PEP 723), so `uv` installs Python and them on its own: nothing else is needed. The protocol and the use of the sessions are in `../distill-research/RULE-T2.md`.

## Install and check (5 minutes)

### On a Mac, from zero

1. Copy `record_session.py` to a folder, for example `Downloads`.
2. Open **Terminal** (Spotlight: Cmd+Space, type "Terminal").
3. Install uv. This takes one line, needs no administrator password and is done only once:

   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

4. Close Terminal and open it again, so that the `uv` command is found.
5. Go to the folder and run the check:

   ```
   cd ~/Downloads
   uv run record_session.py --check
   ```

   The first time, uv downloads Python and OpenCV, which takes about a minute.
6. **Camera permission, first run only.** macOS asks whether Terminal may use the camera. Click **Allow**.
   - The script stops with "Camera 0 non disponibile" on this first run.
   - Run the same command again.
   - If the question does not appear, or was refused: System Settings > Privacy & Security > Camera, turn on Terminal, quit Terminal (Cmd+Q), and start again from step 5.
7. If the Mac has an external monitor, the window opens on the main display. That is the screen to look at.

### On Windows

1. Copy `record_session.py` to a folder, for example `Downloads`.
2. Install uv, once. In PowerShell:

   ```
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. Open a new PowerShell and run:

   ```
   cd ~\Downloads
   uv run record_session.py --check
   ```

   Windows may ask for camera access: allow it.

### On Linux

Install uv:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in a new terminal, run `uv run record_session.py --check`.

**What `--check` does.** It records nothing. It opens the camera and the fullscreen window, with a red numbered mark in each corner of the screen.

- After 5 seconds, press **S** if all four marks are visible and whole, or **N** if one is missing or cut.
- It prints the camera's frame rate, the resolution read from the window and from the system, whether the face is found, and the answer.
- It must end with `OK`.

| If | Do this |
|---|---|
| A corner mark is missing or cut (for example on Windows with display scaling) | Pass the screen resolution, for example `--screen 1920x1080`, or set the display scaling to 100%; then run `--check` again |
| The wrong camera opens (the preview shows another view) | Use `--camera 1` (or 2) |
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
uv run record_session.py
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

**Where the sessions go.** The files contain images of the face.

- The zip is handed to Emanuele, who copies it to the Mac mini HARD DISK in `/Volumes/HARD DISK/gaze_sessions_t2/`. The sessions stay only there.
- The local `gaze_sessions/` folder is deleted once the zip is on the mini.
- Sessions never go into git, in this repository or any other; `.gitignore` excludes `gaze_sessions/` and `*.zip`.

## Tested (2026-12-14)

- **`--test`** (a video file as the camera, no window, short targets):
  - macOS with `uv run`: OpenCV 4.14, Python 3.11;
  - macOS with pip: OpenCV 5.1, Python 3.15;
  - Linux (Ubuntu, x86_64): OpenCV 5.1 and 4.14.
- **Mac mini, real USB webcam (`--camera 1`) and 1920×1080 display, with `uv run`:**
  - `--check` read 1920×1080 from both the window and the system, at 29–30 fps;
  - a full session with automatic advance and 1 s targets: all 10 phases at about 30 fps.

  Nobody sat in front of the camera, so the face check and the keys (S, Space) were not exercised, and the corner marks were not looked at.
- **Windows: not run yet.** The camera uses DirectShow, and the screen size comes from the system in physical px, with the process made DPI aware.
- **On a busy disk.** Writing frames directly to the mini's busy HARD DISK took seconds per frame. Frames are now written by a separate thread, and the recording keeps its frame rate.

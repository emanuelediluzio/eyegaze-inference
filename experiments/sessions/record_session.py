# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["opencv-python==4.14.0.94", "numpy>=1.24,<3"]
# ///
"""Record a gaze calibration session: fullscreen targets + webcam frames with timestamps (macOS, Windows, Linux).

One file; with uv (https://docs.astral.sh/uv/) nothing else is needed, uv fetches Python and the packages above:

    uv run record_session.py --check         # checks camera and screen, records nothing
    uv run record_session.py                 # asks a few questions, then records (about 10 minutes)

Phases (protocol of RULE-T2.md): 16 calibration targets (4x4), then 9 check targets (3x3) per phase, 3 s each:
still, back, left, closer, down (as the 2026-11-07 sessions), far and near (about 15 cm
farther / nearer, by eye), turn (nose on the right screen edge), still_end (calibration position again, for drift).
Output: <out>/<person>_<config>_<date-time>/ with frames/NNNNNN.jpg, log.jsonl (one line per frame), session.json,
and a .zip of the folder to send back. Space continues at each pause, Esc aborts (only at the pauses).
"""
import argparse, json, platform, queue, shutil, sys, threading, time
from datetime import datetime
from pathlib import Path

try:
    import cv2, numpy as np
except ImportError:
    sys.exit("Mancano dei pacchetti: avvialo con  uv run record_session.py  (oppure pip install opencv-python numpy).")

VERSION = "2026-12-14"
TARGET_S = 3.0
CONFIGS = {"1": "laptop", "2": "external", "3": "far65", "4": "other"}
CONFIG_TEXT = {"laptop": "portatile, camera del portatile (in asse con lo schermo)",
               "external": "monitor esterno, camera fuori asse (es. camera del portatile accanto al monitor)",
               "far65": "lontano dallo schermo, circa un braccio teso (65-70 cm)",
               "other": "altro (descrivilo nella nota)"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="gaze_sessions", help="folder for the sessions (default: ./gaze_sessions)")
ap.add_argument("--camera", default="0", help="camera index (default 0), or a video file")
ap.add_argument("--screen", help="screen size WxH in px, if the fullscreen window is measured wrong")
ap.add_argument("--check", action="store_true", help="check camera and screen only")
ap.add_argument("--test", action="store_true", help=argparse.SUPPRESS)   # no window, no questions, short targets
ap.add_argument("--auto", action="store_true", help=argparse.SUPPRESS)   # real window and camera, no questions, no keys
args = ap.parse_args()
auto = args.test or args.auto
if args.test or args.auto:
    TARGET_S = 0.3 if args.test else 1.0


def openCamera(spec):
    if not spec.isdigit():
        return cv2.VideoCapture(spec)
    backend = {"Darwin": cv2.CAP_AVFOUNDATION, "Windows": cv2.CAP_DSHOW, "Linux": cv2.CAP_V4L2}.get(platform.system(), cv2.CAP_ANY)
    cam = cv2.VideoCapture(int(spec), backend)
    if not cam.isOpened():
        cam = cv2.VideoCapture(int(spec))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cam


cam = openCamera(args.camera)


def read():
    ok, frame = cam.read()
    if not ok and args.test:            # a test video starts again from the beginning
        cam.set(cv2.CAP_PROP_POS_FRAMES, 0); ok, frame = cam.read()
    return ok, frame


ok, frame = read() if cam.isOpened() else (False, None)
if not ok:
    sys.exit(f"Camera {args.camera} non disponibile. Prova --camera 1 (o 2), e su macOS dai al Terminale il permesso "
             "per la camera (Impostazioni di Sistema > Privacy e sicurezza > Fotocamera).")
for _ in range(30):
    cam.grab()
camH, camW = frame.shape[:2]

# the system's screen size. Windows: physical px, and the process is made DPI aware so that the window uses them too
# (otherwise a scaled display shows a blurred, stretched window). macOS: the main display in points from
# system_profiler (tkinter there kills the process when OpenCV has a window, and OpenCV 4.14 measures only the
# image). Linux: tkinter.
osW = osH = None
try:
    if platform.system() == "Darwin":
        import subprocess
        info = json.loads(subprocess.run(["system_profiler", "-json", "SPDisplaysDataType"], capture_output=True,
                                         text=True, timeout=20).stdout)
        for screen in (s for g in info["SPDisplaysDataType"] for s in g.get("spdisplays_ndrvs", [])):
            if screen.get("spdisplays_main") == "spdisplays_yes":
                osW, osH = map(int, screen["_spdisplays_resolution"].split("@")[0].split("x"))
    elif platform.system() == "Windows":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
        osW, osH = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    elif platform.system() == "Linux":
        import tkinter
        root = tkinter.Tk(); osW, osH = root.winfo_screenwidth(), root.winfo_screenheight(); root.destroy()
except Exception:
    pass

# fullscreen window, measured once the transition is over (it takes a moment on macOS); --screen wins
if not args.test:
    cv2.namedWindow("cal", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("cal", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
W = H = 0
for _ in range(0 if args.test else 40):
    cv2.imshow("cal", np.full((10, 10, 3), 247, np.uint8)); cv2.waitKey(100)
    _, _, W, H = cv2.getWindowImageRect("cal")
    if W >= 800 or (osW and _ >= 10):  # with the system's size, only wait for the transition
        break
if osW:
    W, H = osW, osH
if args.screen:
    W, H = map(int, args.screen.lower().split("x"))
if W < 800:
    W, H = 1440, 900
# Haar face finder, only a guide for the distance (not a measurement); OpenCV 5 no longer ships it, then no guide
faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if hasattr(cv2, "CascadeClassifier") else None


def faceWidth(img):
    """Width in px of the largest face, None if no face or no face finder."""
    if faces is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    found = faces.detectMultiScale(gray, 1.15, 5, minSize=(60, 60))
    return max(f[2] for f in found) if len(found) else None


def corners(img):
    """A numbered mark in each corner: all four must be visible, or the window is scaled or cut."""
    for i, (x, y) in enumerate([(0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1)]):
        dx, dy = (1 if x == 0 else -1), (1 if y == 0 else -1)
        cv2.line(img, (x, y), (x + dx * 80, y), (40, 40, 220), 8); cv2.line(img, (x, y), (x, y + dy * 80), (40, 40, 220), 8)
        cv2.putText(img, str(i + 1), (x + dx * 40 - 10, y + dy * 60 + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 40, 220), 3)


if args.check:
    t0, n, fw, answer = time.monotonic(), 0, [], None
    while answer is None:
        ok, frame = read()
        if ok:
            n += 1; fw.append(faceWidth(frame))
        img = np.full((H, W, 3), 247, np.uint8)
        if ok:
            img[60:60 + 240, (W - 320) // 2:(W + 320) // 2] = cv2.resize(cv2.flip(frame, 1), (320, 240))
        corners(img)
        for i, line in enumerate(["Vedi tutti e 4 i segni rossi numerati agli angoli dello schermo, interi?",
                                  "Premi S se si', N se ne manca qualcuno o e' tagliato."]):
            size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            cv2.putText(img, line, ((W - size[0]) // 2, H // 2 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
        key = -1 if args.test else cv2.waitKey(1)
        if not args.test:
            cv2.imshow("cal", img)
        if time.monotonic() - t0 >= 5:          # at least 5 s, to measure the frame rate
            if key in (ord("s"), ord("S")): answer = "yes"
            if key in (ord("n"), ord("N")): answer = "no"
            if auto: answer = "auto"
    elapsed = time.monotonic() - t0
    args.test or cv2.destroyAllWindows(); cam.release()
    found = sum(w is not None for w in fw)
    print(f"camera {args.camera}: {camW}x{camH}, {n / elapsed:.0f} fps | finestra {W}x{H}, sistema {osW}x{osH} | "
          + (f"volto trovato in {found}/{n} frame" if faces else "controllo del volto non disponibile (OpenCV 5)")
          + f" | angoli visti: {answer}")
    good = n / elapsed >= 10 and (faces is None or found >= n * 0.8) and answer != "no"
    print("OK" if good else "Controlla: servono almeno 10 fps, il volto ben visibile e tutti e 4 gli angoli.")
    if answer == "no":
        print("Per gli angoli: riprova con  --screen LARGHEZZAxALTEZZA  (la risoluzione dello schermo"
              + (f", qui {osW}x{osH}" if osW else "") + ") o con la scalatura dello schermo al 100%, e ripeti --check.")
    sys.exit()


def ask(question, check=lambda s: bool(s), default=None):
    while True:
        s = input(question + (f" [{default}]" if default else "") + ": ").strip() or (default or "")
        if check(s):
            return s
        print("  valore non valido, riprova")




if auto:
    meta = {"person": "TEST", "config": "other", "note": "test" if args.test else "auto"}
else:
    print("\nRegistrazione di una sessione di calibrazione dello sguardo (circa 10 minuti).")
    print("Vengono salvate immagini del tuo volto dalla webcam, usate solo per valutare i modelli di stima dello sguardo.")
    if ask("Sei d'accordo? (si/no)", lambda s: s.lower() in ("si", "sì", "no")).lower() == "no":
        sys.exit("Nessuna registrazione.")
    meta = {"person": ask("Codice persona (es. P01, niente nomi)", lambda s: s.isalnum()).upper()}
    print("Configurazione:")
    for k, v in CONFIGS.items():
        print(f"  {k}) {CONFIG_TEXT[v]}")
    meta["config"] = CONFIGS[ask("Numero", lambda s: s in CONFIGS)]
    meta["camera_position"] = ask("Dove sta la camera (es. sopra al centro, sopra il bordo sinistro, 20 cm a destra)")
    meta["note"] = ask("Note (luce, occhiali, altro; invio per nessuna)", lambda s: True, "-")

stamp = datetime.now().strftime("%Y%m%d-%H%M")
out = Path(args.out) / f"{meta['person']}_{meta['config']}_{stamp}"
(out / "frames").mkdir(parents=True, exist_ok=True)

calib = [(W * (i + 0.5) / 4, H * (j + 0.5) / 4) for j in range(4) for i in range(4)]
valid = [(W * (i + 1) / 4, H * (j + 1) / 4) for j in range(3) for i in range(3)]
TURN_X = W - 30        # turn: the nose points at the right edge of the screen
PHASES = [   # distances are estimated by eye: the real ones are measured afterwards from the head pose in the frames
    ("calib", calib, ["Siediti come starai per tutta la sessione.", "Guarda il centro del mirino, testa ferma."]),
    ("still", valid, ["Verifica: stessa posizione, non muoverti."]),
    ("back", valid, ["Spostati INDIETRO di circa 15 cm (schiena allo schienale)."]),
    ("left", valid, ["Torna normale, poi sposta la testa a SINISTRA di circa 10 cm."]),
    ("closer", valid, ["Torna al centro e AVVICINATI di circa 10 cm."]),
    ("down", valid, ["Torna normale, poi scivola un po' GIU' con la testa (circa 8 cm)."]),
    ("far", valid, ["Torna al centro e ALLONTANATI dallo schermo di circa 15 cm (una spanna) rispetto alla calibrazione."]),
    ("near", valid, ["Ora AVVICINATI di circa 15 cm (una spanna) rispetto alla calibrazione."]),
    ("turn", valid, ["Torna come in calibrazione e GIRA LA TESTA a destra finche' il naso punta al segno rosso.",
                     "Tieni la testa cosi' e guarda i punti muovendo solo gli occhi."]),
    ("still_end", valid, ["Ultima fase: torna esattamente come in calibrazione, testa dritta."]),
]
meta.update({"version": VERSION, "date": stamp, "w": W, "h": H, "camera": args.camera,
             "camera_size": [camW, camH], "platform": platform.platform(), "python": platform.python_version(),
             "opencv": cv2.__version__, "calib": calib, "valid": valid, "phases": [p[0] for p in PHASES],
             "turn_mark_px": TURN_X, "face_width_px": {}})
log = open(out / "log.jsonl", "w"); n = 0
# frames are encoded in the loop and written by a thread, so a slow disk does not lower the frame rate
# (the queue holds about a minute of frames; when full, the loop waits and the frame-rate warning shows it)
pending = queue.Queue(maxsize=2000)


def writer():
    while (item := pending.get()) is not None:
        (out / "frames" / item[0]).write_bytes(item[1])


writing = threading.Thread(target=writer, daemon=True); writing.start()


def text(img, s, y, scale=0.9, color=(40, 40, 40)):
    size = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
    cv2.putText(img, s, ((W - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def show(img):
    if not args.test:
        cv2.imshow("cal", img)
    return -1 if args.test else cv2.waitKey(1)


def pause(phase, lines):
    """Camera preview and instruction until Space; the median face width of the last frames is logged."""
    widths, t0 = [], time.monotonic()
    while True:
        ok, frame = read()
        img = np.full((H, W, 3), 247, np.uint8)
        if ok:
            img[60:300, (W - 320) // 2:(W + 320) // 2] = cv2.resize(cv2.flip(frame, 1), (320, 240))
            widths = (widths + [faceWidth(frame)])[-15:]
        for i, s in enumerate(lines):
            text(img, s, H // 2 + 40 * i)
        y = H // 2 + 40 * len(lines) + 30
        seen = [w for w in widths if w]
        if faces is not None and not seen:
            text(img, "volto non visibile: mettiti davanti alla camera", y, 0.8, (40, 40, 200)); y += 40
        if phase == "turn":
            cv2.circle(img, (TURN_X, H // 2 - 120), 18, (40, 40, 220), -1)
        text(img, "Premi SPAZIO quando sei in posizione (Esc annulla)", y + 10, 0.7)
        key = show(img)
        if key == 27:
            log.close(); cam.release(); args.test or cv2.destroyAllWindows()
            pending.put(None); writing.join()
            sys.exit(f"Annullato: la sessione incompleta resta in {out}")
        if key == 32 or (auto and time.monotonic() - t0 > (0.5 if args.test else 2)):
            meta["face_width_px"][phase] = float(np.median(seen)) if seen else None
            return


def draw(target, t, label, phase):
    img = np.full((H, W, 3), 247, np.uint8)
    x, y = int(target[0]), int(target[1]); color = (48, 120, 215) if t < 1.0 else (127, 178, 63)
    r = int(28 * (1 - 0.7 * min(1, t / TARGET_S)))
    cv2.circle(img, (x, y), max(r, 6), color, 3); cv2.line(img, (x - 28, y), (x + 28, y), color, 2); cv2.line(img, (x, y - 28), (x, y + 28), color, 2)
    cv2.circle(img, (x, y), 7, (247, 247, 247), -1); cv2.circle(img, (x, y), 4, (20, 20, 20), -1)
    cv2.putText(img, str(3 - int(t * 3 / TARGET_S)), (x + 30, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 102, 91), 2)
    if phase == "turn":
        cv2.circle(img, (TURN_X, H // 2), 6, (40, 40, 220), -1)
    text(img, label, H - 30, 0.7)
    return img


for phase, targets, instruction in PHASES:
    pause(phase, instruction + ["Durante i punti muovi solo gli occhi."])
    for k, target in enumerate(targets):
        start = time.monotonic()
        while (t := time.monotonic() - start) < TARGET_S:
            ok, frame = read()
            show(draw(target, t, f"{phase} {k + 1}/{len(targets)} - guarda il centro del mirino", phase))   # Esc only at the pauses
            if ok:
                pending.put((f"{n:06d}.jpg", cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()))
                log.write(json.dumps({"i": n, "t": t, "phase": phase, "k": k, "x": target[0], "y": target[1],
                                      "mono": time.monotonic()}) + "\n"); n += 1
log.close(); cam.release(); args.test or cv2.destroyAllWindows()
print("salvataggio dei frame...", flush=True)
pending.put(None); writing.join()
meta["frames"] = n
(out / "session.json").write_text(json.dumps(meta, indent=1))
archive = shutil.make_archive(str(out), "zip", out.parent, out.name)
counts = {}
for line in open(out / "log.jsonl"):
    phase = json.loads(line)["phase"]; counts[phase] = counts.get(phase, 0) + 1
print(f"\nFatto: {n} frame, schermo {W}x{H}. Cartella {out}\nDa inviare: {archive}")
print("frame per fase: " + ", ".join(f"{p[0]} {counts.get(p[0], 0)}" for p in PHASES))
few = [p[0] for p in PHASES if counts.get(p[0], 0) < 10 * TARGET_S * len(p[1])]
if few:
    print("ATTENZIONE: meno di 10 frame al secondo in " + ", ".join(few) + ": la camera era lenta, meglio ripetere.")

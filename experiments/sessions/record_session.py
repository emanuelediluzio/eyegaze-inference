"""Record a gaze calibration session: fullscreen targets + webcam frames with timestamps (macOS, Windows, Linux).

One file, needs only Python 3.8+, opencv-python and numpy:

    pip install opencv-python numpy
    python record_session.py                 # asks a few questions, then records (about 10 minutes)
    python record_session.py --check         # only checks camera and screen, records nothing

Phases (protocol of RULE-T2.md): 16 calibration targets (4x4), then 9 check targets (3x3) per phase, 3 s each:
still, back, left, closer, down (as the 2026-11-07 sessions), far and near (calibration distance +-15 cm),
turn (head turned about 15 deg to the right), still_end (calibration position again, for drift).
Output: <out>/<person>_<config>_<date-time>/ with frames/NNNNNN.jpg, log.jsonl (one line per frame), session.json,
and a .zip of the folder to send back. Space continues at each pause, Esc aborts (only at the pauses).
"""
import argparse, json, math, platform, shutil, sys, time
from datetime import datetime
from pathlib import Path

try:
    import cv2, numpy as np
except ImportError:
    sys.exit("Mancano dei pacchetti: esegui  python -m pip install opencv-python numpy  e riprova.")

VERSION = "2026-12-14"
TARGET_S = 3.0
SHIFT_CM = 15          # far / near: calibration distance +- this
TURN_DEG = 15          # turn: head yaw to the right
CONFIGS = {"1": "laptop", "2": "external", "3": "far65", "4": "other"}
CONFIG_TEXT = {"laptop": "portatile, camera del portatile (in asse con lo schermo)",
               "external": "monitor esterno, camera fuori asse (es. camera del portatile accanto al monitor)",
               "far65": "distanza 65-70 cm dallo schermo",
               "other": "altro (descrivilo nella nota)"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="gaze_sessions", help="folder for the sessions (default: ./gaze_sessions)")
ap.add_argument("--camera", default="0", help="camera index (default 0), or a video file")
ap.add_argument("--screen", help="screen size WxH in px, if the fullscreen window is measured wrong")
ap.add_argument("--check", action="store_true", help="check camera and screen only")
ap.add_argument("--test", action="store_true", help=argparse.SUPPRESS)   # no window, no questions, short targets
args = ap.parse_args()
if args.test:
    TARGET_S = 0.3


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

# fullscreen window, measured once the transition is over (it takes a moment on macOS); --screen wins
if not args.test:
    cv2.namedWindow("cal", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("cal", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
W = H = 0
for _ in range(0 if args.test else 40):
    cv2.imshow("cal", np.full((10, 10, 3), 247, np.uint8)); cv2.waitKey(100)
    _, _, W, H = cv2.getWindowImageRect("cal")
    if W >= 800:
        break
if args.screen:
    W, H = map(int, args.screen.lower().split("x"))
if W < 800:
    try:
        import tkinter
        root = tkinter.Tk(); W, H = root.winfo_screenwidth(), root.winfo_screenheight(); root.destroy()
    except Exception:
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


if args.check:
    t0, n, fw = time.monotonic(), 0, []
    while time.monotonic() - t0 < 5:
        ok, frame = read()
        if ok:
            n += 1; fw.append(faceWidth(frame))
            img = np.full((H, W, 3), 247, np.uint8)
            img[60:60 + 240, (W - 320) // 2:(W + 320) // 2] = cv2.resize(cv2.flip(frame, 1), (320, 240))
            cv2.imshow("cal", img); cv2.waitKey(1)
    cv2.destroyAllWindows(); cam.release()
    found = sum(w is not None for w in fw)
    print(f"camera {args.camera}: {camW}x{camH}, {n / 5:.0f} fps | schermo {W}x{H} | "
          + (f"volto trovato in {found}/{n} frame" if faces else "controllo del volto non disponibile con OpenCV 5"))
    print("OK" if n >= 50 and (faces is None or found >= n * 0.8) else "Controlla: servono almeno 10 fps e il volto ben visibile.")
    sys.exit()


def ask(question, check=lambda s: bool(s), default=None):
    while True:
        s = input(question + (f" [{default}]" if default else "") + ": ").strip() or (default or "")
        if check(s):
            return s
        print("  valore non valido, riprova")


def isNumber(lo, hi):
    def check(s):
        try:
            return lo <= float(s.replace(",", ".")) <= hi
        except ValueError:
            return False
    return check


if args.test:
    meta = {"person": "TEST", "config": "laptop", "distance_cm": 50.0, "screen_width_cm": 30.0, "note": "test"}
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
    meta["distance_cm"] = float(ask("Distanza misurata occhi-schermo in cm (dall'angolo esterno dell'occhio al vetro)",
                                    isNumber(25, 120)).replace(",", "."))
    meta["screen_width_cm"] = float(ask("Larghezza dell'area visibile dello schermo in cm (solo la parte che si accende)",
                                        isNumber(15, 120)).replace(",", "."))
    meta["camera_position"] = ask("Dove sta la camera (es. sopra al centro, sopra il bordo sinistro, 20 cm a destra)")
    meta["note"] = ask("Note (luce, occhiali, altro; invio per nessuna)", lambda s: True, "-")

d0, pxPerCm = meta["distance_cm"], W / meta["screen_width_cm"]
stamp = datetime.now().strftime("%Y%m%d-%H%M")
out = Path(args.out) / f"{meta['person']}_{meta['config']}_{stamp}"
(out / "frames").mkdir(parents=True, exist_ok=True)

calib = [(W * (i + 0.5) / 4, H * (j + 0.5) / 4) for j in range(4) for i in range(4)]
valid = [(W * (i + 1) / 4, H * (j + 1) / 4) for j in range(3) for i in range(3)]
# turn: the nose points at a mark TURN_DEG to the right of the screen centre, at the calibration distance
turnX = W / 2 + math.tan(math.radians(TURN_DEG)) * d0 * pxPerCm
turnOnScreen = turnX <= W - 20
turnCm = math.tan(math.radians(TURN_DEG)) * d0
PHASES = [
    ("calib", calib, None, ["Siediti come starai per tutta la sessione, alla distanza misurata.",
                            "Guarda il centro del mirino, testa ferma."]),
    ("still", valid, None, ["Verifica: stessa posizione, non muoverti."]),
    ("back", valid, None, ["Spostati INDIETRO di circa 15 cm (schiena allo schienale)."]),
    ("left", valid, None, ["Torna normale, poi sposta la testa a SINISTRA di circa 10 cm."]),
    ("closer", valid, None, ["Torna al centro e AVVICINATI di circa 10 cm."]),
    ("down", valid, None, ["Torna normale, poi scivola un po' GIU' con la testa (circa 8 cm)."]),
    ("far", valid, d0 + SHIFT_CM, [f"Torna al centro e ALLONTANATI: occhi a {d0 + SHIFT_CM:.0f} cm dallo schermo (misura col metro).",
                                   "La stima qui sotto aiuta, ma vale il metro."]),
    ("near", valid, d0 - SHIFT_CM, [f"AVVICINATI: occhi a {d0 - SHIFT_CM:.0f} cm dallo schermo (misura col metro).",
                                    "La stima qui sotto aiuta, ma vale il metro."]),
    ("turn", valid, None, [f"Torna alla distanza di calibrazione ({d0:.0f} cm). GIRA LA TESTA a destra di circa {TURN_DEG} gradi:",
                           "il naso punta al segno rosso." if turnOnScreen else
                           f"il naso punta a un segno attaccato {turnCm:.0f} cm a destra del centro dello schermo.",
                           "Tieni la testa cosi' e guarda i punti muovendo solo gli occhi."]),
    ("still_end", valid, None, [f"Ultima fase: torna esattamente come in calibrazione ({d0:.0f} cm), testa dritta."]),
]
meta.update({"version": VERSION, "date": stamp, "w": W, "h": H, "px_per_cm": pxPerCm, "camera": args.camera,
             "camera_size": [camW, camH], "platform": platform.platform(), "python": platform.python_version(),
             "opencv": cv2.__version__, "calib": calib, "valid": valid, "phases": [p[0] for p in PHASES],
             "phase_distance_cm": {p[0]: p[2] or d0 for p in PHASES if p[0] not in ("back", "closer")},
             "turn_deg": TURN_DEG, "turn_mark_px": turnX if turnOnScreen else None, "face_width_px": {}})
log = open(out / "log.jsonl", "w"); n = 0


def text(img, s, y, scale=0.9, color=(40, 40, 40)):
    size = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0]
    cv2.putText(img, s, ((W - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def show(img):
    if not args.test:
        cv2.imshow("cal", img)
    return -1 if args.test else cv2.waitKey(1)


def pause(phase, lines, want):
    """Camera preview and instruction until Space; the face width of the last frames is kept as a distance guide."""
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
        w0 = meta["face_width_px"].get("calib")
        seen = [w for w in widths if w]
        if want and w0 and seen:
            est = d0 * w0 / np.median(seen)
            good = abs(est - want) <= 3
            text(img, f"distanza stimata {est:.0f} cm (obiettivo {want:.0f})", y, 0.8, (60, 150, 60) if good else (40, 40, 200))
            y += 40
        elif want:
            text(img, "stima non disponibile: misura col metro", y, 0.8); y += 40
        if faces is not None and not seen:
            text(img, "volto non visibile: mettiti davanti alla camera", y, 0.8, (40, 40, 200)); y += 40
        if phase == "turn" and turnOnScreen:
            cv2.circle(img, (int(turnX), H // 2 - 120), 18, (40, 40, 220), -1)
        text(img, "Premi SPAZIO quando sei in posizione (Esc annulla)", y + 10, 0.7)
        key = show(img)
        if key == 27:
            log.close(); cam.release(); args.test or cv2.destroyAllWindows()
            sys.exit(f"Annullato: la sessione incompleta resta in {out}")
        if key == 32 or (args.test and time.monotonic() - t0 > 0.5):
            meta["face_width_px"][phase] = float(np.median(seen)) if seen else None
            return


def draw(target, t, label, phase):
    img = np.full((H, W, 3), 247, np.uint8)
    x, y = int(target[0]), int(target[1]); color = (48, 120, 215) if t < 1.0 else (127, 178, 63)
    r = int(28 * (1 - 0.7 * min(1, t / TARGET_S)))
    cv2.circle(img, (x, y), max(r, 6), color, 3); cv2.line(img, (x - 28, y), (x + 28, y), color, 2); cv2.line(img, (x, y - 28), (x, y + 28), color, 2)
    cv2.circle(img, (x, y), 7, (247, 247, 247), -1); cv2.circle(img, (x, y), 4, (20, 20, 20), -1)
    cv2.putText(img, str(3 - int(t * 3 / TARGET_S)), (x + 30, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 102, 91), 2)
    if phase == "turn" and turnOnScreen:
        cv2.circle(img, (int(turnX), H // 2), 6, (40, 40, 220), -1)
    text(img, label, H - 30, 0.7)
    return img


for phase, targets, want, instruction in PHASES:
    pause(phase, instruction + ["Durante i punti muovi solo gli occhi."], want)
    for k, target in enumerate(targets):
        start = time.monotonic()
        while (t := time.monotonic() - start) < TARGET_S:
            ok, frame = read()
            show(draw(target, t, f"{phase} {k + 1}/{len(targets)} - guarda il centro del mirino", phase))   # Esc only at the pauses
            if ok:
                cv2.imwrite(str(out / "frames" / f"{n:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                log.write(json.dumps({"i": n, "t": t, "phase": phase, "k": k, "x": target[0], "y": target[1],
                                      "mono": time.monotonic()}) + "\n"); n += 1
log.close(); cam.release(); args.test or cv2.destroyAllWindows()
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

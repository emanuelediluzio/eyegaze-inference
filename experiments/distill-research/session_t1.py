"""Why T1 loses to the teacher on session 3: per session and phase, head geometry, pose, light, face quality,
calibration fit, and per-target errors of the teacher and T1 (same ScreenCalibration as compare_models.py).

    python session_t1.py N2UCORE_DIR SESSIONS_DIR
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path.home() / "training_mini/gazedistill/research/head-adaptation"))
sys.path.insert(0, str(Path.home() / "training_mini/gazedistill/research"))
from adapt_sessions import IMAGE_W, PHASES, SETTLED, polyPoint  # noqa: E402

MODELS = {"teacher": "r1eval_teacher.npz", "t1": "t1eval_t1.npz"}


def calibrate(D, ScreenCalibration):
    W, H = (int(v) for v in D["screen"])
    G = np.column_stack([D["yaw"], D["pitch"], D["iris"]])
    head = np.column_stack([D["eye_center"] / IMAGE_W, D["eye_span"] / IMAGE_W])
    S = np.column_stack([D["x"], D["y"]])
    cal = ScreenCalibration()
    cal.begin(W, H)
    for target in range(16):
        rows = np.flatnonzero((D["phase"] == "calib") & (D["k"] == target))
        cal.target(*S[rows[0]], D["mono"][rows[0]] - D["t"][rows[0]])
        for i in rows[D["ok"][rows]]:
            cal.feed(G[i].tolist(), D["mono"][i], head[i].tolist())
        cal.finishTarget()
    report = cal.fit()
    return G, S, cal.calibration(), report, (W, H)


def targets(D, G, S, C, WH, ph):
    """Per target: screen point, median predicted point, error of the median, settled frame count."""
    out = []
    for target in np.unique(D["k"][D["phase"] == ph]):
        rows = np.flatnonzero((D["phase"] == ph) & (D["k"] == target) & D["ok"] & (D["t"] >= SETTLED))
        if len(rows) < 3:
            continue
        P = np.clip(polyPoint(G[rows], C), 0, [WH[0] - 1, WH[1] - 1])
        m = np.median(P, 0)
        out.append((int(target), S[rows[0]], m, np.linalg.norm(m - S[rows[0]]), len(rows)))
    return out


def pose(M):
    """Yaw, pitch, roll (deg) and distance (cm, the matrix translation) of the FaceLandmarker head matrix."""
    R = M[:3, :3]
    yaw = np.degrees(np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])))
    pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    roll = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return yaw, pitch, roll, -M[2, 3]


def main():
    n2u, root = sys.argv[1], Path(sys.argv[2])
    sys.path.insert(0, n2u)
    from N2uCore.inference.screengaze import ScreenCalibration
    from tracking_landmarks import TrackingLandmarks

    lm = TrackingLandmarks(n2u, matrices=True)
    for sname in ("session2", "session3"):
        s = root / sname
        Ds = {m: dict(np.load(s / f)) for m, f in MODELS.items()}
        D = Ds["teacher"]
        W, H = (int(v) for v in D["screen"])
        print(f"\n######## {sname}  screen {W}x{H}")

        # head pose, distance, light, face size on every 6th logged frame of each phase (settled)
        print("phase   frames ok%t ok%T1 | eye_span px | head yaw pitch roll deg | dist cm | face luma  sharp | eyeC x y")
        for ph in ("calib",) + PHASES:
            idx = np.flatnonzero((D["phase"] == ph) & (D["t"] >= SETTLED))
            okT, ok1 = Ds["teacher"]["ok"][idx].mean() * 100, Ds["t1"]["ok"][idx].mean() * 100
            span = np.nanmedian(D["eye_span"][idx])
            ec = np.nanmedian(D["eye_center"][idx], 0)
            P, L, Sh = [], [], []
            for i in idx[::6]:
                bgr = cv2.imread(str(s / "frames" / f"{D['i'][i]:06d}.jpg"))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mesh, M = lm.detect(rgb)
                if M is None:
                    continue
                P.append(pose(M))
                h, w = rgb.shape[:2]
                x1, y1 = (mesh[:, :2].min(0) * [w, h]).astype(int).clip(0)
                x2, y2 = (mesh[:, :2].max(0) * [w, h]).astype(int)
                face = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                L.append(face.mean())
                Sh.append(cv2.Laplacian(face, cv2.CV_64F).var())
            P = np.median(np.array(P), 0) if P else [np.nan] * 4
            print(f"{ph:7s} {len(idx):6d} {okT:4.0f} {ok1:5.0f} | {span:11.1f} | {P[0]:8.1f} {P[1]:5.1f} {P[2]:5.1f}     |"
                  f" {P[3]:7.1f} | {np.median(L):9.1f} {np.median(Sh):6.0f} | {ec[0]:4.0f} {ec[1]:4.0f}")

        # calibration and angles per model
        for m, Dm in Ds.items():
            G, S, C, rep, WH = calibrate(Dm, ScreenCalibration)
            cal = targets(Dm, G, S, C, WH, "calib")
            # angle medians of the 16 calibration targets: span and how linear they are in the screen position
            A, T = [], []
            for target in range(16):
                rows = np.flatnonzero((Dm["phase"] == "calib") & (Dm["k"] == target) & Dm["ok"] & (Dm["t"] >= SETTLED))
                A.append(np.degrees(np.median(G[rows, :2], 0)))
                T.append(S[rows[0]])
            A, T = np.array(A), np.array(T)
            r2 = []
            for ax in range(2):
                X = np.column_stack([np.ones(16), T])
                res = A[:, ax] - X @ np.linalg.lstsq(X, A[:, ax], rcond=None)[0]
                r2.append(1 - res.var() / A[:, ax].var())
            jit = []
            for target in range(16):
                rows = np.flatnonzero((Dm["phase"] == "calib") & (Dm["k"] == target) & Dm["ok"] & (Dm["t"] >= SETTLED))
                jit.append(np.degrees(np.std(G[rows, :2], 0)))
            print(f"\n  {m}: cv {rep['cv_error_px']:.0f} px, calib fit {np.mean([c[3] for c in cal]):.0f} px | "
                  f"angle span yaw {np.ptp(A[:, 0]):.1f} pitch {np.ptp(A[:, 1]):.1f} deg | linear R2 yaw {r2[0]:.2f} "
                  f"pitch {r2[1]:.2f} | frame jitter yaw {np.mean(jit, 0)[0]:.2f} pitch {np.mean(jit, 0)[1]:.2f} deg")
            for ph in PHASES:
                tt = targets(Dm, G, S, C, WH, ph)
                bias = np.mean([c[2] - c[1] for c in tt], 0)
                # mean angle shift against the calibration: same targets of "still" vs this phase
                print(f"    {ph:7s} err {np.mean([c[3] for c in tt]):4.0f} px  bias x {bias[0]:+5.0f} y {bias[1]:+5.0f}  "
                      f"per target " + " ".join(f"{c[3]:.0f}" for c in tt))
            for ph in PHASES:
                idx = np.flatnonzero((Dm["phase"] == ph) & Dm["ok"] & (Dm["t"] >= SETTLED))
                ref = np.flatnonzero((Dm["phase"] == "still") & Dm["ok"] & (Dm["t"] >= SETTLED))
                d = np.degrees(np.nanmedian(G[idx, :2], 0) - np.nanmedian(G[ref, :2], 0))
                print(f"    {ph:7s} median angle vs still: yaw {d[0]:+5.1f} pitch {d[1]:+5.1f} deg")
    lm.close()


if __name__ == "__main__":
    main()

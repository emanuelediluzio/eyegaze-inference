"""The R1 test (RULE-R1.md): calibrated angular error on MPIIFaceGaze p10-p14 and the RT-GENE test people, with true
labels, the same frames for every model.

    python test_eval.py frames  N2UCORE_DIR OUT_DIR --mpii MPII_DIR --rtgene RTGENE_EXTRACTED --people s003,... \
                                [--eth ETH_SHARDS]
    python test_eval.py predict N2UCORE_DIR OUT_DIR --model NAME=PATH [--device auto]
    python test_eval.py report  OUT_DIR --models teacher,v3,r1 [--base v3 --new r1]
    python test_eval.py axes    N2UCORE_DIR SHARD_DIR RTGENE_EXTRACTED --model PATH --people s000,s010

frames   chooses the test frames from the file lists and labels only, then finds the face box with the tracking
         node's landmarks (tracking_landmarks.py, GazeDinoEngine._faceBox). Frames without a face, with the eyes
         closed or with the box at the image edge are dropped and counted. No model runs. OUT_DIR/frames.npz.
           MPIIFaceGaze: 300 lines of pXX.txt per person, evenly spaced; the label is the direction from the face
             centre to the gaze target, as in ../model-size/eval_mpii.py.
           RT-GENE: per person, the frames with a gaze label in label_combined.txt and an image in
             inpainted/face_after_inpainting, sessions in name order (s005 before s015), then by sequence number;
             at most 1,000, evenly spaced. label_combined.txt gives the head pose and the gaze relative to the head,
             [right, up] in radians; the label is the camera-frame gaze (r1stats.cameraGaze), the head pose is
             kept in degrees, [right, up], for the bands.
           ETH-XGaze (T2, RULE-T2.md): the test people of ETH_SHARDS/split.json, their crops of the first 600 drawn
             frames (rank < 600; eth_xgaze.py already cut them and counted the drops), written as PNG to
             OUT_DIR/eth/ with the whole image as the box; head pose from FaceLandmarker in degrees.
predict  runs one model on the face box of every valid frame through GazeDinoEngine._predictCrop, the engine's own
         preprocessing and model (.pt, .joblib or .mlpackage). OUT_DIR/pred_NAME.npz.
report   scores every model on the frames valid for all of them (r1stats.py): per person, the mean over 20 draws of
         the error after a line per axis fitted on 16 frames, with a bootstrap over the person's frames; the paired
         difference NEW - BASE over people, both datasets together and apart; the uncalibrated error on MPII; the
         RT-GENE error per head pose band and per face size.
axes     the convention check of the RT-GENE gaze columns, on distillation people only (never test people): the
         correlation of the model's (yaw, pitch) with each label column, on the crops of their shards.
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

import r1stats as s

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MPII_PER_PERSON, RTGENE_AT_MOST = 300, 1000


def mpiiAngles(vec):
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    return np.stack([np.arctan2(x, -z), np.arctan2(-y, np.sqrt(x**2 + z**2))], axis=-1)


def rtgeneLabels(path):
    """{sequence number: (gaze [right, up], head pose [right, up])} in radians, from label_combined.txt."""
    out = {}
    for line in open(path):
        v = [float(t) for t in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", line)]
        if len(v) >= 5:
            out[int(v[0])] = (v[3:5], v[1:3])
    return out


def mpiiFrames(root):
    for subject in [f"p{i}" for i in range(10, 15)]:
        lines = [l.split() for l in open(Path(root) / subject / f"{subject}.txt")]
        for l in [lines[i] for i in s.evenlySpaced(len(lines), MPII_PER_PERSON)]:
            fc, gt = np.array(l[21:24], float), np.array(l[24:27], float)
            yield "mpii", subject, subject, Path(root) / subject / l[0], mpiiAngles(gt - fc), (np.nan, np.nan)


def rtgeneFrames(root, people):
    for person in people:
        rows = []
        for session in sorted(p for p in Path(root).iterdir() if re.match(rf"{person}_glasses|s01[45]_glasses", p.name)):
            sid = session.name[:4]
            if {"s014": "s002", "s015": "s005"}.get(sid, sid) != person:
                continue
            labels = rtgeneLabels(session / "label_combined.txt")
            images = session / "inpainted" / "face_after_inpainting"
            for seq in sorted(labels):
                image = images / f"{seq:06d}.png"
                if image.exists():
                    rows.append((sid, image, *labels[seq]))
        for i in s.evenlySpaced(len(rows), RTGENE_AT_MOST):
            sid, image, gaze, head = rows[i]
            # [right, up] relative to the head -> GazeGene's (yaw, pitch) in the camera frame (README.md, T1 check)
            label = s.cameraGaze(np.array([[-head[0], head[1]]]), np.array([[-gaze[0], gaze[1]]]))[0]
            yield "rtgene", person, sid, image, label, np.degrees(head)


def ethFrames(shards, folder):
    import json

    folder.mkdir(parents=True, exist_ok=True)
    for person in json.loads((Path(shards) / "split.json").read_text())["test"]:
        z = np.load(Path(shards) / f"{person}.npz")
        for i in np.flatnonzero(z["rank"] < 600):
            image = folder / f"{person}_{int(z['rank'][i]):04d}.png"
            if not image.exists():
                image.write_bytes(cv2.imencode(".png", cv2.imdecode(z["jpeg"][z["offsets"][i]:z["offsets"][i + 1]],
                                                                   cv2.IMREAD_COLOR))[1].tobytes())
            yield "eth", person, person, image, z["gaze"][i], (z["yaw"][i], z["pitch"][i])


def frames(args):
    sys.path.insert(0, args.n2ucore)
    from N2uCore.inference.gazedinoengine import GazeDinoEngine
    from tracking_landmarks import TrackingLandmarks

    engine = GazeDinoEngine("unused")          # face box and eye opening only: no model is loaded
    landmarks = TrackingLandmarks(args.n2ucore)
    rows = {k: [] for k in ("dataset", "person", "session", "image", "label", "head", "box", "face_size", "status")}
    sources = list(mpiiFrames(args.mpii)) if args.mpii else []
    sources += list(rtgeneFrames(args.rtgene, args.people.split(","))) if args.rtgene else []
    sources += list(ethFrames(args.eth, Path(args.out) / "eth")) if args.eth else []
    for dataset, person, session, image, label, head in sources:
        rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        if dataset == "eth":                   # already Iride's crop (eth_xgaze.py): the box is the whole image
            box, status = (0, 0, width, height), "ok"
        else:
            mesh = landmarks(rgb)
            box, atEdge = engine._faceBox(mesh, width, height) if mesh.any() else (None, False)
            status = ("no_face" if box is None else "edge" if atEdge else
                      "closed" if engine._eyeOpening(mesh, width, height) < engine.BLINK_EAR else "ok")
        box = box or (0, 0, 0, 0)
        for k, v in [("dataset", dataset), ("person", person), ("session", session), ("image", str(image)),
                     ("label", label), ("head", head), ("box", box), ("status", status),
                     ("face_size", max(box[2] - box[0], box[3] - box[1]) / width)]:
            rows[k].append(v)
    landmarks.close()
    data = {k: np.array(v) for k, v in rows.items()}
    np.savez(Path(args.out) / "frames.npz", **data, label_frame="camera")
    for dataset in np.unique(data["dataset"]):
        for person in np.unique(data["person"][data["dataset"] == dataset]):
            m = (data["dataset"] == dataset) & (data["person"] == person)
            counts = {st: int((data["status"][m] == st).sum()) for st in ("ok", "no_face", "edge", "closed")}
            print(f"{dataset} {person}: chosen {m.sum()}  " + "  ".join(f"{k} {v}" for k, v in counts.items()), flush=True)


def predict(args):
    sys.path.insert(0, args.n2ucore)
    from N2uCore.inference.gazedinoengine import GazeDinoEngine

    name, path = args.model.split("=", 1)
    engine = GazeDinoEngine(path, deviceName=args.device)
    if not engine.load():
        sys.exit(f"cannot load {path}")
    data = np.load(Path(args.out) / "frames.npz")
    pred = np.full((len(data["status"]), 2), np.nan)
    for i in np.flatnonzero(data["status"] == "ok"):
        x1, y1, x2, y2 = data["box"][i]
        rgb = cv2.cvtColor(cv2.imread(str(data["image"][i])), cv2.COLOR_BGR2RGB)
        out = engine._predictCrop(rgb[y1:y2, x1:x2])        # the crop analyze() gives the model in Iride
        if out is not None:
            pred[i] = out
    engine.close()
    np.savez(Path(args.out) / f"pred_{name}.npz", pred=pred, path=path)
    print(f"{name}: {np.isfinite(pred[:, 0]).sum()} frames predicted")


def report(args):
    out = Path(args.out)
    data = np.load(out / "frames.npz")
    names = args.models.split(",")
    preds = {n: np.load(out / f"pred_{n}.npz")["pred"] for n in names}
    if "label_frame" not in data:          # frames.npz written before the camera-frame RT-GENE labels
        data = dict(data)
        r = data["dataset"] == "rtgene"
        head, gaze = np.radians(data["head"][r]), data["label"][r]
        data["label"] = data["label"].copy()
        data["label"][r] = s.cameraGaze(np.c_[-head[:, 0], head[:, 1]], np.c_[-gaze[:, 0], gaze[:, 1]])
    valid = (data["status"] == "ok") & np.all([np.isfinite(p[:, 0]) for p in preds.values()], 0)
    print(f"frames chosen {len(valid)}, scored {valid.sum()} (valid for {', '.join(names)})")
    errors = {n: {} for n in names}                            # (dataset, person) -> error
    frameErr = {n: {} for n in names}
    for dataset in np.unique(data["dataset"]):
        print(f"\n== {dataset}: calibrated error per person, degrees [95% bootstrap over the person's frames]")
        print("  person   frames  " + "  ".join(f"{n:>20}" for n in names) + ("   raw " + " ".join(names) if dataset == "mpii" else ""))
        for person in np.unique(data["person"][data["dataset"] == dataset]):
            m = valid & (data["dataset"] == dataset) & (data["person"] == person)
            true = data["label"][m]
            draws = s.calibrationDraws(dataset, person, int(m.sum()))
            cells, raws = [], []
            for n in names:
                e, perFrame = s.calibratedError(preds[n][m], true, draws)
                errors[n][(dataset, person)] = e
                full = np.full(m.sum(), np.nan)         # perFrame covers the frames scored in at least one draw
                full[np.unique(np.concatenate([np.setdiff1d(np.arange(m.sum()), d) for d in draws]))] = perFrame
                frameErr[n][(dataset, person)] = full
                _, lo, hi = s.bootstrapMean(perFrame)
                cells.append(f"{e:6.2f} [{lo:5.2f},{hi:5.2f}]")
                raws.append(f"{s.angularError(preds[n][m], true).mean():.2f}")
            print(f"  {person:<7} {m.sum():>6}  " + "  ".join(f"{c:>20}" for c in cells)
                  + ("   " + " ".join(raws) if dataset == "mpii" else ""))
        people = [k for k in errors[names[0]] if k[0] == dataset]
        print("  mean           " + "  ".join(f"{np.mean([errors[n][k] for k in people]):>20.2f}" for n in names))
    if args.base and args.new:
        print(f"\n== {args.new} - {args.base}, mean over people [95% bootstrap over people]")
        for title, keep in [("all", lambda k: True)] + [(d, lambda k, d=d: k[0] == d) for d in np.unique(data["dataset"])]:
            a = {k: v for k, v in errors[args.new].items() if keep(k)}
            b = {k: v for k, v in errors[args.base].items() if keep(k)}
            mean, lo, hi = s.pairedDifference(a, b)
            print(f"  {title:<7} {mean:+.2f} [{lo:+.2f}, {hi:+.2f}]  ({len(a)} people)")
    for dataset in ("rtgene", "eth"):
        bandReport(data, valid, frameErr, names, dataset)


def bandReport(data, valid, frameErr, names, dataset):
    r = valid & (data["dataset"] == dataset)
    if r.any():
        people = data["person"][r]
        for title, values, edges, absolute in [("|head yaw|", data["head"][r][:, 0], s.YAW_BANDS, True),
                                               ("head pitch", data["head"][r][:, 1], s.PITCH_BANDS, False),
                                               ("face size", data["face_size"][r], s.SIZE_BANDS, False)]:
            print(f"\n== {dataset} per {title} band: mean over people (people with >= {s.BAND_MIN} frames in the band)")
            for n in names:
                # each frame's calibrated error, from the person's draws
                e = np.concatenate([frameErr[n][(dataset, p)] for p in np.unique(people)])
                order = np.concatenate([np.flatnonzero(people == p) for p in np.unique(people)])
                byFrame = np.empty(len(people))
                byFrame[order] = e
                ok = np.isfinite(byFrame)
                print(f"  {n:<8} " + "  ".join(f"[{lo:g},{hi:g}) {v:.2f} ({k})" for lo, hi, v, k in
                                              s.perBand(byFrame[ok], people[ok], values[ok], edges, absolute)))


def axes(args):
    sys.path.insert(0, args.n2ucore)
    from N2uCore.inference.gazedinoengine import GazeDinoEngine

    engine = GazeDinoEngine(args.model)
    if not engine.load():
        sys.exit(f"cannot load {args.model}")
    for person in args.people.split(","):
        z = np.load(Path(args.shards) / f"{person}.npz")
        labels = rtgeneLabels(Path(args.rtgene) / f"{person}_glasses" / "label_combined.txt")
        picks = [i for i in s.evenlySpaced(len(z["frame"]), 500) if int(z["frame"][i]) in labels]
        pred, gaze = [], []
        for i in picks:
            crop = cv2.imdecode(z["jpeg"][z["offsets"][i]:z["offsets"][i + 1]], cv2.IMREAD_COLOR)
            p = engine._predictCrop(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            if p is not None:
                pred.append(p)
                gaze.append(labels[int(z["frame"][i])][0])
        pred, gaze = np.array(pred), np.array(gaze)
        c = np.corrcoef(np.column_stack([pred, gaze]).T)[:2, 2:]
        print(f"{person}: {len(pred)} crops; correlation of model (yaw, pitch) with label columns (0, 1):")
        print(f"  yaw   {c[0, 0]:+.2f} {c[0, 1]:+.2f}\n  pitch {c[1, 0]:+.2f} {c[1, 1]:+.2f}")
    engine.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["frames", "predict", "report", "axes"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--mpii")
    ap.add_argument("--rtgene")
    ap.add_argument("--people")
    ap.add_argument("--eth")
    ap.add_argument("--model")
    ap.add_argument("--models")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--base")
    ap.add_argument("--new")
    args = ap.parse_args()
    if args.step == "report":
        args.out = args.paths[0]
    elif args.step == "axes":
        args.n2ucore, args.shards, args.rtgene = args.paths
    else:
        args.n2ucore, args.out = args.paths
        Path(args.out).mkdir(parents=True, exist_ok=True)
    {"frames": frames, "predict": predict, "report": report, "axes": axes}[args.step](args)


if __name__ == "__main__":
    main()

"""ETH-XGaze 224 for T2 (RULE-T2.md): one sequential pass over the archive, Iride's face crops, the person split.

    python eth_xgaze.py extract N2UCORE_DIR ARCHIVE.tar.gz OUT_DIR [--tmp TMP_DIR --host HOST_VOLUME]
    python eth_xgaze.py split OUT_DIR
    python eth_xgaze.py fake N2UCORE_DIR TEACHER.pt SESSION_DIR OUT.tar.gz [--people 6] [--flip]

extract  reads the archive once, in order (gzip -dc into tarfile's stream mode): it is never extracted whole. Every
         member named .../subjectNNNN.h5 is written to TMP_DIR, read, and deleted. TMP_DIR (default
         /Volumes/ETH-XGaze-tmp, an APFS image kept on the HARD DISK, which is FAT32 and takes no file over 4 GB) and
         OUT_DIR must not be on the internal disk. Before writing a member, the free space of TMP_DIR and of HOST_VOLUME
         (the disk that holds the image, default /Volumes/HARD DISK) must each be at least 3 x its size + 20 GB
         (RULE-T2.md), and the internal disk must keep 2 GB, otherwise the pass stops (a rerun skips the people
         already done, but reads the archive again). People without face_gaze (the official test people) are
         counted and skipped. Of a person's frames (all cameras), 1,200 are drawn with seed (42, person number);
         each drawn patch (BGR, as stored) is padded by PAD px, so that the face box can lie inside the image, and goes
         through export_crops_video.Cropper (tracking landmarks, Iride's box, 224x224); drops are counted. The labels
         face_gaze (pitch, yaw) become a unit vector (-cos p sin y, -sin p, -cos p cos y) and from it GazeGene's
         (yaw, pitch) as in RULE-T1.md. OUT_DIR/subjectNNNN.npz holds the crops as export_crops_video.py does, plus
         gaze (yaw, pitch rad), rank (position in the draw: selection and test people use rank < 600), cam and
         frame; OUT_DIR/manifest.json the counts per person.
split    RULE-T2.md: the people with labels sorted by sha256 of "eyegaze-t2:" + ID; the first 10 test, the next 5
         selection, the rest training. Writes OUT_DIR/split.json.
fake     a small archive with the layout of xgaze_224.tar.gz, for testing extract and the label check without the
         real one: the frames of a recorded session cut tight around the face (as ETH-XGaze's normalized patches),
         one h5 per person with face_patch, face_gaze, face_head_pose, frame_index, cam_index, plus a person without
         face_gaze and a file that is not an h5. face_gaze is the current teacher's own estimate on the frame (through
         GazeDinoEngine), turned into ETH-XGaze's convention, plus 2 deg of noise: the label check must pass on it,
         and fail on the sign of yaw with --flip.
"""
import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import cv2
import numpy as np

PAD = 64
DRAW, DRAW_EVAL = 1200, 600
GB = 1 << 30
MARGIN = 20 * GB          # RULE-T2.md
INTERNAL_MIN = 2 * GB     # the Mac mini's internal disk: below this everything stops
TMP, HOST = "/Volumes/ETH-XGaze-tmp", "/Volumes/HARD DISK"
MEMBER = re.compile(r"(?:^|/)(subject\d{4})\.h5$")


def toGazeGene(face_gaze):
    """ETH-XGaze (pitch, yaw) -> GazeGene (yaw, pitch) through the unit vector, as RULE-T2.md writes it."""
    p, y = face_gaze[:, 0].astype(np.float64), face_gaze[:, 1].astype(np.float64)
    x, yy, z = -np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)
    return np.column_stack([np.arctan2(x, -z), np.arctan2(-yy, np.hypot(x, z))]).astype(np.float32)


def fromGazeGene(angles):
    """The inverse, for the fake archive: GazeGene (yaw, pitch) -> ETH-XGaze (pitch, yaw)."""
    yaw, pitch = angles[:, 0], angles[:, 1]
    x, yy, z = np.cos(pitch) * np.sin(yaw), -np.sin(pitch), -np.cos(pitch) * np.cos(yaw)   # GazeGene's vector
    # ETH-XGaze: x = -cos p sin y, y = -sin p, z = -cos p cos y  ->  p = asin(-y), y = atan2(-x, -z)
    return np.column_stack([np.arcsin(-yy), np.arctan2(-x, -z)]).astype(np.float32)


def stream(archive):
    """(name, size, file object) of every tar member, reading the gzip once in a separate process."""
    gz = subprocess.Popen(["gzip", "-dc", str(archive)], stdout=subprocess.PIPE, bufsize=1 << 20)
    complete = False
    try:
        with tarfile.open(fileobj=gz.stdout, mode="r|") as tar:
            for member in tar:
                if member.isfile():
                    yield member.name, member.size, tar.extractfile(member)
        complete = True
    finally:                                 # a pass stopped early (space) leaves gzip writing: stop it
        if not complete:
            gz.kill()
        gz.stdout.close()
        if gz.wait() != 0 and complete:
            raise RuntimeError(f"gzip -dc exited with {gz.returncode}")


def person(cropper, h5path, subject):
    import h5py

    with h5py.File(h5path, "r") as h:
        if "face_gaze" not in h:
            return None, {"labels": False}
        n = len(h["face_gaze"])
        order = np.random.default_rng([42, int(subject[7:])]).permutation(n)[:DRAW]
        sortedIdx = np.sort(order)
        rows = {k: h[k][sortedIdx] for k in ("face_patch", "face_gaze", "cam_index", "frame_index") if k in h}
    where = {int(i): j for j, i in enumerate(sortedIdx)}
    counts = dict(sampled=0, no_face=0, edge=0, closed=0)
    jpegs, fields = [], []
    for rank, i in enumerate(order):
        j = where[int(i)]
        counts["sampled"] += 1
        patch = cv2.copyMakeBorder(rows["face_patch"][j], PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        status, crop, size, yaw, pitch = cropper(patch)
        if status != "ok":
            counts[status] += 1
            continue
        jpegs.append(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel())
        fields.append((rank, int(rows["cam_index"][j].ravel()[0]) if "cam_index" in rows else -1,
                       int(rows["frame_index"][j].ravel()[0]) if "frame_index" in rows else int(i),
                       size, yaw, pitch, *toGazeGene(rows["face_gaze"][j:j + 1])[0]))
    f = np.array(fields, np.float64).reshape(-1, 8)
    shard = dict(jpeg=np.concatenate(jpegs) if jpegs else np.zeros(0, np.uint8),
                 offsets=np.cumsum([0] + [len(x) for x in jpegs]).astype(np.int64),
                 rank=f[:, 0].astype(np.int16), cam=f[:, 1].astype(np.int16), frame=f[:, 2].astype(np.int32),
                 face_size=f[:, 3].astype(np.float32), yaw=f[:, 4].astype(np.float32), pitch=f[:, 5].astype(np.float32),
                 gaze=f[:, 6:8].astype(np.float32), **{k: np.int64(v) for k, v in counts.items()})
    return shard, {"labels": True, "frames": int(n), **counts, "kept": len(jpegs)}


def extract(args):
    from export_crops_video import Cropper

    out, tmp = Path(args.out), Path(args.tmp)
    out.mkdir(parents=True, exist_ok=True); tmp.mkdir(parents=True, exist_ok=True)
    internal = os.stat(Path.home()).st_dev
    for folder in (out, tmp):
        if os.stat(folder).st_dev == internal:
            raise SystemExit(f"{folder} is on the internal disk: use the HARD DISK")
    manifestPath = out / "manifest.json"
    manifest = json.loads(manifestPath.read_text()) if manifestPath.exists() else {}
    cropper = Cropper(args.n2ucore)
    for name, size, f in stream(args.archive):
        m = MEMBER.search(name)
        if not m:
            continue
        subject = m.group(1)
        if subject in manifest:
            continue
        need = 3 * size + MARGIN
        short = [f"{d}: {shutil.disk_usage(d).free / GB:.0f} GB free, needs {need / GB:.0f}"
                 for d in (tmp, args.host) if shutil.disk_usage(d).free < need]
        if shutil.disk_usage(Path.home()).free < INTERNAL_MIN:
            short.append(f"internal disk under {INTERNAL_MIN / GB:.0f} GB")
        if short:
            print(f"stop before {subject}: " + "; ".join(short), flush=True)
            break
        h5path = tmp / f"{subject}.h5"
        with open(h5path, "wb") as dst:
            shutil.copyfileobj(f, dst, 1 << 22)
        try:
            shard, info = person(cropper, h5path, subject)
        finally:
            h5path.unlink()
        if shard is not None:
            np.savez(out / f"{subject}.partial.npz", **shard)
            os.replace(out / f"{subject}.partial.npz", out / f"{subject}.npz")
        manifest[subject] = {"member": name, "bytes": size, **info}
        manifestPath.write_text(json.dumps(manifest, indent=1))
        print(subject, json.dumps(manifest[subject]), flush=True)
    cropper.close()
    done = [s for s, v in manifest.items() if v["labels"]]
    print(f"people with labels: {len(done)}, without: {len(manifest) - len(done)}")


def split(args):
    manifest = json.loads((Path(args.out) / "manifest.json").read_text())
    people = sorted((s for s, v in manifest.items() if v["labels"]),
                    key=lambda s: hashlib.sha256(f"eyegaze-t2:{s}".encode()).hexdigest())
    result = {"test": people[:10], "selection": people[10:15], "training": people[15:]}
    (Path(args.out) / "split.json").write_text(json.dumps(result, indent=1))
    print({k: len(v) for k, v in result.items()}, "test:", ",".join(result["test"]), "selection:", ",".join(result["selection"]))


def fake(args):
    import sys

    import h5py

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, args.n2ucore)
    from N2uCore.inference.gazedinoengine import GazeDinoEngine
    from tracking_landmarks import TrackingLandmarks

    engine = GazeDinoEngine(args.teacher)
    if not engine.load():
        raise SystemExit("cannot load the teacher")
    landmarks = TrackingLandmarks(args.n2ucore)
    session = Path(args.session)
    log = [json.loads(line) for line in open(session / "log.jsonl")]
    log = [r for r in log if r["t"] >= 0.7][::7]
    patches, labels = [], []
    rng = np.random.default_rng(0)
    for r in log:
        bgr = cv2.imread(str(session / "frames" / f"{r['i']:06d}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mesh = landmarks(rgb)
        s = engine.analyze(rgb, mesh, r["mono"] * 1e6) or {}
        if s.get("status") != "ok":
            continue
        h, w = bgr.shape[:2]   # tight square around the landmarks, as a normalized ETH-XGaze patch
        cx, cy = mesh[:, 0].mean() * w, mesh[:, 1].mean() * h
        half = 0.62 * max(np.ptp(mesh[:, 0]) * w, np.ptp(mesh[:, 1]) * h)
        x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
        x2, y2 = int(min(cx + half, w)), int(min(cy + half, h))
        patches.append(cv2.resize(bgr[y1:y2, x1:x2], (224, 224)))
        labels.append((s["yaw_rad"], s["pitch_rad"]))
    landmarks.close(); engine.close()
    eth = fromGazeGene(np.array(labels)) + rng.normal(0, math.radians(2), (len(labels), 2))
    if args.flip:
        eth[:, 1] = -eth[:, 1]
    per = len(patches) // args.people
    with tarfile.open(args.out, "w:gz") as tar:
        def add(name, data):
            info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
        add("xgaze_224/README.txt", b"fake archive for tests\n")
        for p in range(args.people + 1):
            buf = io.BytesIO()
            sl = slice(p * per, (p + 1) * per) if p < args.people else slice(0, per)
            with h5py.File(buf, "w") as h:
                h["face_patch"] = np.array(patches[sl], np.uint8)
                if p < args.people:          # the last person stands for an official test person: no labels
                    h["face_gaze"] = eth[sl].astype(np.float32)
                h["face_head_pose"] = np.zeros((len(h["face_patch"]), 2), np.float32)
                h["frame_index"] = np.arange(len(h["face_patch"]))[:, None]
                h["cam_index"] = (np.arange(len(h["face_patch"])) % 18)[:, None]
            folder = "train" if p < args.people else "test"
            add(f"xgaze_224/{folder}/subject{p:04d}.h5", buf.getvalue())
    print(f"{args.out}: {args.people} people with labels, 1 without, {per} patches each{' (yaw flipped)' if args.flip else ''}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    e = sub.add_parser("extract")
    e.add_argument("n2ucore"); e.add_argument("archive"); e.add_argument("out")
    e.add_argument("--tmp", default=TMP, help="temporary h5 files: an APFS image on the HARD DISK, never the internal disk")
    e.add_argument("--host", default=HOST, help="the disk that holds the --tmp image, checked for space too")
    s = sub.add_parser("split")
    s.add_argument("out")
    f = sub.add_parser("fake")
    f.add_argument("n2ucore"); f.add_argument("teacher"); f.add_argument("session"); f.add_argument("out")
    f.add_argument("--people", type=int, default=6); f.add_argument("--flip", action="store_true")
    args = ap.parse_args()
    {"extract": extract, "split": split, "fake": fake}[args.step](args)


if __name__ == "__main__":
    main()

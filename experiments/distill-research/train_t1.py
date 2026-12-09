"""T1 (RULE-T1.md): the teacher fine-tuned on GazeGene plus real faces with their true gaze labels.

    python train_t1.py check --teacher T.pt --rtgene_shards DIR --rtgene_labels DIR --people s000,s002,s014,...
    python train_t1.py train --teacher T.pt --dataset_dir GAZEGENE --mpii_crops DIR --mpii_labels DIR \
                             --rtgene_shards DIR --rtgene_labels DIR --out_dir OUT [--resume OUT/.../last.pt]

Runs from the eye-gaze training code (data/, models/), like distill_gaze_r1.py, whose shard reader it uses.

Labels, all in GazeGene's (yaw, pitch) in radians, yaw > 0 looking right, pitch > 0 looking up:
  MPIIFaceGaze  the direction from the face centre to the gaze target (eval_mpii.py); a crop pXX_NNNN.jpg of
                export_crops.py is line NNNN of pXX.txt.
  RT-GENE       label_combined.txt gives the head pose and the gaze, both [right, up] in radians, and the gaze is
                relative to the head (the conversion check found it: README.md, T1). Both become GazeGene angles
                (yaw = -right, pitch = up, the signs the check found) and the gaze direction is rotated by the head
                pose into the camera frame (r1stats.cameraGaze). A shard crop's frame number is the label's sequence number.

check  the conversion check of RULE-T1.md on the RT-GENE training people: the teacher on at most 1,000 crops per
       session (evenly spaced) against the converted labels; per axis the correlation, the slope of the calibration
       line (label = a + b * prediction, fitted on all crops) and the uncalibrated median angular error.
train  fine-tunes every layer from the teacher at 5e-6 (AdamW, cosine), each batch half GazeGene, half real faces
       drawn so that every training person weighs the same; augmentation of the eye-gaze datasets (the flip negates
       yaw). An epoch is --max_batches batches. After each epoch: the GazeGene validation error, and the mean
       calibrated error (r1stats.py, 16 frames, 20 draws) over the selection people s001 and s013, at most 1,000
       crops each, evenly spaced. Kept: the lowest selection error among epochs whose GazeGene error is at most the
       teacher's + 0.3 deg; a tie goes to the earlier epoch. Patience counts from the first eligible epoch. last.pt
       after every epoch, for --resume.
"""
import argparse
import csv
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

import r1stats
from distill_gaze_r1 import Jpegs, get_device, shard

TRAIN_PEOPLE = {"s000": "s000", "s002": "s002", "s014": "s002", "s007": "s007", "s008": "s008", "s010": "s010"}
SELECTION = ["s001", "s013"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["check", "train"])
    p.add_argument("--teacher", required=True)
    p.add_argument("--dataset_dir")
    p.add_argument("--max_subjects", type=int, default=50)      # as Run 3
    p.add_argument("--max_frames", type=int, default=200)
    p.add_argument("--mpii_crops")
    p.add_argument("--mpii_labels", help="folder with pXX/pXX.txt")
    p.add_argument("--rtgene_shards")
    p.add_argument("--rtgene_labels", help="folder with sNNN_glasses/label_combined.txt")
    p.add_argument("--people", default=",".join(TRAIN_PEOPLE))
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--max_batches", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out_dir", default=".")
    p.add_argument("--resume")
    return p.parse_args()


def rtgeneLabels(path):
    """{sequence number: (yaw, pitch)} of the camera-frame gaze in GazeGene's convention, from label_combined.txt."""
    rows = []
    for line in open(path):
        v = [float(t) for t in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", line)]
        if len(v) >= 5:
            rows.append(v)
    v = np.array(rows)
    angles = r1stats.cameraGaze(np.c_[-v[:, 1], v[:, 2]], np.c_[-v[:, 3], v[:, 4]])
    return {int(n): tuple(a) for n, a in zip(v[:, 0], angles)}


def rtgene(shards, labels, session, at_most=None):
    """(JPEG crops, labels) of a session's shard, the crops that have a label, in frame order."""
    z = np.load(Path(shards) / f"{session}.npz")
    lab = rtgeneLabels(Path(labels) / f"{session}_glasses" / "label_combined.txt")
    keep = [i for i in range(len(z["frame"])) if int(z["frame"][i]) in lab]
    if at_most:
        keep = [keep[i] for i in r1stats.evenlySpaced(len(keep), at_most)]
    return shard(Path(shards) / f"{session}.npz", keep), np.array([lab[int(z["frame"][i])] for i in keep], np.float32)


def mpii(crops, labels):
    """(paths, labels, people) of the MPIIFaceGaze crops pXX_NNNN.jpg."""
    lines = {}
    paths, out, people = [], [], []
    for p in sorted(Path(crops).glob("p[0-9][0-9]_*.jpg")):
        subject, n = p.stem.split("_")
        if subject not in lines:
            lines[subject] = [l.split() for l in open(Path(labels) / subject / f"{subject}.txt")]
        l = lines[subject][int(n)]
        x, y, z = np.array(l[24:27], float) - np.array(l[21:24], float)
        paths.append(str(p))
        out.append((math.atan2(x, -z), math.atan2(-y, math.hypot(x, z))))
        people.append(subject)
    return paths, np.array(out, np.float32), people


def load(path, device):
    from models.gaze_model import GazeDINO

    model = GazeDINO(backbone="dinov2_vitb14", dropout=0.3)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"])
    return model.to(device)


@torch.no_grad()
def predict(model, dataset, device, batch_size=64):
    model.eval()
    return torch.cat([model(x.to(device)).float().cpu()
                      for x, _ in DataLoader(dataset, batch_size=batch_size)]).numpy()


def check(args):
    from data.gaze_dataset import GazeDataset

    device = get_device()
    teacher = load(args.teacher, device)
    print("session  crops  corr yaw  corr pitch  slope yaw  slope pitch  median deg (uncalibrated)")
    byPerson = {}
    for session in args.people.split(","):
        items, true = rtgene(args.rtgene_shards, args.rtgene_labels, session, at_most=1000)
        pred = predict(teacher, GazeDataset(Jpegs(items), true), device)
        byPerson.setdefault(TRAIN_PEOPLE.get(session, session), []).append((pred, true))
        row(session, pred, true)
    print("per person (sessions together):")
    for person, parts in byPerson.items():
        row(person, np.concatenate([p for p, _ in parts]), np.concatenate([t for _, t in parts]))


def row(name, pred, true):
    corr = [np.corrcoef(pred[:, a], true[:, a])[0, 1] for a in (0, 1)]
    slope = [np.polyfit(pred[:, a], true[:, a], 1)[0] for a in (0, 1)]
    median = np.median(r1stats.angularError(pred, true))
    print(f"{name}    {len(true):5d}  {corr[0]:+8.2f}  {corr[1]:+10.2f}  {slope[0]:9.2f}  {slope[1]:11.2f}  {median:8.2f}")


def train(args):
    from data.gaze_dataset import GazeDataset, LazyGazeDataset
    from data.gazegene_loader import load_gazegene
    from models.gaze_model import angular_loss

    device = get_device()
    p_train, p_val, y_train, y_val = load_gazegene(args.dataset_dir, max_subjects=args.max_subjects,
                                                   max_frames_per_camera=args.max_frames, lazy=True)
    half = args.batch_size // 2
    synthetic = DataLoader(LazyGazeDataset(p_train, y_train, augment=True), batch_size=half, shuffle=True,
                           num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    val = DataLoader(LazyGazeDataset(p_val, y_val, augment=False), batch_size=64, num_workers=args.workers,
                     persistent_workers=args.workers > 0)

    paths, labels, owners = mpii(args.mpii_crops, args.mpii_labels)
    parts = [LazyGazeDataset(paths, labels, augment=True)]
    for session in args.people.split(","):
        items, lab = rtgene(args.rtgene_shards, args.rtgene_labels, session)
        parts.append(GazeDataset(Jpegs(items), lab, augment=True))
        owners += [TRAIN_PEOPLE[session]] * len(items)
    counts = {p: owners.count(p) for p in set(owners)}
    real = DataLoader(ConcatDataset(parts), batch_size=half, num_workers=0, drop_last=True,
                      sampler=WeightedRandomSampler([1 / counts[p] for p in owners], len(owners)))
    selection = []
    for session in SELECTION:
        items, lab = rtgene(args.rtgene_shards, args.rtgene_labels, session, at_most=1000)
        selection.append((session, GazeDataset(Jpegs(items), lab), lab))
    print(f"[T1] GazeGene train {len(p_train)}, val {len(p_val)}; real: {len(owners)} crops of {len(counts)} people "
          f"({', '.join(f'{p} {n}' for p, n in sorted(counts.items()))}); selection "
          + ", ".join(f"{s} {len(l)}" for s, _, l in selection), flush=True)

    def forever(loader):
        while True:
            yield from loader

    def validate(model):
        model.eval()
        err, n = 0.0, 0
        with torch.no_grad():
            for x, y in val:
                err += angular_loss(model(x.to(device)), y.to(device)).item() * len(x)
                n += len(x)
        errors = []
        for session, dataset, true in selection:
            pred = predict(model, dataset, device)
            errors.append(r1stats.calibratedError(pred, true, r1stats.calibrationDraws("rtgene-t1sel", session, len(true)))[0])
        return math.degrees(err / n), float(np.mean(errors)), errors

    model = load(args.teacher, device)
    model.unfreeze_backbone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    state = torch.load(args.resume, map_location="cpu") if args.resume else None
    run = state["run"] if state else time.strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) / f"t1_{run}"
    out.mkdir(parents=True, exist_ok=True)
    if state:
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, bestEpoch, noImprove, teacherVal = (state["epoch"] + 1, state["best"], state["best_epoch"],
                                                         state["no_improve"], state["teacher_val"])
        noImprove = noImprove if bestEpoch else 0  # runs of 2026-11-30 counted epochs before any eligible one
        print(f"[T1] resumed after epoch {state['epoch']}", flush=True)
    else:
        teacherVal, sel, per = validate(model)
        start, best, bestEpoch, noImprove = 1, float("inf"), 0, 0
        print(f"[T1] teacher: GazeGene val {teacherVal:.2f} deg, selection {sel:.2f} deg "
              f"({' / '.join(f'{e:.2f}' for e in per)})", flush=True)
    limit = teacherVal + 0.3
    log = open(out / "training_log.csv", "a", newline="")
    writer = csv.writer(log)
    syntheticBatches, realBatches = forever(synthetic), forever(real)
    for epoch in range(start, args.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for _ in range(args.max_batches):
            xs, ys = next(syntheticBatches)
            xr, yr = next(realBatches)
            x, y = torch.cat([xs, xr]).to(device), torch.cat([ys, yr]).to(device)
            loss = angular_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item()
        scheduler.step()
        gg, sel, per = validate(model)
        eligible = gg <= limit
        line = (f"  ep {epoch:03d}/{args.epochs}  loss {math.degrees(total / args.max_batches):.2f} deg  |  "
                f"GazeGene val {gg:.2f} deg{'' if eligible else ' (not eligible)'}  selection {sel:.2f} deg "
                f"({' / '.join(f'{e:.2f}' for e in per)})  lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")
        print(line, flush=True)
        writer.writerow([epoch, total / args.max_batches, gg, sel, *per, int(eligible), time.time() - t0])
        log.flush()
        if eligible and sel < best:
            best, bestEpoch, noImprove = sel, epoch, 0
            torch.save({"epoch": epoch, "val_err_deg": gg, "selection_deg": sel, "model": model.state_dict()},
                       out / "best.pt")
            print(f"  best T1 saved (selection {sel:.2f} deg, GazeGene {gg:.2f} deg)", flush=True)
        elif bestEpoch:  # patience counts from the first eligible epoch
            noImprove += 1
        torch.save({"run": run, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best": best, "best_epoch": bestEpoch,
                    "no_improve": noImprove, "teacher_val": teacherVal}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        if noImprove >= args.patience:
            print(f"  early stop: no improvement for {args.patience} epochs", flush=True)
            break
    print(f"[T1] best: epoch {bestEpoch}, selection {best:.2f} deg -> {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    args = parse_args()
    check(args) if args.step == "check" else train(args)

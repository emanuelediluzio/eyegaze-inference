"""T2 (RULE-T2.md): the teacher fine-tuned on GazeGene plus MPIIFaceGaze, RT-GENE and ETH-XGaze with true labels.

    python train_t2.py check --teacher T.pt --eth_shards DIR
    python train_t2.py train --teacher T.pt --dataset_dir GAZEGENE --mpii_crops DIR --mpii_labels DIR \\
                             --rtgene_shards DIR --rtgene_labels DIR --eth_shards DIR \\
                             --sessions_root DIR --sessions_json sessions-t2.json --n2ucore DIR --n2u_python PYTHON \\
                             --out_dir OUT [--resume OUT/.../last.pt]

Runs from the eye-gaze training code (data/, models/), like train_t1.py, whose data readers it uses.

check  the label check of RULE-T1.md on 5 ETH-XGaze training people (the first 5 of split.json "training"): the
       teacher on at most 1,000 crops each against the converted labels (eth_xgaze.py); per axis the correlation,
       the calibration slope and the uncalibrated median error. Must pass: same sign, slope 0.5-2, median < 20 deg.
train  T1's recipe (train_t1.py) with the changes of RULE-T2.md:
         - the real half of each batch gives a third of its weight to each of MPIIFaceGaze, RT-GENE and ETH-XGaze
           (training people of split.json, every crop), every person of a dataset weighing the same;
         - box scale jitter on every training image, GazeGene included: the 224 crops are already cut, so the box
           change is done on the crop, a zoom about the centre by a factor 1/s, s log-uniform in [0.80, 1.25], and a
           shift of up to 5% of the side; beyond the crop the edge pixels are repeated;
         - selection error: the mean calibrated error over s001, s013 (at most 1,000 crops) and the 5 ETH-XGaze
           selection people (their crops of rank < 600), each person weighing the same;
         - after each epoch, the selection sessions of sessions-t2.json: the epoch's weights go through
           extract_session.py (every 3rd frame) and eval_sessions_t2.py, in the N2uCore python (--n2u_python), against
           the teacher's angles of the same frames (computed once, at the start);
         - eligible: GazeGene val <= teacher's + 0.3 deg, no session column ratio above 1.10, distance shift D ratio
           <= 1 on the new selection sessions. Kept: the lowest selection error among eligible epochs; a tie goes to the
           earlier epoch. Patience 8, counted from the first eligible epoch.
"""
import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

import r1stats
from distill_gaze_r1 import Jpegs, get_device, shard
from train_t1 import SELECTION, TRAIN_PEOPLE, load, mpii, predict, row, rtgene

HERE = Path(__file__).resolve().parent
SCALE = (0.80, 1.25)
SHIFT = 0.05


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["check", "train"])
    p.add_argument("--teacher", required=True)
    p.add_argument("--dataset_dir")
    p.add_argument("--max_subjects", type=int, default=50)
    p.add_argument("--max_frames", type=int, default=200)
    p.add_argument("--mpii_crops")
    p.add_argument("--mpii_labels")
    p.add_argument("--rtgene_shards")
    p.add_argument("--rtgene_labels")
    p.add_argument("--people", default=",".join(TRAIN_PEOPLE))
    p.add_argument("--eth_shards")
    p.add_argument("--sessions_root")
    p.add_argument("--sessions_json")
    p.add_argument("--n2ucore")
    p.add_argument("--n2u_python")
    p.add_argument("--session_stride", type=int, default=3)
    p.add_argument("--experiments", default=str(HERE.parent),
                   help="the experiments folder (head-adaptation/extract_session.py, distill-research/eval_sessions_t2.py)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--max_batches", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out_dir", default=".")
    p.add_argument("--resume")
    return p.parse_args()


def ethSplit(shards):
    return json.loads((Path(shards) / "split.json").read_text())


def eth(shards, person, evaluation=False, at_most=None):
    """(JPEG crops, labels) of an ETH-XGaze person; for selection and test only the crops of rank < 600."""
    z = np.load(Path(shards) / f"{person}.npz")
    keep = np.flatnonzero(z["rank"] < 600) if evaluation else np.arange(len(z["rank"]))
    if at_most:
        keep = keep[r1stats.evenlySpaced(len(keep), at_most)]
    return shard(Path(shards) / f"{person}.npz", keep), z["gaze"][keep].astype(np.float32)


class Jitter(Dataset):
    """Box scale jitter on a dataset of 224 crops (tensor, label): zoom about the centre and shift, edges repeated."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        s = math.exp(np.random.uniform(math.log(SCALE[0]), math.log(SCALE[1])))     # box side x s
        dx, dy = np.random.uniform(-SHIFT, SHIFT, 2) * 2                             # grid units: side = 2
        theta = torch.tensor([[s, 0, dx], [0, s, dy]], dtype=torch.float32)[None]
        grid = F.affine_grid(theta, (1, *x.shape), align_corners=False)
        return F.grid_sample(x[None], grid, padding_mode="border", align_corners=False)[0], y


def check(args):
    from data.gaze_dataset import GazeDataset

    device = get_device()
    teacher = load(args.teacher, device)
    people = ethSplit(args.eth_shards)["training"][:5]
    print("person       crops  corr yaw  corr pitch  slope yaw  slope pitch  median deg (uncalibrated)")
    failed = []
    for person in people:
        items, true = eth(args.eth_shards, person, at_most=1000)
        pred = predict(teacher, GazeDataset(Jpegs(items), true), device)
        row(person, pred, true)
        corr = [np.corrcoef(pred[:, a], true[:, a])[0, 1] for a in (0, 1)]
        slope = [np.polyfit(pred[:, a], true[:, a], 1)[0] for a in (0, 1)]
        median = np.median(r1stats.angularError(pred, true))
        if min(corr) <= 0 or not all(0.5 <= b <= 2 for b in slope) or median >= 20:
            failed.append(person)
    print("label check " + ("passes" if not failed else f"FAILS on {', '.join(failed)}"))


class Sessions:
    """The selection sessions, evaluated through the N2uCore engine in its own python, as Iride runs the model."""

    def __init__(self, args, out):
        self.args, self.out = args, out
        frozen = json.loads(Path(args.sessions_json).read_text())
        self.sessions = [e["session"] for e in frozen if e["split"] == "selection"]

    def angles(self, checkpoint, name):
        for s in self.sessions:
            if name == "t2sel_teacher.npz" and (Path(self.args.sessions_root) / s / name).exists():
                continue
            subprocess.run([self.args.n2u_python, str(Path(self.args.experiments) / "head-adaptation" / "extract_session.py"),
                            self.args.n2ucore, str(checkpoint), str(Path(self.args.sessions_root) / s),
                            "--stride", str(self.args.session_stride), "--out", name],
                           check=True, stdout=subprocess.DEVNULL)

    def ratios(self, model):
        """{column: ratio to the teacher} of the epoch's weights (model state dict)."""
        checkpoint = self.out / "epoch_sessions.pt"
        torch.save({"model": model}, checkpoint)
        self.angles(checkpoint, "t2sel_epoch.npz")
        result = self.out / "epoch_sessions.json"
        subprocess.run([self.args.n2u_python, str(Path(self.args.experiments) / "distill-research" / "eval_sessions_t2.py"), self.args.n2ucore,
                        self.args.sessions_root, self.args.sessions_json, "--split", "selection",
                        "--models", "teacher=t2sel_teacher.npz,t2=t2sel_epoch.npz", "--json", str(result)],
                       check=True, stdout=subprocess.DEVNULL)
        return json.loads(result.read_text())["ratios"]["t2"]


def train(args):
    from data.gaze_dataset import GazeDataset, LazyGazeDataset
    from data.gazegene_loader import load_gazegene
    from models.gaze_model import angular_loss

    device = get_device()
    p_train, p_val, y_train, y_val = load_gazegene(args.dataset_dir, max_subjects=args.max_subjects,
                                                   max_frames_per_camera=args.max_frames, lazy=True)
    half = args.batch_size // 2
    synthetic = DataLoader(Jitter(LazyGazeDataset(p_train, y_train, augment=True)), batch_size=half, shuffle=True,
                           num_workers=args.workers, drop_last=True, persistent_workers=args.workers > 0)
    val = DataLoader(LazyGazeDataset(p_val, y_val, augment=False), batch_size=64, num_workers=args.workers,
                     persistent_workers=args.workers > 0)

    paths, labels, owners = mpii(args.mpii_crops, args.mpii_labels)
    datasets = ["mpii"] * len(owners)
    parts = [LazyGazeDataset(paths, labels, augment=True)]
    for session in args.people.split(","):
        items, lab = rtgene(args.rtgene_shards, args.rtgene_labels, session)
        parts.append(GazeDataset(Jpegs(items), lab, augment=True))
        owners += [TRAIN_PEOPLE[session]] * len(items); datasets += ["rtgene"] * len(items)
    split = ethSplit(args.eth_shards)
    for person in split["training"]:
        items, lab = eth(args.eth_shards, person)
        parts.append(GazeDataset(Jpegs(items), lab, augment=True))
        owners += [person] * len(items); datasets += ["eth"] * len(items)
    counts = {p: owners.count(p) for p in set(owners)}
    peopleIn = {d: len({p for p, dd in zip(owners, datasets) if dd == d}) for d in set(datasets)}
    weights = [1 / (3 * peopleIn[d] * counts[p]) for p, d in zip(owners, datasets)]   # a third per dataset
    real = DataLoader(Jitter(ConcatDataset(parts)), batch_size=half, num_workers=0, drop_last=True,
                      sampler=WeightedRandomSampler(weights, len(owners)))
    selection = []
    for session in SELECTION:
        items, lab = rtgene(args.rtgene_shards, args.rtgene_labels, session, at_most=1000)
        selection.append((session, "rtgene-t1sel", GazeDataset(Jpegs(items), lab), lab))
    for person in split["selection"]:
        items, lab = eth(args.eth_shards, person, evaluation=True)
        selection.append((person, "eth-t2sel", GazeDataset(Jpegs(items), lab), lab))
    print(f"[T2] GazeGene train {len(p_train)}, val {len(p_val)}; real: {len(owners)} crops, people "
          + ", ".join(f"{d} {n}" for d, n in sorted(peopleIn.items())) + "; selection "
          + ", ".join(f"{s} {len(l)}" for s, _, _, l in selection), flush=True)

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
        for person, key, dataset, true in selection:
            pred = predict(model, dataset, device)
            errors.append(r1stats.calibratedError(pred, true, r1stats.calibrationDraws(key, person, len(true)))[0])
        return math.degrees(err / n), float(np.mean(errors)), errors

    model = load(args.teacher, device)
    model.unfreeze_backbone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    state = torch.load(args.resume, map_location="cpu") if args.resume else None
    run = state["run"] if state else time.strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir) / f"t2_{run}"
    out.mkdir(parents=True, exist_ok=True)
    sessions = Sessions(args, out)
    sessions.angles(args.teacher, "t2sel_teacher.npz")
    if state:
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best, bestEpoch, noImprove, teacherVal = (state["epoch"] + 1, state["best"], state["best_epoch"],
                                                         state["no_improve"], state["teacher_val"])
        print(f"[T2] resumed after epoch {state['epoch']}", flush=True)
    else:
        teacherVal, sel, per = validate(model)
        start, best, bestEpoch, noImprove = 1, float("inf"), 0, 0
        print(f"[T2] teacher: GazeGene val {teacherVal:.2f} deg, selection {sel:.2f} deg "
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
        ratios = sessions.ratios(model.state_dict())
        worst = max((v, c) for c, v in ratios.items() if c != "D")
        eligible = gg <= limit and worst[0] <= 1.10 and ratios.get("D", 0) <= 1.0
        line = (f"  ep {epoch:03d}/{args.epochs}  loss {math.degrees(total / args.max_batches):.2f} deg  |  "
                f"GazeGene val {gg:.2f} deg  selection {sel:.2f} deg ({' / '.join(f'{e:.2f}' for e in per)})  "
                f"sessions worst {worst[1]} x{worst[0]:.2f}, D x{ratios.get('D', float('nan')):.2f}"
                f"{'' if eligible else '  (not eligible)'}  lr {scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")
        print(line, flush=True)
        writer.writerow([epoch, total / args.max_batches, gg, sel, *per, json.dumps(ratios), int(eligible), time.time() - t0])
        log.flush()
        if eligible and sel < best:
            best, bestEpoch, noImprove = sel, epoch, 0
            torch.save({"epoch": epoch, "val_err_deg": gg, "selection_deg": sel, "sessions": ratios,
                        "model": model.state_dict()}, out / "best.pt")
            print(f"  best T2 saved (selection {sel:.2f} deg, GazeGene {gg:.2f} deg)", flush=True)
        elif bestEpoch:
            noImprove += 1
        torch.save({"run": run, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "best": best, "best_epoch": bestEpoch,
                    "no_improve": noImprove, "teacher_val": teacherVal}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(out / "last.pt")
        if noImprove >= args.patience:
            print(f"  early stop: no improvement for {args.patience} epochs", flush=True)
            break
    print(f"[T2] best: epoch {bestEpoch}, selection {best:.2f} deg -> {out / 'best.pt'}"
          if bestEpoch else "[T2] no eligible epoch: T2 fails (RULE-T2.md)", flush=True)


if __name__ == "__main__":
    args = parse_args()
    check(args) if args.step == "check" else train(args)

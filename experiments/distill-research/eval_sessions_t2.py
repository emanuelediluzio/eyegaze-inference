"""Session measures and criteria 4 and 5 of RULE-T2.md, from the angles of extract_session.py.

    python eval_sessions_t2.py N2UCORE_DIR SESSIONS_ROOT sessions-t2.json --models teacher=A.npz,t2=B.npz,t1=C.npz \
                               [--base teacher] [--split test] [--json OUT.json]

Per model and session, as compare_models.py: N2uCore's ScreenCalibration on the 16 targets, its leave-one-out
error (cv), then per phase the error of the median point of each check target (from 0.7 s), in screen px, and the
distance shift D: the mean over the 9 targets of the distance between the median points of "far" and of "near".
Then, against the base model: per session and column the ratio model / base; a person's ratio is the geometric
mean over their sessions of the split, a column's the geometric mean over people. Criterion 4: no column above
1.10; criterion 5: D at most 1.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "head-adaptation"))
from adapt_sessions import IMAGE_W, SETTLED, polyPoint  # noqa: E402

ORDER = ("cv", "still", "back", "left", "closer", "down", "far", "near", "turn", "still_end", "D")
LIMIT, D_LIMIT = 1.10, 1.0


def medians(D, G, C, W, H, ph):
    """{target: median screen point} of a phase, with the target positions."""
    out = {}
    for target in np.unique(D["k"][D["phase"] == ph]):
        rows = np.flatnonzero((D["phase"] == ph) & (D["k"] == target) & D["ok"] & (D["t"] >= SETTLED))
        if len(rows) >= 3:
            out[int(target)] = (np.median(np.clip(polyPoint(G[rows], C), 0, [W - 1, H - 1]), 0),
                                np.array([D["x"][rows[0]], D["y"][rows[0]]]))
    return out


def evaluate(D, ScreenCalibration, drop_phases=()):
    """{column: px} of one model on one session (D only when the session has far and near)."""
    drop = set(drop_phases)
    W, H = (int(v) for v in D["screen"])
    G = np.column_stack([D["yaw"], D["pitch"], D["iris"]])
    head = np.column_stack([D["eye_center"] / IMAGE_W, D["eye_span"] / IMAGE_W])
    cal = ScreenCalibration()
    cal.begin(W, H)
    for target in range(16):
        rows = np.flatnonzero((D["phase"] == "calib") & (D["k"] == target))
        cal.target(D["x"][rows[0]], D["y"][rows[0]], D["mono"][rows[0]] - D["t"][rows[0]])
        for i in rows[D["ok"][rows]]:
            cal.feed(G[i].tolist(), D["mono"][i], head[i].tolist())
        cal.finishTarget()
    res = {"cv": cal.fit()["cv_error_px"]}
    C = cal.calibration()
    points = {}
    for ph in dict.fromkeys(D["phase"]):
        if ph == "calib" or ph in drop:
            continue
        points[ph] = medians(D, G, C, W, H, ph)
        res[ph] = float(np.mean([np.linalg.norm(p - s) for p, s in points[ph].values()]))
    if "far" in points and "near" in points:
        both = sorted(set(points["far"]) & set(points["near"]))
        res["D"] = float(np.mean([np.linalg.norm(points["far"][k][0] - points["near"][k][0]) for k in both]))
    return res


def aggregate(perSession, people, base):
    """{model: {column: ratio}}: per session model / base, geometric mean per person, then over people."""
    out = {}
    for model in perSession:
        out[model] = {}
        for col in ORDER:
            personLogs = []
            for person in sorted(set(people.values())):
                logs = [np.log(perSession[model][s][col] / perSession[base][s][col]) for s in people
                        if people[s] == person and col in perSession[model][s] and perSession[base][s].get(col)]
                if logs:
                    personLogs.append(np.mean(logs))
            if personLogs:
                out[model][col] = float(np.exp(np.mean(personLogs)))
    return out


def gate(ratios):
    """(criterion 4 passes, criterion 5 passes, failing columns) for one model's aggregated ratios."""
    bad = [c for c in ORDER if c != "D" and ratios.get(c, 0) > LIMIT]
    return not bad, ratios.get("D", 0) <= D_LIMIT, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n2ucore")
    ap.add_argument("root")
    ap.add_argument("frozen")
    ap.add_argument("--models", required=True, help="name=npz,name=npz (npz inside each session folder)")
    ap.add_argument("--base", default="teacher")
    ap.add_argument("--split", default="test")
    ap.add_argument("--json", help="also write the px and the ratios here (train_t2.py reads it)")
    args = ap.parse_args()
    sys.path.insert(0, args.n2ucore)
    from N2uCore.inference.screengaze import ScreenCalibration

    models = dict(m.split("=") for m in args.models.split(","))
    entries = [e for e in json.loads(Path(args.frozen).read_text()) if e["split"] == args.split]
    people = {e["session"]: e["person"] for e in entries}
    perSession = {m: {} for m in models}
    print(f"{'session':34s}{'model':10s}" + "".join(f"{c:>10s}" for c in ORDER) + "   (px)")
    for e in entries:
        for m, npz in models.items():
            r = evaluate(dict(np.load(Path(args.root) / e["session"] / npz)), ScreenCalibration,
                         drop_phases=e.get("drop_phases", ()))
            perSession[m][e["session"]] = r
            print(f"{e['session'][:33]:34s}{m:10s}" + "".join(f"{r[c]:10.0f}" if c in r else f"{'-':>10s}" for c in ORDER))
    ratios = aggregate(perSession, people, args.base)
    print(f"\nratio to {args.base}, geometric mean per person then over {len(set(people.values()))} people ({args.split})")
    for m, r in ratios.items():
        c4, c5, bad = gate(r)
        print(f"{m:10s}" + "".join(f"{r[c]:10.2f}" if c in r else f"{'-':>10s}" for c in ORDER)
              + ("" if m == args.base else f"   criterion 4 {'passes' if c4 else 'fails: ' + ','.join(bad)}, "
                                           f"criterion 5 {'passes' if c5 else 'fails'}"))
    if args.json:
        Path(args.json).write_text(json.dumps({"px": perSession, "ratios": ratios}, indent=1))


if __name__ == "__main__":
    main()

"""The recorded sessions of RULE-T2.md: quality check, split and freeze. No model is involved.

    python sessions_t2.py qc N2UCORE_DIR SESSION_DIR [SESSION_DIR ...] [--drop-phases down]
    python sessions_t2.py label N2UCORE_DIR SESSION_DIR [SESSION_DIR ...]
    python sessions_t2.py freeze SESSION_DIR [SESSION_DIR ...] --core P01,P02 --old OLD_DIR,OLD_DIR --out sessions-t2.json

RULE-T2-A1.md (written before any model saw a new session) changes three things, applied here: the far/near check is
the span between the two (far - near >= 5 cm) instead of 8 cm each from calib; sessions of the web recorder
(gaze-recorder-web) are admitted; a core person may lack B, C or B'.

qc      for every session (record_session.py: frames/, log.jsonl, session.json; or the 2026-11-07 record.py layout
        with screen.json), on every 3rd settled frame (t >= 0.7 s) of every phase: the share of frames with a face
        (the tracking FaceLandmarker), the frame rate (frames over the targets' recorded time), and the median head
        distance and yaw from the FaceLandmarker matrix (as session_t1.py). Written to SESSION_DIR/qc.json; the
        checks of RULE-T2.md and RULE-T2-A1.md are printed. Configuration C needs the qc.json of the same person's A, so qc A first
        or run them together.
label   the head distance (cm) and yaw (deg) of every frame, measured as in qc: SESSION_DIR/labels.jsonl (one line
        per frame of log.jsonl: i, phase, k, face, distance_cm, yaw_deg) and SESSION_DIR/distances.json (per phase:
        median distance and yaw, shift from calib). The distance assumes an average face: 10-15% off between people,
        the shifts within a session are reliable.
freeze  the split of RULE-T2.md over the sessions that pass the check:
          core people (--core)  A and the first B: selection; C and a B recorded on a later day than that B: test;
                                the ones missing are listed (RULE-T2-A1.md)
          other people          every passing session: test (a C without an A of the same person counts as other)
          --old                 sessions 2 and 3 of 2026-11-07: selection
        with the sha256 of log.jsonl and session.json (screen.json for the old ones), to commit before ETH-XGaze is
        opened. Each entry also carries the measured median distance per phase and the far-near span.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking_landmarks import TrackingLandmarks  # noqa: E402

SETTLED, STRIDE = 0.7, 3
MIN_FACE, MIN_FPS = 0.90, 10
MIN_SPAN_CM, MIN_TURN_DEG, C_OVER_A = 5, 8, 1.25      # span: RULE-T2-A1.md (was 8 cm each way in RULE-T2.md)
CONFIG = {"laptop": "A", "external": "B", "far65": "C", "other": "other", "phone": "phone", "tablet": "tablet"}   # phone, tablet: web recorder


def pose(M):
    """Yaw (deg) and distance (cm) of the FaceLandmarker head matrix, as session_t1.py."""
    R = M[:3, :3]
    return np.degrees(np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))), -M[2, 3]


def meta(session):
    s = Path(session)
    if (s / "session.json").exists():
        return json.loads((s / "session.json").read_text())
    screen = json.loads((s / "screen.json").read_text())   # record.py of 2026-11-07
    return {"person": "P01", "config": "old", "date": "20261107", "w": screen["w"], "h": screen["h"]}


def measure(session, landmarks):
    s = Path(session)
    log = [json.loads(line) for line in open(s / "log.jsonl")]
    phases = list(dict.fromkeys(r["phase"] for r in log))
    out = {}
    for ph in phases:
        rows = [r for r in log if r["phase"] == ph]
        seconds = sum(max(r["t"] for r in rows if r["k"] == k) for k in {r["k"] for r in rows})
        sample = [r for r in rows if r["t"] >= SETTLED][::STRIDE]
        found, yaw, dist = 0, [], []
        for r in sample:
            mesh, M = landmarks.detect(cv2.cvtColor(cv2.imread(str(s / "frames" / f"{r['i']:06d}.jpg")), cv2.COLOR_BGR2RGB))
            if mesh.any():
                found += 1
            if M is not None:
                y, d = pose(M)
                yaw.append(y); dist.append(d)
        out[ph] = {"frames": len(rows), "fps": len(rows) / max(seconds, 1e-6), "face": found / max(len(sample), 1),
                   "sampled": len(sample), "yaw_deg": float(np.median(yaw)) if yaw else None,
                   "distance_cm": float(np.median(dist)) if dist else None}
    return out


def checks(m, phases, aDistance, drop_phases=()):
    """(passed, list of failures) of RULE-T2.md for one session."""
    drop = set(drop_phases)
    anchors = {"calib", "far", "near", "turn"}
    if drop & anchors:
        return False, [f"cannot drop anchor phases: {sorted(drop & anchors)}"]
    fail = [f"{ph}: face {v['face']:.0%}" for ph, v in phases.items() if ph not in drop and v["face"] < MIN_FACE]
    fail += [f"{ph}: {v['fps']:.1f} fps" for ph, v in phases.items() if ph not in drop and v["fps"] < MIN_FPS]
    if m.get("config") != "old":
        calib = phases["calib"]
        far, near = (phases.get(ph, {}).get("distance_cm") for ph in ("far", "near"))
        span = None if far is None or near is None else far - near
        if span is None or span < MIN_SPAN_CM:
            fail.append(f"far - near: {span if span is None else round(span, 1)} cm (needs {MIN_SPAN_CM})")
        turn = None if phases.get("turn", {}).get("yaw_deg") is None else abs(phases["turn"]["yaw_deg"] - calib["yaw_deg"])
        if turn is None or turn < MIN_TURN_DEG:
            fail.append(f"turn: {turn if turn is None else round(turn, 1)} deg (needs {MIN_TURN_DEG})")
        if m["config"] == "far65" and aDistance is not None and calib["distance_cm"] < C_OVER_A * aDistance:
            fail.append(f"C: calib {calib['distance_cm']:.0f} cm < {C_OVER_A} x A {aDistance:.0f} cm")
    return not fail, fail


def qc(args):
    landmarks = TrackingLandmarks(args.n2ucore, matrices=True)
    results = {}
    for s in args.sessions:
        results[s] = (meta(s), measure(s, landmarks))
    landmarks.close()
    for s in args.sessions:   # A of each person, from this run or an earlier qc.json
        for other in Path(s).parent.iterdir():
            q = other / "qc.json"
            if str(other) not in results and q.exists():
                d = json.loads(q.read_text())
                results[str(other)] = (d["meta"], d["phases"])
    print("session                          phase      frames  fps  face  dist cm  yaw deg")
    drop = sorted({p.strip() for p in args.drop_phases.split(",") if p.strip()})
    for s in args.sessions:
        m, phases = results[s]
        aRuns = [ph["calib"]["distance_cm"] for mm, ph in results.values()
                 if mm.get("person") == m.get("person") and mm.get("config") == "laptop" and ph["calib"]["distance_cm"]]
        passed, fail = checks(m, phases, np.median(aRuns) if aRuns else None, drop_phases=drop)
        if m.get("config") == "far65" and not aRuns:
            fail.append("C without an A of the same person: counts as other")
        for ph, v in phases.items():
            tag = " [dropped]" if ph in drop else ""
            print(f"{Path(s).name[:32]:32s} {ph:9s} {v['frames']:6d} {v['fps']:4.0f} {v['face']:5.0%} "
                  f"{v['distance_cm'] or float('nan'):8.1f} {v['yaw_deg'] or float('nan'):8.1f}{tag}")
        print(f"  -> {'PASS' if passed else 'FAIL'}" + ("" if not fail else ": " + "; ".join(fail)))
        out_qc = {"meta": m, "phases": phases, "passed": passed, "failures": fail,
                  "c_counts_as_other": m.get("config") == "far65" and not aRuns}
        if drop:
            out_qc["drop_phases"] = drop
        (Path(s) / "qc.json").write_text(json.dumps(out_qc, indent=1))


def label(args):
    landmarks = TrackingLandmarks(args.n2ucore, matrices=True)
    for session in args.sessions:
        s = Path(session)
        log = [json.loads(line) for line in open(s / "log.jsonl")]
        rows = []
        for r in log:
            mesh, M = landmarks.detect(cv2.cvtColor(cv2.imread(str(s / "frames" / f"{r['i']:06d}.jpg")), cv2.COLOR_BGR2RGB))
            yaw, dist = pose(M) if M is not None else (None, None)
            rows.append({"i": r["i"], "phase": r["phase"], "k": r["k"], "face": bool(mesh.any()),
                         "distance_cm": None if dist is None else round(float(dist), 2),
                         "yaw_deg": None if yaw is None else round(float(yaw), 2)})
        (s / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary = {}
        for ph in dict.fromkeys(r["phase"] for r in rows):
            d = [r["distance_cm"] for r in rows if r["phase"] == ph and r["distance_cm"] is not None]
            y = [r["yaw_deg"] for r in rows if r["phase"] == ph and r["yaw_deg"] is not None]
            summary[ph] = {"frames": sum(r["phase"] == ph for r in rows), "measured": len(d),
                           "distance_cm": float(np.median(d)) if d else None, "yaw_deg": float(np.median(y)) if y else None}
        for v in summary.values():
            v["shift_from_calib_cm"] = None if v["distance_cm"] is None else round(v["distance_cm"] - summary["calib"]["distance_cm"], 1)
        (s / "distances.json").write_text(json.dumps(summary, indent=1))
        print(s.name)
        for ph, v in summary.items():
            print(f"  {ph:9s} {v['measured']:5d}/{v['frames']:<5d} {v['distance_cm'] or float('nan'):6.1f} cm "
                  f"({v['shift_from_calib_cm'] if v['shift_from_calib_cm'] is not None else float('nan'):+5.1f})  yaw {v['yaw_deg'] or float('nan'):6.1f}")
    landmarks.close()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(args):
    core = args.core.split(",")
    entries = []
    for s in args.old.split(",") if args.old else []:
        entries.append({"session": Path(s).name, "person": "P01", "config": "old", "split": "selection",
                        "log_sha256": sha(Path(s) / "log.jsonl"), "meta_sha256": sha(Path(s) / "screen.json")})
    passing = []
    for s in args.sessions:
        q = json.loads((Path(s) / "qc.json").read_text())
        if q["passed"]:
            m = q["meta"]
            config = "other" if q.get("c_counts_as_other") else CONFIG[m["config"]]
            passing.append((m["person"], m["date"], config, s))
        else:
            print(f"left out (failed the check): {Path(s).name}")
    passing.sort()
    for person in sorted({p for p, *_ in passing}):
        mine = [(d, c, s) for p, d, c, s in passing if p == person]
        split = {}
        if person in core:
            first = lambda c: next((x for x in mine if x[1] == c), None)
            a, b, c = first("A"), first("B"), first("C")
            b2 = next((x for x in mine if x[1] == "B" and b and x[0][:8] > b[0][:8]), None)
            missing = [n for n, x in (("A", a), ("B", b), ("C", c), ("B'", b2)) if x is None]
            if missing:
                print(f"{person}: no passing {', '.join(missing)} (allowed by RULE-T2-A1.md)")
            split = {x[2]: (part, code) for x, part, code in ((a, "selection", "A"), (b, "selection", "B"),
                                                              (c, "test", "C"), (b2, "test", "B'")) if x}
            split.update({s: ("test", c) for _, c, s in mine if s not in split and c not in ("A", "B", "C")})  # phone, tablet, other
        else:
            split = {s: ("test", c) for _, c, s in mine}
        for s, (part, code) in split.items():
            q = json.loads((Path(s) / "qc.json").read_text())
            dist = {ph: None if v["distance_cm"] is None else round(v["distance_cm"], 1) for ph, v in q["phases"].items()}
            entry = {"session": Path(s).name, "person": person, "config": code, "split": part,
                     "recorder": q["meta"].get("recorder", "python"), "distance_cm": dist,
                     "far_near_span_cm": round(dist["far"] - dist["near"], 1),
                     "log_sha256": sha(Path(s) / "log.jsonl"), "meta_sha256": sha(Path(s) / "session.json")}
            if q.get("drop_phases"):
                entry["drop_phases"] = q["drop_phases"]
            entries.append(entry)
    Path(args.out).write_text(json.dumps(entries, indent=1) + "\n")
    for e in entries:
        print(f"{e['split']:9s} {e['person']:5s} {e['config']:5s} {e['session']}")
    print(f"-> {args.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    q = sub.add_parser("qc")
    q.add_argument("n2ucore")
    q.add_argument("sessions", nargs="+")
    q.add_argument("--drop-phases", default="", help="comma-separated non-anchor phases dropped under RULE-T2-A2")
    lb = sub.add_parser("label")
    lb.add_argument("n2ucore")
    lb.add_argument("sessions", nargs="+")
    f = sub.add_parser("freeze")
    f.add_argument("sessions", nargs="+")
    f.add_argument("--core", required=True)
    f.add_argument("--old", default="")
    f.add_argument("--out", default="sessions-t2.json")
    args = ap.parse_args()
    {"qc": qc, "label": label, "freeze": freeze}[args.step](args)


if __name__ == "__main__":
    main()

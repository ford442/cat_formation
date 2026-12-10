#!/usr/bin/env python3
"""
Evaluate the RTMPose-m AP-10K ONNX model on held-out AP-10K cats, top-down with
the ground-truth boxes (the standard AP-10K val protocol), and time it.

Data: the LibreYOLO/ap10k-pose mirror on Hugging Face (CC-BY-4.0, AP-10K split1).
Only the val split is used -- the model was trained on split1 *train*.

    python tools/keypoints/eval_ap10k.py \
        --model  path/to/end2end.onnx \
        --data   path/to/ap10k-pose \
        --classes 23 --label cat --out results-cat.json

Metrics (all on labelled keypoints, v > 0):
  * PCK@0.05 / @0.10   fraction within t * max(bbox w, h) of the ground truth
  * mean OKS           COCO formula with the AP-10K sigmas. The labels carry no
                       segmentation area, so bbox area is used as the "area";
                       it is >= the true area, so OKS here is a bit lenient and
                       NOT comparable to published AP-10K AP numbers.
  * heading error      angle between predicted and true (nose - root_of_tail)
  * facing-side agreement  whether the cat points left/right in the image
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtmpose as rp  # noqa: E402

NOSE, NECK, TAIL = 2, 3, 4


def load_instances(data_dir: str, classes: set[int]):
    """Yield dicts with image path, class, bbox (xywh px), gt keypoints (17,2) and visibility (17,)."""
    for lab in sorted(glob.glob(os.path.join(data_dir, "labels", "val", "*.txt"))):
        stem = os.path.splitext(os.path.basename(lab))[0]
        img_path = os.path.join(data_dir, "images", "val", stem + ".jpg")
        lines = [ln.split() for ln in open(lab) if ln.strip()]
        lines = [t for t in lines if int(t[0]) in classes]
        if not lines:
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        for i, t in enumerate(lines):
            cls = int(t[0])
            cx, cy, bw, bh = [float(v) for v in t[1:5]]
            kp = np.array(t[5:5 + 51], dtype=np.float32).reshape(17, 3)
            gt = kp[:, :2] * [w, h]
            yield {
                "id": f"{stem}#{i}",
                "image": img_path,
                "cls": cls,
                "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h],
                "gt": gt,
                "vis": kp[:, 2],
            }


def oks(pred, gt, vis, bbox):
    area = max(bbox[2] * bbox[3], 1e-6)
    m = vis > 0
    if not m.any():
        return None
    d2 = ((pred - gt) ** 2).sum(axis=1)
    e = d2 / ((2 * rp.OKS_SIGMAS) ** 2 * (area + np.spacing(1)) * 2)
    return float(np.exp(-e)[m].mean())


def heading(kp):
    return kp[NOSE] - kp[TAIL]


def angle_between(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))))


def cluster_bootstrap(num, den, reps: int = 4000, seed: int = 1):
    """
    95% CI for sum(num)/sum(den) resampling whole *instances* (keypoints inside one
    cat are correlated, so resampling keypoints would make the interval too narrow).
    """
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    if n == 0 or den.sum() == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    d = den[idx].sum(axis=1)
    vals = num[idx].sum(axis=1)[d > 0] / d[d > 0]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def jitter_bbox(bbox, rng, shift=0.10, scale=0.15):
    """Perturb a GT box the way a loose detector would: shift centre and rescale w/h independently."""
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    cx += rng.uniform(-shift, shift) * w
    cy += rng.uniform(-shift, shift) * h
    w *= 1 + rng.uniform(-scale, scale)
    h *= 1 + rng.uniform(-scale, scale)
    return [cx - w / 2, cy - h / 2, w, h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--classes", default="23", help="comma separated AP-10K class ids (23 = cat)")
    ap.add_argument("--label", default="cat")
    ap.add_argument("--no-flip", action="store_true", help="disable flip test (2x faster)")
    ap.add_argument("--jitter", action="store_true", help="perturb GT boxes (detector-like noise)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", help="write per-instance results + summary here (JSON)")
    ap.add_argument("--overlay-dir", help="save overlay images here")
    args = ap.parse_args()

    classes = {int(c) for c in args.classes.split(",")}
    model = rp.RTMPose(args.model, threads=args.threads or None)
    rng = np.random.default_rng(args.seed)
    flip = not args.no_flip

    rows, times = [], []
    for inst in load_instances(args.data, classes):
        img = cv2.cvtColor(cv2.imread(inst["image"]), cv2.COLOR_BGR2RGB)
        bbox = jitter_bbox(inst["bbox"], rng) if args.jitter else inst["bbox"]
        t0 = time.perf_counter()
        pred, score = model.predict(img, bbox, flip_test=flip)
        times.append((time.perf_counter() - t0) * 1000)
        rows.append({**inst, "pred": pred, "score": score, "used_bbox": bbox})
        if args.overlay_dir:
            os.makedirs(args.overlay_dir, exist_ok=True)
            vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (200, 200, 200), 1)
            for k in range(17):
                if inst["vis"][k] > 0:
                    cv2.circle(vis, tuple(int(v) for v in inst["gt"][k]), 4, (0, 200, 0), -1)
                cv2.circle(vis, tuple(int(v) for v in pred[k]), 3, (0, 0, 255), -1)
            cv2.imwrite(os.path.join(args.overlay_dir, inst["id"].replace("#", "_") + ".jpg"), vis)

    n = len(rows)
    out = {"label": args.label, "classes": sorted(classes), "instances": n,
           "flip_test": flip, "jitter": args.jitter, "model": os.path.basename(os.path.dirname(args.model))}
    if n == 0:
        print("no instances"); return

    # --- keypoint accuracy -------------------------------------------------
    for t in (0.05, 0.10):
        num, den = [], []
        for r in rows:
            m = r["vis"] > 0
            norm = max(r["bbox"][2], r["bbox"][3])
            d = np.linalg.norm(r["pred"] - r["gt"], axis=1) / norm
            num.append(int((d[m] < t).sum())); den.append(int(m.sum()))
        lo, hi = cluster_bootstrap(num, den)
        out[f"pck@{t:.2f}"] = {"value": sum(num) / sum(den), "ci95_cluster_bootstrap": [lo, hi],
                               "keypoints": sum(den), "instances": n}

    o = [x for x in (oks(r["pred"], r["gt"], r["vis"], r["bbox"]) for r in rows) if x is not None]
    out["mean_oks_bbox_area"] = float(np.mean(o))
    for thr in (0.5, 0.75):
        hit = [float(x >= thr) for x in o]
        lo, hi = cluster_bootstrap(hit, [1] * len(hit))
        out[f"oks>={thr}_rate"] = {"value": float(np.mean(hit)), "ci95_cluster_bootstrap": [lo, hi]}

    # per keypoint PCK@0.10
    per = {}
    for k, name in enumerate(rp.KEYPOINT_NAMES):
        ok = tot = 0
        for r in rows:
            if r["vis"][k] > 0:
                norm = max(r["bbox"][2], r["bbox"][3])
                ok += int(np.linalg.norm(r["pred"][k] - r["gt"][k]) / norm < 0.10); tot += 1
        per[name] = {"pck@0.10": (ok / tot) if tot else None, "n": tot}
    out["per_keypoint"] = per

    # --- orientation (what this project needs) ------------------------------
    errs, sign_ok, sign_n, sign_hits = [], 0, 0, []
    for r in rows:
        if r["vis"][NOSE] > 0 and r["vis"][TAIL] > 0:
            g, p = heading(r["gt"]), heading(r["pred"])
            a = angle_between(g, p)
            if a is not None:
                errs.append(a)
            norm = max(r["bbox"][2], r["bbox"][3])
            if abs(g[0]) / norm > 0.15:  # clearly pointing left or right, not at/away from the camera
                sign_n += 1
                hit = int(np.sign(g[0]) == np.sign(p[0]))
                sign_ok += hit
                sign_hits.append(float(hit))
    if errs:
        out["heading_error_deg"] = {"n": len(errs), "median": statistics.median(errs),
                                    "mean": statistics.mean(errs), "p90": float(np.percentile(errs, 90))}
    if sign_n:
        lo, hi = cluster_bootstrap(sign_hits, [1] * len(sign_hits))
        out["facing_left_right_agreement"] = {"value": sign_ok / sign_n, "ci95_cluster_bootstrap": [lo, hi], "n": sign_n}

    # --- speed ---------------------------------------------------------------
    ts = times[3:] if len(times) > 6 else times  # drop warm-up
    out["latency_ms_cpu"] = {"median": statistics.median(ts), "p90": float(np.percentile(ts, 90)),
                             "threads": args.threads or "default", "includes": "crop + preprocess + inference + decode"}

    print(json.dumps(out, indent=2))
    if args.out:
        slim = [{"id": r["id"], "image": os.path.basename(r["image"]), "cls": r["cls"], "bbox": r["bbox"],
                 "gt": r["gt"].tolist(), "vis": r["vis"].tolist(),
                 "pred": r["pred"].tolist(), "score": r["score"].tolist()} for r in rows]
        with open(args.out, "w") as f:
            json.dump({"summary": out, "instances": slim}, f)


if __name__ == "__main__":
    main()

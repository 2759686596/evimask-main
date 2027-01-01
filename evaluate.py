#!/usr/bin/env python3
"""Strict COD evaluator for S-alpha, mean E-phi, weighted F-beta, and MAE."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from py_sod_metrics import MAE, Emeasure, Smeasure, WeightedFmeasure

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def by_stem(directory):
    files = {}
    for path in Path(directory).iterdir():
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in files:
                raise ValueError(f"duplicate basename in {directory}: {path.stem}")
            files[path.stem] = path
    return files


def curve_mean(result):
    if isinstance(result, dict):
        result = result["curve"]
    return float(np.nanmean(np.asarray(result)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    predictions = by_stem(args.pred_dir)
    ground_truth = by_stem(args.gt_dir)
    missing = sorted(set(ground_truth) - set(predictions))
    extra = sorted(set(predictions) - set(ground_truth))
    if missing or extra:
        raise RuntimeError(
            f"prediction/GT mismatch: missing={len(missing)} {missing[:10]}, "
            f"extra={len(extra)} {extra[:10]}"
        )
    if not ground_truth:
        raise RuntimeError("no ground-truth images found")

    sm, em, wfm, mae = Smeasure(), Emeasure(), WeightedFmeasure(), MAE()
    for stem in sorted(ground_truth):
        pred = cv2.imread(str(predictions[stem]), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(str(ground_truth[stem]), cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None:
            raise RuntimeError(f"damaged image for basename: {stem}")
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch for {stem}")
        sm.step(pred=pred.astype(np.uint8), gt=gt.astype(np.uint8))
        em.step(pred=pred.astype(np.uint8), gt=gt.astype(np.uint8))
        wfm.step(pred=pred.astype(np.uint8), gt=gt.astype(np.uint8))
        mae.step(pred=pred.astype(np.uint8), gt=gt.astype(np.uint8))

    metrics = {
        "image_count": len(ground_truth),
        "S": float(sm.get_results()["sm"]),
        "E": curve_mean(em.get_results()["em"]),
        "Fw": float(wfm.get_results()["wfm"]),
        "MAE": float(mae.get_results()["mae"]),
    }
    metrics["rounded_3decimal"] = {
        key: round(value, 3) for key, value in metrics.items() if key != "image_count"
    }
    text = json.dumps(metrics, indent=2) + "\n"
    print(text, end="")
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

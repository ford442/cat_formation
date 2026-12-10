#!/usr/bin/env python3
"""
Shrink the RTMPose-m AP-10K ONNX model for the web.

  fp16   weights stored as float16 (graph I/O stays float32)           ~half size
  int8   static QDQ quantisation, per-channel weights, calibrated on
         real crops from the AP-10K *train* split                      ~quarter size

Calibration uses train images only, so the val cats used for evaluation stay
unseen. Run eval_ap10k.py on each output to see what the shrinking costs.

    python tools/keypoints/quantize.py --model end2end.onnx \
        --data path/to/ap10k-train-subset --out-dir out/ --methods fp16 int8-minmax int8-pct
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtmpose as rp  # noqa: E402


def calibration_tensors(data_dir: str, limit: int):
    """Preprocessed crops (1x3x256x256) from every labelled instance under data_dir/{images,labels}/train."""
    out = []
    for lab in sorted(glob.glob(os.path.join(data_dir, "**", "labels", "train", "*.txt"), recursive=True)):
        img_path = lab.replace(os.sep + "labels" + os.sep, os.sep + "images" + os.sep)[:-4] + ".jpg"
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        for ln in open(lab):
            t = ln.split()
            if len(t) < 5:
                continue
            cx, cy, bw, bh = [float(v) for v in t[1:5]]
            bbox = [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]
            center, scale = rp.bbox_center_scale(bbox)
            out.append(rp.to_tensor(rp.crop(img, center, scale)))
            if len(out) >= limit:
                return out
    return out


class Reader:
    def __init__(self, tensors, input_name):
        self.it = iter(tensors)
        self.name = input_name

    def get_next(self):
        t = next(self.it, None)
        return None if t is None else {self.name: t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--methods", nargs="+", default=["fp16", "int8-minmax", "int8-pct"])
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import onnx

    if "fp16" in args.methods:
        from onnxconverter_common import float16

        m = onnx.load(args.model)
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        p = os.path.join(args.out_dir, "rtmpose-m_ap10k_fp16.onnx")
        onnx.save(m16, p)
        print("wrote", p, os.path.getsize(p) // 1024, "KiB")

    int8 = [m for m in args.methods if m.startswith("int8")]
    if int8:
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process

        # The published export is opset 11, but per-channel QDQ needs DequantizeLinear's `axis`
        # attribute (opset >= 13). Converting is lossless here (checked: max |diff| = 0 on the outputs).
        from onnx import version_converter

        up = os.path.join(args.out_dir, "_opset13.onnx")
        onnx.save(version_converter.convert_version(onnx.load(args.model), 13), up)
        pre = os.path.join(args.out_dir, "_preprocessed.onnx")
        quant_pre_process(up, pre, skip_symbolic_shape=True)
        tensors = calibration_tensors(args.data, args.n_calib)
        print("calibration crops:", len(tensors))
        in_name = onnx.load(pre).graph.input[0].name
        for method in int8:
            calib = {"int8-minmax": CalibrationMethod.MinMax, "int8-pct": CalibrationMethod.Percentile,
                     "int8-entropy": CalibrationMethod.Entropy}[method]
            p = os.path.join(args.out_dir, f"rtmpose-m_ap10k_{method.replace('-', '_')}.onnx")
            quantize_static(
                pre, p, Reader(tensors, in_name),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=calib,
                extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
            )
            print("wrote", p, os.path.getsize(p) // 1024, "KiB")


if __name__ == "__main__":
    main()

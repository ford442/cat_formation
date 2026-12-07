"""
Reference (Python / onnxruntime) implementation of the RTMPose-m AP-10K
top-down pipeline, written to match mmpose 1.x exactly:

  bbox -> center/scale (fix aspect, x1.25 padding) -> affine crop 256x256
       -> RGB normalise -> ONNX -> SimCC argmax decode -> map back to the image

The browser port in src/animalPose.ts is checked against this file, so keep the
two in step. Nothing here is specific to cats: AP-10K is a 17-keypoint
quadruped skeleton shared by 54 species.

Sources the constants/decoding were copied from (mmpose main):
  - configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose-m_8xb64-210e_ap10k-256x256.py
      input_size=(256,256), simcc_split_ratio=2.0, use_dark=False, flip_test=True
  - mmpose/codecs/utils/post_processing.py::get_simcc_maximum
      score = min(max over x bins, max over y bins) of the *raw* SimCC output
  - GetBBoxCenterScale(padding=1.25)
"""
from __future__ import annotations

import numpy as np

try:  # OpenCV gives bit-for-bit what mmpose uses; Pillow fallback is close but not identical.
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

INPUT_SIZE = 256
SIMCC_SPLIT_RATIO = 2.0
BBOX_PADDING = 1.25
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

KEYPOINT_NAMES = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
]
# Left<->right partner of every keypoint (from the AP-10K dataset meta).
FLIP_INDICES = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
# Per-keypoint OKS falloff constants from the AP-10K dataset meta.
OKS_SIGMAS = np.array(
    [0.025, 0.025, 0.026, 0.035, 0.035, 0.079, 0.072, 0.062, 0.079,
     0.072, 0.062, 0.107, 0.087, 0.089, 0.107, 0.087, 0.089],
    dtype=np.float32,
)


def bbox_center_scale(bbox_xywh, padding: float = BBOX_PADDING):
    """(x, y, w, h) -> center (2,), scale (w, h) after fixing the aspect ratio to 1:1 and padding."""
    x, y, w, h = [float(v) for v in bbox_xywh]
    center = np.array([x + w / 2, y + h / 2], dtype=np.float32)
    if w > h:  # aspect = 1
        h = w
    else:
        w = h
    return center, np.array([w * padding, h * padding], dtype=np.float32)


def affine_matrix(center, scale, size: int = INPUT_SIZE) -> np.ndarray:
    """2x3 matrix mapping the (center, scale) window of the source onto a size x size crop (no rotation)."""
    sx = size / scale[0]
    sy = size / scale[1]
    return np.array(
        [[sx, 0, size / 2 - sx * center[0]], [0, sy, size / 2 - sy * center[1]]],
        dtype=np.float32,
    )


def crop(img_rgb: np.ndarray, center, scale, size: int = INPUT_SIZE) -> np.ndarray:
    """Affine crop with bilinear sampling and zero (black) padding, like cv2.warpAffine in mmpose."""
    m = affine_matrix(center, scale, size)
    if cv2 is None:
        raise RuntimeError("opencv-python-headless is required for the reference pipeline")
    return cv2.warpAffine(img_rgb, m, (size, size), flags=cv2.INTER_LINEAR)


def to_tensor(crop_rgb: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 RGB -> float32 1x3xHxW, normalised with the model's mean/std."""
    x = (crop_rgb.astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def simcc_maximum(simcc_x: np.ndarray, simcc_y: np.ndarray):
    """(K, Wx), (K, Wy) -> locs (K, 2) in SimCC bins, vals (K,). Mirrors get_simcc_maximum."""
    x_locs = simcc_x.argmax(axis=1)
    y_locs = simcc_y.argmax(axis=1)
    vals = np.minimum(simcc_x.max(axis=1), simcc_y.max(axis=1))
    locs = np.stack([x_locs, y_locs], axis=-1).astype(np.float32)
    locs[vals <= 0.0] = -1
    return locs, vals


def flip_simcc(simcc_x, simcc_y, flip_indices=FLIP_INDICES):
    """
    Undo a horizontal flip of the input on one instance's SimCC outputs, shapes (K, W):
    swap each keypoint with its left/right partner and reverse the x bins
    (mmpose's flip_vectors does the same on (B, K, W) tensors).
    """
    return simcc_x[flip_indices][:, ::-1], simcc_y[flip_indices]


def crop_to_source(kpts_crop: np.ndarray, center, scale, size: int = INPUT_SIZE) -> np.ndarray:
    """Keypoints in crop pixels -> source image pixels."""
    return kpts_crop / size * scale + (center - scale / 2)


class RTMPose:
    """RTMPose-m AP-10K ONNX session. `predict` returns (keypoints (17,2), scores (17,)) in image pixels."""

    def __init__(self, onnx_path: str, providers=None, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(onnx_path, opts, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _run(self, tensor: np.ndarray):
        sx, sy = self.session.run(None, {self.input_name: tensor})
        return sx, sy

    def predict(self, img_rgb: np.ndarray, bbox_xywh, flip_test: bool = True, padding: float = BBOX_PADDING):
        center, scale = bbox_center_scale(bbox_xywh, padding)
        c = crop(img_rgb, center, scale)
        t = to_tensor(c)
        if flip_test:
            batch = np.concatenate([t, t[..., ::-1]], axis=0)
            sx, sy = self._run(np.ascontiguousarray(batch))
            fx, fy = flip_simcc(sx[1], sy[1])
            sx0, sy0 = (sx[0] + fx) / 2, (sy[0] + fy) / 2
        else:
            sx, sy = self._run(t)
            sx0, sy0 = sx[0], sy[0]
        locs, vals = simcc_maximum(sx0, sy0)
        kpts_crop = locs / SIMCC_SPLIT_RATIO
        return crop_to_source(kpts_crop, center, scale), vals

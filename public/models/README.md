# Cat face models

`cat_box_uint8/` and `cat_landmarks_uint8/` are the TF.js graph models from
[DanielRapp/cat-filter](https://github.com/DanielRapp/cat-filter), copied
unmodified. (`LICENSE-cat-filter.txt` is that repo's MIT licence for its code.)

Per the cat-filter README, the models were trained on data derived from the
NVIDIA cat StyleGAN, which is CC-BY-NC — **non-commercial use only, possibly**.

The larger `uint16` / `f32` variants are not bundled; the app can load them
from jsDelivr with `?precision=uint16` or `?precision=f32`.

## `rtmpose_ap10k/` — body keypoints

`rtmpose-m_ap10k_int8.onnx` (14.0 MB, SHA-256 `c6e389d9…cc750`) is **RTMPose-m trained on AP-10K**
from [OpenMMLab mmpose](https://github.com/open-mmlab/mmpose) (code: Apache-2.0), converted by us:

1. Official ONNX deploy bundle `rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206`
   (fp32, opset 11, 54.5 MB).
2. Opset upgraded 11 → 13 (outputs bit-identical on a test input) so per-channel quantisation is legal.
3. Static int8 (QDQ, per-channel weights, percentile-calibrated on 128 AP-10K *train* crops) with
   `tools/keypoints/quantize.py`. On 1,272 held-out AP-10K animals this costs ≈0.2 points of
   PCK@0.10 versus fp32 (0.907 vs 0.909); see `docs/keypoint-models.md`.

Licensing — **not fully clear, check before any commercial use.** The mmpose repository is
Apache-2.0 and states no separate licence for these weights. They were fine-tuned on
[AP-10K](https://github.com/AlexTheBad/AP-10K) (CC-BY-4.0, attribution below) from a backbone
pretrained on human-pose data (the file name's `pt-aic-coco`: AI Challenger + COCO), whose own terms
also apply to anyone redistributing the weights.

> Hang Yu, Yufei Xu, Jing Zhang, Wei Zhao, Ziyu Guan, Dacheng Tao. "AP-10K: A Benchmark for Animal
> Pose Estimation in the Wild." NeurIPS 2021 Datasets and Benchmarks Track.

This is the opposite of the cat-filter face models above, whose training data is flagged non-commercial.

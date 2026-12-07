"""Build DeepLabCut's SuperAnimal-Quadruped RTMPose network and load a downloaded checkpoint.

Needs `pip install torch deeplabcut` (DLC 3.x; the TensorFlow extra is not needed). The checkpoint is a
plain state dict (`torch.load(..., weights_only=True)`), it embeds no config, so the network is rebuilt from
the configs that ship inside the deeplabcut package.

    python build_model.py s path/to/superanimal_quadruped_rtmpose_s.pt

DLC 3.0.3 ships a SuperAnimal model config for rtmpose_s but not rtmpose_m; for m this uses the generic
rtmpose_m template with 39 keypoints. The weights load with strict=True, but I found no official statement
that this is the intended config.
"""
import sys
from pathlib import Path

import deeplabcut
import deeplabcut.pose_estimation_pytorch.config.utils as config_utils
import torch
from deeplabcut.core.config import read_config_as_dict
from deeplabcut.pose_estimation_pytorch.models.model import PoseModel

DLC = Path(deeplabcut.__file__).parent


def get_cfg(variant):
    proj = read_config_as_dict(DLC / "modelzoo/project_configs/superanimal_quadruped.yaml")
    bodyparts = proj["bodyparts"]
    shipped = DLC / f"modelzoo/model_configs/rtmpose_{variant}.yaml"
    if shipped.exists():
        cfg, src = read_config_as_dict(shipped), str(shipped)
    else:
        cfg = read_config_as_dict(DLC / f"pose_estimation_pytorch/config/rtmpose/rtmpose_{variant}.yaml")
        src = "generic template"
    cfg = config_utils.replace_default_values(
        cfg,
        num_bodyparts=len(bodyparts),
        num_individuals=1,
        backbone_output_channels=cfg["model"]["backbone_output_channels"],
    )
    return cfg, bodyparts, src


def load(variant, checkpoint):
    cfg, bodyparts, src = get_cfg(variant)
    model = PoseModel.build(cfg["model"])
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result = model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, cfg, bodyparts, src, result


if __name__ == "__main__":
    variant, checkpoint = sys.argv[1], sys.argv[2]
    model, cfg, bodyparts, src, result = load(variant, checkpoint)
    print("config source:", src)
    print("load_state_dict:", result)
    print("keypoints:", len(bodyparts), "params:", sum(p.numel() for p in model.parameters()))
    with torch.no_grad():
        out = model(torch.randn(1, 3, 256, 256))
    print({k: {kk: tuple(vv.shape) for kk, vv in d.items()} for k, d in out.items()})

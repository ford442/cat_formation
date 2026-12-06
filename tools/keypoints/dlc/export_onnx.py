"""Export SuperAnimal-Quadruped RTMPose to ONNX: input [B,3,256,256] -> simcc_x, simcc_y [B,39,512].

Same I/O contract (and same mean/std, 256x256 crop, SimCC decode) as the AP-10K RTMPose-m the app uses,
only 39 keypoints instead of 17.

    python export_onnx.py s path/to/superanimal_quadruped_rtmpose_s.pt out.onnx [legacy|dynamo] [opset]

`legacy` = the TorchScript exporter (opset 17 default), `dynamo` = torch.export (opset 18 default).
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_model import load  # noqa: E402


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        o = self.m(x)["bodypart"]
        return o["x"], o["y"]


variant, checkpoint, out = sys.argv[1], sys.argv[2], sys.argv[3]
mode = sys.argv[4] if len(sys.argv) > 4 else "legacy"
opset = int(sys.argv[5]) if len(sys.argv) > 5 else (17 if mode == "legacy" else 18)

model = load(variant, checkpoint)[0]
wrapped = Wrap(model).eval()
x = torch.randn(1, 3, 256, 256)
kw = dict(input_names=["input"], output_names=["simcc_x", "simcc_y"], opset_version=opset)
if mode == "legacy":
    torch.onnx.export(
        wrapped, x, out, dynamo=False,
        dynamic_axes={"input": {0: "batch"}, "simcc_x": {0: "batch"}, "simcc_y": {0: "batch"}}, **kw,
    )
else:
    from torch.export import Dim

    torch.onnx.export(
        wrapped, (x,), out, dynamo=True, external_data=False,
        dynamic_shapes={"x": {0: Dim("batch", min=1, max=64)}}, **kw,
    )
print("exported", out)

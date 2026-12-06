"""Export Justin McLean's trained half-butterfly UNet (esp32-diffusion, runs/h64s-v-qata)
to ONNX and safetensors, plus reference data so the Groovy side can be checked exactly.

    PYTHONPATH=../../esp32-diffusion:../../esp32-ai/src .venv/bin/python export_onnx.py

Writes into ../models:
  butterfly.onnx            the float network: input [N, 4, 64, 32] -> v [N, 3, 64, 32]
  butterfly.safetensors     the same weights, by PyTorch parameter name
  ref/noise.bin             starting noise, float32 [4, 3, 64, 32], seeds 0..3
  ref/step0-out.bin         the network's output for the first step (t = 1) of that noise
  ref/final-10.bin          the finished left halves after 10 DDIM steps, [4, 3, 64, 32]
  ref/meta.json             shapes and the sampler settings
"""
import json
import math
import os

import torch
from safetensors.torch import save_file

import train
from unet import UNet

RUN = os.path.join(os.path.dirname(train.__file__), "runs", "h64s-v-qata")
OUT = os.path.join(os.path.dirname(__file__), "..", "models")
H, W, STEPS, N = 64, 32, 10, 4

os.makedirs(f"{OUT}/ref", exist_ok=True)
cfg = json.load(open(f"{RUN}/config.json"))
name = cfg["variant"]
model = UNet(train.HALF[name], name in train.SEPARABLE)
model.load_state_dict(torch.load(f"{RUN}/model.pt", map_location="cpu"))
model.eval()
print(f"{name}, pred={cfg['pred']}, {sum(p.numel() for p in model.parameters())} parameters")

dummy = torch.zeros(1, 4, H, W)
torch.onnx.export(model, dummy, f"{OUT}/butterfly.onnx", input_names=["x"], output_names=["v"],
                  dynamic_axes={"x": {0: "n"}, "v": {0: "n"}}, opset_version=17, dynamo=False)
save_file({k: v.contiguous() for k, v in model.state_dict().items()}, f"{OUT}/butterfly.safetensors")
json.dump([k for k, _ in model.named_parameters()], open(f"{OUT}/butterfly-params.json", "w"), indent=1)

noise = torch.cat([torch.randn(1, 3, H, W, generator=torch.Generator().manual_seed(s)) for s in range(N)])


def ddim(x, steps):   # the device's sampler (app/src/main.cpp), batched
    A = train.alphas_bar
    ts = torch.linspace(1, 0, steps + 1)
    first = None
    with torch.no_grad():
        for i in range(steps):
            t, tn = ts[i], ts[i + 1]
            a, an = A(t), A(tn)
            v = model(train.with_t(x, torch.full((len(x),), float(t))))
            if first is None:
                first = v.clone()
            x0 = (a.sqrt() * x - (1 - a).sqrt() * v).clamp(-1, 1)
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = an.sqrt() * x0 + (1 - an).sqrt() * eps
    return x, first


final, first = ddim(noise.clone(), STEPS)
for fname, t in [("noise", noise), ("step0-out", first), ("final-10", final)]:
    t.contiguous().numpy().astype("<f4").tofile(f"{OUT}/ref/{fname}.bin")
json.dump({"n": N, "c": 3, "h": H, "w": W, "steps": STEPS, "schedule": "cosine",
           "alphas_bar": "clamp(cos((t + 0.008) / 1.008 * pi / 2)^2, min=1e-4)", "pred": "v"},
          open(f"{OUT}/ref/meta.json", "w"), indent=1)
train.save_grid(train.mirror(final), f"{OUT}/ref/final-10.png", cols=4)
print("wrote", os.path.abspath(OUT))

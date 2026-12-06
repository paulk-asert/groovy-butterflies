# groovy-butterflies

Spike: a Groovy take on Justin McLean's
[esp32-diffusion](https://github.com/justinmclean/esp32-diffusion) (MIT), which draws
butterflies from noise with a 0.17 M parameter diffusion UNet. Here it runs on the JVM with
[jitNN](https://github.com/beestream-ai/jitNN) 0.1.0-alpha, on the CPU (Vector API) or the GPU
through TornadoVM 8.2.0 (Metal on Apple silicon).

## Step 1: Justin's trained network through jitNN's ONNX importer

```bash
# one-off: export runs/h64s-v-qata to ONNX + safetensors, with PyTorch reference outputs
git clone https://github.com/justinmclean/esp32-diffusion ../esp32-diffusion
git clone https://github.com/justinmclean/esp32-ai ../esp32-ai && git -C ../esp32-ai checkout 3a4f9ff
cd python && uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.15.0 onnx==1.19.1 onnxscript==0.7.2 numpy pillow pyarrow safetensors
PYTHONPATH=../../esp32-diffusion:../../esp32-ai/src .venv/bin/python export_onnx.py && cd ..

# jitNN's one-jar into libs/, a jdk22plus TornadoVM SDK under sdk/unpack/ (or TORNADOVM_HOME)
./gradlew runOnnxCheckCpu     # Vector API backend
./gradlew runOnnxCheckGpu     # TornadoVM; Metal on a Mac
```

Results on an M4 Pro (4 butterflies, 10 DDIM steps, batch 4):

| Backend | First step vs PyTorch (max abs) | After 10 steps vs PyTorch (max abs) | 10 steps |
|---|---|---|---|
| CPU (Vector API) | 1.4e-6 | 6.1e-6 | ~410 ms |
| TornadoVM Metal | 1.7e-6 | 6.1e-6 | ~155-180 ms |

Both are far below one 8-bit colour level; the PNGs in `out/` match PyTorch's.

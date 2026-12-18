# groovy-butterflies

Companion code for the Apache Groovy blog post "Butterflies from noise: a diffusion model in Groovy": a Groovy take on Justin McLean's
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

## Step 2: the network in Groovy, trained on the GPU

- `Butterflies.groovy` reads the 1,000 Smithsonian photos (CC0) from Hugging Face's Parquet file
  with Apache Parquet's `parquet-java` 1.18.2, then flattens, squares and shrinks them and splits each
  into a left half and a mirrored right half (2,000 training halves).
- `HalfUNet.groovy` is Justin's network (24/48/96 channels, big 3x3 layers split depthwise +
  pointwise) on jitNN: 169,731 parameters. `./gradlew runWeightsCheckCpu` loads his trained
  weights into it and matches PyTorch to 6e-6 after 10 steps, so it is the same network.
- `Train.groovy`: v-prediction, cosine schedule, Adam 2e-3 with warm-up + cosine decay, gradient
  clipping, an EMA copy of the weights updated inside the compiled step (`Tensor.assign`).
  `./gradlew runTrainGpu -Psteps=20000 -Pevery=5000`.

| Backend (M4 Pro) | ms per step (batch 64) |
|---|---|
| jitNN CPU (Vector API) | ~530 |
| jitNN on TornadoVM Metal | ~55 (20,000 steps in 18.3 min) |

The raw model draws recognisable butterflies after 2,000 steps (under 2 minutes).

### Parquet findings

- **parquet-java can't read a file with no Hadoop at all** (1.18.2), even through
  `LocalInputFile` + `PlainParquetConfiguration`: `ParquetReadOptions.Builder`'s constructor calls
  `HadoopCodecs.newFactory` (hadoop-common) and `ParquetInputFormat.getFilter` (which extends
  hadoop-mapreduce's `FileInputFormat`), and the default `CodecFactory` builds a full Hadoop
  `Configuration` (Woodstox and more) just to find Snappy.
- What works: `hadoop-common` and `hadoop-mapreduce-client-core` **without their dependencies**,
  plus a 25-line `CompressionCodecFactory` that decompresses Snappy with snappy-java.
- **Groovy compiler:** a dynamic Groovy anonymous subclass of `ParquetReader.Builder`, and even a
  `@CompileStatic` call to `ParquetFileReader.open(InputFile)`, fail to compile without Hadoop
  on the compile class path: the compiler resolves *every* method signature of the class
  (`DecompiledClassNode.lazyInitMembers` / `StaticTypeCheckingVisitor.findMethod`), including
  overloads taking `Configuration`/`Path`. (Not yet checked how javac handles the same call;
  if it compiles there, this is a possible Groovy improvement.)
- matrix-parquet 0.7.0 depends on full `hadoop-common` + `hadoop-mapreduce-client-core`
  (transitively), so it would make a native image harder; not used.

After 20,000 steps (EMA weights, 10 sampling steps, the same 32 starting noises; final loss 0.076):

![Butterflies from the Groovy-trained network](docs/groovy-trained-20000.png)

## Step 3: a groovy-fx viewer

`Viewer.groovy` is a desktop take on Justin's CoreS3 app, built with Groovy 7's incubating
`groovy-fx` module (`SceneGraphBuilder`, `fxBuilder`/`fx`/`fxLater`). It draws a butterfly from
noise, showing the network's clean guess after every step, with a strip of the per-step guesses.
Choose the network (trained in Groovy, or Justin's PyTorch weights), the number of steps
(5/7/10/20), a pause between steps to watch it form, and "Same seed" to compare on the same noise.

```bash
# Groovy 7 snapshot first: in apache/groovy, ./gradlew publishToMavenLocal -x test -x javadoc -x groovydoc -x asciidoctor
./gradlew runViewerGpu
./gradlew runViewerGpu -Pshot=out/viewer.png -Pnet=justin -Psteps=20 -Pseed=7   # snapshot and exit
```

| | Network time per butterfly |
|---|---|
| CoreS3 (ESP32-S3, 8-bit) | 4.6 s for 20 steps (Justin's README); his app uses 10 steps, 3.2 s per butterfly including drawing the screen |
| M4 Pro GPU via jitNN/TornadoVM Metal, 10 steps | ~38 ms |
| M4 Pro GPU, 20 steps | ~68 ms |

The first run of each network compiles its GPU plan (~2 s), so the viewer warms both up first.

![The viewer, Groovy-trained network](docs/viewer-groovy-10.png)

Gotchas met on the way:
- `0xff000000 | rgb` is a `Long` in Groovy (the literal doesn't fit an `int`), so JavaFX's
  `setArgb(int, int, int)` isn't found; `0xff << 24 | rgb` stays an `int`.
- An exception in `fxBuilder`/`fx` on the main thread kills `main`, but the JavaFX thread keeps
  the JVM (and an empty window) alive; the viewer catches it and exits.
- JavaFX is on the class path (not the module path), alongside TornadoVM's modules; that works,
  with JavaFX's "Unsupported JavaFX configuration" warning.

## Step 4: a GraalVM native image, drawing on the GPU

`Sample.groovy` is a small command-line sampler: `Sample [count] [seed] [steps] [file.png]`.
TornadoVM 8.x's kernel compiler is plain Java, so `tornado-native-image` can build the whole
thing (Groovy runtime, jitNN, TornadoVM runtime, Metal driver and kernel compiler) into one
executable. It traces a GPU run with the native-image agent, then builds:

```bash
GRAALVM_HOME=~/.sdkman/candidates/java/25.2.4-graalce ./gradlew nativeSample   # ~45 s, ~3.5 GB peak
./build/native/butterflies 8 0 10 out/native.png
```

![Eight butterflies from the native image](docs/native-sample.png)

Same seed, same picture: the native image's PNG is byte-identical to the JVM's.
Timings on an M4 Pro (8 butterflies, 10 steps, warm Metal shader cache, median of 3):

| | JVM (JDK 25) | JVM + Leyden AOT cache | Native image |
|---|---|---|---|
| Before `main` | ~190 ms | ~145 ms | ~9 ms |
| Load weights | ~110 ms | ~95 ms | ~14 ms |
| Compile the GPU plan | ~1,390 ms | ~1,290 ms | ~945 ms |
| 10 steps | ~112 ms | ~108 ms | ~120 ms |
| **Wall clock** | **~1.9 s** | **~1.74 s** | **~1.12 s** |

The executable is 57.7 MB. Compiling the GPU plan (TornadoVM's kernel compiler plus Metal)
dominates; the image runs it about a third faster since the compiler itself is precompiled.

Findings:
- **Dynamic Groovy works in the image** (Groovy 7 ships reachability metadata for its own
  runtime; the agent records what the scripts do), with one gap: in a native image Groovy
  coerces a closure to a functional interface (`Grad.inference { ... }` → `Supplier`) through
  `IndyInterface.aotDispatch` and a dynamic proxy, a path the JVM never takes, so the tracing
  agent never records it (`MissingReflectionRegistrationError` for a `Supplier` proxy).
  `src/main/resources/META-INF/native-image/groovy-butterflies/reachability-metadata.json`
  registers the two proxies. Possible Groovy improvement: have the agent run see that path, or
  document it next to GROOVY-12365.
- **No AWT:** the sampler writes its PNG with a 40-line `Png` class (`Deflater` + `CRC32`), and
  the AWT helpers live in `Pictures`, so the image bundles no AWT libraries.
- **Single-byte writes are slow natively:** writing the PNG a byte at a time through
  `DeflaterOutputStream` took ~900 ms in the image against ~130 ms on the JVM (the JIT hides
  it); one bulk write takes ~14 ms.
- `tornado-native-image` worked as documented on Metal (its published measurements are CUDA on
  Linux). It still passes `--no-fallback`, which GraalVM 25.2 reports as deprecated.
- The Leyden cache warns that it skips Groovy's shaded ASM classes ("Unlinked class not
  supported"); it is used anyway.
- **Groovy 6 works too:** `GRAALVM_HOME=... ./gradlew -PgroovyVersion=6.0.1 nativeSample` builds
  everything except the viewer (groovy-fx is Groovy 7). groovy-6.0.1.jar ships its reachability
  metadata as well; timings (median of 3): JVM 2.04 s, JVM + AOT cache 1.76 s, native 1.13 s,
  all three PNGs byte-identical.

## Step 5: a Jupyter notebook

[notebooks/butterflies.ipynb](notebooks/butterflies.ipynb) does what the viewer does, in Jupyter with
the [groovy-jupyter](https://github.com/paulk-asert/groovy-jupyter) kernel (0.2.0 or later, on JDK 22+):
a butterfly forms from noise in place, one step at a time, then eight from each network. Its first
cell, `profile 'jitnn-gpu'`, grabs jitNN 0.3.0 and TornadoVM 8.3.0 from Maven Central, so it needs no
TornadoVM install, and falls back to the CPU without a GPU. It uses the networks from steps 1 and 2.
On the M4 Pro's GPU, 10 steps for eight butterflies take about 35 ms.

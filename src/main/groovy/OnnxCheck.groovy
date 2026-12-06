/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Step 1 of the spike: run Justin McLean's trained butterfly network (exported to ONNX by
// python/export_onnx.py) through jitNN, sample with the device's 10-step DDIM loop, and
// compare with PyTorch on the same starting noise.

import ai.beestream.jitnn.JitnnRuntime
import ai.beestream.jitnn.Tensor
import ai.beestream.jitnn.onnx.OnnxSession

import javax.imageio.ImageIO
import java.awt.image.BufferedImage
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path

def models = new File(args ? args[0] : 'models')
int N = 4, C = 3, H = 64, W = 32, STEPS = 10
int plane = H * W

float[] read(File f) {
    def buf = ByteBuffer.wrap(f.bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
    new float[buf.remaining()].tap { buf.get(it) }
}

double alphasBar(double t) {   // cosine schedule: how much picture is left at time t
    Math.max(Math.cos((t + 0.008) / 1.008 * Math.PI / 2) ** 2, 1e-4)
}

// the network's input: three colour planes, plus the time as a fourth constant plane
float[] withTime(float[] x, int n, int c, int plane, double t) {
    def out = new float[n * (c + 1) * plane]
    n.times { i ->
        System.arraycopy(x, i * c * plane, out, i * (c + 1) * plane, c * plane)
        Arrays.fill(out, (i * (c + 1) + c) * plane, (i + 1) * (c + 1) * plane, t as float)
    }
    out
}

def stats(float[] a, float[] b) {
    double max = 0, sum = 0
    a.length.times { i -> def d = Math.abs(a[i] - b[i]); max = Math.max(max, d); sum += d }
    [max: max, mean: sum / a.length]
}

println "jitNN backend: ${JitnnRuntime.backend()}${JitnnRuntime.onMetal() ? " (Metal)" : ""}"
def session = OnnxSession.load(Path.of(models.path, 'butterfly.onnx'))
def network = { float[] x, double t ->
    session.run([x: Tensor.of(withTime(x, N, C, plane, t), N, C + 1, H, W)]).v.toFloatArray()
}

float[] noise = read(new File(models, 'ref/noise.bin'))

// 1. one step: the same network output as PyTorch?
long t0 = System.nanoTime()
def first = network(noise, 1.0d)
long t1 = System.nanoTime()
def s = stats(first, read(new File(models, 'ref/step0-out.bin')))
printf 'first step:  max diff %.2e, mean %.2e (first run, with compile: %d ms)%n', s.max, s.mean, (t1 - t0).intdiv(1_000_000)

// 2. ten DDIM steps, as on the CoreS3: v-prediction, the clean guess clipped to [-1, 1]
float[] x = noise.clone()
long start = System.nanoTime()
STEPS.times { i ->
    double t = 1 - i / STEPS, tn = 1 - (i + 1) / STEPS
    double a = alphasBar(t), an = alphasBar(tn)
    float[] v = network(x, t)
    x.length.times { k ->
        double x0 = Math.clamp(Math.sqrt(a) * x[k] - Math.sqrt(1 - a) * v[k], -1d, 1d)
        double eps = (x[k] - Math.sqrt(a) * x0) / Math.sqrt(1 - a)
        x[k] = (float) (Math.sqrt(an) * x0 + Math.sqrt(1 - an) * eps)
    }
}
long end = System.nanoTime()
s = stats(x, read(new File(models, 'ref/final-10.bin')))
printf 'ten steps:   max diff %.2e, mean %.2e (%.1f of 255 levels at most), %d ms for %d butterflies%n',
    s.max, s.mean, s.max * 127.5, (end - start).intdiv(1_000_000), N

// 3. the left halves, mirrored into whole butterflies, scaled up 2x
int scale = 2
def img = new BufferedImage(N * (2 * W + 2) * scale, H * scale, BufferedImage.TYPE_INT_RGB)
N.times { n ->
    H.times { r ->
        (2 * W).times { col ->
            int c = col < W ? col : 2 * W - 1 - col
            def rgb = (0..<C).collect { ch ->
                Math.clamp(Math.round((x[(n * C + ch) * plane + r * W + c] + 1) * 127.5), 0, 255) as int
            }
            int px = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
            scale.times { dy -> scale.times { dx -> img.setRGB((n * (2 * W + 2) + col) * scale + dx, r * scale + dy, px) } }
        }
    }
}
def out = new File('out').tap { mkdirs() }
ImageIO.write(img, 'png', new File(out, "onnx-${JitnnRuntime.backend().toString().toLowerCase()}.png"))
println "wrote out/onnx-${JitnnRuntime.backend().toString().toLowerCase()}.png"
session.close()

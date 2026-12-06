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

// Sampling: from pure noise to a butterfly in a few DDIM steps, as on Justin McLean's CoreS3
// app (esp32-diffusion, app/src/main.cpp): cosine schedule, v-prediction, the network's
// clean guess clipped to [-1, 1]. Images are left halves, [n, 3, 64, 32] floats in [-1, 1].

import groovy.transform.CompileStatic

import javax.imageio.ImageIO
import java.awt.image.BufferedImage
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.function.BiFunction

@CompileStatic
class Diffusion {
    static final int C = 3, H = 64, W = 32, PLANE = H * W, SIZE = C * PLANE

    // how much of the picture is left at time t (1 = pure noise, 0 = the picture)
    static double alphasBar(double t) {
        double c = Math.cos((t + 0.008d) / 1.008d * Math.PI / 2)
        Math.max(c * c, 1e-4d)
    }

    // the network's input: three colour planes plus the time as a fourth, constant plane
    static float[] withTime(float[] x, double t) {
        int n = x.length.intdiv(SIZE)
        def out = new float[n * (C + 1) * PLANE]
        n.times { int i ->
            System.arraycopy(x, i * SIZE, out, i * (C + 1) * PLANE, SIZE)
            Arrays.fill(out, (i * (C + 1) + C) * PLANE, (i + 1) * (C + 1) * PLANE, t as float)
        }
        out
    }

    // DDIM, deterministic: network(x, t) gives v; onStep sees each step's clean guess
    static float[] sample(float[] noise, int steps, BiFunction<float[], Double, float[]> network,
                          Closure onStep = null) {
        float[] x = noise.clone(), x0 = new float[x.length]
        for (int i in 0..<steps) {
            double t = 1 - i / (double) steps, tn = 1 - (i + 1) / (double) steps
            double sa = Math.sqrt(alphasBar(t)), sb = Math.sqrt(1 - alphasBar(t))
            double san = Math.sqrt(alphasBar(tn)), sbn = Math.sqrt(1 - alphasBar(tn))
            float[] v = network.apply(x, t)
            for (int k in 0..<x.length) {
                double guess = Math.clamp(sa * x[k] - sb * v[k], -1d, 1d)
                double eps = (x[k] - sa * guess) / sb
                x0[k] = (float) guess
                x[k] = (float) (san * guess + sbn * eps)
            }
            onStep?.call(i + 1, x0)
        }
        x
    }

    // A training batch: n random halves at random times t, noised as the sampler would see them.
    // The network learns v = sqrt(a) * noise - sqrt(1 - a) * picture, which (unlike the noise
    // itself) can be turned back into a picture without dividing by a tiny number.
    static List<float[]> batch(float[] data, int n, Random random) {
        int count = data.length.intdiv(SIZE)
        def input = new float[n * (C + 1) * PLANE], target = new float[n * SIZE]
        for (int i in 0..<n) {
            int src = random.nextInt(count) * SIZE
            double t = random.nextDouble(), a = alphasBar(t), sa = Math.sqrt(a), sb = Math.sqrt(1 - a)
            int in0 = i * (C + 1) * PLANE
            for (int k in 0..<SIZE) {
                double x0 = data[src + k], eps = random.nextGaussian()
                input[in0 + k] = (float) (sa * x0 + sb * eps)
                target[i * SIZE + k] = (float) (sa * eps - sb * x0)
            }
            Arrays.fill(input, in0 + SIZE, in0 + (C + 1) * PLANE, (float) t)
        }
        [input, target]
    }

    static float[] gaussian(int n, long seed) {
        def random = new Random(seed)
        def out = new float[n * SIZE]
        for (int i in 0..<out.length) out[i] = (float) random.nextGaussian()
        out
    }

    static float[] readFloats(File f) {
        def buf = ByteBuffer.wrap(f.bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        def out = new float[buf.remaining()]
        buf.get(out)
        out
    }

    static Map<String, Double> diff(float[] a, float[] b) {
        double max = 0, sum = 0
        for (int i in 0..<a.length) { double d = Math.abs(a[i] - b[i]); max = Math.max(max, d); sum += d }
        [max: max, mean: sum / a.length]
    }

    // the colour of pixel (r, c) of half i, as 0xRRGGBB
    static int rgb(float[] x, int i, int r, int c) {
        int rgb = 0
        for (int ch in 0..<C) {
            rgb = (rgb << 8) | (int) Math.clamp(Math.round((x[i * SIZE + ch * PLANE + r * W + c] + 1) * 127.5d), 0L, 255L)
        }
        rgb
    }

    // whole butterflies: each left half beside its mirror image, in a grid, scaled up
    static BufferedImage grid(float[] x, int cols = 8, int scale = 2) {
        int n = x.length.intdiv(SIZE), rows = (n + cols - 1).intdiv(cols)
        int cw = 2 * W + 2, chh = H + 2
        def img = new BufferedImage(cols * cw * scale, rows * chh * scale, BufferedImage.TYPE_INT_RGB)
        def g = img.createGraphics()
        g.color = new java.awt.Color(30, 31, 36)
        g.fillRect(0, 0, img.width, img.height)
        g.dispose()
        for (int i in 0..<n) {
            int ox = (i % cols) * cw, oy = i.intdiv(cols) * chh
            for (int r in 0..<H) for (int col in 0..<2 * W) {
                int rgb = rgb(x, i, r, col < W ? col : 2 * W - 1 - col)
                for (int dy in 0..<scale) for (int dx in 0..<scale) img.setRGB((ox + col) * scale + dx, (oy + r) * scale + dy, rgb)
            }
        }
        img
    }

    static void save(BufferedImage img, String path) {
        def f = new File(path)
        f.parentFile?.mkdirs()
        ImageIO.write(img, 'png', f)
    }
}

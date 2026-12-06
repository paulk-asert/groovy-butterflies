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

// Draw butterflies from the command line: Sample [count] [seed] [steps] [file.png]
// Small enough to build into a GraalVM native image with TornadoVM's tornado-native-image.
// -Dweights=... picks the weights (default: those Train.groovy saved).

import ai.beestream.jitnn.Grad
import ai.beestream.jitnn.JitnnRuntime
import ai.beestream.jitnn.Tensor

import java.lang.management.ManagementFactory
import java.nio.file.Path

import static Diffusion.*

int count = args.length > 0 ? args[0] as int : 8
long seed = args.length > 1 ? args[1] as long : 0
int steps = args.length > 2 ? args[2] as int : 10
def file = new File(args.length > 3 ? args[3] : 'out/sample.png')

long t0 = System.nanoTime()
def net = HalfUNet.load(Path.of(System.getProperty('weights', 'out/train-tornado/ema.safetensors')))
def network = { float[] x, Double t ->
    Grad.inference { net.forward(Tensor.of(withTime(x, t), count, C + 1, H, W)) }.toFloatArray()
}
long t1 = System.nanoTime()
network(gaussian(count, seed), 1d)   // the first run compiles the GPU plan
long t2 = System.nanoTime()
def x = sample(gaussian(count, seed), steps, network)
long t3 = System.nanoTime()
def (int[] pixels, int width, int height) = gridPixels(x, Math.min(count, 8))
Png.write(pixels, width, height, file)
long t4 = System.nanoTime()

def ms = { long a, long b -> (b - a).intdiv(1_000_000) }
def uptime = ManagementFactory.runtimeMXBean.uptime
printf '%d butterflies, seed %d, %d steps, %s%s -> %s%n', count, seed, steps, JitnnRuntime.backend(),
    JitnnRuntime.onMetal() ? ' (Metal)' : '', file
printf 'start-up %d ms, load %d ms, compile %d ms, %d steps %d ms, png %d ms%n',
    uptime - ms(t0, System.nanoTime()), ms(t0, t1), ms(t1, t2), steps, ms(t2, t3), ms(t3, t4)
if (Boolean.getBoolean('timing')) printf 'end of script at %d ms%n', ManagementFactory.runtimeMXBean.uptime

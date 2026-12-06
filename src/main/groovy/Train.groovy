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

// Train the butterfly network from scratch with jitNN, on the GPU through TornadoVM or on the CPU.
// Settings (system properties): steps (20000), batch (64), lr (2e-3), every (2500: samples + checkpoint)

import ai.beestream.jitnn.F
import ai.beestream.jitnn.Grad
import ai.beestream.jitnn.JitnnRuntime
import ai.beestream.jitnn.Tensor
import ai.beestream.jitnn.nn.optim.Adam
import ai.beestream.jitnn.nn.optim.LRScheduler

import java.nio.file.Path

import static Diffusion.*
import static Pictures.*

int steps = Integer.getInteger('steps', 20_000), batchSize = Integer.getInteger('batch', 64)
int every = Integer.getInteger('every', 2_500)
float lr = System.getProperty('lr', '2e-3') as float
def out = "out/train-${JitnnRuntime.backend().toString().toLowerCase()}"
println "jitNN backend: ${JitnnRuntime.backend()}${JitnnRuntime.onMetal() ? ' (Metal)' : ''}"

long t0 = System.nanoTime()
def photos = Butterflies.read(Path.of('data/butterflies.parquet'), H)
float[] data = Butterflies.halves(photos*.image, H)
printf '%d photos, %d halves in %d ms%n', photos.size(), data.length.intdiv(SIZE), (System.nanoTime() - t0).intdiv(1_000_000)
save(grid(Arrays.copyOf(data, 32 * SIZE)), "$out/training-halves.png")

def model = new HalfUNet()
def ema = new HalfUNet().train(false)   // same seeds, so the same starting weights
printf '%,d parameters%n', model.parameterCount()
def opt = new Adam(model.parameters(), lr)
def schedule = LRScheduler.warmupCosine(opt, steps.intdiv(20), steps, 0f)
def pairs = [ema.parameters(), model.parameters()].transpose()

def random = new Random(0)
float[] noise = gaussian(32, 42)
def sampleWith = { HalfUNet net ->
    sample(noise, 10) { float[] x, Double t ->
        Grad.inference { net.forward(Tensor.of(withTime(x, t), 32, C + 1, H, W)) }.toFloatArray()
    }
}

double lossSum = 0
long tick = System.nanoTime(), start = tick
for (step in 1..steps) {
    def (input, target) = batch(data, batchSize, random)
    def loss = F.mseLoss(model.forward(Tensor.of(input, batchSize, C + 1, H, W)), Tensor.of(target, batchSize, C, H, W))
    loss.backward()
    opt.clipGradNorm(1f)
    opt.step()
    schedule.step()
    pairs.each { Tensor e, Tensor p -> e.assign(e.mul(0.999f).add(p.detach().mul(0.001f))) }   // EMA
    lossSum += loss.item()   // sync point: the whole step runs as one compiled plan
    opt.zeroGrad()
    if (step % 100 == 0) {
        long now = System.nanoTime()
        printf 'step %5d  loss %.4f  lr %.2e  %.1f ms/step%n', step, lossSum / 100, schedule.currentRate(), (now - tick) / 1e8d
        lossSum = 0
        tick = now
    }
    if (step % every == 0 || step == steps) {
        save(grid(sampleWith(ema)), "$out/samples-${step}.png")
        model.train(false)
        save(grid(sampleWith(model)), "$out/samples-${step}-raw.png")   // without the average
        model.train(true)
        ema.stateDict().save(Path.of("$out/ema.safetensors"))
        tick = System.nanoTime()
    }
}
printf 'trained %d steps in %.1f min%n', steps, (System.nanoTime() - start) / 6e10d

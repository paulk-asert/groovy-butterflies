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

// Is HalfUNet really Justin's network? Load his trained weights (python/export_onnx.py wrote
// them as safetensors) and compare with PyTorch on the same noise.

import ai.beestream.jitnn.Grad
import ai.beestream.jitnn.JitnnRuntime
import ai.beestream.jitnn.Tensor
import ai.beestream.jitnn.io.StateDict
import groovy.json.JsonSlurper

import static Diffusion.*

def models = new File(args ? args[0] : 'models')
println "jitNN backend: ${JitnnRuntime.backend()}${JitnnRuntime.onMetal() ? ' (Metal)' : ''}"
def model = new HalfUNet().train(false)
def names = new JsonSlurper().parse(new File(models, 'butterfly-params.json'))
def weights = StateDict.load(new File(models, 'butterfly.safetensors').toPath())
assert names.size() == model.parameters().size()
[model.parameters(), names].transpose().each { Tensor p, String name ->
    p.copyFrom(weights.tensor(name).toFloatArray())
}
printf '%d parameters loaded%n', model.parameterCount()

float[] noise = readFloats(new File(models, 'ref/noise.bin'))
int n = noise.length.intdiv(SIZE)
def network = { float[] x, Double t ->
    Grad.inference { model.forward(Tensor.of(withTime(x, t), n, C + 1, H, W)) }.toFloatArray()
}
def d = diff(network(noise, 1d), readFloats(new File(models, 'ref/step0-out.bin')))
printf 'first step:  max diff %.2e, mean %.2e%n', d.max, d.mean
long t0 = System.nanoTime()
def x = sample(noise, 10, network)
d = diff(x, readFloats(new File(models, 'ref/final-10.bin')))
printf 'ten steps:   max diff %.2e, mean %.2e, %d ms%n', d.max, d.mean, (System.nanoTime() - t0).intdiv(1_000_000)
save(grid(x, 4), 'out/weights-check.png')

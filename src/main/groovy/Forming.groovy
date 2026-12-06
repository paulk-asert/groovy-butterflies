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

// The network's clean guess after each of the 10 steps, for a few seeds: one row per butterfly.

import ai.beestream.jitnn.Grad
import ai.beestream.jitnn.Tensor

import java.nio.file.Path

import static Diffusion.*
import static Pictures.*

def net = HalfUNet.load(Path.of('out/train-tornado/ema.safetensors'))
def frames = []
[3, 11, 26].each { seed ->
    sample(gaussian(1, seed), 10, { float[] x, Double t ->
        Grad.inference { net.forward(Tensor.of(withTime(x, t), 1, C + 1, H, W)) }.toFloatArray()
    }) { int step, float[] guess -> frames << guess.clone() }
}
save(grid(frames.collectMany { it as List } as float[], 10), 'out/forming.png')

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

// The denoising network: a small UNet after Justin McLean's esp32-diffusion (unet.py), built
// from convolutions, SiLU, add, concat and nearest-neighbour upsampling. The input is a noisy
// left half-butterfly plus a fourth plane holding the time; the output is the network's
// v-prediction (a mix of the picture and the noise).

import ai.beestream.jitnn.F
import ai.beestream.jitnn.Tensor
import ai.beestream.jitnn.nn.Conv2d
import ai.beestream.jitnn.nn.Module
import ai.beestream.jitnn.nn.Sequential
import ai.beestream.jitnn.io.StateDict
import groovy.json.JsonSlurper

import java.nio.file.Path

class HalfUNet extends Module {
    // weights saved by Train.groovy (jitNN's own state dict)
    static HalfUNet load(Path weights) {
        new HalfUNet().tap {
            train(false)
            loadStateDict(StateDict.load(weights))
        }
    }

    // Justin's trained PyTorch weights, by name, in the order PyTorch registers them
    static HalfUNet fromPyTorch(Path safetensors, Path names) {
        def weights = StateDict.load(safetensors)
        new HalfUNet().tap { net ->
            net.train(false)
            List<String> order = new JsonSlurper().parse(names.toFile())
            assert order.size() == net.parameters().size()
            [net.parameters(), order].transpose().each { Tensor p, String name ->
                p.copyFrom(weights.tensor(name).toFloatArray())
            }
        }
    }

    private long seed

    // A 3x3 convolution; when its weights are big, split into a depthwise 3x3 (each channel
    // on its own) and a pointwise 1x1 (mixing channels), as in MobileNet: far less arithmetic.
    private Module conv3(int cin, int cout) {
        if (cin * cout * 9 <= 24 * 1024) return conv(cin, cout, 3)
        child(new Sequential(newConv(cin, cin, 3, 1, cin), newConv(cin, cout, 1)))
    }

    private Conv2d conv(int cin, int cout, int k, int stride = 1) {
        child(newConv(cin, cout, k, stride))
    }

    private Conv2d newConv(int cin, int cout, int k, int stride = 1, int groups = 1) {
        new Conv2d(cin, cout, k, stride, k.intdiv(2), 1, groups, true, seed++)
    }

    // two convolutions with a shortcut around them
    class Block {
        Module c1, c2, skip
        Block(int cin, int cout) {
            c1 = conv3(cin, cout)
            c2 = conv3(cout, cout)
            skip = cin != cout ? conv(cin, cout, 1) : null
        }
        Tensor call(Tensor x) {
            def h = c2.forward(c1.forward(x).silu())
            h.add(skip ? skip.forward(x) : x).silu()
        }
    }

    private Conv2d inp, out
    private List<Block> down = [], up = []
    private List<Conv2d> pool = []
    private Block mid

    HalfUNet(List<Integer> ch = [24, 48, 96], long seed = 0) {
        this.seed = seed
        inp = conv(4, ch[0], 3)
        int c = ch[0]
        ch.each { int co ->
            down << new Block(c, co)
            c = co
        }
        pool = ch[0..<-1].collect { int co -> conv(co, co, 3, 2) }   // stride 2: half the size
        mid = new Block(c, c)
        ch[0..<-1].reverse().each { int co ->
            up << new Block(c + co, co)
            c = co
        }
        out = conv(c, 3, 3)
    }

    @Override
    Tensor forward(Tensor x) {
        def h = inp.forward(x)
        def skips = []
        down.eachWithIndex { b, i ->
            h = b(h)
            if (i < pool.size()) {
                skips << h
                h = pool[i].forward(h)
            }
        }
        h = mid(h)
        up.each { b ->
            h = b(Tensor.cat(1, F.upsampleNearest(h, 2f), skips.removeLast()))
        }
        out.forward(h)
    }
}

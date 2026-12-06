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

// A desktop take on Justin McLean's CoreS3 app: draw a butterfly from noise, showing the
// network's guess after every step. Built with Groovy 7's groovy-fx (JavaFX).
// -Dshot=out/viewer.png draws one butterfly, saves a snapshot of the window and exits.

import ai.beestream.jitnn.Grad
import ai.beestream.jitnn.JitnnRuntime
import ai.beestream.jitnn.Tensor
import javafx.scene.image.ImageView
import javafx.scene.image.WritableImage
import org.apache.groovy.groovyfx.SceneGraphBuilder

import javax.imageio.ImageIO
import java.awt.image.BufferedImage
import java.nio.file.Path
import java.util.concurrent.Executors

import static Diffusion.*

def networks = [
    'Trained in Groovy': HalfUNet.load(Path.of('out/train-tornado/ema.safetensors')),
    "Justin's (PyTorch)": HalfUNet.fromPyTorch(Path.of('models/butterfly.safetensors'), Path.of('models/butterfly-params.json'))
]
def device = JitnnRuntime.onMetal() ? 'GPU (Metal)' : JitnnRuntime.backend().toString()
def shot = System.getProperty('shot')
def firstNetwork = networks.keySet().toList()[System.getProperty('net') == 'justin' ? 1 : 0]

// a left half, mirrored into a whole butterfly
WritableImage butterfly(float[] x) {
    def img = new WritableImage(2 * W, H)
    def pixels = img.pixelWriter
    for (r in 0..<H) for (col in 0..<2 * W) {
        pixels.setArgb(col, r, 0xff << 24 | rgb(x, 0, r, col < W ? col : 2 * W - 1 - col))   // opaque
    }
    img
}

def ui = SceneGraphBuilder.fxBuilder {
    stage(id: 'window', title: 'Butterflies from noise', show: true, onCloseRequest: { System.exit(0) }) {
        scene {
            vbox(spacing: 10, padding: 16, alignment: 'CENTER', prefWidth: 400, style: '-fx-background-color: #1e1f24') {
                label(id: 'caption', text: 'Loading...', textFill: 'white', font: 16)
                imageView(id: 'view', fitWidth: 256, fitHeight: 256, smooth: true)
                progressBar(id: 'progress', prefWidth: 256, progress: 0, style: '-fx-accent: #ffa500')
                label(id: 'status', text: ' ', textFill: '#8c8e94')
                hbox(id: 'strip', spacing: 3, alignment: 'CENTER', minHeight: 32)
                gridPane(hgap: 10, vgap: 8, alignment: 'CENTER') {
                    label('Network', row: 0, column: 0, textFill: 'white')
                    choiceBox(id: 'network', items: networks.keySet().toList(), value: firstNetwork, row: 0, column: 1)
                    label('Steps', row: 1, column: 0, textFill: 'white')
                    choiceBox(id: 'steps', items: [5, 7, 10, 20], value: Integer.getInteger('steps', 10), row: 1, column: 1)
                    label('Pause (ms)', row: 2, column: 0, textFill: 'white')
                    slider(id: 'pause', min: 0, max: 400, value: shot ? 0 : 150, showTickLabels: true, majorTickUnit: 100, row: 2, column: 1)
                    checkBox(id: 'sameSeed', text: 'Same seed', textFill: 'white', row: 3, column: 1)
                }
                button(id: 'again', text: 'Draw another', defaultButton: true)
            }
        }
    }
}

def sampler = Executors.newSingleThreadExecutor { r -> new Thread(r, 'sampler').tap { daemon = true } }
sampler.submit {   // the first run of each network compiles its GPU plan: do that before timing anything
    networks.values().each { net -> Grad.inference { net.forward(Tensor.of(withTime(gaussian(1, 0), 1), 1, C + 1, H, W)) }.toFloatArray() }
}
long seed = Long.getLong('seed', 0) - 1
Closure draw
draw = {
    ui.fx {   // read the settings and reset the display on the JavaFX thread
        if (again.disabled) return
        if (!sameSeed.selected || seed < 0) seed++
        def net = networks[network.value], n = steps.value as int, wait = pause.value as long
        again.disable = true
        caption.text = "Drawing butterfly #$seed from noise"
        progress.progress = 0
        strip.children.setAll((1..n).collect { new ImageView(fitWidth: Math.min(32, 360.intdiv(n) - 3), preserveRatio: true, smooth: true) })
        view.image = butterfly(gaussian(1, seed))
        sampler.submit {
            try {
                long start = System.nanoTime(), inNetwork = 0
                sample(gaussian(1, seed), n, { float[] x, Double t ->
                    long t0 = System.nanoTime()
                    def v = Grad.inference { net.forward(Tensor.of(withTime(x, t), 1, C + 1, H, W)) }.toFloatArray()
                    inNetwork += System.nanoTime() - t0
                    v
                }) { int step, float[] guess ->
                    def img = butterfly(guess)   // the clean picture the network sees in the noise
                    ui.fxLater {
                        view.image = img
                        strip.children[step - 1].image = img
                        progress.progress = step / n
                    }
                    if (wait) Thread.sleep(wait)
                }
                double total = (System.nanoTime() - start) / 1e9d, network = inNetwork / 1e9d
                ui.fxLater {
                    caption.text = 'Click for another'
                    status.text = sprintf('%d steps on the %s: network %.0f ms, %.1f s in all', n, device, network * 1000, total)
                    again.disable = false
                    if (shot) saveAndExit(window.scene.snapshot(null), shot)
                }
            } catch (Throwable t) {
                t.printStackTrace()
                System.exit(1)
            }
        }
    }
}

void saveAndExit(WritableImage img, String path) {
    def out = new BufferedImage(img.width as int, img.height as int, BufferedImage.TYPE_INT_ARGB)
    def pixels = img.pixelReader
    for (y in 0..<out.height) for (x in 0..<out.width) out.setRGB(x, y, pixels.getArgb(x, y))
    new File(path).tap { parentFile?.mkdirs(); ImageIO.write(out, 'png', it) }
    println "saved $path"
    System.exit(0)
}

try {
    ui.fx {
        again.onAction = { draw() }
        view.onMouseClicked = { draw() }
    }
    draw()
} catch (Throwable t) {   // otherwise the JavaFX thread keeps a broken window open
    t.printStackTrace()
    System.exit(1)
}

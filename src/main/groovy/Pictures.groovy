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

// Grids of butterflies as AWT images and PNG files, for the JVM scripts. (The sampler uses
// Diffusion.gridPixels and Png instead, keeping AWT out of its native image.)

import groovy.transform.CompileStatic

import javax.imageio.ImageIO
import java.awt.image.BufferedImage

@CompileStatic
class Pictures {
    static BufferedImage grid(float[] x, int cols = 8, int scale = 2) {
        def (int[] pixels, int width, int height) = Diffusion.gridPixels(x, cols, scale)
        new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB).tap { setRGB(0, 0, width, height, pixels, 0, width) }
    }

    static void save(BufferedImage img, String path) {
        def f = new File(path)
        f.parentFile?.mkdirs()
        ImageIO.write(img, 'png', f)
    }
}

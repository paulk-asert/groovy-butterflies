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

// A minimal PNG writer (8-bit RGB, no AWT), so the sampler also works as a native image.

import groovy.transform.CompileStatic

import java.nio.ByteBuffer
import java.util.zip.CRC32
import java.util.zip.DeflaterOutputStream

@CompileStatic
class Png {
    static void write(int[] rgb, int width, int height, File file) {
        def scanlines = new byte[height * (1 + 3 * width)]   // each row: filter 0 (none), then RGB
        int i = 0
        for (int y in 0..<height) {
            scanlines[i++] = 0
            for (int x in 0..<width) {
                int p = rgb[y * width + x]
                scanlines[i++] = (byte) (p >> 16); scanlines[i++] = (byte) (p >> 8); scanlines[i++] = (byte) p
            }
        }
        def raw = new ByteArrayOutputStream()
        new DeflaterOutputStream(raw).withCloseable { it.write(scanlines) }
        file.parentFile?.mkdirs()
        file.withOutputStream { out ->
            out.write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A] as byte[])   // \x89PNG\r\n\x1a\n
            chunk(out, 'IHDR', ByteBuffer.allocate(13).putInt(width).putInt(height).put([8, 2, 0, 0, 0] as byte[]).array())
            chunk(out, 'IDAT', raw.toByteArray())
            chunk(out, 'IEND', new byte[0])
        }
    }

    private static void chunk(OutputStream out, String type, byte[] data) {
        def crc = new CRC32()
        crc.update(type.bytes)
        crc.update(data)
        out.write(ByteBuffer.allocate(4).putInt(data.length).array())
        out.write(type.bytes)
        out.write(data)
        out.write(ByteBuffer.allocate(4).putInt((int) crc.value).array())
    }
}

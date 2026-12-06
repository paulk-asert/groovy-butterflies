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

// The training data: 1,000 public-domain (CC0) butterfly photos from the Smithsonian, via
// huggan/smithsonian_butterflies_subset on Hugging Face, read with Apache Parquet's parquet-java.

import groovy.transform.CompileStatic
import org.apache.parquet.ParquetReadOptions
import org.apache.parquet.bytes.BytesInput
import org.apache.parquet.compression.CompressionCodecFactory
import org.apache.parquet.compression.CompressionCodecFactory.BytesInputCompressor
import org.apache.parquet.compression.CompressionCodecFactory.BytesInputDecompressor
import org.apache.parquet.conf.PlainParquetConfiguration
import org.apache.parquet.example.data.Group
import org.apache.parquet.example.data.simple.convert.GroupRecordConverter
import org.apache.parquet.hadoop.ParquetFileReader
import org.apache.parquet.hadoop.metadata.CompressionCodecName
import org.apache.parquet.io.ColumnIOFactory
import org.apache.parquet.io.LocalInputFile
import org.apache.parquet.schema.MessageType
import org.apache.parquet.schema.MessageTypeParser
import org.xerial.snappy.Snappy

import javax.imageio.ImageIO
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.nio.ByteBuffer
import java.nio.file.Path

import static java.awt.Color.WHITE

@CompileStatic // parquet-java's classes mention Hadoop types; static calls keep Groovy's runtime away from them
class Butterflies {
    // just the two columns we need
    static final MessageType SCHEMA = MessageTypeParser.parseMessageType('''
        message butterflies {
            optional binary scientific_name (STRING);
            optional group image { optional binary bytes; }
        }''')

    // name and image (shrunk to size x size as it is read) for every row
    static List<Map> read(Path file, int size) {
        List<Map> rows = []
        def options = ParquetReadOptions.builder(new PlainParquetConfiguration())
            .withCodecFactory(new SnappyCodecs()).build()
        try (def reader = ParquetFileReader.open(new LocalInputFile(file), options)) {
            reader.requestedSchema = SCHEMA
            def columns = new ColumnIOFactory().getColumnIO(SCHEMA)
            for (def pages = reader.readNextRowGroup(); pages; pages = reader.readNextRowGroup()) {
                def records = columns.getRecordReader(pages, new GroupRecordConverter(SCHEMA))
                pages.rowCount.times {
                    Group row = records.read()
                    rows << [name : row.getString('scientific_name', 0),
                             image: square(ImageIO.read(new ByteArrayInputStream(row.getGroup('image', 0).getBinary('bytes', 0).bytes)), size)]
                }
            }
        }
        rows
    }

    // flatten onto white, pad to a square (keeping the whole butterfly), shrink to size x size
    static BufferedImage square(BufferedImage src, int size) {
        int s = Math.max(src.width, src.height)
        def img = new BufferedImage(s, s, BufferedImage.TYPE_INT_RGB)
        img.createGraphics().with {
            color = WHITE
            fillRect(0, 0, s, s)
            drawImage(src, (s - src.width).intdiv(2), (s - src.height).intdiv(2), null)
            dispose()
        }
        while (img.width > size) {   // halve at a time, then a last bicubic step: no aliasing
            int next = Math.max(size, img.width.intdiv(2))
            def smaller = new BufferedImage(next, next, BufferedImage.TYPE_INT_RGB)
            smaller.createGraphics().with {
                setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC)
                drawImage(img, 0, 0, next, next, null)
                dispose()
            }
            img = smaller
        }
        img
    }

    // Each photo gives two training examples: its left half, and its right half mirrored, both
    // [3, size, size / 2] in [-1, 1]. The network only ever draws a left half.
    static float[] halves(List<BufferedImage> images, int size) {
        int w = size.intdiv(2), plane = size * w
        def out = new float[images.size() * 2 * 3 * plane]
        images.eachWithIndex { BufferedImage img, int n ->
            for (int side in 0..1) {
                int base = (n * 2 + side) * 3 * plane
                for (int r in 0..<size) {
                    for (int c in 0..<w) {
                        int rgb = img.getRGB(side == 0 ? c : size - 1 - c, r)
                        for (int ch in 0..2) {
                            out[base + ch * plane + r * w + c] = (float) (((rgb >> (16 - 8 * ch)) & 0xff) / 127.5d - 1)
                        }
                    }
                }
            }
        }
        out
    }
}

// parquet-java's default codec factory builds a full Hadoop Configuration just to find Snappy;
// this one decompresses Snappy (the file's codec) with snappy-java directly
@CompileStatic
class SnappyCodecs implements CompressionCodecFactory {
    BytesInputDecompressor getDecompressor(CompressionCodecName codec) {
        if (codec !in [CompressionCodecName.SNAPPY, CompressionCodecName.UNCOMPRESSED]) {
            throw new UnsupportedOperationException("No $codec decompressor")
        }
        boolean snappy = codec == CompressionCodecName.SNAPPY
        new BytesInputDecompressor() {
            BytesInput decompress(BytesInput bytes, int size) {
                snappy ? BytesInput.from(Snappy.uncompress(bytes.toByteArray())) : bytes
            }
            void decompress(ByteBuffer input, int compressedSize, ByteBuffer output, int size) {
                byte[] src = new byte[compressedSize]
                input.get(src)
                output.put(snappy ? Snappy.uncompress(src) : src)
            }
            void release() {}
        }
    }
    BytesInputCompressor getCompressor(CompressionCodecName codec) { throw new UnsupportedOperationException('read only') }
    void release() {}
}

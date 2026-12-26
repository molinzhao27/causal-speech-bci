package org.bitexperiments.bci.data

import java.nio.ByteBuffer

/** 3 s of observed 20 ms TX bins plus one quantum for display interpolation.
 * Single writer. Canvas copies the pixels once per arrival, never per frame. */
class RasterRing {
    private val pixels = IntArray(WIDTH * ROWS) { BLACK }
    private val incoming = IntArray(CHUNK * ROWS)
    private var next = 0

    fun stage(spikes: ByteBuffer, count: Int) {
        for (t in 0 until count) {
            for (ch in 0 until ROWS) {
                val value = spikes.getFloat((t * CHANNELS + ch) * 4)
                val z = ((value + .45f) / 2.8f).coerceIn(0f, 1f)
                val squared = z * z
                val red = 9 + (204 * squared).toInt()
                val green = 11 + (120 * z + 104 * squared).toInt()
                val blue = 15 + (168 * z + 68 * squared).toInt()
                incoming[t * ROWS + ch] = (255 shl 24) or (red shl 16) or (green shl 8) or blue
            }
        }
    }

    @Synchronized fun commit(count: Int) {
        for (t in 0 until count) {
            for (ch in 0 until ROWS) pixels[ch * WIDTH + next] = incoming[t * ROWS + ch]
            next = (next + 1) % WIDTH
        }
    }

    @Synchronized fun copyTo(out: IntArray) {
        for (row in 0 until ROWS) {
            val base = row * WIDTH
            pixels.copyInto(out, base, base + next, base + WIDTH)
            pixels.copyInto(out, base + WIDTH - next, base, base + next)
        }
    }

    @Synchronized fun clear() { pixels.fill(BLACK); next = 0 }

    companion object {
        const val ROWS = 256
        const val VISIBLE = 150
        const val WIDTH = VISIBLE + CHUNK
        const val BLACK = 0xff090b0f.toInt()
    }
}

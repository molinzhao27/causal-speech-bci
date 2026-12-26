package org.bitexperiments.bci.ui

import android.graphics.Bitmap
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.graphics.createBitmap
import androidx.core.graphics.withClip
import org.bitexperiments.bci.Phase
import org.bitexperiments.bci.StudioState
import org.bitexperiments.bci.data.BIN_MS
import org.bitexperiments.bci.data.RasterRing

/** Only the last observed packet scrolls into view. No reads from future bins.
 * Draw four bitmap strips per frame instead of issuing 38,400 draw calls. */
@Composable
internal fun NeuralRasterCanvas(ring: RasterRing, s: StudioState, modifier: Modifier = Modifier) {
    val raster = remember(ring) { RasterImage() }
    val remaining = remember(ring) { Animatable(0f) }
    var generation by remember(ring) { mutableIntStateOf(0) }
    val count = s.take.count
    LaunchedEffect(ring, s.take.position, s.take.recoveries, s.phase) {
        ring.copyTo(raster.pixels)
        raster.image.setPixels(raster.pixels, 0, RasterRing.WIDTH, 0, 0, RasterRing.WIDTH, RasterRing.ROWS)
        generation++
        if (count > 0 && s.phase == Phase.PLAYING) {
            remaining.snapTo(count.toFloat())
            remaining.animateTo(0f, tween((count * BIN_MS / s.speed).toInt(), easing = LinearEasing))
        } else remaining.snapTo(0f)
    }
    Row(modifier.semantics { contentDescription = "Threshold crossings, four arrays, last three seconds" }) {
        Column(Modifier.fillMaxHeight().width(36.dp)) {
            for (label in listOf("v6v", "4", "55b", "d6v")) {
                Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                    Text(label, color = Muted, fontFamily = Mono, fontSize = 11.sp)
                }
            }
        }
        Canvas(Modifier.fillMaxSize()) {
            if (generation == 0) return@Canvas
            val step = size.width / RasterRing.VISIBLE
            val left = -(RasterRing.WIDTH - RasterRing.VISIBLE - remaining.value) * step
            val band = size.height / 4f
            val gap = 1.5.dp.toPx()
            drawIntoCanvas { target ->
                target.nativeCanvas.withClip(0f, 0f, size.width, size.height) {
                    for (i in 0..3) {
                        raster.dst.set(left, i * band + gap, left + step * RasterRing.WIDTH, (i + 1) * band - gap)
                        drawBitmap(raster.image, raster.src[i], raster.dst, raster.paint)
                    }
                }
            }
        }
    }
}

private class RasterImage {
    val paint = Paint().apply { isFilterBitmap = false }
    val src = Array(4) { Rect(0, it * 64, RasterRing.WIDTH, it * 64 + 64) }
    val dst = RectF()
    val image = createBitmap(RasterRing.WIDTH, RasterRing.ROWS, Bitmap.Config.ARGB_8888)
    val pixels = IntArray(RasterRing.WIDTH * RasterRing.ROWS)
}

// BenchService.kt -- times one analysis sample's stages in a non-debuggable
// build (debuggable ART runs these Kotlin loops several times slower, so the
// debug build's own timing misleads). Synthetic frames at the sizes a 1080p
// match produces: the 960x540 near proxy and a 1098x314 far band.
package com.build2launch.anyatennis

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.util.Log
import com.build2launch.anya2.engine.Court
import com.build2launch.anya2.engine.FarBand
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.LetterboxGeometry
import com.build2launch.anya2.perception.PerceiveRules
import com.build2launch.anya2.perception.SwscaleBt601
import com.build2launch.anya2.perception.YuvPlanes
import com.build2launch.anya2.perception.decodePeople
import com.build2launch.anya2.perception.grayscale
import com.build2launch.anya2.perception.letterbox
import com.build2launch.anyatennis.analysis.ComputeProfile
import com.build2launch.anyatennis.analysis.LitePoseRunner
import kotlin.concurrent.thread

// A foreground service, not an activity: it runs while another app is on screen
// (an activity in the back is frozen within seconds).
//   adb shell am start-foreground-service -n com.build2launch.anyatennis.bench/com.build2launch.anyatennis.BenchService
class BenchService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel("bench", "Bench", NotificationManager.IMPORTANCE_LOW))
        val notification = Notification.Builder(this, "bench").setSmallIcon(R.drawable.ic_recording).setContentTitle("Timing pose").build()
        startForeground(2, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        thread(name = "bench") {
            runCatching { bench() }.onFailure { Log.e(TAG, "bench failed", it) }
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun yuv(w: Int, h: Int): YuvPlanes {
        val cw = (w + 1) / 2; val ch = (h + 1) / 2
        val y = ByteArray(w * h) { ((it % w) * 255 / w).toByte() }
        val u = ByteArray(cw * ch) { (100 + it % 50).toByte() }
        val v = ByteArray(cw * ch) { (140 - it % 40).toByte() }
        return YuvPlanes(w, h, y, w, u, 0, v, 0, cw, 1)
    }

    private fun bench() {
        val profiles = listOf(
            "gpu sustained" to ComputeProfile(ComputeProfile.Hardware.GPU, "bench"),
            "cpu x1" to ComputeProfile(ComputeProfile.Hardware.CPU, "bench", cpuThreads = 1),
            "cpu x4" to ComputeProfile(ComputeProfile.Hardware.CPU, "bench", cpuThreads = 4),
            "cpu x4 no-xnnpack" to ComputeProfile(ComputeProfile.Hardware.CPU, "bench", cpuThreads = 4, xnnpack = false),
        )
        for ((label, profile) in profiles) bench(label, profile)
        val gpu = ComputeProfile(ComputeProfile.Hardware.GPU, "bench")
        overlapped("both GPU", gpu, gpu)
        overlapped("near GPU, far CPU x4", gpu, ComputeProfile(ComputeProfile.Hardware.CPU, "bench", cpuThreads = 4))
        overlapped("near CPU x4, far GPU", ComputeProfile(ComputeProfile.Hardware.CPU, "bench", cpuThreads = 4), gpu)
    }

    /** Wall time per sample with the two passes on two threads, as AnalysisScheduler runs them. */
    private fun overlapped(label: String, nearProfile: ComputeProfile, farProfile: ComputeProfile) {
        val band = FarBand(692, 38, 1241, 195, 2.0, 2.0)
        val farThread = java.util.concurrent.Executors.newSingleThreadExecutor()
        val nearGeometry = LetterboxGeometry(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT, PerceiveRules.NEAR_IMGSZ)
        val farGeometry = LetterboxGeometry(band.encodedWidth, band.encodedHeight, PerceiveRules.FAR_IMGSZ)
        val near = LitePoseRunner.create(this, nearGeometry.inputWidth, nearGeometry.inputHeight, nearProfile)
        val far = farThread.submit(java.util.concurrent.Callable {
            LitePoseRunner.create(this, farGeometry.inputWidth, farGeometry.inputHeight, farProfile) }).get()
        val perceiver = com.build2launch.anya2.perception.Perceiver(near, far, band)
        val converter = SwscaleBt601(false)
        val n = BgrImage(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT, converter.toBgr(yuv(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT)))
        val f = BgrImage(band.encodedWidth, band.encodedHeight, converter.toBgr(yuv(band.encodedWidth, band.encodedHeight)))
        val runs = 60
        var start = 0L
        for (i in 0 until runs + 10) {
            if (i == 10) start = System.nanoTime()
            val farRow = farThread.submit(java.util.concurrent.Callable { perceiver.far(f) })
            perceiver.near(n)
            farRow.get()
        }
        val ms = (System.nanoTime() - start) / 1e6 / runs
        Log.i(TAG, "[overlapped: $label] %.1f ms per sample, %.1f samples/s (live needs 15)".format(ms, 1000 / ms))
        near.close(); farThread.submit { far.close() }.get(); farThread.shutdown()
    }

    private fun bench(label: String, profile: ComputeProfile) {
        val band = FarBand(692, 38, 1241, 195, 2.0, 2.0)
        val nearGeometry = LetterboxGeometry(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT, PerceiveRules.NEAR_IMGSZ)
        val farGeometry = LetterboxGeometry(band.encodedWidth, band.encodedHeight, PerceiveRules.FAR_IMGSZ)
        val near = LitePoseRunner.create(this, nearGeometry.inputWidth, nearGeometry.inputHeight, profile)
        val far = LitePoseRunner.create(this, farGeometry.inputWidth, farGeometry.inputHeight, profile)
        val converter = SwscaleBt601(false)
        val nearYuv = yuv(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT)
        val farYuv = yuv(band.encodedWidth, band.encodedHeight)
        val nearInput = BgrImage(nearGeometry.inputWidth, nearGeometry.inputHeight)
        val farInput = BgrImage(farGeometry.inputWidth, farGeometry.inputHeight)
        val names = listOf("yuv->bgr", "letterbox", "convert", "interpreter", "decode", "grayscale", "near pose", "far pose")
        val total = LongArray(names.size)
        val runs = 60
        for (i in 0 until runs + 10) {
            val t = LongArray(names.size)
            var s = System.nanoTime()
            val n = BgrImage(nearYuv.width, nearYuv.height, converter.toBgr(nearYuv))
            val f = BgrImage(farYuv.width, farYuv.height, converter.toBgr(farYuv))
            t[0] = System.nanoTime() - s; s = System.nanoTime()
            letterbox(n, nearGeometry, out = nearInput); letterbox(f, farGeometry, out = farInput)
            t[1] = System.nanoTime() - s
            val nearMaps = near.run(nearInput)
            t[2] += near.lastConvertNanos; t[3] += near.lastInferNanos; t[6] = near.lastInferNanos
            s = System.nanoTime(); decodePeople(nearMaps, nearGeometry); t[4] += System.nanoTime() - s
            val farMaps = far.run(farInput)
            t[2] += far.lastConvertNanos; t[3] += far.lastInferNanos; t[7] = far.lastInferNanos
            s = System.nanoTime(); decodePeople(farMaps, farGeometry); t[4] += System.nanoTime() - s
            s = System.nanoTime(); grayscale(n); t[5] = System.nanoTime() - s
            if (i >= 10) for (k in t.indices) total[k] += t[k]
        }
        Log.i(TAG, "[$label] pose near ${near.hardware}, far ${far.hardware}; per sample: " +
            names.indices.joinToString { "${names[it]} %.1f ms".format(total[it] / 1e6 / runs) } +
            "; total %.1f ms".format(total.take(6).sum() / 1e6 / runs))
        near.close(); far.close()
    }

    companion object { private const val TAG = "AnyaBench" }
}

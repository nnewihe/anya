// CameraSession.kt -- the back wide camera at 4K or 1080p, 30 fps, into the frame pipeline
// (CameraSession.swift's twin). Set up for measurement, not for pretty video:
//   - video stabilisation OFF: it crops and shifts the picture frame to frame,
//     which would move the court under the tapped corners
//   - zoom 1x on the main back camera, never the ultra-wide (different geometry)
//   - one camera stream only (the pipeline's SurfaceTexture), so every phone
//     that offers the size at 30 fps at all can run it; the pipeline makes every
//     other picture
//   - the size is a CaptureResolution (Settings); a match keeps the one it began with
package com.build2launch.anyatennis.capture

import android.annotation.SuppressLint
import android.content.Context
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Range
import android.util.Size
import android.view.Surface
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.concurrent.Executor
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class CameraSession(private val context: Context) {
    class SetupError(message: String) : Exception(message)

    /** What the chosen camera is, decided before it opens. */
    class Choice(val id: String, val resolution: CaptureResolution, val sensorFlipped: Boolean, val clockIsBoottime: Boolean)

    private val manager = context.getSystemService(CameraManager::class.java)
    private val thread = HandlerThread("anya.camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val executor = Executor { handler.post(it) }
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    /** The camera went away (another app took it, or an error): the recording must pause. */
    @Volatile var onInterrupted: ((String) -> Unit)? = null

    val isOpen: Boolean get() = session != null

    /** The main back camera, if it records `resolution` at 30 fps. */
    fun choose(resolution: CaptureResolution): Choice {
        val id = backCamera() ?: throw SetupError("No back camera found.")
        val characteristics = manager.getCameraCharacteristics(id)
        if (!records(characteristics, resolution)) {
            throw SetupError("This phone's camera cannot record ${resolution.label} at 30 fps.")
        }
        val orientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        val source = characteristics.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
        return Choice(id, resolution, sensorFlipped = orientation == 270,
            clockIsBoottime = source == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME)
    }

    /** The sizes the main back camera records at 30 fps and the phone can encode (empty if there is none). */
    fun supportedResolutions(): Set<CaptureResolution> = runCatching {
        val id = backCamera() ?: return emptySet()
        val characteristics = manager.getCameraCharacteristics(id)
        CaptureResolution.entries.filter {
            records(characteristics, it) && MasterCodec.choose(it.width, it.height, FPS, it.masterBitRate) != null
        }.toSet()
    }.getOrDefault(emptySet())

    private fun backCamera(): String? = manager.cameraIdList.firstOrNull {
        manager.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
    }

    private fun records(characteristics: CameraCharacteristics, resolution: CaptureResolution): Boolean {
        val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return false
        val size = Size(resolution.width, resolution.height)
        val supportsSize = map.getOutputSizes(android.graphics.SurfaceTexture::class.java)?.contains(size) == true
        val fastEnough = supportsSize &&
            map.getOutputMinFrameDuration(android.graphics.SurfaceTexture::class.java, size) <= 1_000_000_000L / FPS + 1000
        val ranges = characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES).orEmpty()
        return fastEnough && ranges.any { it.upper >= FPS && it.lower <= FPS }
    }

    /** Open `choice` and stream into `target` (the pipeline's input surface). */
    @SuppressLint("MissingPermission")   // the caller has checked CAMERA
    suspend fun open(choice: Choice, target: Surface) {
        close()
        val camera = suspendCancellableCoroutine { continuation ->
            manager.openCamera(choice.id, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) { if (continuation.isActive) continuation.resume(camera) }
                override fun onDisconnected(camera: CameraDevice) {
                    camera.close()
                    if (continuation.isActive) continuation.resumeWithException(SetupError("The camera is in use by another app."))
                    else interrupted("the camera was taken by another app")
                }
                override fun onError(camera: CameraDevice, error: Int) {
                    camera.close()
                    if (continuation.isActive) continuation.resumeWithException(SetupError("The camera failed to open ($error)."))
                    else interrupted("the camera stopped (error $error)")
                }
            })
        }
        device = camera
        val configured = suspendCancellableCoroutine { continuation ->
            val outputs = listOf(OutputConfiguration(target))
            camera.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
                object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(session: CameraCaptureSession) { continuation.resume(session) }
                    override fun onConfigureFailed(session: CameraCaptureSession) {
                        continuation.resumeWithException(SetupError("The camera refused ${choice.resolution.label} at 30 fps."))
                    }
                }))
        }
        session = configured
        val request = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
            addTarget(target)
            set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(FPS, FPS))
            set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
            if (Build.VERSION.SDK_INT >= 30) set(CaptureRequest.CONTROL_ZOOM_RATIO, 1f)
            set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
        }.build()
        configured.setRepeatingRequest(request, null, handler)
    }

    private fun interrupted(why: String) {
        session = null
        device = null
        onInterrupted?.invoke(why)
    }

    fun close() {
        runCatching { session?.close() }
        runCatching { device?.close() }
        session = null
        device = null
    }

    companion object {
        const val FPS = 30
    }
}

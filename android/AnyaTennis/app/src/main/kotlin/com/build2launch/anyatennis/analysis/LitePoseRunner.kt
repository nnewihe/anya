// LitePoseRunner.kt -- yolov8n-pose on LiteRT (assets/pose.tflite, exported by
// ios/AnyaTennis/tools/export_pose_tflite.py), the Android twin of PoseModel.swift's
// model half. Decode and NMS are :perception's (PoseDecode.kt), shared with tests.
//
// One runner per pass, each resized ONCE to its pass's input (near 640x384, far
// 960xH fixed for the match): the GPU delegate re-prepares on every resize, so
// a runner never alternates shapes.
package com.build2launch.anyatennis.analysis

import android.content.Context
import android.util.Log
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.PoseRunner
import com.build2launch.anya2.perception.RawPoseMap
import com.build2launch.anyatennis.BuildConfig
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class LitePoseRunner private constructor(
    private val interpreter: Interpreter,
    private val delegate: GpuDelegate?,
    val width: Int,
    val height: Int,
    val hardware: ComputeProfile.Hardware,
) : PoseRunner, Closeable {
    private val input: ByteBuffer = ByteBuffer.allocateDirect(width * height * 3 * 4).order(ByteOrder.nativeOrder())
    private val staging = FloatArray(width * height * 3)
    private val outputs: Map<Int, FloatBuffer>
    private val maps: List<NhwcMap>

    init {
        // Pick each map by its height: the converter doesn't promise the index order.
        val byIndex = HashMap<Int, FloatBuffer>()
        val found = ArrayList<NhwcMap>()
        for (index in 0 until interpreter.outputTensorCount) {
            val shape = interpreter.getOutputTensor(index).shape()   // [1, h, w, 116]
            val stride = height / shape[1]
            val buffer = ByteBuffer.allocateDirect(shape[1] * shape[2] * shape[3] * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            byIndex[index] = buffer
            found += NhwcMap(stride, shape[1], shape[2], shape[3], buffer)
        }
        check(found.map { it.stride }.sorted() == listOf(8, 16, 32)) { "pose model outputs are not p8/p16/p32" }
        outputs = byIndex
        maps = found.sortedBy { it.stride }
    }

    override fun run(input: BgrImage): List<RawPoseMap> {
        require(input.width == width && input.height == height) { "pose input ${input.width}x${input.height}, runner is ${width}x$height" }
        val t0 = System.nanoTime()
        // BGR bytes -> RGB float /255, the Ultralytics preprocessing: through a
        // float array and one bulk put (a put per value is several times slower).
        val p = input.pixels
        val f = staging
        var i = 0
        while (i < p.size) {
            f[i] = UNIT[p[i + 2].toInt() and 0xFF]
            f[i + 1] = UNIT[p[i + 1].toInt() and 0xFF]
            f[i + 2] = UNIT[p[i].toInt() and 0xFF]
            i += 3
        }
        this.input.rewind()
        this.input.asFloatBuffer().put(f)
        this.input.rewind()
        for (buffer in outputs.values) buffer.rewind()
        val t1 = System.nanoTime()
        interpreter.runForMultipleInputsOutputs(arrayOf(this.input), outputs)
        val t2 = System.nanoTime()
        lastConvertNanos = t1 - t0; lastInferNanos = t2 - t1
        if (BuildConfig.DEBUG) {
            convertNanos += t1 - t0; inferNanos += t2 - t1
            if (++runs % 60 == 0) {
                Log.i(TAG, "${width}x$height: convert %.1f ms, interpreter %.1f ms".format(convertNanos / 6e7, inferNanos / 6e7))
                convertNanos = 0; inferNanos = 0
            }
        }
        return maps
    }

    /** The last run's input conversion and interpreter times (for the bench). */
    var lastConvertNanos = 0L; private set
    var lastInferNanos = 0L; private set
    private var runs = 0
    private var convertNanos = 0L
    private var inferNanos = 0L

    override fun close() {
        interpreter.close()
        delegate?.close()
    }

    /** One raw map, [1, h, w, 116] channel-last. */
    private class NhwcMap(
        override val stride: Int, override val height: Int, override val width: Int,
        private val channels: Int, private val data: FloatBuffer,
    ) : RawPoseMap {
        override fun value(channel: Int, row: Int, column: Int): Double =
            data.get((row * width + column) * channels + channel).toDouble()
    }

    companion object {
        private const val TAG = "AnyaPose"
        /** v / 255f for every byte value: the same floats the division gives. */
        private val UNIT = FloatArray(256) { it / 255f }

        /** A runner for `width` x `height` inputs on this device's profile, falling back to the CPU if the GPU refuses. */
        fun create(context: Context, width: Int, height: Int, profile: ComputeProfile = ComputeProfile.current(context)): LitePoseRunner {
            val model = loadModel(context)
            if (profile.hardware == ComputeProfile.Hardware.GPU) {
                try {
                    val delegate = GpuDelegate(profile.gpuOptions())
                    val interpreter = Interpreter(model, Interpreter.Options().addDelegate(delegate))
                    return prepared(interpreter, delegate, width, height, ComputeProfile.Hardware.GPU)
                } catch (error: Throwable) {
                    Log.w(TAG, "GPU delegate failed for ${width}x$height, using the CPU", error)
                }
            }
            val interpreter = Interpreter(model, Interpreter.Options().setNumThreads(profile.cpuThreads).setUseXNNPACK(profile.xnnpack))
            return prepared(interpreter, null, width, height, ComputeProfile.Hardware.CPU)
        }

        private fun prepared(interpreter: Interpreter, delegate: GpuDelegate?, width: Int, height: Int,
                             hardware: ComputeProfile.Hardware): LitePoseRunner {
            try {
                interpreter.resizeInput(0, intArrayOf(1, height, width, 3))
                interpreter.allocateTensors()
                return LitePoseRunner(interpreter, delegate, width, height, hardware)
            } catch (error: Throwable) {
                interpreter.close(); delegate?.close()
                throw error
            }
        }

        private fun loadModel(context: Context): MappedByteBuffer =
            context.assets.openFd("pose.tflite").use { fd ->
                FileInputStream(fd.fileDescriptor).channel.use { channel ->
                    channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
    }
}

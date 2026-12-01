// ComputeProfile.kt -- where the pose model runs on THIS phone (ComputeProfile.swift's twin).
//
//   GPU   LiteRT's GPU delegate, when its compatibility list supports this
//         device. It computes in fp16, as the iPhone's Neural Engine does.
//   CPU   XNNPACK on 4 threads otherwise, and whenever the delegate refuses
//         the model (LitePoseRunner falls back on its own).
//
// Debug builds can force a choice for A/B timing with the shared preference
// "AnyaComputeUnits" = cpu | gpu.
package com.build2launch.anyatennis.analysis

import android.content.Context
import com.build2launch.anyatennis.BuildConfig
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.gpu.GpuDelegateFactory

class ComputeProfile(val hardware: Hardware, val reason: String, val cpuThreads: Int = 4, val xnnpack: Boolean = true,
                     val sustainedSpeed: Boolean = true) {
    enum class Hardware { CPU, GPU }

    private var bestOptions: GpuDelegate.Options? = null

    fun gpuOptions(): GpuDelegate.Options = (bestOptions ?: GpuDelegate.Options()).apply {
        setPrecisionLossAllowed(true)
        setInferencePreference(if (sustainedSpeed) GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED
                               else GpuDelegateFactory.Options.INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER)
    }

    override fun toString() = "pose on $hardware ($reason)"

    companion object {
        val isEmulator: Boolean = android.os.Build.HARDWARE.contains("ranchu") || android.os.Build.HARDWARE.contains("goldfish")

        @Volatile private var detected: ComputeProfile? = null

        fun current(context: Context): ComputeProfile = detected ?: synchronized(this) {
            detected ?: detect(context).also { detected = it }
        }

        private fun detect(context: Context): ComputeProfile {
            if (BuildConfig.DEBUG) {
                when (context.getSharedPreferences("debug", Context.MODE_PRIVATE).getString("AnyaComputeUnits", null)) {
                    "cpu" -> return ComputeProfile(Hardware.CPU, "forced")
                    "gpu" -> return ComputeProfile(Hardware.GPU, "forced")
                }
            }
            if (isEmulator) {
                // XNNPACK's newest Arm kernels die with SIGILL under the emulator's
                // hypervisor on Apple silicon, so try the GPU and fall back to the
                // plain (slow) CPU kernels. Real phones never take this branch.
                return ComputeProfile(Hardware.GPU, "emulator", xnnpack = false)
            }
            return try {
                CompatibilityList().use { list ->
                    if (list.isDelegateSupportedOnThisDevice) {
                        ComputeProfile(Hardware.GPU, "GPU delegate supported").also { it.bestOptions = list.bestOptionsForThisDevice }
                    } else {
                        ComputeProfile(Hardware.CPU, "GPU delegate not supported on this device")
                    }
                }
            } catch (error: Throwable) {
                ComputeProfile(Hardware.CPU, "GPU check failed: ${error.message}")
            }
        }
    }
}

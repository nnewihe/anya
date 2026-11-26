// ReplayClip.kt  --  port of Anya2Engine/ReplayClip.swift
//
// Reads one clip written by ios/AnyaTennis/tools/export_replay.py: the corpus
// clip's cached pose passes (the INPUT) and main's own stage outputs (the
// REFERENCE the Kotlin pipeline is checked against). Used by the parity tests
// and the replay tool; nothing in the app depends on it.
package com.build2launch.anya2.engine

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.file.StandardOpenOption
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject

class ReplayClip(val directory: File) {
    @Serializable
    class ArrayLocation(val offset: Int, val count: Int, val shape: List<Int>, val dtype: String)

    @Serializable
    class CameraJSON(val frames: List<Int>, val warps: List<List<Double>>)

    @Serializable
    class Meta(
        val clip: String,
        val stem: String,
        val corners: List<List<Double>>,
        val homography: List<Double>? = null,   // what Python's cv2.getPerspectiveTransform returned
        val fps: Double,
        val stride: Int,
        val camera: CameraJSON? = null,
        val inputs: Map<String, ArrayLocation>,
        val reference: Map<String, ArrayLocation>,
    )

    private val json = Json { ignoreUnknownKeys = true }
    val meta: Meta = json.decodeFromString(Meta.serializer(), File(directory, "meta.json").readText())
    private val inputBytes = map(File(directory, "inputs.bin"))
    private val referenceBytes = map(File(directory, "reference.bin"))

    private fun map(file: File): ByteBuffer =
        FileChannel.open(file.toPath(), StandardOpenOption.READ).use { channel ->
            channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()).order(ByteOrder.LITTLE_ENDIAN)
        }

    // ---- Inputs

    val geometry: Geometry
        get() {
            val homography = Homography.fromCourtCorners(meta.corners.map { Point2(it[0], it[1]) })
            val camera = meta.camera ?: return Geometry(homography)
            val track = CameraTrack(camera.frames, camera.warps.map { Homography(it.toDoubleArray()) })
            return Geometry(homography, track)
        }

    fun poseDetections(pass: String): PoseDetections {
        val location = meta.inputs.getValue("$pass.confidences")
        return PoseDetections(location.shape[0], location.shape[1],
            float32Array(inputBytes, meta.inputs.getValue("$pass.keypoints")),
            float32Array(inputBytes, meta.inputs.getValue("$pass.boxes")),
            float32Array(inputBytes, location), meta.fps, meta.stride)
    }

    // ---- Reference outputs

    fun referenceFloat32(name: String): FloatArray = float32Array(referenceBytes, meta.reference.getValue(name))

    fun referenceFloat64(name: String): DoubleArray {
        val location = meta.reference.getValue(name)
        return DoubleArray(location.count) { referenceBytes.getDouble(location.offset + it * 8) }
    }

    fun referenceBool(name: String): BooleanArray {
        val location = meta.reference.getValue(name)
        return BooleanArray(location.count) { referenceBytes.get(location.offset + it).toInt() != 0 }
    }

    fun referenceJSON(): JsonObject = json.parseToJsonElement(File(directory, "reference.json").readText()).jsonObject

    private fun float32Array(bytes: ByteBuffer, location: ArrayLocation): FloatArray =
        FloatArray(location.count) { bytes.getFloat(location.offset + it * 4) }

    companion object {
        /** Every exported clip under `root`, optionally limited to `only` (clip directory names). */
        fun corpus(root: File, only: Set<String> = emptySet()): List<ReplayClip> =
            (root.listFiles() ?: emptyArray())
                .filter { File(it, "meta.json").exists() }
                .filter { only.isEmpty() || it.name in only }
                .sortedBy { it.name }
                .map { ReplayClip(it) }
    }
}

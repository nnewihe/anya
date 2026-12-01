// FeatureColumns.kt  --  port of Anya2Engine/Live/FeatureColumns.swift
//
// Lets the live pipeline build a detector's per-sample features a chunk at a
// time: start empty, then append the rows of each window it computes. Each
// feature class lists its columns once, here.
package com.build2launch.anya2.engine.live

import com.build2launch.anya2.engine.FarServeFeatures
import com.build2launch.anya2.engine.NearServeFeatures

/** A DoubleArray that grows at the end. */
class GrowableDoubles {
    private var data = DoubleArray(256)
    var size = 0
        private set

    fun append(values: DoubleArray, from: Int = 0, until: Int = values.size) {
        val count = until - from
        if (size + count > data.size) data = data.copyOf(maxOf(size + count, data.size * 2))
        System.arraycopy(values, from, data, size, count)
        size += count
    }

    operator fun get(i: Int): Double = data[i]
    fun slice(from: Int, until: Int): DoubleArray = data.copyOfRange(from, until)
    fun toArray(): DoubleArray = data.copyOf(size)
}

/** A BooleanArray that grows at the end. */
class GrowableBooleans {
    private var data = BooleanArray(256)
    var size = 0
        private set

    fun append(values: BooleanArray, from: Int, until: Int) {
        val count = until - from
        if (size + count > data.size) data = data.copyOf(maxOf(size + count, data.size * 2))
        System.arraycopy(values, from, data, size, count)
        size += count
    }

    fun toArray(): BooleanArray = data.copyOf(size)
}

/** Near-serve feature rows committed so far. */
class NearServeColumns(private val fps: Double) {
    private val numbers = List(12) { GrowableDoubles() }
    private val flags = List(2) { GrowableBooleans() }

    private fun numberColumns(f: NearServeFeatures) = listOf(
        f.ready, f.trophy, f.still, f.leftWristAboveShoulders, f.rightWristAboveShoulders,
        f.leftWristAboveHead, f.rightWristAboveHead, f.higherWristAboveShoulders,
        f.lowerWristAboveShoulders, f.higherWristAboveHead, f.higherWristSide, f.wristGap)

    private fun flagColumns(f: NearServeFeatures) = listOf(f.valid, f.inServeZone)

    /** Append rows [from, until) of a window's features. */
    fun appendRows(other: NearServeFeatures, from: Int, until: Int) {
        numberColumns(other).forEachIndexed { i, column -> numbers[i].append(column, from, until) }
        flagColumns(other).forEachIndexed { i, column -> flags[i].append(column, from, until) }
    }

    fun features(): NearServeFeatures {
        val n = numbers.map { it.toArray() }
        val b = flags.map { it.toArray() }
        return NearServeFeatures(fps, valid = b[0], ready = n[0], trophy = n[1],
            leftWristAboveShoulders = n[3], rightWristAboveShoulders = n[4],
            leftWristAboveHead = n[5], rightWristAboveHead = n[6], higherWristAboveShoulders = n[7],
            lowerWristAboveShoulders = n[8], higherWristAboveHead = n[9], higherWristSide = n[10],
            wristGap = n[11], still = n[2], inServeZone = b[1])
    }
}

/** Far-serve feature rows committed so far. */
class FarServeColumns(private val fps: Double) {
    private val numbers = List(14) { GrowableDoubles() }
    private val flags = List(2) { GrowableBooleans() }

    private fun numberColumns(f: FarServeFeatures) = listOf(
        f.ready, f.trophy, f.still, f.boxTravel, f.leftWristAboveShoulders, f.rightWristAboveShoulders,
        f.leftWristAboveHead, f.rightWristAboveHead, f.higherWristAboveShoulders,
        f.lowerWristAboveShoulders, f.higherWristAboveHead, f.higherWristSide,
        f.leftWristSideways, f.rightWristSideways)

    private fun flagColumns(f: FarServeFeatures) = listOf(f.valid, f.eligible)

    fun appendRows(other: FarServeFeatures, from: Int, until: Int) {
        numberColumns(other).forEachIndexed { i, column -> numbers[i].append(column, from, until) }
        flagColumns(other).forEachIndexed { i, column -> flags[i].append(column, from, until) }
    }

    fun features(): FarServeFeatures {
        val n = numbers.map { it.toArray() }
        val b = flags.map { it.toArray() }
        return FarServeFeatures(fps, valid = b[0], ready = n[0], trophy = n[1],
            leftWristAboveShoulders = n[4], rightWristAboveShoulders = n[5],
            leftWristAboveHead = n[6], rightWristAboveHead = n[7], higherWristAboveShoulders = n[8],
            lowerWristAboveShoulders = n[9], higherWristAboveHead = n[10], higherWristSide = n[11],
            leftWristSideways = n[12], rightWristSideways = n[13], still = n[2], boxTravel = n[3],
            eligible = b[1])
    }
}

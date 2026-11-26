// Contract.kt  --  port of Anya2Engine/Contract.swift (pipeline/anya2/contract.py)
//
// The one thing a detector emits: an Event. Detectors never exchange anything
// else, so each can be tuned without the others knowing.
package com.build2launch.anya2.engine

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
enum class EventKind(val raw: String) {
    @SerialName("near_serve") NEAR_SERVE("near_serve"),
    @SerialName("far_serve") FAR_SERVE("far_serve"),
    @SerialName("point_end") POINT_END("point_end");

    companion object {
        fun fromRaw(raw: String): EventKind = entries.first { it.raw == raw }
    }
}

/**
 * One detected point boundary.
 * `t` is always SECONDS ON THE SOURCE VIDEO's timeline -- never a pose-sample
 * index or a proxy frame number.
 */
@Serializable
data class Event(
    val t: Double,
    val p: Double,                          // confidence, 0..1
    val kind: EventKind,
    val track: Int? = null,                 // player slot (0, 1 near; 2, 3 far), if any
    val detail: Map<String, Double> = emptyMap(),  // diagnostics; far serves also carry "toss"
)

// Port of ios/AnyaTennis/Packages/Anya2Engine (Sources/Anya2Engine): the anya2
// point-detection pipeline from pipeline/anya2. Pure computation.
plugins {
    kotlin("jvm")
    kotlin("plugin.serialization")
}

kotlin { jvmToolchain(21) }

sourceSets {
    main {
        // One copy of the walking classifier's trees, shared with iOS
        // (written by ios/AnyaTennis/tools/export_walking_model.py).
        resources.srcDir("../../../ios/AnyaTennis/Packages/Anya2Engine/Sources/Anya2Engine/Resources")
    }
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.test {
    useJUnitPlatform()
    // The corpus parity check reads Python's exported stage outputs
    // (ios/AnyaTennis/tools/export_replay.py); it skips when unset.
    environment("ANYA2_REPLAY", System.getenv("ANYA2_REPLAY") ?: "")
    environment("ANYA2_CLIPS", System.getenv("ANYA2_CLIPS") ?: "")
    maxHeapSize = "4g"
    testLogging { events("passed", "skipped", "failed"); showStandardStreams = true }
}

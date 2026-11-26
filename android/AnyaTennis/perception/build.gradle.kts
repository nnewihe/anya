// The pure half of ios/AnyaTennis/Packages/Anya2Engine/Sources/Anya2Perception:
// frames -> people -> the perception log, with no Android or model runtime,
// so every bit-exact step tests on the JVM. The LiteRT pose runner and the
// OpenCV camera registration plug in through PoseRunner / CameraRegistrar.
plugins {
    kotlin("jvm")
}

kotlin { jvmToolchain(21) }

dependencies {
    api(project(":engine"))
    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testImplementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.test {
    useJUnitPlatform()
    // tools/make_perception_fixtures.py output; the bit-exact tests skip when unset.
    environment("ANYA2_PERCEPTION_FIXTURES", System.getenv("ANYA2_PERCEPTION_FIXTURES") ?: "")
    environment("ANYA2_REPLAY", System.getenv("ANYA2_REPLAY") ?: "")
    environment("ANYA2_CLIPS", System.getenv("ANYA2_CLIPS") ?: "")
    maxHeapSize = "4g"
    testLogging { events("passed", "skipped", "failed") }
}

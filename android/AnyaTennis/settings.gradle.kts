// Anya Tennis for Android: a native Kotlin port of ios/AnyaTennis.
// :engine is pure Kotlin (no Android) so it builds and tests on the JVM,
// exactly as Anya2Engine builds and tests on macOS.
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "AnyaTennis"
include(":engine")
include(":perception")
include(":app")

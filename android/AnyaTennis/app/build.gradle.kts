// Anya Tennis for Android: the app around :perception and :engine, a port of
// ios/AnyaTennis/AnyaTennis (App, Screens, Capture, Analysis, Storage, Output).
import java.util.Properties

plugins {
    id("com.android.application")
    kotlin("android")
    kotlin("plugin.compose")
    kotlin("plugin.serialization")
}

// Release signing: an upload key kept OUTSIDE git. Its passwords are read from
// ~/.anya/keystore.properties, one file shared by every checkout and worktree
// (a keystore.properties in this project, gitignored, overrides it). See
// PLAY_STORE.md. Without either file, release builds are unsigned.
val keystoreProperties = Properties().apply {
    val file = listOf(rootProject.file("keystore.properties"),
        File(System.getProperty("user.home"), ".anya/keystore.properties")).firstOrNull { it.exists() }
    file?.inputStream()?.use { load(it) }
}

android {
    namespace = "com.build2launch.anyatennis"
    compileSdk = 36
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "com.build2launch.anyatennis"
        minSdk = 29
        targetSdk = 36
        versionCode = 4
        versionName = "0.1.0"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake { arguments += listOf("-DANDROID_STL=c++_shared") }
        }
        // YouTube upload stays hidden until the Android OAuth client exists in
        // Google Cloud (package + the Play app-signing SHA-1). Then flip this.
        buildConfigField("boolean", "YOUTUBE_CLIENT_CONFIGURED", "false")
    }

    signingConfigs {
        if (keystoreProperties.isNotEmpty()) {
            create("upload") {
                storeFile = file(keystoreProperties.getProperty("storeFile"))
                storePassword = keystoreProperties.getProperty("storePassword")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                keyPassword = keystoreProperties.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (keystoreProperties.isNotEmpty()) signingConfig = signingConfigs.getByName("upload")
        }
        // Release code, debug key, its own package: for timing on a device (src/bench).
        create("bench") {
            initWith(getByName("release"))
            applicationIdSuffix = ".bench"
            signingConfig = signingConfigs.getByName("debug")
            matchingFallbacks += "release"
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
        prefab = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    androidResources {
        noCompress += "tflite"   // memory-mapped by the interpreter
    }

    packaging {
        jniLibs { useLegacyPackaging = false }
    }
}

kotlin {
    jvmToolchain(21)
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) }
}

dependencies {
    implementation(project(":perception"))

    implementation(platform("androidx.compose:compose-bom:2026.03.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.12.4")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.10.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.10.0")
    implementation("androidx.core:core-ktx:1.17.0")

    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-play-services:1.10.2")

    // Pose: the Interpreter API (resizable input) with the GPU delegate.
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu-api:1.4.2")
    // Camera registration: the same OpenCV release as iOS (tools/build_opencv.sh), through JNI.
    implementation("org.opencv:opencv:4.12.0")
    // The master recording: fragmented MP4, so a kill leaves a playable file.
    implementation("androidx.media3:media3-muxer:1.11.1")
    implementation("androidx.media3:media3-common:1.11.1")

    // YouTube (hidden until YOUTUBE_CLIENT_CONFIGURED).
    implementation("com.google.android.gms:play-services-auth:21.6.0")
    implementation("androidx.work:work-runtime-ktx:2.11.2")

    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<Test>().configureEach { useJUnitPlatform() }

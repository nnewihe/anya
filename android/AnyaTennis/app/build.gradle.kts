// Anya Tennis for Android: the app around :perception and :engine, a port of
// ios/AnyaTennis/AnyaTennis (App, Screens, Capture, Analysis, Storage, Output).
import java.util.Properties

plugins {
    id("com.android.application")
    kotlin("android")
    kotlin("plugin.compose")
    kotlin("plugin.serialization")
}

// Firebase config: app/google-services.json, downloaded from the Firebase console
// (project anya-tennis-61658 → Project settings → Your apps → Android
// com.build2launch.anyatennis). It is NOT in git. Without it a debug build still
// compiles and runs, with sign-in and Premium switched off (FIREBASE_CONFIGURED
// false, and the match gate lets every match through); a release build refuses.
val firebaseConfigured = file("google-services.json").exists()
if (firebaseConfigured) apply(plugin = "com.google.gms.google-services")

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
        versionCode = 12
        versionName = "0.2.5"
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake { arguments += listOf("-DANDROID_STL=c++_shared") }
        }
        // YouTube upload stays hidden until the Android OAuth client exists in
        // Google Cloud (package + the Play app-signing SHA-1). Then flip this.
        buildConfigField("boolean", "YOUTUBE_CLIENT_CONFIGURED", "false")
        buildConfigField("boolean", "FIREBASE_CONFIGURED", firebaseConfigured.toString())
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

    // Premium: Firebase Auth + Functions (the callables in functions/src), Play Billing
    // (the server verifies and acknowledges; the app never acknowledges), and
    // Credential Manager for Sign in with Google.
    // BoM 34.x / googleid 1.1.x: BoM 35 (firebase-auth 25) and googleid 1.2 carry Kotlin
    // 2.4 metadata, which this project's Kotlin 2.2 compiler can't read.
    implementation(platform("com.google.firebase:firebase-bom:34.19.0"))
    implementation("com.google.firebase:firebase-auth")
    implementation("com.google.firebase:firebase-functions")
    implementation("com.android.billingclient:billing-ktx:8.3.0")
    implementation("androidx.credentials:credentials:1.6.0")
    implementation("androidx.credentials:credentials-play-services-auth:1.6.0")
    implementation("com.google.android.libraries.identity.googleid:googleid:1.1.1")

    testImplementation(kotlin("test"))
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<Test>().configureEach { useJUnitPlatform() }

// A store build without Firebase would ship with Premium switched off, and one
// without the pose model (git-ignored, so a fresh checkout or worktree has none)
// fails as soon as a match starts (0.2.2 (9) shipped that way): refuse both.
val poseModelPresent = file("src/main/assets/pose.tflite").exists()
tasks.configureEach {
    if (name == "assembleRelease" || name == "bundleRelease") {
        if (!firebaseConfigured) {
            doFirst { throw GradleException("app/google-services.json is missing: download it from the Firebase console (see PLAY_STORE.md, Premium setup).") }
        }
        if (!poseModelPresent) {
            doFirst { throw GradleException("app/src/main/assets/pose.tflite is missing: make it with ios/AnyaTennis/tools/export_pose_tflite.py, or copy it from another checkout (see README.md).") }
        }
    }
}

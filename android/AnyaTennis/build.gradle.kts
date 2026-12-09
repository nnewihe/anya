plugins {
    id("com.android.application") version "8.13.2" apply false
    kotlin("android") version "2.2.20" apply false
    kotlin("jvm") version "2.2.20" apply false
    kotlin("plugin.serialization") version "2.2.20" apply false
    kotlin("plugin.compose") version "2.2.20" apply false
    // Firebase (Auth + Functions): applied by :app only when google-services.json is present.
    id("com.google.gms.google-services") version "4.6.0" apply false
}

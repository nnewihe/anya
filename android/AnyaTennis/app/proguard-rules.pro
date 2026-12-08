# LiteRT (TensorFlow Lite) and its GPU delegate are reached from native code.
-keep class org.tensorflow.lite.** { *; }
-dontwarn org.tensorflow.lite.**
# The JNI entry points for camera registration.
-keep class com.build2launch.anyatennis.analysis.NativeOpenCv { native <methods>; *; }
# OpenCV's Java classes are unused (registration goes through our own JNI), but keep them intact.
-keep class org.opencv.** { *; }
-dontwarn org.opencv.**
# kotlinx.serialization: the manifest and the walking model.
-keepattributes *Annotation*, InnerClasses
-keepclassmembers class **$$serializer { *; }
-keepclasseswithmembers class ** { kotlinx.serialization.KSerializer serializer(...); }
-keep,includedescriptorclasses class com.build2launch.**$$serializer { *; }
-keepclassmembers class com.build2launch.** { *** Companion; }
# Premium. Firebase Auth/Functions and Play Billing ship their own consumer rules;
# these cover what we reach by reflection or name.
# Credential Manager loads its Play Services provider by class name.
-if class androidx.credentials.CredentialManager
-keep class androidx.credentials.playservices.** { *; }
-keep class com.google.android.libraries.identity.googleid.** { *; }
# Play Billing's AIDL interface.
-keep class com.android.vending.billing.** { *; }
# Callable results are plain Maps/Lists read by key; keep our parse types' names for crash reports.
-keep class com.build2launch.anyatennis.account.** { *; }

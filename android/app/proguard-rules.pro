# Unused optional ML Kit text recognition scripts (app uses Latin only)
-dontwarn com.google.mlkit.vision.text.chinese.**
-dontwarn com.google.mlkit.vision.text.devanagari.**
-dontwarn com.google.mlkit.vision.text.japanese.**
-dontwarn com.google.mlkit.vision.text.korean.**

# R8 full mode strips zero-arg constructors on ComponentRegistrar classes loaded via reflection
-keepclassmembers class * implements com.google.firebase.components.ComponentRegistrar {
    <init>();
}

# Preserve ONNX Runtime Java/JNI classes for flutter_onnxruntime in release R8 builds
-keep class ai.onnxruntime.** { *; }

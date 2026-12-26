plugins {
    id("com.android.application")
    kotlin("android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val workspace = rootProject.projectDir.parentFile
val ndkRevision = providers.gradleProperty("bci.ndkVersion").getOrElse("27.2.12479018")
val prebuiltJniDir = providers.gradleProperty("bciPrebuiltJniDir").orNull?.let { rootProject.file(it) }
val rustJniLibs = layout.buildDirectory.dir("generated/rustJniLibs")
val jniPath = "arm64-v8a/libbci_jni.so"

android {
    namespace = "org.bitexperiments.bci"
    compileSdk = 35
    if (prebuiltJniDir == null) ndkVersion = ndkRevision
    defaultConfig {
        applicationId = "org.bitexperiments.bci"
        minSdk = 33
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += "arm64-v8a" }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    // Ignore any obsolete hand-staged libraries under src/main/jniLibs.
    sourceSets["main"].jniLibs.setSrcDirs(listOf(rustJniLibs))
    sourceSets["test"].java.srcDir("src/sharedTest/java")
    sourceSets["androidTest"].java.srcDir("src/sharedTest/java")
    packaging {
        resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}")
        if (prebuiltJniDir != null) jniLibs.keepDebugSymbols += "**/libbci_jni.so"
    }
}

val prepareJni = if (prebuiltJniDir == null) {
    val ndkHome = providers.environmentVariable("ANDROID_NDK_HOME").orElse(
        androidComponents.sdkComponents.sdkDirectory.map { it.dir("ndk/$ndkRevision").asFile.absolutePath }
    )
    tasks.register<Exec>("buildRustJni") {
        workingDir(workspace)
        commandLine("bash", "android_bridge/build_android_rs.sh", rustJniLibs.get().asFile)
        doFirst { environment("ANDROID_NDK_HOME", ndkHome.get()) }
        outputs.file(rustJniLibs.map { it.file(jniPath) })
        // Let Cargo track Rust, GLSL, toolchain and environment changes.
        outputs.upToDateWhen { false }
    }
} else {
    val library = prebuiltJniDir.resolve(jniPath)
    val destination = rustJniLibs.get().file(jniPath).asFile
    tasks.register("stagePrebuiltJni") {
        inputs.file(library)
        outputs.file(destination)
        doLast {
            val header = library.inputStream().use { it.readNBytes(20) }
            // Little-endian ELF64, ET_DYN, EM_AARCH64.
            require(header.size == 20 &&
                header.copyOfRange(0, 6).contentEquals(byteArrayOf(0x7f, 69, 76, 70, 2, 1)) &&
                header.copyOfRange(16, 20).contentEquals(byteArrayOf(3, 0, 0xb7.toByte(), 0))) {
                "Expected an arm64 Android shared library at $library"
            }
            if (library.canonicalFile != destination.canonicalFile) {
                library.copyTo(destination, overwrite = true)
            }
        }
    }
}
tasks.named("preBuild") { dependsOn(prepareJni) }

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.04.01")
    implementation(composeBom)
    androidTestImplementation(composeBom)
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250107")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.7.0")
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}

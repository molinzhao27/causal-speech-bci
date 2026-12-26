plugins {
    id("com.android.application")
    kotlin("android")
    id("org.jetbrains.kotlin.plugin.compose")
}

val skipNative = providers.gradleProperty("bci.skipNative").orNull == "true"
val vulkan = providers.gradleProperty("bci.vulkan").orNull != "false"

android {
    namespace = "org.bitexperiments.bci"
    compileSdk = 35
    ndkVersion = providers.gradleProperty("bci.ndkVersion").getOrElse("27.2.12479018")
    defaultConfig {
        applicationId = "org.bitexperiments.bci"
        minSdk = 33
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk { abiFilters += "arm64-v8a" }
        if (!skipNative) {
            externalNativeBuild.cmake {
                arguments += listOf(
                    "-DBCI_ENABLE_VULKAN=" + if (vulkan) "ON" else "OFF",
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                )
                targets += "bci_jni"
            }
        }
    }
    if (!skipNative) {
        externalNativeBuild.cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = providers.gradleProperty("bci.cmakeVersion").getOrElse("3.22.1")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    sourceSets["test"].java.srcDir("src/sharedTest/java")
    sourceSets["androidTest"].java.srcDir("src/sharedTest/java")
    packaging { resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}") }
}

// Never ship a package from a Kotlin-only compilation check.
if (skipNative) {
    tasks.matching { it.name.startsWith("package") && it.name.endsWith("Release") }
        .configureEach { doFirst { error("Remove -Pbci.skipNative for release packaging") } }
}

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

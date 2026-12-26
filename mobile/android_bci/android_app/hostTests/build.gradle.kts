plugins { kotlin("jvm") }

kotlin {
    jvmToolchain(17)
    sourceSets.main {
        kotlin.srcDir("../app/src/main/java")
        kotlin.exclude("**/ui/**", "**/MainActivity.kt", "**/SessionService.kt", "**/Android*.kt")
    }
    sourceSets.test { kotlin.srcDirs("../app/src/test/java", "../app/src/sharedTest/java") }
}

dependencies {
    implementation("androidx.lifecycle:lifecycle-viewmodel:2.8.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    implementation("org.json:json:20250107")
    testImplementation("junit:junit:4.13.2")
}

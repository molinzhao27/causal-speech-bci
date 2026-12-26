// Kotlin needs AGP in the same classloader for combined app and host builds.
// Keep both AGP and SDK discovery out of standalone :hostTests:test.
buildscript {
    if (project.findProject(":app") != null) {
        repositories {
            google()
            mavenCentral()
        }
        dependencies { classpath("com.android.tools.build:gradle:8.11.1") }
    }
}

plugins {
    base
    kotlin("jvm") apply false
}

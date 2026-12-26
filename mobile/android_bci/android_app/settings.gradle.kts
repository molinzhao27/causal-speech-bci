pluginManagement {
    repositories {
        google { content { includeGroupByRegex("com\\.android.*"); includeGroupByRegex("androidx.*"); includeGroupByRegex("com\\.google.*") } }
        mavenCentral()
        gradlePluginPortal()
    }
    plugins {
        kotlin("android") version "2.1.21"
        kotlin("jvm") version "2.1.21"
        id("org.jetbrains.kotlin.plugin.compose") version "2.1.21"
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}

rootProject.name = "SpeechBCIStudio"
// A direct host test invocation must not configure AGP or discover an SDK.
val requested = gradle.startParameter.taskNames.map { it.removePrefix(":") }
val hostTests = providers.gradleProperty("bci.hostTests").orNull == "true" ||
    requested.any { it.startsWith("hostTests:") }
if (hostTests) include(":hostTests")
if (!hostTests || requested.any { it.startsWith("app:") }) include(":app")

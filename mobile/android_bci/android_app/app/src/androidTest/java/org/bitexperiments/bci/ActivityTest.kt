package org.bitexperiments.bci

import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.os.ParcelFileDescriptor
import android.database.MatrixCursor
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import android.system.Os
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.core.content.FileProvider
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.bitexperiments.bci.data.*
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

@RunWith(AndroidJUnit4::class)
class ActivityTest {
    @get:Rule val compose = createAndroidComposeRule<MainActivity>()

    @Test fun launchAndRecreateTabletActivity() {
        compose.onNodeWithText("Speech BCI Studio").assertIsDisplayed()
        compose.onNodeWithText("Neural activity").assertIsDisplayed()
        compose.activityRule.scenario.recreate()
        compose.onNodeWithText("Conversation").assertIsDisplayed()
    }

    @Test fun reportChooserOffersReadAccessOnlyToTheSelectedReport() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        val reports = File(app.filesDir, "reports").apply { mkdirs() }
        val report = File.createTempFile("share-check", ".json", reports)
        try {
            report.writeText("""{"split":"val"}""")
            val chooser = compose.activity.reportChooser(report)
            assertEquals(Intent.ACTION_CHOOSER, chooser.action)
            val send = requireNotNull(chooser.getParcelableExtra(Intent.EXTRA_INTENT, Intent::class.java))
            assertEquals(Intent.ACTION_SEND, send.action)
            assertEquals("application/json", send.type)
            val uri = requireNotNull(send.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java))
            assertEquals("content", uri.scheme)
            assertEquals(app.packageName + ".reports", uri.authority)
            assertEquals(uri, requireNotNull(send.clipData).getItemAt(0).uri)
            assertTrue(send.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION != 0)
            assertEquals(0, send.flags and Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            val contents = requireNotNull(app.contentResolver.openInputStream(uri)).bufferedReader().use { it.readText() }
            assertEquals(report.readText(), contents)
            assertThrows(IllegalArgumentException::class.java) {
                FileProvider.getUriForFile(app, app.packageName + ".reports", File(app.filesDir, "packs/private.bin"))
            }
        } finally {
            report.delete()
        }
    }

    @Test fun devicePowerMonitorCollectsTelemetryWithoutAssumingBatterySupport() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        val source = AndroidPower(app)
        val monitor = PowerMonitor()
        val first = source.read()
        val second = source.read()
        assertTrue(second.elapsedMs >= first.elapsedMs)
        assertTrue(requireNotNull(second.vmHwmKiB) > 0)
        second.thermalHeadroom?.let { assertTrue(it.isFinite()) }
        second.milliwatts?.let { assertTrue(it >= 0.0) }
        assertTrue(monitor.observe(second).json().has("thermal_status"))
    }

    @Test fun immediateSessionFailureDoesNotStopAnUnpromotedService() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        val session = AndroidSession(object : ContextWrapper(app) {
            override fun stopService(name: Intent): Boolean {
                fail("A cold service must promote itself before stopping")
                return false
            }
        })
        compose.waitUntil(5_000) { !SessionService.foregroundStarted.get() }
        // Hold the main looper until both operations finish. Android cannot
        // dispatch onCreate between them, exactly like a fast pack-open failure.
        compose.runOnIdle {
            session.begin { fail("Unexpected cancellation") }
            session.end()
            assertNull(SessionService.cancel.get())
        }
        compose.waitForIdle()
        // A second session must still start normally after the pending start.
        val next = AndroidSession(app)
        try {
            compose.runOnIdle { next.begin {} }
            compose.waitUntil(5_000) { SessionService.foregroundStarted.get() }
        } finally {
            next.end()
        }
        compose.waitUntil(5_000) { !SessionService.foregroundStarted.get() }
    }

    @Test fun foregroundNotificationActionReachesSessionOwner() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        val session = AndroidSession(app)
        val stop = CountDownLatch(1)
        try {
            compose.runOnIdle { session.begin { stop.countDown() } }
            app.startService(Intent(app, SessionService::class.java).setAction("org.bitexperiments.bci.STOP"))
            assertTrue(stop.await(5, TimeUnit.SECONDS))
        } finally {
            session.end()
        }
        assertNull(SessionService.cancel.get())
    }

    @Test fun documentTreeListsEachDirectoryOnceAndSkipsUnnamedRows() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        val tree = DocumentsContract.buildTreeDocumentUri("org.bitexperiments.fixture", "root")
        var queries = 0
        val files = TreeFiles(app, tree) { source, fields ->
            queries++
            MatrixCursor(fields).apply {
                when {
                    fields.size == 1 -> addRow(arrayOf("Validation"))
                    DocumentsContract.getDocumentId(source) == "root" -> {
                        addRow(arrayOf<Any?>(null, "bad-id", "text/plain", 0))
                        addRow(arrayOf<Any?>(" ", "blank-id", "text/plain", 0))
                        addRow(arrayOf<Any?>("Spikes", "nested", Document.MIME_TYPE_DIR, null))
                        addRow(arrayOf<Any?>("corpus.json", "json", "application/json", 1024L))
                    }
                    else -> repeat(713) {
                        addRow(arrayOf<Any?>("trial_$it.bin", "file-$it", "application/octet-stream", 32L))
                    }
                }
            }
        }
        assertEquals(setOf("Spikes", "corpus.json"), files.names)
        assertEquals(1024L, files.length("corpus.json"))
        repeat(2) { repeat(713) { assertEquals(32L, files.length("Spikes/trial_$it.bin")) } }
        assertEquals(3, queries) // Folder label and one listing per directory.
    }

    @Test fun detachedAndroidDescriptorsPreserveExactNamesAndCloseOnRollback() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        val root = Files.createTempDirectory(app.cacheDir.toPath(), "descriptor-test").toFile()
        try {
            val dir = modelFolder(root)
            val closed = mutableListOf<Int>()
            val source = object : PackFiles by LocalFiles(dir) {
                override val directory: File? = null
                override fun detach(name: String) = ParcelFileDescriptor.open(
                    File(dir, name), ParcelFileDescriptor.MODE_READ_ONLY,
                ).use { it.detachFd() }
                override fun closeDetached(fd: Int) {
                    ParcelFileDescriptor.adoptFd(fd).close()
                    closed += fd
                }
            }
            val model = PackManager(emptyList()).inspect(source, PackKind.SIRLOIN)
            NativeSource.open(model).use { opened ->
                val fds = requireNotNull(opened.fds)
                val names = requireNotNull(opened.names)
                for (i in names.indices) {
                    assertEquals(File(dir, names[i]).canonicalPath, Os.readlink("/proc/self/fd/" + fds[i]))
                }
            }
            assertEquals(model.members.size, closed.distinct().size)
        } finally {
            root.deleteRecursively()
        }
    }
}

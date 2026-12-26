package org.bitexperiments.bci

import android.Manifest
import android.content.ClipData
import android.content.Intent
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.SystemBarStyle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.core.content.FileProvider
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import org.bitexperiments.bci.data.AndroidPower
import org.bitexperiments.bci.data.AndroidStorage
import org.bitexperiments.bci.ui.StudioApp
import java.io.File

class MainActivity : ComponentActivity() {
    private val storage by lazy { AndroidStorage(applicationContext) }
    private val factory: ViewModelProvider.Factory by lazy {
        viewModelFactory {
            initializer {
                StudioViewModel(
                    storage.manager, JniEngine(codeCacheDir, BuildConfig.VERSION_NAME, android.os.Build.MODEL), AndroidSession(applicationContext),
                    File(filesDir, "reports"), File(cacheDir, "benchmark"), AndroidPower(applicationContext)::read,
                )
            }
        }
    }
    private val studio by viewModels<StudioViewModel> { factory }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val bars = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        enableEdgeToEdge(statusBarStyle = bars, navigationBarStyle = bars)
        setContent {
            val state by studio.state.collectAsStateWithLifecycle()
            val power by studio.power.collectAsStateWithLifecycle()
            var stageCopy by rememberSaveable { mutableStateOf(false) }
            val folder = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
                val copy = stageCopy
                if (uri != null) studio.refresh { stopped -> storage.addTree(uri, copy, stopped) }
            }
            val notifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}
            val keepAwake = state.work == Work.PLAY || state.work == Work.BENCHMARK
            DisposableEffect(keepAwake) {
                if (keepAwake) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            }
            StudioApp(
                studio, state, power,
                pickFolder = { copy -> stageCopy = copy; folder.launch(null) },
                unlink = { id -> studio.refresh { storage.unlink(id) } },
                notify = { notifications.launch(Manifest.permission.POST_NOTIFICATIONS) },
                share = ::shareReport,
            )
        }
    }

    override fun onStart() {
        super.onStart()
        studio.setVisible(true)
    }

    override fun onStop() {
        if (!isChangingConfigurations) studio.setVisible(false)
        super.onStop()
    }

    private fun shareReport(file: File) {
        startActivity(reportChooser(file))
    }

    internal fun reportChooser(file: File): Intent {
        val uri = FileProvider.getUriForFile(this, "$packageName.reports", file)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "application/json"
            clipData = ClipData.newRawUri("Validation report", uri)
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Share validation report")
    }
}

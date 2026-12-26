package org.bitexperiments.bci

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import androidx.core.content.ContextCompat
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/** One user-initiated replay, import or benchmark holds this lease. The action
 * only requests cancellation. The serial owner stops the service after JNI drains. */
class AndroidSession(private val context: Context) : SessionLease {
    override fun begin(stop: () -> Unit) {
        check(SessionService.cancel.compareAndSet(null, stop)) { "A session is already running" }
        try {
            ContextCompat.startForegroundService(context, Intent(context, SessionService::class.java))
        } catch (failure: Exception) {
            SessionService.cancel.compareAndSet(stop, null)
            throw failure
        }
    }

    override fun end() {
        // A pending startForegroundService must reach startForeground even
        // when the worker failed before Android could create the service.
        if (SessionService.cancel.getAndSet(null) != null &&
            SessionService.foregroundStarted.getAndSet(false)) {
            context.stopService(Intent(context, SessionService::class.java))
        }
    }
}

class SessionService : Service() {
    private val handler = Handler(Looper.getMainLooper())
    private var wake: PowerManager.WakeLock? = null
    private val renew = object : Runnable {
        override fun run() {
            // Bound each acquisition even if service destruction is delayed.
            wake?.acquire(15 * 60_000L)
            handler.postDelayed(this, 10 * 60_000L)
        }
    }

    override fun onCreate() {
        super.onCreate()
        val manager = requireNotNull(getSystemService(NotificationManager::class.java))
        manager.createNotificationChannel(NotificationChannel(CHANNEL, "Active replay", NotificationManager.IMPORTANCE_LOW))
        val flags = PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        val open = PendingIntent.getActivity(this, 0,
            Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), flags)
        val stop = PendingIntent.getService(this, 1,
            Intent(this, SessionService::class.java).setAction(STOP), flags)
        val notification = Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_studio)
            .setContentTitle(getString(R.string.app_name))
            .setContentText("Replay, import or validation in progress")
            .setOngoing(true).setContentIntent(open)
            .setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
            .addAction(Notification.Action.Builder(null, "Stop", stop).build())
            .build()
        if (Build.VERSION.SDK_INT >= 34) startForeground(42, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        else startForeground(42, notification)
        foregroundStarted.set(true)
        wake = getSystemService(PowerManager::class.java)?.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK, "SpeechBCI:Replay",
        )?.apply { setReferenceCounted(false) }
        renew.run()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == STOP) cancel.get()?.invoke()
        if (cancel.get() == null && stopSelfResult(startId)) foregroundStarted.set(false)
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        foregroundStarted.set(false)
        handler.removeCallbacks(renew)
        wake?.takeIf { it.isHeld }?.release()
        wake = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    companion object {
        private const val CHANNEL = "studio_replay"
        private const val STOP = "org.bitexperiments.bci.STOP"
        internal val foregroundStarted = AtomicBoolean(false)
        internal val cancel = AtomicReference<(() -> Unit)?>(null)
    }
}

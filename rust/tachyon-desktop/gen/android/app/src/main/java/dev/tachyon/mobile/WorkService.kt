package dev.tachyon.mobile

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat

/**
 * Keeps the app running while it answers and shows the answer's progress in
 * the notification shade, with a Stop action. The Rust side drives it through
 * [WorkPlugin]; Stop calls back into Rust through [nativeStop].
 */
class WorkService : Service() {
  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_STOP) {
      stopAnswer()
      return START_NOT_STICKY
    }
    val type = if (Build.VERSION.SDK_INT >= 34) ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE else 0
    ServiceCompat.startForeground(this, ID, build(this), type)
    if (!running) stopSelf()
    return START_NOT_STICKY
  }

  override fun onTaskRemoved(rootIntent: Intent?) {
    stopAnswer()
    running = false
    stopSelf()
  }

  override fun onDestroy() {
    ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
    super.onDestroy()
  }

  companion object {
    private const val ID = 7301
    private const val CHANNEL = "answers"
    private const val ACTION_STOP = "dev.tachyon.mobile.STOP"

    @Volatile private var title = ""
    @Volatile private var text = ""
    @Volatile private var lines = emptyList<String>()
    @Volatile private var running = false

    @JvmStatic external fun nativeStop()

    private fun stopAnswer() {
      try {
        nativeStop()
      } catch (_: UnsatisfiedLinkError) {
      }
    }

    fun begin(context: Context, title: String, text: String, lines: List<String>) {
      set(title, text, lines)
      channel(context)
      running = true
      ContextCompat.startForegroundService(context, Intent(context, WorkService::class.java))
    }

    fun update(context: Context, title: String, text: String, lines: List<String>) {
      set(title, text, lines)
      if (!running) return
      if (Build.VERSION.SDK_INT >= 33 &&
        context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
      ) return
      context.getSystemService(NotificationManager::class.java)?.notify(ID, build(context))
    }

    fun end(context: Context) {
      running = false
      context.stopService(Intent(context, WorkService::class.java))
    }

    private fun set(title: String, text: String, lines: List<String>) {
      this.title = title
      this.text = text
      this.lines = lines
    }

    private fun channel(context: Context) {
      if (Build.VERSION.SDK_INT < 26) return
      val manager = context.getSystemService(NotificationManager::class.java) ?: return
      if (manager.getNotificationChannel(CHANNEL) != null) return
      val ch = NotificationChannel(CHANNEL, "Answers", NotificationManager.IMPORTANCE_LOW)
      ch.description = "Progress while the app answers, with a button to stop"
      ch.setShowBadge(false)
      manager.createNotificationChannel(ch)
    }

    private fun heat(context: Context): String? {
      if (Build.VERSION.SDK_INT < 29) return null
      val power = context.getSystemService(PowerManager::class.java) ?: return null
      val word = when (power.currentThermalStatus) {
        PowerManager.THERMAL_STATUS_NONE -> "normal"
        PowerManager.THERMAL_STATUS_LIGHT -> "warm"
        PowerManager.THERMAL_STATUS_MODERATE -> "hot, the phone may slow down"
        PowerManager.THERMAL_STATUS_SEVERE -> "very hot, the phone slows down"
        else -> "critical"
      }
      return "Heat: $word"
    }

    private fun build(context: Context): Notification {
      val open = PendingIntent.getActivity(
        context, 0,
        Intent(context, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
      )
      val stop = PendingIntent.getService(
        context, 1,
        Intent(context, WorkService::class.java).setAction(ACTION_STOP),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
      )
      val details = (lines + listOfNotNull(heat(context))).joinToString("\n")
      return NotificationCompat.Builder(context, CHANNEL)
        .setSmallIcon(R.drawable.ic_stat_tachyon)
        .setContentTitle(title)
        .setContentText(text)
        .setStyle(NotificationCompat.BigTextStyle().bigText(details))
        .setOngoing(true)
        .setOnlyAlertOnce(true)
        .setSilent(true)
        .setShowWhen(false)
        .setCategory(NotificationCompat.CATEGORY_PROGRESS)
        .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
        .setContentIntent(open)
        .addAction(0, "Stop", stop)
        .build()
    }
  }
}

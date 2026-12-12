package me.getjump.tachyon

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Build
import app.tauri.annotation.Command
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.Plugin

/** The Rust side's handle on [WorkService] (`src/work.rs`). */
@TauriPlugin
class WorkPlugin(private val activity: Activity) : Plugin(activity) {
  private var asked = false

  private fun note(invoke: Invoke): Triple<String, String, List<String>> {
    val args = invoke.getArgs()
    val arr = args.optJSONArray("lines")
    val lines = (0 until (arr?.length() ?: 0)).map { arr!!.optString(it) }
    return Triple(args.optString("title"), args.optString("text"), lines)
  }

  @Command
  fun begin(invoke: Invoke) {
    if (Build.VERSION.SDK_INT >= 33 && !asked &&
      activity.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
    ) {
      asked = true
      activity.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 7301)
    }
    val (title, text, lines) = note(invoke)
    try {
      WorkService.begin(activity.applicationContext, title, text, lines)
    } catch (e: Exception) {
      invoke.reject(e.message)
      return
    }
    invoke.resolve()
  }

  @Command
  fun update(invoke: Invoke) {
    val (title, text, lines) = note(invoke)
    WorkService.update(activity.applicationContext, title, text, lines)
    invoke.resolve()
  }

  @Command
  fun end(invoke: Invoke) {
    WorkService.end(activity.applicationContext)
    invoke.resolve()
  }
}

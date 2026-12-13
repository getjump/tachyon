package me.getjump.tachyon

import android.Manifest
import android.app.Activity
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.location.Location
import android.location.LocationManager
import android.net.Uri
import android.os.BatteryManager
import android.os.Build
import android.os.CancellationSignal
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.provider.Settings
import android.speech.tts.TextToSpeech
import androidx.core.app.NotificationManagerCompat
import app.tauri.PermissionState
import app.tauri.annotation.Command
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import org.json.JSONObject

/**
 * Android 17's permission for the local network (the computer's LAN address, mDNS). The platform
 * constant is spelled out so the code compiles against any SDK; before Android 17 the permission
 * does not exist and the network is open.
 */
private const val LOCAL_NETWORK = "android.permission.ACCESS_LOCAL_NETWORK"

/** What the phone's agent can ask of the phone (`src/device.rs`). */
@TauriPlugin(
  permissions = [
    Permission(
      strings = [Manifest.permission.ACCESS_COARSE_LOCATION, Manifest.permission.ACCESS_FINE_LOCATION],
      alias = "location"
    ),
    Permission(strings = [Manifest.permission.POST_NOTIFICATIONS], alias = "notifications"),
    Permission(strings = [Manifest.permission.RECORD_AUDIO], alias = "microphone"),
    Permission(strings = [LOCAL_NETWORK], alias = "local_network")
  ]
)
class DevicePlugin(private val activity: Activity) : Plugin(activity) {
  /** Location callbacks run here: one thread, reused by every call, which ends after 30 s idle. */
  private val locationRun = ThreadPoolExecutor(1, 1, 30, TimeUnit.SECONDS, LinkedBlockingQueue()).apply {
    allowCoreThreadTimeOut(true)
  }

  private var tts: TextToSpeech? = null
  private var ttsReady = false
  private val waiting = mutableListOf<Pair<String, Invoke>>()

  @Command
  fun location(invoke: Invoke) {
    if (getPermissionState("location") == PermissionState.GRANTED) fix(invoke)
    else requestPermissionForAlias("location", invoke, "locationAllowed")
  }

  @PermissionCallback
  private fun locationAllowed(invoke: Invoke) {
    if (getPermissionState("location") == PermissionState.GRANTED) fix(invoke)
    else invoke.reject("The phone's owner did not allow the app to use the location.")
  }

  private fun fix(invoke: Invoke) {
    val lm = activity.getSystemService(Context.LOCATION_SERVICE) as LocationManager
    val providers = lm.getProviders(true)
    val provider = listOf("fused", LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)
      .firstOrNull { providers.contains(it) }
    if (provider == null) {
      invoke.reject("Location is turned off on the phone.")
      return
    }
    try {
      if (Build.VERSION.SDK_INT >= 30) {
        lm.getCurrentLocation(provider, CancellationSignal(), locationRun) { loc ->
          if (loc != null) invoke.resolve(place(loc, false))
          else last(lm, providers, invoke)
        }
      } else {
        last(lm, providers, invoke)
      }
    } catch (e: SecurityException) {
      invoke.reject("The app may not use the location: ${e.message}")
    }
  }

  @Suppress("MissingPermission")
  private fun last(lm: LocationManager, providers: List<String>, invoke: Invoke) {
    val loc = providers.mapNotNull { lm.getLastKnownLocation(it) }.maxByOrNull { it.time }
    if (loc != null) invoke.resolve(place(loc, true)) else invoke.reject("The phone has no location fix yet.")
  }

  private fun place(loc: Location, old: Boolean): JSObject {
    val o = JSObject()
    o.put("latitude", loc.latitude)
    o.put("longitude", loc.longitude)
    o.put("accuracy_m", loc.accuracy.toDouble())
    if (loc.hasAltitude()) o.put("altitude_m", loc.altitude)
    o.put("provider", loc.provider)
    o.put("time_ms", loc.time)
    o.put("last_known", old)
    return o
  }

  @Command
  fun status(invoke: Invoke) {
    val o = JSObject()
    val bm = activity.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
    o.put("battery_percent", bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY))
    val sticky = activity.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    val plugged = sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
    o.put("charging", plugged != 0)
    sticky?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)?.takeIf { it >= 0 }?.let { o.put("battery_celsius", it / 10.0) }
    o.put("model", "${Build.MANUFACTURER} ${Build.MODEL}")
    o.put("android", Build.VERSION.RELEASE)
    invoke.resolve(o)
  }

  @Command
  fun speak(invoke: Invoke) {
    val text = invoke.getArgs().optString("text")
    if (text.isBlank()) {
      invoke.reject("Nothing to say.")
      return
    }
    val t = tts
    if (t != null && ttsReady) {
      say(t, text, invoke)
      return
    }
    waiting.add(text to invoke)
    if (t == null) {
      tts = TextToSpeech(activity.applicationContext) { code ->
        activity.runOnUiThread {
          ttsReady = code == TextToSpeech.SUCCESS
          val pending = waiting.toList()
          waiting.clear()
          for ((s, inv) in pending) {
            val engine = tts
            if (ttsReady && engine != null) say(engine, s, inv) else inv.reject("The phone has no speech engine.")
          }
        }
      }
    }
  }

  // The keys of cloud models (`src/cloud.rs`), in the Keystore: only the Rust side asks for them.

  @Command
  fun secretGet(invoke: Invoke) {
    val name = invoke.getArgs().optString("name")
    val o = JSObject()
    Secrets.get(activity, name)?.let { o.put("value", it) }
    invoke.resolve(o)
  }

  @Command
  fun secretSet(invoke: Invoke) {
    val args = invoke.getArgs()
    val name = args.optString("name")
    if (name.isBlank()) {
      invoke.reject("A secret needs a name.")
      return
    }
    try {
      Secrets.set(activity, name, if (args.isNull("value")) null else args.optString("value"))
      invoke.resolve()
    } catch (e: Exception) {
      invoke.reject("The Keystore did not save the key: ${e.message}")
    }
  }

  // Tachy (TachyService, src/pet.rs): the bubble's messages, its view, and the screen.

  @Command
  fun petNext(invoke: Invoke) = Pet.next(invoke)

  @Command
  fun petShow(invoke: Invoke) {
    Pet.show(invoke.getArgs())
    invoke.resolve()
  }

  @Command
  fun petChoices(invoke: Invoke) {
    Pet.choices(invoke.getArgs())
    invoke.resolve()
  }

  /** The voices chosen in the app (`src/voice.rs`): kept for the bubble, which may start later. */
  @Command
  fun voiceSet(invoke: Invoke) {
    val engine = JSONObject(invoke.getArgs().toString())
    activity.getSharedPreferences("tachy", Context.MODE_PRIVATE).edit().putString("voice", engine.toString()).apply()
    Handler(Looper.getMainLooper()).post { TachyService.instance?.voiceSet(engine) }
    invoke.resolve()
  }

  // Dictation into the app's inputs: Tachy's ears, outside the bubble.
  private val main = Handler(Looper.getMainLooper())
  private var dictation: TachyVoice? = null
  private var dictating: Invoke? = null

  /** One phrase, with the voice downloaded on the Models tab or the phone's recognizer: answers `{text}`. */
  @Command
  fun dictate(invoke: Invoke) {
    main.post {
      dictating?.reject("Dictation started again.")
      dictating = invoke
      val v = dictation ?: TachyVoice(activity, main, object : TachyVoice.Ear {
        override fun listening(on: Boolean) {}
        override fun loudness(level: Float) {}
        override fun heard(partial: String) {}
        override fun said(text: String) = finish { it.resolve(JSObject().put("text", text)) }
        override fun failed(why: String) = finish { it.reject(why) }
        override fun speaking(on: Boolean) {}
        override fun alwaysOff() {}
      }).also { dictation = it }
      v.configure(JSONObject(activity.getSharedPreferences("tachy", Context.MODE_PRIVATE).getString("voice", null) ?: "{}"))
      TachyService.instance?.pauseEars(true)
      v.listen()
    }
  }

  /** Ends the phrase: what was said so far is the text. */
  @Command
  fun dictateStop(invoke: Invoke) {
    main.post {
      dictation?.stop()
      invoke.resolve()
    }
  }

  private fun finish(answer: (Invoke) -> Unit) {
    dictating?.let(answer)
    dictating = null
    TachyService.instance?.pauseEars(false)
  }

  @Command
  fun petState(invoke: Invoke) {
    val o = JSObject()
    o.put("on", TachyService.instance != null)
    invoke.resolve(o)
  }

  @Command
  fun petSettings(invoke: Invoke) {
    if (openFirst(settingsFor("tachy"))) invoke.resolve() else invoke.reject("The phone has no Accessibility settings page.")
  }

  @Command
  fun petWake(invoke: Invoke) {
    val s = TachyService.instance ?: return invoke.reject(TachyService.OFF)
    Handler(Looper.getMainLooper()).post { s.wake() }
    invoke.resolve()
  }

  @Command
  fun screen(invoke: Invoke) {
    val s = TachyService.instance ?: return invoke.reject(TachyService.OFF)
    s.work {
      try {
        val o = JSObject()
        o.put("screen", s.screen())
        invoke.resolve(o)
      } catch (e: Exception) {
        invoke.reject(e.message ?: "The screen could not be read.")
      }
    }
  }

  /** The screen as a JPEG for the model that looks at it (`src/look.rs`). */
  @Command
  fun screenShot(invoke: Invoke) {
    val s = TachyService.instance ?: return invoke.reject(TachyService.OFF)
    s.work {
      try {
        invoke.resolve(s.shot())
      } catch (e: Exception) {
        invoke.reject(e.message ?: "The screen could not be seen.")
      }
    }
  }

  @Command
  fun screenAct(invoke: Invoke) {
    val s = TachyService.instance ?: return invoke.reject(TachyService.OFF)
    s.work {
      try {
        invoke.resolve(s.act(invoke.getArgs()))
      } catch (e: Exception) {
        invoke.reject(e.message ?: "That did not work.")
      }
    }
  }

  // The setup page (`ui/mobile.js`): what the app may do on the phone, and the way to each switch.

  private fun setupView(): JSObject {
    val ctx = activity.applicationContext
    val o = JSObject()
    o.put("sdk", Build.VERSION.SDK_INT)
    o.put("notifications", NotificationManagerCompat.from(ctx).areNotificationsEnabled())
    o.put("location", getPermissionState("location") == PermissionState.GRANTED)
    o.put("microphone", getPermissionState("microphone") == PermissionState.GRANTED)
    o.put("localNetwork", localNetworkAllowed())
    val me = ComponentName(ctx, TachyService::class.java)
    val enabled = Settings.Secure.getString(ctx.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES).orEmpty()
    o.put("tachy", enabled.split(':').any { ComponentName.unflattenFromString(it) == me })
    o.put("tachyRunning", TachyService.instance != null)
    val power = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
    o.put("background", power.isIgnoringBatteryOptimizations(ctx.packageName))
    return o
  }

  /** True before Android 17, where nothing guards the local network. */
  private fun localNetworkAllowed() =
    Build.VERSION.SDK_INT < 37 || getPermissionState("local_network") == PermissionState.GRANTED

  @Command
  fun setupState(invoke: Invoke) = invoke.resolve(setupView())

  /** Android's own question for a permission; the answer is the new state. */
  @Command
  fun setupAsk(invoke: Invoke) {
    val alias = invoke.getArgs().text("what")
    if (alias !in listOf("notifications", "location", "microphone", "local_network")) {
      return invoke.reject("No permission called $alias.")
    }
    // Before Android 17 there is nothing to ask: the network is open.
    if (alias == "local_network") {
      if (localNetworkAllowed()) return invoke.resolve(setupView())
      return requestPermissionForAlias(alias, invoke, "setupAsked")
    }
    // Before Android 13 notifications need no permission, only the app's switch.
    if (alias == "notifications" && Build.VERSION.SDK_INT < 33) {
      openFirst(settingsFor("notifications"))
      return invoke.resolve(setupView())
    }
    if (getPermissionState(alias) == PermissionState.GRANTED) return invoke.resolve(setupView())
    requestPermissionForAlias(alias, invoke, "setupAsked")
  }

  @PermissionCallback
  private fun setupAsked(invoke: Invoke) = invoke.resolve(setupView())

  /** Opens the settings page with the switch, or the nearest one this phone has. */
  @Command
  fun setupOpen(invoke: Invoke) {
    val what = invoke.getArgs().text("what")
    val pages = settingsFor(what)
    if (pages.isEmpty()) return invoke.reject("No settings page for $what.")
    if (openFirst(pages)) invoke.resolve() else invoke.reject("The phone has no such settings page.")
  }

  private fun settingsFor(what: String): List<Intent> {
    val pkg = activity.packageName
    val app = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$pkg"))
    return when (what) {
      // Tachy's own switch; the list of services where that page is missing.
      "tachy" -> listOf(
        Intent("android.settings.ACCESSIBILITY_DETAILS_SETTINGS")
          .putExtra(Intent.EXTRA_COMPONENT_NAME, ComponentName(activity, TachyService::class.java).flattenToString()),
        Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
      )
      "notifications" -> if (Build.VERSION.SDK_INT >= 26) {
        listOf(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, pkg), app)
      } else {
        listOf(app)
      }
      // Android's own "let it run in the background?" question.
      "background" -> listOf(
        Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$pkg")),
        Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
        app
      )
      "app", "location", "microphone", "local_network" -> listOf(app)
      else -> emptyList()
    }
  }

  private fun openFirst(pages: List<Intent>): Boolean {
    for (page in pages) {
      try {
        activity.startActivity(page)
        return true
      } catch (e: Exception) {
        // Not on this phone, or not for this app: the next one.
      }
    }
    return false
  }

  private fun say(t: TextToSpeech, text: String, invoke: Invoke) {
    val r = t.speak(text, TextToSpeech.QUEUE_ADD, null, "tachyon-${System.nanoTime()}")
    if (r == TextToSpeech.SUCCESS) invoke.resolve() else invoke.reject("The speech engine refused the text.")
  }
}

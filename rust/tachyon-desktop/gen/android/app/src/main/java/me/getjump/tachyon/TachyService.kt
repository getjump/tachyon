package me.getjump.tachyon

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import android.view.Display
import android.text.Editable
import android.text.InputType
import android.text.TextUtils
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import app.tauri.plugin.JSObject
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.concurrent.atomic.AtomicBoolean
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.hypot
import kotlin.math.roundToInt

/**
 * Tachy: a bubble over the other apps to talk to the phone's agent (`src/pet.rs`), and the
 * agent's eyes and hands there. An accessibility service, so one switch in the phone's
 * settings gives it a window over every app, the text of the screen, and taps. It hears
 * and speaks through [TachyVoice].
 */
class TachyService : AccessibilityService(), TachyVoice.Ear, TachyTalk.Listener {
  companion object {
    @Volatile var instance: TachyService? = null
    const val OFF = "Tachy is off: turn it on in the phone's Settings, Accessibility, Tachy."

    /** Logcat tag of what Tachy does on the screen: `adb logcat -s Tachy`. */
    private const val TAG = "Tachy"

    /** Nothing happened this long and the panel is closed: Tachy dozes off. */
    private const val SLEEP_MS = 180_000L

    /** How long Tachy is pleased with a finished answer. */
    private const val DONE_MS = 3_600L
    private const val HOLD_MS = 450L
  }

  private val main = Handler(Looper.getMainLooper())
  private val worker = Executors.newSingleThreadExecutor()
  private lateinit var wm: WindowManager
  private lateinit var voice: TachyVoice
  private val prefs by lazy { getSharedPreferences("tachy", MODE_PRIVATE) }

  private lateinit var bubble: TachyView
  private lateinit var bubbleAt: WindowManager.LayoutParams
  private lateinit var panel: LinearLayout
  private lateinit var panelAt: WindowManager.LayoutParams
  private lateinit var said: TextView
  private lateinit var reply: TextView
  private lateinit var status: TextView
  private lateinit var scroll: ScrollView
  private lateinit var askBox: LinearLayout
  private lateinit var askTitle: TextView
  private lateinit var askButtons: LinearLayout
  private lateinit var input: EditText
  private lateinit var action: ImageView
  private lateinit var mute: ImageView
  private lateinit var ears: ImageView
  private lateinit var talkButton: ImageView
  private lateinit var chip: TextView
  private lateinit var choiceBox: LinearLayout
  private var shown = false
  private var open = false

  // What the agent is doing, from `src/pet.rs`, and what Tachy does with its voice.
  private var busy = false
  private var working = false
  private var asking = false
  private var speaking = false
  private var doneUntil = 0L
  private var lastActive = SystemClock.uptimeMillis()
  private var agentStatus = ""

  /** A voice conversation with OpenAI's realtime model (TachyTalk), and what it is doing. */
  private lateinit var talk: TachyTalk
  private var talking = false
  private var talkState = ""

  /** The voice's request in Tachy's agent: answered with the agent's words once its turn ends. */
  private var pendingCall: String? = null
  private var callBusy = false

  /** A word from Tachy itself, such as why it did not hear; gone with the next message. */
  private var note = ""

  /** The panel's choices from `src/pet.rs`: the phone's models and the thinking levels. */
  private var choices = JSONArray()
  private var thinking = "off"

  /** The elements of the last screen read, numbered from 1. */
  private val elements = mutableListOf<AccessibilityNodeInfo>()

  /** Set by [gone]; the system calls `onUnbind` and then `onDestroy`, and the teardown must run once. */
  private val torn = AtomicBoolean(false)

  override fun onServiceConnected() {
    torn.set(false)
    instance = this
    wm = getSystemService(WINDOW_SERVICE) as WindowManager
    voice = TachyVoice(this, main, this)
    talk = TachyTalk(this, main, this)
    voice.muted = prefs.getBoolean("muted", false)
    // The voices chosen in the app, as `voiceSet` last gave them.
    prefs.getString("voice", null)?.let { runCatching { voice.configure(JSONObject(it)) } }
    thinking = prefs.getString("thinking", "off") ?: "off"
    build()
    wake()
    // The answer shown again is not read aloud again.
    paint(Pet.last, quiet = true)
    main.postDelayed(tick, 20_000)
  }

  override fun onAccessibilityEvent(event: AccessibilityEvent?) {}

  override fun onInterrupt() {}

  override fun onUnbind(intent: Intent?): Boolean {
    gone()
    return super.onUnbind(intent)
  }

  override fun onDestroy() {
    gone()
    worker.shutdownNow()
    super.onDestroy()
  }

  private fun gone() {
    if (!torn.compareAndSet(false, true)) return
    if (instance === this) instance = null
    main.removeCallbacks(tick)
    if (::talk.isInitialized) talk.stop()
    if (::voice.isInitialized) voice.close()
    hideDismiss()
    if (open) runCatching { wm.removeView(panel) }
    if (shown) runCatching { wm.removeView(bubble) }
    open = false
    shown = false
  }

  // --- the bubble and its panel ---

  private fun dp(v: Int): Int = (v * resources.displayMetrics.density).roundToInt()

  private fun screenSize(): Pair<Int, Int> {
    if (Build.VERSION.SDK_INT >= 30) {
      val b = wm.currentWindowMetrics.bounds
      return b.width() to b.height()
    }
    val m = resources.displayMetrics
    return m.widthPixels to m.heightPixels
  }

  private fun layer(w: Int, h: Int, focusable: Boolean) = WindowManager.LayoutParams(
    w, h,
    WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
    (if (focusable) 0 else WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE) or
      WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
      WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH or
      WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
    PixelFormat.TRANSLUCENT
  ).apply { gravity = Gravity.TOP or Gravity.START }

  private fun rounded(color: String, radius: Int, stroke: String? = null) = GradientDrawable().apply {
    setColor(Color.parseColor(color))
    cornerRadius = dp(radius).toFloat()
    if (stroke != null) setStroke(dp(1), Color.parseColor(stroke))
  }

  private fun label(text: String, sp: Float, color: String, bold: Boolean = false) = TextView(this).apply {
    this.text = text
    setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
    setTextColor(Color.parseColor(color))
    if (bold) typeface = Typeface.DEFAULT_BOLD
  }

  private fun button(text: String, fill: String, ink: String, onTap: () -> Unit) =
    label(text, 14f, ink, true).apply {
      background = rounded(fill, 16)
      setPadding(dp(14), dp(8), dp(14), dp(8))
      gravity = Gravity.CENTER
      setOnClickListener { onTap() }
    }

  /** A round 44 dp button with one of the `tachy_*` icons. */
  private fun icon(res: Int, what: String, onTap: () -> Unit) = ImageView(this).apply {
    setImageResource(res)
    contentDescription = what
    background = rounded("#1d232d", 22, "#2a313c")
    imageTintList = ColorStateList.valueOf(Color.parseColor("#e4e7ec"))
    setPadding(dp(12), dp(12), dp(12), dp(12))
    setOnClickListener { onTap() }
  }

  /** One of a choice's values, as a pill that shows whether it is the current one. */
  private fun pill(text: String, on: Boolean, onTap: () -> Unit) =
    label(text, 13f, if (on) "#2fc4f2" else "#e4e7ec", on).apply {
      background = rounded(if (on) "#1f2fc4f2" else "#0b0e13", 18, if (on) "#2fc4f2" else "#2a313c")
      setPadding(dp(12), dp(9), dp(12), dp(9))
      gravity = Gravity.CENTER_VERTICAL
      minHeight = dp(40)
      isSelected = on
      setOnClickListener { onTap() }
    }

  private fun build() {
    val (w, h) = screenSize()
    val size = dp(84)
    bubble = TachyView(this)
    bubble.muted = voice.muted
    bubbleAt = layer(size, size, false).apply {
      x = w - size - dp(2)
      y = (h * 0.62).toInt()
    }
    bubble.contentDescription = "Tachy"
    bubble.setOnTouchListener(Drag())

    said = label("", 13f, "#a3acb9").apply { maxLines = 3; ellipsize = TextUtils.TruncateAt.END }
    reply = label("", 15f, "#e4e7ec").apply { setLineSpacing(0f, 1.15f) }
    status = label("", 12f, "#a3acb9").apply {
      maxLines = 1
      ellipsize = TextUtils.TruncateAt.END
    }
    val text = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      addView(said)
      addView(reply, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(6) })
    }
    scroll = object : ScrollView(this) {
      override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        super.onMeasure(widthMeasureSpec, MeasureSpec.makeMeasureSpec(dp(260), MeasureSpec.AT_MOST))
      }
    }.apply { addView(text) }

    val name = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      addView(label("Tachy", 16f, "#e4e7ec", true))
      addView(status)
    }
    mute = icon(R.drawable.tachy_sound, "Mute Tachy") { setMuted(!voice.muted) }
    ears = icon(R.drawable.tachy_mic_off, "Listen all the time") {
      prefs.edit().putBoolean("listeningChosen", true).apply()
      setAlways(!voice.always)
    }
    talkButton = icon(R.drawable.tachy_talk, "Talk with OpenAI") { if (talking) talk.stop() else startTalk() }
    // The head is about the conversation and where to go: a new one, the app, back to the bubble.
    // Hiding Tachy itself is dropping the bubble on the cross that shows while it is dragged.
    val head = LinearLayout(this).apply {
      orientation = LinearLayout.HORIZONTAL
      gravity = Gravity.CENTER_VERTICAL
      addView(name, LinearLayout.LayoutParams(0, -2, 1f))
      addView(icon(R.drawable.tachy_new, "New conversation") { fresh() }, LinearLayout.LayoutParams(dp(44), dp(44)))
      addView(icon(R.drawable.tachy_open, "Open Tachyon") {
        close()
        openTachyon()
      }, LinearLayout.LayoutParams(dp(44), dp(44)).apply { marginStart = dp(6) })
      addView(icon(R.drawable.tachy_hide, "Close") { close() }, LinearLayout.LayoutParams(dp(44), dp(44)).apply { marginStart = dp(6) })
    }

    askTitle = label("", 14f, "#e4e7ec")
    askButtons = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    askBox = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      background = rounded("#0b0e13", 14, "#2fc4f2")
      setPadding(dp(12), dp(10), dp(12), dp(10))
      visibility = View.GONE
      addView(askTitle)
      addView(askButtons, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(8) })
    }

    // The model and how long it thinks: a chip that opens the choices under it.
    chip = label("", 12f, "#a3acb9").apply {
      typeface = Typeface.MONOSPACE
      background = rounded("#11151c", 16, "#2a313c")
      setPadding(dp(10), dp(7), dp(10), dp(7))
      minHeight = dp(32)
      gravity = Gravity.CENTER_VERTICAL
      maxLines = 1
      ellipsize = TextUtils.TruncateAt.END
      setOnClickListener {
        choiceBox.visibility = if (choiceBox.visibility == View.VISIBLE) View.GONE else View.VISIBLE
        paintChoices()
      }
    }
    choiceBox = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      visibility = View.GONE
    }

    input = EditText(this).apply {
      hint = "Ask Tachy, or hold the mic"
      setHintTextColor(Color.parseColor("#6b7585"))
      setTextColor(Color.parseColor("#e4e7ec"))
      setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
      background = rounded("#0b0e13", 18, "#2a313c")
      setPadding(dp(14), dp(10), dp(14), dp(10))
      inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES or InputType.TYPE_TEXT_FLAG_MULTI_LINE
      maxLines = 4
      imeOptions = EditorInfo.IME_ACTION_SEND
      setOnEditorActionListener { _, id, _ ->
        if (id == EditorInfo.IME_ACTION_SEND) {
          submit(input.text.toString())
          true
        } else {
          false
        }
      }
      // The panel takes the keyboard only while the user types in it.
      setOnTouchListener { _, e ->
        if (e.actionMasked == MotionEvent.ACTION_DOWN) focus(true)
        false
      }
      addTextChangedListener(object : TextWatcher {
        override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
        override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
        override fun afterTextChanged(s: Editable?) = paintAction()
      })
    }
    // One button for the moment: stop an answer, send typed words, or talk.
    action = ImageView(this).apply {
      setPadding(dp(14), dp(14), dp(14), dp(14))
      setOnClickListener {
        when {
          busy -> Pet.send("stop")
          voice.listening -> voice.stop()
          input.text.isNotBlank() -> submit(input.text.toString())
          else -> listen()
        }
      }
    }
    // Above the box: the model, and the voice's switches beside the mic they go with.
    val chipBox = LinearLayout(this).apply { addView(chip, LinearLayout.LayoutParams(-2, -2)) }
    val tools = LinearLayout(this).apply {
      orientation = LinearLayout.HORIZONTAL
      gravity = Gravity.CENTER_VERTICAL
      addView(chipBox, LinearLayout.LayoutParams(0, -2, 1f))
      addView(talkButton, LinearLayout.LayoutParams(dp(40), dp(40)).apply { marginStart = dp(6) })
      addView(ears, LinearLayout.LayoutParams(dp(40), dp(40)).apply { marginStart = dp(6) })
      addView(mute, LinearLayout.LayoutParams(dp(40), dp(40)).apply { marginStart = dp(6) })
    }
    val row = LinearLayout(this).apply {
      orientation = LinearLayout.HORIZONTAL
      gravity = Gravity.CENTER_VERTICAL
      addView(input, LinearLayout.LayoutParams(0, -2, 1f))
      addView(action, LinearLayout.LayoutParams(dp(52), dp(52)).apply { marginStart = dp(8) })
    }

    panel = object : LinearLayout(this) {
      override fun dispatchTouchEvent(e: MotionEvent): Boolean {
        if (e.actionMasked == MotionEvent.ACTION_OUTSIDE) {
          focus(false)
          return true
        }
        return super.dispatchTouchEvent(e)
      }
    }.apply {
      orientation = LinearLayout.VERTICAL
      background = rounded("#171c24", 22, "#2a313c")
      elevation = dp(8).toFloat()
      setPadding(dp(14), dp(12), dp(14), dp(14))
      addView(head)
      addView(scroll, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
      addView(askBox, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
      addView(tools, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
      addView(choiceBox, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(6) })
      addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(10) })
    }
    // At the top, under the status bar: clear of the keyboard, which comes up from below.
    panelAt = layer(minOf(w - dp(20), dp(420)), WindowManager.LayoutParams.WRAP_CONTENT, false).apply {
      x = (w - minOf(w - dp(20), dp(420))) / 2
      y = dp(40)
      softInputMode = WindowManager.LayoutParams.SOFT_INPUT_ADJUST_NOTHING
    }
    setMuted(voice.muted)
    setAlways(listensByDefault())
    paintAction()
    paintChoices()
  }

  /** Shows the bubble (again, after Hide). */
  fun wake() {
    if (!shown) {
      wm.addView(bubble, bubbleAt)
      shown = true
    }
    stir()
  }

  /** Puts Tachy away, bubble and all, until the Agent tab's Show (`petWake`). */
  private fun hide() {
    close()
    if (talking) talk.stop()
    voice.cancel()
    voice.hush()
    if (shown) wm.removeView(bubble)
    shown = false
    Toast.makeText(this, "Tachy is hidden. To bring it back: Tachyon, the Agent tab, Show.", Toast.LENGTH_LONG).show()
  }

  // --- the cross that shows at the bottom while the bubble is dragged: dropped there, Tachy hides ---

  private var dismiss: ImageView? = null
  private lateinit var dismissAt: WindowManager.LayoutParams

  private fun showDismiss() {
    if (dismiss != null) return
    val (w, h) = screenSize()
    val size = dp(64)
    val v = ImageView(this).apply {
      setImageResource(R.drawable.tachy_dismiss)
      contentDescription = "Drop here to hide Tachy"
      imageTintList = ColorStateList.valueOf(Color.parseColor("#e4e7ec"))
      setPadding(dp(20), dp(20), dp(20), dp(20))
    }
    dismissAt = layer(size, size, false).apply {
      flags = flags or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
      x = (w - size) / 2
      y = h - size - dp(96)
    }
    paintDismiss(v, false)
    runCatching { wm.addView(v, dismissAt) }.onSuccess { dismiss = v }
  }

  private fun paintDismiss(v: ImageView, over: Boolean) {
    v.background = rounded(if (over) "#e5484d" else "#1d232d", 32, if (over) "#ff8a8d" else "#2a313c")
    v.scaleX = if (over) 1.15f else 1f
    v.scaleY = v.scaleX
  }

  /** Whether the bubble, by its middle, is over the cross; paints the cross to say so. */
  private fun overDismiss(): Boolean {
    val v = dismiss ?: return false
    val bx = bubbleAt.x + bubble.width / 2f
    val by = bubbleAt.y + bubble.height / 2f
    val over = hypot(bx - (dismissAt.x + dp(32)), by - (dismissAt.y + dp(32))) < dp(72)
    paintDismiss(v, over)
    return over
  }

  private fun hideDismiss() {
    dismiss?.let { runCatching { wm.removeView(it) } }
    dismiss = null
  }

  private fun toggle() = if (open) close() else show()

  private fun show() {
    wake()
    if (!open) {
      wm.addView(panel, panelAt)
      open = true
    }
    bubble.news = false
    paintTalk()
    Pet.send("choices") { put("thinking", thinking) }
    scrollDown()
  }

  private fun close() {
    if (!open) return
    focus(false)
    choiceBox.visibility = View.GONE
    wm.removeView(panel)
    open = false
    stir()
  }

  private fun focus(on: Boolean) {
    if (!open) return
    val flags = if (on) {
      panelAt.flags and WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE.inv()
    } else {
      panelAt.flags or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
    }
    if (flags != panelAt.flags) {
      panelAt.flags = flags
      wm.updateViewLayout(panel, panelAt)
    }
    val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
    if (on) {
      main.postDelayed({
        input.requestFocus()
        imm.showSoftInput(input, 0)
      }, 120)
    } else {
      imm.hideSoftInputFromWindow(input.windowToken, 0)
      input.clearFocus()
    }
  }

  private fun scrollDown() = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }

  private fun submit(words: String) {
    val text = words.trim()
    if (text.isEmpty() || busy) return
    note = ""
    input.setText("")
    // Hand the keyboard back, so the app below is the one Tachy works in.
    focus(false)
    val now = SimpleDateFormat("EEE d MMM yyyy, HH:mm", Locale.getDefault()).format(Date())
    Pet.send("say") {
      put("text", text)
      put("now", now)
      put("thinking", thinking)
    }
    paint(JSONObject().put("user", text).put("text", "").put("status", "Thinking").put("busy", true))
  }

  private fun fresh() {
    note = ""
    voice.hush()
    Pet.send("new")
    paint(JSONObject())
  }

  private fun setMuted(on: Boolean) {
    voice.muted = on
    prefs.edit().putBoolean("muted", on).apply()
    bubble.muted = on
    mute.setImageResource(if (on) R.drawable.tachy_muted else R.drawable.tachy_sound)
    mute.contentDescription = if (on) "Unmute Tachy" else "Mute Tachy"
    mute.imageTintList = ColorStateList.valueOf(Color.parseColor(if (on) "#f2a93b" else "#e4e7ec"))
    mute.background = rounded("#1d232d", 22, if (on) "#f2a93b" else "#2a313c")
  }

  /** Listening all the time, or only when asked: the panel's microphone button. */
  private fun setAlways(on: Boolean) {
    if (on && !voice.mayListen()) {
      failed(TachyVoice.NO_MIC)
      openTachyon()
    } else if (on && !voice.hasEars) {
      failed(TachyVoice.NO_EARS)
    } else {
      voice.setAlways(on)
    }
    paintEars()
  }

  private fun paintEars() {
    val on = voice.always
    prefs.edit().putBoolean("listening", on).apply()
    ears.setImageResource(if (on) R.drawable.tachy_mic else R.drawable.tachy_mic_off)
    ears.contentDescription = if (on) "Stop listening all the time" else "Listen all the time"
    ears.imageTintList = ColorStateList.valueOf(Color.parseColor(if (on) "#2fc4f2" else "#e4e7ec"))
    ears.background = rounded("#1d232d", 22, if (on) "#2fc4f2" else "#2a313c")
    restate()
  }

  /** Dictation in the app has the microphone: Tachy stops listening until it is done. */
  fun pauseEars(on: Boolean) {
    if (::voice.isInitialized) voice.pause(on)
  }

  /** The voices downloaded and chosen in the app (`src/voice.rs`), from `voiceSet`. */
  fun voiceSet(engine: JSONObject) {
    voice.configure(engine)
    if (!::ears.isInitialized) return
    // A listening voice just downloaded: Tachy starts listening, unless the user said otherwise.
    if (!voice.always && listensByDefault()) setAlways(true) else paintEars()
  }

  /** Listening all the time is the default once Tachy can hear; the ear button's choice wins. */
  private fun listensByDefault(): Boolean =
    if (prefs.getBoolean("listeningChosen", false)) {
      prefs.getBoolean("listening", false)
    } else {
      voice.hasEars && voice.mayListen()
    }

  // --- listening and speaking (TachyVoice.Ear) ---

  private fun listen() {
    // In a voice conversation the call already hears: holding Tachy only stops it speaking.
    if (talking) return talk.hush()
    if (!voice.mayListen()) {
      failed(TachyVoice.NO_MIC)
      openTachyon()
      return
    }
    voice.listen()
  }

  override fun listening(on: Boolean) {
    if (on) {
      note = ""
      input.setText("")
    }
    paintAction()
    restate()
  }

  override fun loudness(level: Float) {
    bubble.level = level
  }

  override fun heard(partial: String) {
    if (open) input.setText(partial)
  }

  override fun said(text: String) {
    if (open) input.setText("")
    submit(text)
  }

  override fun failed(why: String) {
    note = why
    paintAction()
    restate()
  }

  override fun speaking(on: Boolean) {
    speaking = on
    restate()
  }

  override fun mouth(level: Float) {
    if (::bubble.isInitialized) bubble.voiceLevel = level
  }

  override fun alwaysOff() {
    paintEars()
  }

  // --- a voice conversation (TachyTalk.Listener) ---

  /** The button shows once an OpenAI key is saved in the app, and glows while the conversation runs. */
  private fun paintTalk() {
    if (!::talkButton.isInitialized) return
    talkButton.visibility = if (talking || TachyTalk.available(this)) View.VISIBLE else View.GONE
    talkButton.contentDescription = if (talking) "End the conversation" else "Talk with OpenAI"
    talkButton.imageTintList = ColorStateList.valueOf(Color.parseColor(if (talking) "#2fc4f2" else "#e4e7ec"))
    talkButton.background = rounded("#1d232d", 22, if (talking) "#2fc4f2" else "#2a313c")
  }

  private fun startTalk() {
    if (!voice.mayListen()) {
      failed(TachyVoice.NO_MIC)
      openTachyon()
      return
    }
    // What was said last goes along, before the panel clears for the conversation.
    val before = if (said.text.isBlank()) "" else "${said.text}\n${reply.text}".trim()
    // The call has the microphone and the speaker: Tachy's own ears and voice wait.
    voice.hush()
    voice.pause(true)
    talking = true
    note = ""
    talkState = "Connecting"
    said.text = ""
    said.visibility = View.GONE
    reply.text = "Talk to me. Your voice goes to OpenAI."
    paintTalk()
    restate()
    talk.start(
      "You are the voice of Tachy, a small assistant that lives on the user's phone: you hear the user and speak " +
        "for it. For anything beyond conversation, call ask_agent with the user's request in full and, before it " +
        "answers, say in a few words that you are on it. When it answers, tell the user the result briefly and " +
        "naturally, in the language the user speaks; do not read long lists, links or code aloud." +
        if (before.isEmpty()) "" else "\n\nWhat was said last:\n$before",
    )
  }

  override fun talkState(text: String) {
    talkState = text
    restate()
  }

  override fun talkHeard(text: String) {
    said.text = text
    said.visibility = if (text.isEmpty()) View.GONE else View.VISIBLE
    if (open) scrollDown()
  }

  override fun talkReply(text: String) {
    reply.text = text
    if (open) scrollDown()
  }

  override fun talkSpeaking(on: Boolean) {
    speaking = on
    restate()
  }

  override fun talkMouth(level: Float) = mouth(level)

  override fun talkFailed(why: String) = failed(why)

  override fun talkCall(id: String, name: String, args: JSONObject) {
    val request = args.optString("request").trim()
    when {
      name != "ask_agent" -> talk.answerCall(id, "There is no such function.")
      request.isEmpty() -> talk.answerCall(id, "The request was empty.")
      busy -> talk.answerCall(id, "Tachy is still busy with the last request.")
      else -> {
        pendingCall = id
        callBusy = false
        submit(request)
      }
    }
  }

  override fun talkEnded() {
    pendingCall = null
    if (!talking) return
    talking = false
    speaking = false
    talkState = ""
    voice.pause(false)
    paintTalk()
    restate()
  }

  /** The app itself, for what only it can ask, such as the microphone. */
  private fun openTachyon() {
    val i = packageManager.getLaunchIntentForPackage(packageName) ?: return
    runCatching { startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)) }
  }

  // --- what the bubble shows ---

  /** Something happened: Tachy is awake again. */
  private fun stir() {
    lastActive = SystemClock.uptimeMillis()
    restate()
  }

  private val tick = object : Runnable {
    override fun run() {
      restate()
      main.postDelayed(this, 20_000)
    }
  }

  /** The bubble's state from what is going on, the most pressing first. */
  private fun restate() {
    if (!::bubble.isInitialized) return
    val now = SystemClock.uptimeMillis()
    bubble.state = when {
      talking && pendingCall != null && busy -> if (working) TachyView.State.WORKING else TachyView.State.THINKING
      talking -> if (speaking) TachyView.State.SPEAKING else TachyView.State.LISTENING
      asking -> TachyView.State.ASKING
      voice.listening -> TachyView.State.LISTENING
      speaking -> TachyView.State.SPEAKING
      busy && working -> TachyView.State.WORKING
      busy -> TachyView.State.THINKING
      now < doneUntil -> TachyView.State.DONE
      !open && !voice.always && now - lastActive > SLEEP_MS -> TachyView.State.SLEEPING
      else -> TachyView.State.IDLE
    }
    main.removeCallbacks(undone)
    if (now < doneUntil) main.postDelayed(undone, doneUntil - now + 20)
    status.text = when {
      talking -> note.ifEmpty { if (pendingCall != null && agentStatus.isNotEmpty()) agentStatus else talkState }
      voice.listening -> "Listening"
      note.isNotEmpty() -> note
      agentStatus.isNotEmpty() -> agentStatus
      speaking -> "Speaking"
      voice.always -> "Listening for you"
      else -> ""
    }
  }

  private val undone = Runnable { restate() }

  private fun paintAction() {
    if (!::action.isInitialized) return
    val (res, what) = when {
      busy -> R.drawable.tachy_stop to "Stop the answer"
      voice.listening -> R.drawable.tachy_mic to "Stop listening and send"
      input.text.isNotBlank() -> R.drawable.tachy_send to "Send"
      else -> R.drawable.tachy_mic to "Talk to Tachy"
    }
    action.setImageResource(res)
    action.contentDescription = what
    val live = voice.listening
    action.background = rounded(if (busy) "#2a313c" else "#2fc4f2", 26, if (live) "#e9fbff" else null)
    action.imageTintList = ColorStateList.valueOf(Color.parseColor(if (busy) "#e4e7ec" else "#0b0e13"))
  }

  /** The chip with the model and the level, and, when open, every value of each. */
  private fun paintChoices() {
    if (!::chip.isInitialized) return
    var model = ""
    var models: JSONArray? = null
    // The levels the chosen model takes and the one it thinks at, as `src/pet.rs`
    // sends them: none when the model has nothing to choose.
    var levels = listOf<Pair<String, String>>()
    var level = ""
    for (i in 0 until choices.length()) {
      val o = choices.getJSONObject(i)
      val opts = o.optJSONArray("options") ?: continue
      val all = (0 until opts.length()).map { opts.getJSONObject(it) }.map { it.text("value") to it.text("name") }
      val cur = all.firstOrNull { it.first == o.text("currentValue") }?.second.orEmpty()
      when (o.text("id")) {
        "model" -> {
          models = opts
          model = cur
        }
        "thinking" -> {
          levels = all
          level = cur
        }
      }
    }
    val current = choices.let { c -> (0 until c.length()).map { c.getJSONObject(it) }.firstOrNull { it.text("id") == "thinking" }?.text("currentValue") }
    chip.text = listOf(model, if (level.isEmpty()) "" else "Thinking ${level.lowercase()}").filter { it.isNotEmpty() }.joinToString(" · ")
    chip.contentDescription = "Model and thinking: ${chip.text}. Change"
    if (choiceBox.visibility != View.VISIBLE) return
    choiceBox.removeAllViews()
    val cur = choices.let { c ->
      (0 until c.length()).map { c.getJSONObject(it) }.firstOrNull { it.text("id") == "model" }?.text("currentValue")
    }
    if (models != null && models.length() > 0) {
      choiceBox.addView(label("Model", 12f, "#a3acb9"))
      for (j in 0 until models.length()) {
        val m = models.getJSONObject(j)
        val v = m.text("value")
        choiceBox.addView(pill(m.text("name"), v == cur) { choose("model", v) },
          LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4) })
      }
    }
    if (levels.isEmpty()) return
    choiceBox.addView(label("Thinking", 12f, "#a3acb9"), LinearLayout.LayoutParams(-2, -2).apply { topMargin = dp(8) })
    val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    for ((n, pair) in levels.withIndex()) {
      val (v, name) = pair
      row.addView(pill(name, v == current) { choose("thinking", v) },
        LinearLayout.LayoutParams(0, -2, 1f).apply { if (n > 0) marginStart = dp(6) })
    }
    choiceBox.addView(row, LinearLayout.LayoutParams(-1, -2).apply { topMargin = dp(4) })
  }

  private fun choose(option: String, value: String) {
    if (option == "thinking") {
      thinking = value
      prefs.edit().putString("thinking", value).apply()
      // At once on screen; `src/pet.rs` answers with the level the model takes.
      for (i in 0 until choices.length()) {
        val o = choices.getJSONObject(i)
        if (o.text("id") == "thinking") o.put("currentValue", value)
      }
    } else {
      // At once on screen; `src/pet.rs` answers with the phone's real choice.
      for (i in 0 until choices.length()) {
        val o = choices.getJSONObject(i)
        if (o.text("id") == "model") o.put("currentValue", value)
      }
    }
    paintChoices()
    Pet.send("option") {
      put("option", option)
      put("value", value)
      put("thinking", thinking)
    }
  }

  /** The choices `src/pet.rs` sends, and why the last one failed, if it did. */
  fun choicesFrom(v: JSONObject) {
    choices = v.optJSONArray("choices") ?: JSONArray()
    val error = v.text("error")
    if (error.isNotEmpty()) note = error
    paintChoices()
    restate()
  }

  /**
   * Paints what `src/pet.rs` sends: the last message, the answer, what Tachy does, a question;
   * and reads the answer aloud as it comes, unless [quiet].
   */
  fun paint(v: JSONObject, quiet: Boolean = false) {
    val wasBusy = busy
    busy = v.optBoolean("busy")
    working = v.optBoolean("working")
    val user = v.text("user")
    said.text = user
    said.visibility = if (user.isEmpty()) View.GONE else View.VISIBLE
    val answer = v.text("text")
    reply.text = if (answer.isEmpty() && user.isEmpty()) {
      "Hi, I'm Tachy. Ask me something, or to do something on this phone. Hold me to talk."
    } else {
      answer
    }
    agentStatus = v.text("status")
    val ask = v.optJSONObject("ask")
    asking = ask != null
    askBox.visibility = if (ask == null) View.GONE else View.VISIBLE
    askButtons.removeAllViews()
    if (ask != null) {
      askTitle.text = "Tachy wants to: ${ask.text("title")}"
      val options = ask.optJSONArray("options")
      for (i in 0 until (options?.length() ?: 0)) {
        val o = options!!.getJSONObject(i)
        val allow = o.text("kind").startsWith("allow")
        val b = button(o.text("name"), if (allow) "#2fc4f2" else "#2a313c", if (allow) "#0b0e13" else "#e4e7ec") {
          Pet.send("answer") {
            put("id", ask.text("id"))
            put("option", o.text("optionId"))
          }
        }
        askButtons.addView(b, LinearLayout.LayoutParams(-2, -2).apply { marginEnd = dp(6) })
      }
    }
    // In a voice conversation the voice says the answer: Tachy's own does not read it.
    if (quiet || talking) voice.heardAlready(user, answer) else voice.along(user, answer, !busy)
    pendingCall?.let { id ->
      if (busy) {
        callBusy = true
      } else if (callBusy) {
        pendingCall = null
        talk.answerCall(id, answer.ifEmpty { "Tachy finished without saying anything." }.take(6000))
      }
    }
    if (wasBusy && !busy && answer.isNotEmpty() && ask == null) doneUntil = SystemClock.uptimeMillis() + DONE_MS
    // A question needs the user's eyes; a finished answer gets a dot until they look.
    if (ask != null) show()
    if (wasBusy && !busy && !open && answer.isNotEmpty()) bubble.news = true
    if (open) scrollDown()
    paintAction()
    stir()
  }

  private inner class Drag : View.OnTouchListener {
    private var downX = 0f
    private var downY = 0f
    private var startX = 0
    private var startY = 0
    private var moved = false
    private var held = false
    private val slop = ViewConfiguration.get(this@TachyService).scaledTouchSlop

    // Holding Tachy still is talking to it: it listens until the finger lifts.
    private val hold = Runnable {
      held = true
      listen()
    }

    override fun onTouch(v: View, e: MotionEvent): Boolean {
      when (e.actionMasked) {
        MotionEvent.ACTION_DOWN -> {
          downX = e.rawX
          downY = e.rawY
          startX = bubbleAt.x
          startY = bubbleAt.y
          moved = false
          held = false
          if (!busy) main.postDelayed(hold, HOLD_MS)
        }
        MotionEvent.ACTION_MOVE -> {
          val dx = e.rawX - downX
          val dy = e.rawY - downY
          if (!held && !moved && hypot(dx, dy) > slop) {
            moved = true
            main.removeCallbacks(hold)
          }
          if (moved) {
            showDismiss()
            bubbleAt.x = startX + dx.toInt()
            bubbleAt.y = startY + dy.toInt()
            wm.updateViewLayout(bubble, bubbleAt)
            overDismiss()
          }
        }
        MotionEvent.ACTION_UP -> {
          main.removeCallbacks(hold)
          when {
            held -> voice.stop()
            moved && overDismiss() -> {
              hideDismiss()
              // Shown again where the drag began, not on the cross.
              bubbleAt.x = startX
              bubbleAt.y = startY
              hide()
            }
            moved -> {
              hideDismiss()
              val (w, h) = screenSize()
              bubbleAt.x = if (bubbleAt.x + v.width / 2 < w / 2) dp(2) else w - v.width - dp(2)
              bubbleAt.y = bubbleAt.y.coerceIn(dp(40), h - v.height - dp(40))
              wm.updateViewLayout(bubble, bubbleAt)
            }
            else -> toggle()
          }
          stir()
        }
        MotionEvent.ACTION_CANCEL -> {
          main.removeCallbacks(hold)
          hideDismiss()
          if (held) voice.cancel()
        }
      }
      return true
    }
  }

  // --- the screen, for the agent (DevicePlugin's `screen` and `screenAct`) ---

  /** Runs `job` off the main thread, which it may wait on. */
  fun work(job: () -> Unit) {
    worker.execute(job)
  }

  /** The app on the screen: the topmost app window, or the notification shade over it. */
  private fun appRoot(): AccessibilityNodeInfo? {
    val (_, h) = screenSize()
    val r = Rect()
    val big = windows.filter { w ->
      (w.type == AccessibilityWindowInfo.TYPE_APPLICATION || w.type == AccessibilityWindowInfo.TYPE_SYSTEM) &&
        run { w.getBoundsInScreen(r); r.height() > h / 2 }
    }
    return big.maxByOrNull { it.layer }?.root ?: rootInActiveWindow
  }

  private fun appName(pkg: CharSequence?): String {
    val p = pkg?.toString() ?: return "?"
    return runCatching { packageManager.getApplicationLabel(packageManager.getApplicationInfo(p, 0)).toString() }
      .getOrDefault(p)
  }

  private fun own(n: AccessibilityNodeInfo): String {
    if (n.isPassword) return "(password)"
    val t = n.text?.toString()?.trim().orEmpty()
    val d = n.contentDescription?.toString()?.trim().orEmpty()
    return when {
      t.isNotEmpty() -> t
      d.isNotEmpty() -> d
      else -> ""
    }
  }

  /** The texts inside a node with none of its own, such as a row of a list. */
  private fun inner(n: AccessibilityNodeInfo, out: StringBuilder, depth: Int = 0) {
    if (out.length > 90 || depth > 6) return
    for (i in 0 until n.childCount) {
      val c = n.getChild(i) ?: continue
      val t = own(c)
      if (t.isNotEmpty()) {
        if (out.isNotEmpty()) out.append(" | ")
        out.append(t)
      } else {
        inner(c, out, depth + 1)
      }
    }
  }

  private fun kind(n: AccessibilityNodeInfo): String {
    val c = n.className?.toString()?.substringAfterLast('.').orEmpty()
    return when {
      n.isEditable -> "Field"
      n.isCheckable -> if (c.contains("Switch")) "Switch" else "Checkbox"
      c.contains("Button") -> "Button"
      n.isScrollable -> "List"
      n.isClickable -> "Button"
      c.contains("Image") -> "Image"
      else -> "Text"
    }
  }

  private fun walk(n: AccessibilityNodeInfo, out: StringBuilder, quiet: Boolean) {
    if (elements.size >= 150 || out.length > 5500 || !n.isVisibleToUser) return
    val acts = n.isClickable || n.isLongClickable || n.isEditable || n.isScrollable || n.isCheckable
    var name = own(n)
    var hush = quiet
    if (name.isEmpty() && n.isClickable) {
      val sb = StringBuilder()
      inner(n, sb)
      name = sb.toString()
      // Its texts are in its name already.
      hush = name.isNotEmpty()
    }
    if ((acts || (name.isNotEmpty() && !quiet)) && (name.isNotEmpty() || n.isEditable || n.isScrollable)) {
      elements.add(n)
      val shownName = name.replace('\n', ' ').let { if (it.length > 90) it.take(88) + ".." else it }
      out.append('[').append(elements.size).append("] ").append(kind(n))
      if (shownName.isNotEmpty()) out.append(" \"").append(shownName).append('"')
      val state = mutableListOf<String>()
      if (n.isEditable && Build.VERSION.SDK_INT >= 26 && !n.hintText.isNullOrBlank() && n.text.isNullOrEmpty()) state.add("hint: ${n.hintText}")
      if (n.isCheckable) state.add(if (n.isChecked) "on" else "off")
      if (n.isSelected) state.add("selected")
      if (n.isFocused && n.isEditable) state.add("in focus")
      if (n.isPassword) state.add("password")
      if (!n.isEnabled) state.add("disabled")
      if (state.isNotEmpty()) out.append(" (").append(state.joinToString(", ")).append(')')
      out.append('\n')
    }
    for (i in 0 until n.childCount) n.getChild(i)?.let { walk(it, out, hush) }
  }

  /** The screen as text: the app, then its elements, each with a number for [act]. */
  fun screen(): String {
    elements.clear()
    val root = appRoot()
    if (root == null) {
      Log.w(TAG, "read: no app window")
      return "Nothing can be read on the screen now."
    }
    val out = StringBuilder("App: ${appName(root.packageName)}\n")
    walk(root, out, false)
    if (elements.isEmpty()) out.append("(no text or buttons to read here)\n")
    Log.i(TAG, "read: ${root.packageName}, ${elements.size} elements, ${out.length} chars")
    return out.toString().trimEnd()
  }

  private fun element(a: JSONObject): AccessibilityNodeInfo? {
    if (a.isNull("element") || !a.has("element")) return null
    val i = a.optInt("element", 0)
    if (elements.isEmpty()) throw IllegalStateException("Look at the screen first (screen_read).")
    val n = elements.getOrNull(i - 1)
      ?: throw IllegalStateException("There is no element [$i] on the last screen; look at the screen again.")
    if (!n.refresh()) throw IllegalStateException("Element [$i] is gone: the screen changed. Look at the screen again.")
    return n
  }

  /** Does what the agent asked and answers with what happened and the screen after it. */
  fun act(a: JSONObject): JSObject {
    // What the agent asked, without the text it types: that can be private.
    val asked = JSONObject(a.toString()).apply { if (has("text")) put("text", "(${optString("text").length} chars)") }
    val done = try {
      perform(a)
    } catch (e: Exception) {
      Log.w(TAG, "act $asked failed: ${e.message}")
      throw e
    }
    Log.i(TAG, "act $asked: $done")
    // Let the app answer the action before the screen is read again.
    Thread.sleep(if (a.text("action") == "open_app") 1800 else 900)
    val o = JSObject()
    o.put("done", done)
    o.put("screen", screen())
    return o
  }

  private fun perform(a: JSONObject): String =
    when (val what = a.text("action")) {
      "tap" -> tapAny(a, long = a.optBoolean("long"))
      "type" -> type(element(a), a.text("text"), a.optBoolean("enter"), a.text("mode"))
      "scroll" -> scroll(element(a), a.text("direction").ifEmpty { "down" })
      "swipe" -> swipe(a)
      "pinch" -> pinch(a)
      "key" -> key(a.text("key"))
      "open_app" -> openApp(a.text("name"))
      else -> throw IllegalStateException("Tachy cannot $what.")
    }

  /** A place on the screen given as percents of its width and height, from the top left. */
  private fun point(a: JSONObject, x: String, y: String): Pair<Float, Float> {
    if (!a.has(x) || !a.has(y) || a.isNull(x) || a.isNull(y)) {
      throw IllegalStateException("Give $x and $y as percents of the screen, from the top left.")
    }
    val (w, h) = screenSize()
    val px = a.optDouble(x).coerceIn(0.0, 100.0)
    val py = a.optDouble(y).coerceIn(0.0, 100.0)
    return (w * px / 100).toFloat().coerceAtMost(w - 1f) to (h * py / 100).toFloat().coerceAtMost(h - 1f)
  }

  /** An element by its number, or a place by percents for what has none (a map, a game, a picture). */
  private fun tapAny(a: JSONObject, long: Boolean): String {
    val n = element(a)
    val what = if (long) "Long-pressed" else "Tapped"
    if (n == null) {
      val (x, y) = point(a, "x", "y")
      val p = Path().apply { moveTo(x, y) }
      if (!gesture(p, if (long) 800 else 60)) throw IllegalStateException("The tap did not go through.")
      return "$what at (${a.optDouble("x").roundToInt()}%, ${a.optDouble("y").roundToInt()}%)."
    }
    return tap(n, a.optInt("element"), long)
  }

  private fun tap(n: AccessibilityNodeInfo, i: Int, long: Boolean = false): String {
    val name = own(n).ifEmpty { kind(n) }
    val what = if (long) "Long-pressed" else "Tapped"
    var t: AccessibilityNodeInfo? = n
    while (t != null && !(if (long) t.isLongClickable else t.isClickable)) t = t.parent
    val action = if (long) AccessibilityNodeInfo.ACTION_LONG_CLICK else AccessibilityNodeInfo.ACTION_CLICK
    if (t != null && t.performAction(action)) return "$what [$i] $name."
    val r = Rect()
    n.getBoundsInScreen(r)
    val p = Path().apply { moveTo(r.exactCenterX(), r.exactCenterY()) }
    if (!gesture(p, if (long) 800 else 60)) throw IllegalStateException("The tap on [$i] did not go through.")
    return "$what [$i] $name."
  }

  /** A finger from one place to another; held first, it drags (an icon, a slider, a map). */
  private fun swipe(a: JSONObject): String {
    val (x1, y1) = point(a, "from_x", "from_y")
    val (x2, y2) = point(a, "to_x", "to_y")
    val ms = a.optLong("ms", 0).takeIf { it > 0 }?.coerceIn(50, 5000) ?: 300
    val path = Path().apply { moveTo(x1, y1); lineTo(x2, y2) }
    if (a.optBoolean("hold") && Build.VERSION.SDK_INT >= 26) {
      // Press and wait, as a long press, then move without letting go.
      val hold = GestureDescription.StrokeDescription(Path().apply { moveTo(x1, y1) }, 0, 700, true)
      if (!strokes(listOf(hold), 700)) throw IllegalStateException("The drag did not start.")
      if (!strokes(listOf(hold.continueStroke(path, 0, ms, false)), ms)) {
        throw IllegalStateException("The drag did not go through.")
      }
      return "Dragged."
    }
    if (!gesture(path, ms)) throw IllegalStateException("The swipe did not go through.")
    return "Swiped."
  }

  /** Two fingers apart (zoom in) or together (zoom out) around a place, the middle by default. */
  private fun pinch(a: JSONObject): String {
    val (w, h) = screenSize()
    val (cx, cy) = if (a.has("x") && a.has("y") && !a.isNull("x") && !a.isNull("y")) point(a, "x", "y") else w / 2f to h / 2f
    val zoomIn = a.text("zoom").ifEmpty { "in" } != "out"
    val near = minOf(w, h) * 0.06f
    val far = minOf(w, h) * 0.3f
    val (from, to) = if (zoomIn) near to far else far to near
    fun finger(sign: Float) = GestureDescription.StrokeDescription(
      Path().apply {
        moveTo((cx + sign * from).coerceIn(0f, w - 1f), (cy + sign * from).coerceIn(0f, h - 1f))
        lineTo((cx + sign * to).coerceIn(0f, w - 1f), (cy + sign * to).coerceIn(0f, h - 1f))
      },
      0, 450,
    )
    if (!strokes(listOf(finger(-1f), finger(1f)), 450)) throw IllegalStateException("The pinch did not go through.")
    return if (zoomIn) "Zoomed in." else "Zoomed out."
  }

  /** `mode` "add" puts the text after what the field holds; otherwise it replaces it. */
  private fun type(target: AccessibilityNodeInfo?, text: String, enter: Boolean, mode: String = ""): String {
    var f = target ?: appRoot()?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
    if (f != null && !f.isEditable) f = firstEditable(f)
    f ?: throw IllegalStateException("There is no text field in focus: tap one first, or give its number.")
    if (f.isPassword) throw IllegalStateException("Tachy does not type passwords: ask the user to type it.")
    f.performAction(AccessibilityNodeInfo.ACTION_FOCUS)
    // An empty field may report its hint as its text.
    val had = if (Build.VERSION.SDK_INT >= 26 && f.isShowingHintText) "" else f.text?.toString().orEmpty()
    val whole = if (mode == "add") had + text else text
    val args = Bundle()
    args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, whole)
    var done = if (mode == "add") "Added the text." else "Typed the text."
    if (!f.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
      // Some fields (web pages, games) take no text this way, but take a paste.
      paste(f, text, replace = mode != "add")
      done = (if (mode == "add") "Pasted the text at the end" else "Pasted the text") + " (it is on the clipboard now)."
    }
    if (enter) {
      val ok = imeEnter(f)
      if (!ok) return "${done.dropLast(1)}; the keyboard's action key could not be pressed: tap the send or search button."
      return "${done.dropLast(1)} and pressed the action key."
    }
    return done
  }

  private fun paste(f: AccessibilityNodeInfo, text: String, replace: Boolean) {
    val set = CountDownLatch(1)
    main.post {
      (getSystemService(CLIPBOARD_SERVICE) as ClipboardManager).setPrimaryClip(ClipData.newPlainText("Tachy", text))
      set.countDown()
    }
    set.await(1, TimeUnit.SECONDS)
    val len = f.text?.length ?: 0
    val sel = Bundle()
    sel.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, if (replace) 0 else len)
    sel.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, len)
    f.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, sel)
    if (!f.performAction(AccessibilityNodeInfo.ACTION_PASTE)) {
      throw IllegalStateException("The field took neither the text nor a paste.")
    }
  }

  private fun imeEnter(f: AccessibilityNodeInfo?): Boolean =
    f != null && Build.VERSION.SDK_INT >= 30 &&
      f.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)

  private fun firstEditable(n: AccessibilityNodeInfo): AccessibilityNodeInfo? {
    if (n.isEditable) return n
    for (i in 0 until n.childCount) n.getChild(i)?.let { c -> firstEditable(c)?.let { return it } }
    return null
  }

  private fun biggestScrollable(n: AccessibilityNodeInfo, best: Pair<AccessibilityNodeInfo?, Int>): Pair<AccessibilityNodeInfo?, Int> {
    var b = best
    if (n.isScrollable && n.isVisibleToUser) {
      val r = Rect()
      n.getBoundsInScreen(r)
      val area = r.width() * r.height()
      if (area > b.second) b = n to area
    }
    for (i in 0 until n.childCount) n.getChild(i)?.let { b = biggestScrollable(it, b) }
    return b
  }

  private fun scroll(target: AccessibilityNodeInfo?, dir: String): String {
    var t = target
    while (t != null && !t.isScrollable) t = t.parent
    if (t == null) t = appRoot()?.let { biggestScrollable(it, null to 0).first }
    val action = if (dir == "down" || dir == "right") {
      AccessibilityNodeInfo.ACTION_SCROLL_FORWARD
    } else {
      AccessibilityNodeInfo.ACTION_SCROLL_BACKWARD
    }
    if (t != null && t.performAction(action)) return "Scrolled $dir."
    val (w, h) = screenSize()
    val p = Path()
    when (dir) {
      "up" -> { p.moveTo(w / 2f, h * 0.3f); p.lineTo(w / 2f, h * 0.7f) }
      "left" -> { p.moveTo(w * 0.2f, h / 2f); p.lineTo(w * 0.8f, h / 2f) }
      "right" -> { p.moveTo(w * 0.8f, h / 2f); p.lineTo(w * 0.2f, h / 2f) }
      else -> { p.moveTo(w / 2f, h * 0.7f); p.lineTo(w / 2f, h * 0.3f) }
    }
    if (!gesture(p, 320)) throw IllegalStateException("The screen did not scroll.")
    return "Scrolled $dir."
  }

  private fun key(k: String): String {
    if (k == "enter") {
      val f = appRoot()?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
      if (!imeEnter(f)) throw IllegalStateException("No field in focus took the keyboard's action key: tap the send or search button.")
      return "Pressed the keyboard's action key."
    }
    val old = Build.VERSION.SDK_INT < 28
    val action = when (k) {
      "back" -> GLOBAL_ACTION_BACK
      "home" -> GLOBAL_ACTION_HOME
      "recents" -> GLOBAL_ACTION_RECENTS
      "notifications" -> GLOBAL_ACTION_NOTIFICATIONS
      "quick_settings" -> GLOBAL_ACTION_QUICK_SETTINGS
      "screenshot" -> if (old) throw IllegalStateException("This Android takes no screenshots this way.") else GLOBAL_ACTION_TAKE_SCREENSHOT
      "lock" -> if (old) throw IllegalStateException("This Android cannot be locked this way.") else GLOBAL_ACTION_LOCK_SCREEN
      else -> throw IllegalStateException("There is no key \"$k\": back, home, recents, notifications, quick_settings, enter, screenshot or lock.")
    }
    if (!performGlobalAction(action)) throw IllegalStateException("The phone did not take the $k key.")
    return "Pressed $k."
  }

  private fun openApp(name: String): String {
    val want = name.trim().lowercase()
    if (want.isEmpty()) throw IllegalStateException("Which app?")
    val launcher = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
    val apps = packageManager.queryIntentActivities(launcher, 0)
      .map { it.activityInfo.packageName to it.loadLabel(packageManager).toString() }
      .distinctBy { it.first }
    val hit = apps.firstOrNull { it.second.lowercase() == want }
      ?: apps.firstOrNull { it.second.lowercase().startsWith(want) }
      ?: apps.firstOrNull { it.second.lowercase().contains(want) }
      ?: throw IllegalStateException(
        "There is no app called \"$name\". The apps: " + apps.map { it.second }.sorted().joinToString(", ")
      )
    val intent = packageManager.getLaunchIntentForPackage(hit.first)
      ?: throw IllegalStateException("${hit.second} cannot be opened.")
    intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    startActivity(intent)
    return "Opened ${hit.second}."
  }

  /** A tap or swipe where an element takes no action; Tachy's own windows let it through meanwhile. */
  private fun gesture(path: Path, ms: Long): Boolean =
    strokes(listOf(GestureDescription.StrokeDescription(path, 0, ms)), ms)

  /** Fingers at once, `ms` long in all. */
  private fun strokes(list: List<GestureDescription.StrokeDescription>, ms: Long): Boolean {
    through(true)
    val done = CountDownLatch(1)
    var ok = false
    val g = GestureDescription.Builder().apply { list.forEach { addStroke(it) } }.build()
    val sent = dispatchGesture(g, object : AccessibilityService.GestureResultCallback() {
      override fun onCompleted(gestureDescription: GestureDescription?) {
        ok = true
        done.countDown()
      }

      override fun onCancelled(gestureDescription: GestureDescription?) {
        done.countDown()
      }
    }, main)
    if (sent) done.await(ms + 2000, TimeUnit.MILLISECONDS)
    through(false)
    return sent && ok
  }

  /**
   * The screen as a JPEG for the model that looks at it ([DevicePlugin.screenShot]), at most
   * 1600 pixels on its longer side, Base64. Android 11 and later.
   */
  fun shot(): JSObject {
    if (Build.VERSION.SDK_INT < 30) throw IllegalStateException("Seeing the screen as a picture needs Android 11 or later.")
    val done = CountDownLatch(1)
    var bitmap: Bitmap? = null
    var why = ""
    // Not `worker`: this runs on it and waits for the answer.
    takeScreenshot(Display.DEFAULT_DISPLAY, mainExecutor, object : TakeScreenshotCallback {
      override fun onSuccess(r: ScreenshotResult) {
        val hw = Bitmap.wrapHardwareBuffer(r.hardwareBuffer, r.colorSpace)
        bitmap = hw?.copy(Bitmap.Config.ARGB_8888, false)
        hw?.recycle()
        r.hardwareBuffer.close()
        done.countDown()
      }

      override fun onFailure(code: Int) {
        why = if (code == ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT) "Too soon after the last look: try again in a second." else "The screenshot failed ($code)."
        done.countDown()
      }
    })
    done.await(5, TimeUnit.SECONDS)
    var b = bitmap ?: run {
      Log.w(TAG, "shot failed: ${why.ifEmpty { "timeout" }}")
      throw IllegalStateException(why.ifEmpty { "The screenshot took too long." })
    }
    val side = maxOf(b.width, b.height)
    if (side > 1600) {
      val k = 1600f / side
      b = Bitmap.createScaledBitmap(b, (b.width * k).roundToInt(), (b.height * k).roundToInt(), true)
    }
    val out = ByteArrayOutputStream()
    b.compress(Bitmap.CompressFormat.JPEG, 75, out)
    val o = JSObject()
    o.put("jpeg", Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP))
    o.put("width", b.width)
    o.put("height", b.height)
    o.put("what", "the phone's screen")
    Log.i(TAG, "shot: ${b.width}x${b.height}, ${out.size()} bytes")
    b.recycle()
    return o
  }

  private fun through(on: Boolean) {
    val done = CountDownLatch(1)
    main.post {
      val bit = WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
      if (shown) {
        bubbleAt.flags = if (on) bubbleAt.flags or bit else bubbleAt.flags and bit.inv()
        wm.updateViewLayout(bubble, bubbleAt)
      }
      if (open) {
        panelAt.flags = if (on) panelAt.flags or bit else panelAt.flags and bit.inv()
        wm.updateViewLayout(panel, panelAt)
      }
      done.countDown()
    }
    done.await(1, TimeUnit.SECONDS)
  }
}

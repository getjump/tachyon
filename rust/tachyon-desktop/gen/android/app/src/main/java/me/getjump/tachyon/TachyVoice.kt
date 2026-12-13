package me.getjump.tachyon

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import com.k2fsa.sherpa.onnx.GenerationConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.sqrt
import org.json.JSONObject

/**
 * Tachy's ears and voice. With voices downloaded in the app (`src/voice.rs`) both run on the
 * phone through sherpa-onnx: a speech detector cuts the microphone into phrases and the listening
 * voice turns each into text, which also lets Tachy listen all the time; the speaking voice reads
 * answers. Without them the phone's own speech recognizer and text-to-speech do it. An answer is
 * read sentence by sentence while it is still being written. The public calls are made on [main].
 */
class TachyVoice(private val ctx: Context, private val main: Handler, private val to: Ear) {
  interface Ear {
    fun listening(on: Boolean)
    fun loudness(level: Float)
    fun heard(partial: String)
    fun said(text: String)
    fun failed(why: String)
    fun speaking(on: Boolean)

    /**
     * How loud the voice is that plays now, 0 to 1, while it is heard; negative while the phone's own
     * voice reads, whose loudness is not known; 0 when it stops. The mouth follows it.
     */
    fun mouth(level: Float) {}

    /** Listening all the time stopped by itself, after a failure. */
    fun alwaysOff()
  }

  companion object {
    const val NO_MIC = "Tachy needs the microphone: allow it on the app's setup page."

    /** Waits before listening all the time tries the microphone again, by failures in a row. */
    private val RETRY_MS = longArrayOf(2_000, 5_000, 15_000, 60_000)
    const val NO_EARS = "Listening all the time needs a listening voice: download one on the Models tab."

    // API 31's codes for an on-device recognizer without the language.
    private const val LANGUAGE_NOT_SUPPORTED = 12
    private const val LANGUAGE_UNAVAILABLE = 13
    private const val RATE = 16_000
  }

  // --- the voices chosen in the app ---

  /** The listening and speaking voices' files, or null for the phone's own. */
  @Volatile private var listenCfg: JSONObject? = null
  @Volatile private var speakCfg: JSONObject? = null

  /** Takes the voices from the app (`voiceSet`); one that changed loads at its next use. */
  fun configure(engine: JSONObject) {
    val l = engine.optJSONObject("listen")
    val s = engine.optJSONObject("speak")
    if (l?.optString("id") != listenCfg?.optString("id")) {
      listenCfg = l
      // The microphone restarts with the new ears, or stops without any.
      if (mic != null) endMic(cancel = true)
      if (always) main.post { syncAlways() }
    }
    if (s?.optString("id") != speakCfg?.optString("id")) {
      hush()
      speakCfg = s
    }
  }

  val hasEars: Boolean get() = listenCfg != null

  // --- ears ---

  private var recognizer: SpeechRecognizer? = null
  var listening = false
    private set

  fun mayListen(): Boolean =
    ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

  /** Starts listening; the words come to [Ear.said] once the user stops talking or [stop] is called. */
  fun listen() {
    if (!mayListen()) return to.failed(NO_MIC)
    hush()
    if (hasEars) {
      // Listening all the time already: this phrase is heard by it, with Tachy quiet.
      if (mic != null && !oneShot) endMic(cancel = true)
      startMic(once = true)
      return
    }
    val onDevice = Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)
    start(onDevice)
  }

  /** Ends listening: what was said so far is the message. */
  fun stop() {
    if (mic != null && oneShot) return endMic(cancel = false)
    recognizer?.stopListening()
  }

  /** Ends listening and drops what was heard. */
  fun cancel() {
    if (mic != null && oneShot) endMic(cancel = true)
    recognizer?.cancel()
    done()
  }

  private fun start(onDevice: Boolean) {
    if (!onDevice && !SpeechRecognizer.isRecognitionAvailable(ctx)) {
      return to.failed("This phone has no speech recognition.")
    }
    recognizer?.destroy()
    val r = if (onDevice && Build.VERSION.SDK_INT >= 31) {
      SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx)
    } else {
      SpeechRecognizer.createSpeechRecognizer(ctx)
    }
    recognizer = r
    r.setRecognitionListener(object : RecognitionListener {
      // A recognizer replaced by another may still call back: only the current one counts.
      private fun mine() = recognizer === r

      override fun onReadyForSpeech(params: Bundle?) {
        if (!mine()) return
        setListening(true)
      }

      override fun onBeginningOfSpeech() {}

      override fun onRmsChanged(rmsdB: Float) {
        if (mine()) to.loudness(((rmsdB + 2f) / 12f).coerceIn(0f, 1f))
      }

      override fun onBufferReceived(buffer: ByteArray?) {}

      override fun onEndOfSpeech() {}

      override fun onError(error: Int) {
        if (!mine()) return
        done()
        if (onDevice && (error == LANGUAGE_NOT_SUPPORTED || error == LANGUAGE_UNAVAILABLE)) {
          return start(false)
        }
        to.failed(
          when (error) {
            SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Didn't catch that."
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> NO_MIC
            SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
              "Speech recognition needs the network for this language."
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "The speech recognizer is busy; try again."
            else -> "Speech recognition failed ($error)."
          }
        )
      }

      override fun onResults(results: Bundle?) {
        if (!mine()) return
        val text = first(results)
        done()
        if (text.isBlank()) to.failed("Didn't catch that.") else to.said(text)
      }

      override fun onPartialResults(partialResults: Bundle?) {
        if (mine()) first(partialResults).takeIf { it.isNotBlank() }?.let { to.heard(it) }
      }

      override fun onEvent(eventType: Int, params: Bundle?) {}
    })
    r.startListening(
      Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
        .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        .putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        .putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, ctx.packageName)
    )
  }

  private fun first(b: Bundle?): String =
    b?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()

  private fun done() {
    recognizer?.destroy()
    recognizer = null
    setListening(false)
    to.loudness(0f)
  }

  private fun setListening(on: Boolean) {
    if (listening == on) return
    listening = on
    to.listening(on)
  }

  // --- ears from a downloaded voice, and listening all the time ---

  private class Ears(val id: String, val vad: Vad, val rec: OfflineRecognizer) {
    fun recognize(samples: FloatArray): String {
      val s = rec.createStream()
      try {
        s.acceptWaveform(samples, RATE)
        rec.decode(s)
        return rec.getResult(s).text.trim()
      } finally {
        s.release()
      }
    }

    fun release() {
      vad.release()
      rec.release()
    }
  }

  private fun ears(c: JSONObject): Ears {
    val f = { k: String -> c.optString(k) }
    val model = when (f("engine")) {
      "transducer" -> OfflineModelConfig(
        transducer = OfflineTransducerModelConfig(encoder = f("encoder"), decoder = f("decoder"), joiner = f("joiner")),
        tokens = f("tokens"),
        modelType = "nemo_transducer",
        numThreads = 2,
      )
      "whisper" -> OfflineModelConfig(
        whisper = OfflineWhisperModelConfig(encoder = f("encoder"), decoder = f("decoder"), task = "transcribe", tailPaddings = -1),
        tokens = f("tokens"),
        numThreads = 2,
      )
      else -> throw IllegalArgumentException("Tachy cannot listen with ${f("engine")}.")
    }
    val rec = OfflineRecognizer(null, OfflineRecognizerConfig(modelConfig = model))
    val vad = Vad(
      null,
      VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
          model = f("vad"),
          threshold = 0.5f,
          // A pause this long ends a phrase: shorter cuts sentences at commas.
          minSilenceDuration = 0.7f,
          minSpeechDuration = 0.25f,
          windowSize = 512,
          maxSpeechDuration = 25f,
        ),
        sampleRate = RATE,
        numThreads = 1,
      ),
    )
    return Ears(f("id"), vad, rec)
  }

  /** Listening all the time, as the panel's microphone button sets it. */
  var always = false
    private set

  fun setAlways(on: Boolean) {
    always = on
    retries = 0
    main.removeCallbacks(retry)
    syncAlways()
  }

  // A failed microphone (a call, another app's dictation, Android's background limits) comes back:
  // listening all the time tries again later, telling the first failure of a run only.
  private var retries = 0
  private val retry = Runnable {
    if (!always || mic != null || paused) return@Runnable
    if (!mayListen() || !hasEars) {
      always = false
      to.alwaysOff()
    }
    syncAlways()
  }

  /** Someone else in the app has the microphone for a while (dictation): listening all the time waits. */
  private var paused = false

  fun pause(on: Boolean) {
    paused = on
    if (on) {
      main.removeCallbacks(retry)
      if (mic != null && !oneShot) endMic(cancel = true)
    } else {
      syncAlways()
    }
  }

  private fun syncAlways() {
    if (!always) {
      if (mic != null && !oneShot) endMic(cancel = true)
      return
    }
    if (paused || mic != null) return
    if (!mayListen()) return to.failed(NO_MIC)
    if (!hasEars) return to.failed(NO_EARS)
    startMic(once = false)
  }

  /** The microphone session: sessions run one at a time, and only they touch [loaded]. */
  private val micRun = Executors.newSingleThreadExecutor { Thread(it, "tachy-ears") }
  private var loaded: Ears? = null

  private class Session(val once: Boolean) {
    @Volatile var end = false
    @Volatile var drop = false
  }

  private var mic: Session? = null
  private val oneShot: Boolean get() = mic?.once == true

  private fun startMic(once: Boolean) {
    val c = listenCfg ?: return to.failed(NO_EARS)
    val s = Session(once)
    mic = s
    if (once) setListening(true)
    micRun.execute { record(s, c) }
  }

  private fun endMic(cancel: Boolean) {
    val s = mic ?: return
    s.drop = cancel
    s.end = true
    mic = null
    if (s.once || listening) setListening(false)
  }

  private fun post(f: () -> Unit) {
    main.post(f)
  }

  /** From [micRun]: the session ends with [why]; listening all the time stops, not to fail again. */
  private fun fail(s: Session, why: String) {
    s.drop = true
    post {
      if (mic === s) endMic(cancel = true)
      if (!s.once && always) {
        if (retries == 0) to.failed(why)
        main.removeCallbacks(retry)
        main.postDelayed(retry, RETRY_MS[minOf(retries, RETRY_MS.size - 1)])
        retries++
        return@post
      }
      to.failed(why)
    }
  }

  /** Runs on [micRun]: the microphone to phrases to text, until the session ends. */
  private fun record(s: Session, c: JSONObject) {
    val ears = try {
      loaded?.takeIf { it.id == c.optString("id") } ?: run {
        loaded?.release()
        loaded = null
        ears(c).also { loaded = it }
      }
    } catch (e: Throwable) {
      fail(s, "The listening voice did not load (${e.message}); download it again.")
      return
    }
    val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT)
    // Room for a few seconds: a phrase is recognized between reads.
    val rec = try {
      AudioRecord(
        MediaRecorder.AudioSource.VOICE_RECOGNITION,
        RATE,
        AudioFormat.CHANNEL_IN_MONO,
        AudioFormat.ENCODING_PCM_FLOAT,
        maxOf(min, RATE * 4 * 8),
      )
    } catch (e: SecurityException) {
      fail(s, NO_MIC)
      return
    }
    if (rec.state != AudioRecord.STATE_INITIALIZED) {
      rec.release()
      fail(s, "The microphone did not open.")
      return
    }
    ears.vad.reset()
    ears.vad.clear()
    rec.startRecording()
    val buf = FloatArray(512)
    var hearing = false
    var read = 0L
    var loudest = 0f
    var lastLevel = 0L
    try {
      while (!s.end) {
        val n = rec.read(buf, 0, buf.size, AudioRecord.READ_BLOCKING)
        if (n <= 0) {
          fail(s, "The microphone stopped ($n).")
          break
        }
        val chunk = if (n == buf.size) buf.copyOf() else buf.copyOf(n)
        // Tachy's own voice in the speaker is not the user talking.
        if (talking && !s.once) {
          ears.vad.clear()
          continue
        }
        read += n
        var sum = 0f
        for (x in chunk) {
          sum += x * x
          if (kotlin.math.abs(x) > loudest) loudest = kotlin.math.abs(x)
        }
        // Android hands a background app silence instead of an error.
        if (read == RATE * 3L && loudest == 0f) {
          fail(s, "The microphone gives Tachy only silence now; Android may keep it from apps in the background.")
          break
        }
        val now = System.nanoTime()
        if (now - lastLevel > 66_000_000L) {
          lastLevel = now
          val level = (sqrt(sum / chunk.size) * 8f).coerceIn(0f, 1f)
          post { if (mic === s) to.loudness(level) }
        }
        ears.vad.acceptWaveform(chunk)
        val speech = ears.vad.isSpeechDetected()
        if (speech != hearing && !s.once) {
          hearing = speech
          post { if (mic === s) setListening(speech) }
        }
        if (phrases(ears, s)) break
      }
      if (s.end && !s.drop && s.once) {
        // Let go: the phrase so far is the message.
        ears.vad.flush()
        if (!phrases(ears, s)) post { to.failed("Didn't catch that.") }
      }
    } finally {
      rec.stop()
      rec.release()
      ears.vad.clear()
      post {
        to.loudness(0f)
        if (mic === s) endMic(cancel = true)
        // After a phrase held to talk, listening all the time goes on.
        if (always && mic == null && !s.drop) syncAlways()
      }
    }
  }

  /** Recognizes the phrases the detector has cut; true when a one-time session has its message. */
  private fun phrases(ears: Ears, s: Session): Boolean {
    var got = false
    while (!ears.vad.empty()) {
      val seg = ears.vad.front().samples
      ears.vad.pop()
      if (s.drop) continue
      val text = ears.recognize(seg)
      if (text.isEmpty()) continue
      got = true
      post {
        if (s.once && mic === s) endMic(cancel = false)
        retries = 0
        to.said(text)
      }
      if (s.once) return true
    }
    return got
  }

  // --- voice ---

  private var tts: TextToSpeech? = null
  private var ready = false
  private val queue = ArrayDeque<String>()
  private var pending = 0
  private var locale: Locale? = null

  /** Speaking, for the microphone to ignore. */
  @Volatile private var talking = false

  /** Bumped by [hush]: a downloaded voice's lines of an older round are dropped. */
  private val round = AtomicInteger()
  private val speakRun = Executors.newSingleThreadExecutor { Thread(it, "tachy-voice") }
  private var mouth: Mouth? = null

  /** The exchange being read aloud, and how much of its answer has been. */
  private var exchange: String? = null
  private var spoken = 0

  var muted = false
    set(v) {
      field = v
      if (v) hush()
    }

  /**
   * Reads the new part of [answer] to the question [user]: whole sentences while it is being
   * written, the rest once [finished]. A new question stops the old answer.
   */
  fun along(user: String, answer: String, finished: Boolean) {
    if (user != exchange) {
      if (exchange != null) hush()
      exchange = user
      spoken = 0
    }
    if (answer.length < spoken) spoken = 0
    // Muted, it keeps its place: unmuted, it goes on from what is new.
    if (muted) {
      spoken = answer.length
      return
    }
    val end = if (finished) answer.length else sentences(answer, spoken)
    if (end <= spoken) return
    val part = speakable(answer.substring(spoken, end))
    spoken = end
    if (part.isNotEmpty()) say(part)
  }

  /** Takes [answer] as already read: for the answer shown again when the bubble comes back. */
  fun heardAlready(user: String, answer: String) {
    exchange = user
    spoken = answer.length
  }

  /** Stops reading. */
  fun hush() {
    queue.clear()
    tts?.stop()
    round.incrementAndGet()
    if (pending > 0) {
      pending = 0
      setTalking(false)
    }
  }

  // Held while Tachy speaks: without it Android may silence and stop a voice from the background.
  private val focus: AudioFocusRequest? = if (Build.VERSION.SDK_INT >= 26) {
    AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
      .setAudioAttributes(
        AudioAttributes.Builder()
          .setUsage(AudioAttributes.USAGE_ASSISTANT)
          .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
          .build()
      )
      .build()
  } else null

  private fun setTalking(on: Boolean) {
    talking = on
    val am = ctx.getSystemService(AudioManager::class.java)
    if (focus != null && am != null && Build.VERSION.SDK_INT >= 26) {
      if (on) am.requestAudioFocus(focus) else am.abandonAudioFocusRequest(focus)
    }
    to.speaking(on)
  }

  /**
   * Where the last whole sentence after [from] ends, or [from] when none has yet. A stop counts
   * once a space follows it: "3." or "e.g." at the very end may still go on.
   */
  private fun sentences(s: String, from: Int): Int {
    var end = from
    for (i in from until s.length) {
      val ch = s[i]
      val next = s.getOrNull(i + 1)
      if (ch == '\n' || (ch in ".!?…" && next != null && next.isWhitespace())) end = i + 1
    }
    return end
  }

  /** What is said of written text: no code, links or markup. */
  private fun speakable(s: String): String = s
    .replace(Regex("```[\\s\\S]*?(```|$)"), " ")
    .replace(Regex("\\[([^\\]]*)]\\([^)]*\\)"), "$1")
    .replace(Regex("https?://\\S+"), " ")
    .replace(Regex("[*_`#>|~]"), "")
    .replace(Regex("\\s+"), " ")
    .trim()

  private fun say(text: String) {
    val c = speakCfg
    if (c != null) return sayWithVoice(c, text)
    val t = tts
    if (t == null) {
      queue.addLast(text)
      tts = TextToSpeech(ctx.applicationContext) { code ->
        main.post {
          ready = code == TextToSpeech.SUCCESS
          val engine = tts
          if (ready && engine != null) {
            engine.setOnUtteranceProgressListener(progress)
            while (queue.isNotEmpty()) speak(engine, queue.removeFirst())
          } else {
            queue.clear()
            to.failed("The phone has no speech engine to read answers.")
          }
        }
      }
      return
    }
    if (ready) speak(t, text) else queue.addLast(text)
  }

  private fun speak(t: TextToSpeech, text: String) {
    // Cyrillic is read in Russian; the rest in the phone's language.
    val want = if (text.any { it in 'Ѐ'..'ӿ' }) Locale.forLanguageTag("ru") else Locale.getDefault()
    if (want != locale) {
      val r = t.setLanguage(want)
      locale = if (r == TextToSpeech.LANG_MISSING_DATA || r == TextToSpeech.LANG_NOT_SUPPORTED) {
        t.setLanguage(Locale.getDefault())
        Locale.getDefault()
      } else {
        want
      }
    }
    if (t.speak(text, TextToSpeech.QUEUE_ADD, null, "tachy-${System.nanoTime()}") == TextToSpeech.SUCCESS) {
      if (pending++ == 0) setTalking(true)
    }
  }

  private val progress = object : UtteranceProgressListener() {
    override fun onStart(utteranceId: String?) {
      // The phone's voice starts this sentence now, not when it was queued.
      main.post { to.mouth(-1f) }
    }

    override fun onDone(utteranceId: String?) {
      main.post { finished() }
    }

    @Deprecated("The engine's older form of onError")
    override fun onError(utteranceId: String?) {
      main.post { finished() }
    }

    override fun onError(utteranceId: String?, errorCode: Int) {
      main.post { finished() }
    }
  }

  private fun finished() {
    to.mouth(0f)
    if (pending == 0) return
    if (--pending == 0) setTalking(false)
  }

  // --- a downloaded speaking voice ---

  private class Mouth(val id: String, val tts: OfflineTts, val sid: Int)

  private fun mouth(c: JSONObject): Mouth {
    val f = { k: String -> c.optString(k) }
    val model = when (f("engine")) {
      "piper" -> OfflineTtsModelConfig(
        vits = OfflineTtsVitsModelConfig(model = f("model"), tokens = f("tokens"), dataDir = f("dataDir")),
        numThreads = 2,
      )
      "kokoro" -> OfflineTtsModelConfig(
        kokoro = OfflineTtsKokoroModelConfig(
          model = f("model"),
          voices = f("voices"),
          tokens = f("tokens"),
          dataDir = f("dataDir"),
          lexicon = f("lexicon"),
          lang = "en-us",
        ),
        numThreads = 2,
      )
      else -> throw IllegalArgumentException("Tachy cannot speak with ${f("engine")}.")
    }
    return Mouth(f("id"), OfflineTts(null, OfflineTtsConfig(model = model)), c.optInt("speaker", 0))
  }

  /** The phone stopped the track that played a sentence. */
  private class Stopped : Exception("Android stopped Tachy's voice; it reads again with the next answer.")

  private fun sayWithVoice(c: JSONObject, text: String) {
    val r = round.get()
    if (pending++ == 0) setTalking(true)
    speakRun.execute {
      var why: String? = null
      var stopped = false
      if (round.get() == r) {
        why = try {
          val m = mouth?.takeIf { it.id == c.optString("id") } ?: run {
            mouth?.tts?.release()
            mouth = null
            mouth(c).also { mouth = it }
          }
          val a = m.tts.generateWithConfig(text, GenerationConfig(sid = m.sid, speed = 1f))
          play(a.samples, a.sampleRate, r)
          null
        } catch (e: Stopped) {
          stopped = true
          e.message
        } catch (e: Throwable) {
          "The speaking voice failed (${e.message})."
        }
      }
      main.post {
        if (why != null) to.failed(why)
        // The rest of the answer would stop the same way, each after waiting for it.
        if (stopped) hush() else if (round.get() == r) finished()
      }
    }
  }

  /**
   * Plays [pcm] until it ends or a newer round starts; runs on [speakRun]. A track the phone stops
   * is replaced once, from where it stood.
   */
  private fun play(pcm: FloatArray, rate: Int, r: Int) {
    var from = 0
    repeat(2) { from = playTrack(pcm, from, rate, r) ?: return }
    throw Stopped()
  }

  /** Plays [pcm] from [from] on a new track: null once done, or where it stood when it stopped. */
  private fun playTrack(pcm: FloatArray, from: Int, rate: Int, r: Int): Int? {
    val usage = if (Build.VERSION.SDK_INT >= 26) AudioAttributes.USAGE_ASSISTANT else AudioAttributes.USAGE_MEDIA
    val min = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_FLOAT)
    val track = AudioTrack.Builder()
      .setAudioAttributes(
        AudioAttributes.Builder().setUsage(usage).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()
      )
      .setAudioFormat(
        AudioFormat.Builder()
          .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
          .setSampleRate(rate)
          .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
          .build()
      )
      .setTransferMode(AudioTrack.MODE_STREAM)
      .setBufferSizeInBytes(maxOf(min, rate * 4 / 2))
      .build()
    val left = pcm.size - from
    // The loudness where the track plays now: what is written runs up to half a second ahead.
    val near = rate / 20
    var shown = 0L
    fun showMouth() {
      val now = System.nanoTime()
      if (now - shown < 40_000_000L) return
      shown = now
      val head = from + track.playbackHeadPosition.coerceIn(0, left)
      val start = maxOf(from, head - near)
      var sum = 0f
      for (i in start until head) sum += pcm[i] * pcm[i]
      val level = if (head > start) (sqrt(sum / (head - start)) * 5f).coerceIn(0f, 1f) else 0f
      post { to.mouth(level) }
    }
    // The phone can stop a track (its audio policy, another app): a play head that stands still is
    // started once more, then left, instead of being waited on for good.
    var head = -1
    var still = System.nanoTime()
    var restarted = false
    fun stalled(): Boolean {
      val h = track.playbackHeadPosition
      val now = System.nanoTime()
      if (h != head) {
        head = h
        still = now
        return false
      }
      if (now - still > 1_000_000_000L && !restarted) {
        restarted = true
        track.play()
      }
      return now - still > 2_000_000_000L
    }
    val reached = { from + track.playbackHeadPosition.coerceIn(0, left) }
    try {
      track.play()
      var at = 0
      while (at < left && round.get() == r) {
        val n = track.write(pcm, from + at, minOf(1024, left - at), AudioTrack.WRITE_NON_BLOCKING)
        if (n < 0) break
        if (n == 0) {
          if (stalled()) return reached()
          Thread.sleep(10)
        } else {
          at += n
        }
        showMouth()
      }
      // A track starts once its buffer is full: silence after a short phrase fills it.
      val quiet = FloatArray(track.bufferSizeInFrames)
      var q = 0
      while (q < quiet.size) {
        val n = track.write(quiet, q, quiet.size - q, AudioTrack.WRITE_NON_BLOCKING)
        if (n <= 0) break
        q += n
      }
      // The last samples are still in the track's buffer.
      while (round.get() == r && track.playbackHeadPosition < at) {
        if (stalled()) return reached()
        showMouth()
        Thread.sleep(20)
      }
      return null
    } finally {
      post { to.mouth(0f) }
      track.pause()
      track.flush()
      track.release()
    }
  }

  private val closed = AtomicBoolean(false)

  /** Ends the voice for good. Called again (unbind, then destroy) it does nothing: the executors are gone. */
  fun close() {
    if (!closed.compareAndSet(false, true)) return
    cancel()
    endMic(cancel = true)
    hush()
    tts?.shutdown()
    tts = null
    ready = false
    speakRun.execute {
      mouth?.tts?.release()
      mouth = null
    }
    micRun.execute {
      loaded?.release()
      loaded = null
    }
    speakRun.shutdown()
    micRun.shutdown()
  }
}

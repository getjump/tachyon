package me.getjump.tachyon

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.Handler
import android.util.Base64
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A voice conversation in Tachy's bubble with OpenAI's realtime model, on the user's own OpenAI key
 * (saved in the app under Cloud models, kept by [Secrets]). Speech goes up as 24 kHz PCM over a
 * WebSocket and the answer comes back the same way. The phone's call mode keeps Tachy's own voice
 * out of the microphone; speaking over Tachy stops it, and what it had not said yet is cut from
 * the conversation, so the model knows where it was interrupted.
 */
class TachyTalk(private val ctx: Context, private val main: Handler, private val to: Listener) {
  interface Listener {
    fun talkState(text: String)
    fun talkHeard(text: String)
    fun talkReply(text: String)
    fun talkSpeaking(on: Boolean)
    fun talkMouth(level: Float)
    fun talkFailed(why: String)
    fun talkEnded()

    /** The voice hands a request to Tachy's agent (`ask_agent`); answer it with [answerCall]. */
    fun talkCall(id: String, name: String, args: JSONObject)
  }

  companion object {
    private const val RATE = 24_000

    /** The microphone goes up in 100 ms pieces; the answer plays in 20 ms ones, so a stop is quick. */
    private const val UP = RATE / 10
    private const val DOWN = RATE / 50
    const val NO_KEY = "Add your OpenAI key in the app: Models, Cloud models."

    /** The one function the voice has: Tachy's agent does the work and answers in text. */
    private val ASK_AGENT = JSONObject()
      .put("type", "function")
      .put("name", "ask_agent")
      .put(
        "description",
        "Hands a request to Tachy's agent, which can use this phone (its screen and apps, the web, its location, " +
          "JavaScript) and answers in text. Use it for anything beyond conversation: doing something on the phone, " +
          "looking something up, or facts you are not sure of.",
      )
      .put(
        "parameters",
        JSONObject()
          .put("type", "object")
          .put("properties", JSONObject().put("request", JSONObject().put("type", "string").put("description", "What the user wants, in full, in the user's own language.")))
          .put("required", JSONArray().put("request")),
      )

    fun available(ctx: Context) = Secrets.get(ctx, "cloud.openai") != null
  }

  private class Chunk(val item: String, val pcm: ByteArray)

  private val http = OkHttpClient.Builder().pingInterval(20, TimeUnit.SECONDS).build()
  private val am = ctx.getSystemService(Context.AUDIO_SERVICE) as AudioManager
  private val lock = Object()
  private val queue = LinkedBlockingQueue<Chunk>()

  @Volatile var running = false
    private set
  @Volatile private var ws: WebSocket? = null
  private var record: AudioRecord? = null
  private var track: AudioTrack? = null
  private var oldMode = AudioManager.MODE_NORMAL

  // The answer that plays: its item, where in the track it began, and what was written in all.
  @Volatile private var playing: String? = null
  @Volatile private var playingFrom = 0L
  @Volatile private var written = 0L
  @Volatile private var dropped: String? = null
  @Volatile private var speaking = false
  @Volatile private var working = 0
  private val heard = HashMap<String, String>()
  private val said = HashMap<String, String>()

  /** Starts the conversation; `instructions` steer the voice, what was said before included. */
  fun start(instructions: String) {
    if (running) return
    if (ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
      return to.talkFailed(TachyVoice.NO_MIC)
    }
    val key = Secrets.get(ctx, "cloud.openai") ?: return to.talkFailed(NO_KEY)
    // The model and voice chosen in the app (`src/cloud.rs` keeps them in its config dir, the data dir here).
    val chosen = runCatching { JSONObject(File(ctx.dataDir, "cloud.json").readText()).optJSONObject("realtime") }.getOrNull()
    val model = chosen?.optString("model").orEmpty().ifEmpty { "gpt-realtime-2.1-mini" }
    val voice = chosen?.optString("voice").orEmpty().ifEmpty { "marin" }
    running = true
    working = 0
    heard.clear()
    said.clear()
    to.talkState("Connecting")
    val req = Request.Builder()
      .url("wss://api.openai.com/v1/realtime?model=$model")
      .header("Authorization", "Bearer $key")
      .build()
    ws = http.newWebSocket(req, object : WebSocketListener() {
      override fun onOpen(webSocket: WebSocket, response: Response) {
        webSocket.send(session(voice, instructions).toString())
        Thread({ audio(webSocket) }, "tachy-talk").start()
      }

      override fun onMessage(webSocket: WebSocket, text: String) {
        runCatching { event(JSONObject(text)) }
      }

      override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
        val why = when (response?.code) {
          401, 403 -> "OpenAI did not accept the key."
          null -> "OpenAI does not answer: ${t.message ?: "no connection"}."
          else -> "OpenAI answered ${response.code}."
        }
        if (running) main.post { to.talkFailed(why) }
        stop()
      }

      override fun onClosed(webSocket: WebSocket, code: Int, reason: String) = stop()
    })
  }

  /** Ends the conversation and gives the microphone and the speaker back. */
  fun stop() {
    if (!running) return
    running = false
    ws?.close(1000, null)
    ws = null
    queue.clear()
    main.post {
      speaking = false
      to.talkMouth(0f)
      to.talkSpeaking(false)
      to.talkEnded()
    }
  }

  /** Stops Tachy mid-sentence, as speaking over it does. */
  fun hush() = cut()

  /** The agent's answer to call `id`: the voice goes on from it. */
  fun answerCall(id: String, output: String) {
    if (working > 0) working--
    if (!running) return
    send(JSONObject().put("type", "conversation.item.create").put("item", JSONObject().put("type", "function_call_output").put("call_id", id).put("output", output)))
    send(JSONObject().put("type", "response.create"))
    main.post { to.talkState("Thinking") }
  }

  private fun session(voice: String, instructions: String) = JSONObject().apply {
    put("type", "session.update")
    put("session", JSONObject().apply {
      put("type", "realtime")
      put("output_modalities", JSONArray().put("audio"))
      if (instructions.isNotBlank()) put("instructions", instructions)
      put("tools", JSONArray().put(ASK_AGENT))
      put("tool_choice", "auto")
      val pcm = JSONObject().put("type", "audio/pcm").put("rate", RATE)
      put("audio", JSONObject().apply {
        put("input", JSONObject().apply {
          put("format", pcm)
          put("transcription", JSONObject().put("model", "gpt-transcribe"))
          put("turn_detection", JSONObject().put("type", "semantic_vad"))
        })
        put("output", JSONObject().put("format", pcm).put("voice", voice))
      })
    })
  }

  private fun send(o: JSONObject) {
    ws?.send(o.toString())
  }

  private fun event(e: JSONObject) {
    when (e.optString("type")) {
      "session.updated" -> main.post { to.talkState("Listening") }
      "input_audio_buffer.speech_started" -> {
        cut()
        main.post { to.talkState("Hearing you") }
      }
      "input_audio_buffer.speech_stopped" -> main.post { to.talkState("Thinking") }
      "conversation.item.input_audio_transcription.delta" -> {
        val id = e.optString("item_id")
        val t = (heard[id] ?: "") + e.optString("delta")
        heard[id] = t
        main.post { to.talkHeard(t) }
      }
      "conversation.item.input_audio_transcription.completed" -> {
        val t = e.optString("transcript")
        heard[e.optString("item_id")] = t
        main.post { to.talkHeard(t) }
      }
      "response.output_audio.delta" -> {
        val item = e.optString("item_id")
        if (item != dropped) queue.put(Chunk(item, Base64.decode(e.optString("delta"), Base64.DEFAULT)))
      }
      "response.output_audio_transcript.delta" -> {
        val id = e.optString("item_id")
        if (id == dropped) return
        val t = (said[id] ?: "") + e.optString("delta")
        said[id] = t
        main.post { to.talkReply(t) }
      }
      "response.output_audio_transcript.done" -> {
        val id = e.optString("item_id")
        if (id == dropped) return
        val t = e.optString("transcript", said[id] ?: "")
        main.post { to.talkReply(t) }
      }
      "response.done" -> {
        val out = e.optJSONObject("response")?.optJSONArray("output") ?: return
        for (i in 0 until out.length()) {
          val item = out.optJSONObject(i) ?: continue
          if (item.optString("type") != "function_call") continue
          working++
          val args = runCatching { JSONObject(item.optString("arguments", "{}")) }.getOrDefault(JSONObject())
          val id = item.optString("call_id")
          val name = item.optString("name")
          main.post {
            to.talkState("Working")
            to.talkCall(id, name, args)
          }
        }
      }
      "error" -> {
        val why = e.optJSONObject("error")?.optString("message").orEmpty().ifEmpty { "OpenAI reported an error." }
        main.post { to.talkFailed(why) }
      }
    }
  }

  /** The answer stops where the user cut in: the rest is dropped here and from the conversation. */
  private fun cut() {
    val t = track ?: return
    val item = playing ?: return
    synchronized(lock) {
      if (!speaking) return
      val head = t.playbackHeadPosition.toLong() and 0xffffffffL
      val ms = ((head - playingFrom).coerceAtLeast(0) * 1000 / RATE)
      dropped = item
      queue.clear()
      t.pause()
      t.flush()
      t.play()
      written = t.playbackHeadPosition.toLong() and 0xffffffffL
      playing = null
      send(JSONObject().put("type", "conversation.item.truncate").put("item_id", item).put("content_index", 0).put("audio_end_ms", ms))
    }
    quiet()
  }

  private fun quiet() {
    if (!speaking) return
    speaking = false
    main.post {
      to.talkMouth(0f)
      to.talkSpeaking(false)
      to.talkState(if (working > 0) "Working" else "Listening")
    }
  }

  /** The call: the phone's call mode, the microphone going up, the answer playing. */
  private fun audio(socket: WebSocket) {
    oldMode = am.mode
    am.mode = AudioManager.MODE_IN_COMMUNICATION
    // Out of the loudspeaker, unless a headset is there: the call mode would pick the earpiece.
    val headset = Build.VERSION.SDK_INT >= 31 && am.availableCommunicationDevices.any {
      it.type in setOf(AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_WIRED_HEADPHONES, AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_BLE_HEADSET)
    }
    if (Build.VERSION.SDK_INT >= 31) {
      if (!headset) am.availableCommunicationDevices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }?.let { am.setCommunicationDevice(it) }
    } else {
      @Suppress("DEPRECATION")
      am.isSpeakerphoneOn = true
    }
    val inMin = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    val outMin = AudioTrack.getMinBufferSize(RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT)
    val rec = try {
      @Suppress("MissingPermission")
      AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(inMin, UP * 4))
    } catch (e: Exception) {
      null
    }
    if (rec == null || rec.state != AudioRecord.STATE_INITIALIZED || inMin <= 0 || outMin <= 0) {
      rec?.release()
      main.post { to.talkFailed("The microphone did not open for the call.") }
      restore()
      stop()
      return
    }
    if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(rec.audioSessionId)?.enabled = true
    if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(rec.audioSessionId)?.enabled = true
    val t = AudioTrack.Builder()
      .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
      .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
      .setBufferSizeInBytes(maxOf(outMin, DOWN * 2 * 6))
      .setTransferMode(AudioTrack.MODE_STREAM)
      .build()
    record = rec
    track = t
    written = 0
    t.play()
    rec.startRecording()
    val player = Thread({ play(t) }, "tachy-talk-out")
    player.start()
    val buf = ByteArray(UP * 2)
    while (running && ws === socket) {
      var n = 0
      while (n < buf.size && running) {
        val r = rec.read(buf, n, buf.size - n)
        if (r <= 0) break
        n += r
      }
      if (n <= 0) break
      send(JSONObject().put("type", "input_audio_buffer.append").put("audio", Base64.encodeToString(buf, 0, n, Base64.NO_WRAP)))
    }
    rec.stop()
    rec.release()
    record = null
    player.join(1_000)
    synchronized(lock) {
      t.pause()
      t.flush()
      t.release()
      track = null
    }
    restore()
  }

  private fun restore() {
    if (Build.VERSION.SDK_INT >= 31) {
      am.clearCommunicationDevice()
    } else {
      @Suppress("DEPRECATION")
      am.isSpeakerphoneOn = false
    }
    am.mode = oldMode
  }

  private fun play(t: AudioTrack) {
    var levelAt = 0L
    while (running) {
      val c = queue.poll(100, TimeUnit.MILLISECONDS)
      if (c == null) {
        val head = t.playbackHeadPosition.toLong() and 0xffffffffL
        if (speaking && head >= written) quiet()
        continue
      }
      var off = 0
      while (off < c.pcm.size && running) {
        val n = min(DOWN * 2, c.pcm.size - off)
        synchronized(lock) {
          if (c.item == dropped || track == null) return@synchronized
          if (c.item != playing) {
            playing = c.item
            playingFrom = written
          }
          t.write(c.pcm, off, n, AudioTrack.WRITE_BLOCKING)
          written += n / 2
          if (!speaking) {
            speaking = true
            main.post {
              to.talkSpeaking(true)
              to.talkState("Speaking")
            }
          }
        }
        val now = System.currentTimeMillis()
        if (now - levelAt > 50) {
          levelAt = now
          val level = rms(c.pcm, off, n)
          main.post { if (speaking) to.talkMouth(level) }
        }
        off += n
      }
    }
  }

  private fun rms(pcm: ByteArray, off: Int, n: Int): Float {
    var sum = 0.0
    var i = off
    while (i + 1 < off + n) {
      val s = ((pcm[i + 1].toInt() shl 8) or (pcm[i].toInt() and 0xff)).toShort() / 32768.0
      sum += s * s
      i += 2
    }
    return min(1f, (sqrt(sum / maxOf(1, n / 2)) * 4).toFloat())
  }
}

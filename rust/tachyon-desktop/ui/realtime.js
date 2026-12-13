/* A voice conversation with OpenAI's realtime models (`cloud_talk_key` in
   src/cloud.rs). The app makes a one-minute key with the user's own key; the
   page connects with it over WebRTC, so the browser engine records, plays,
   cancels the echo and smooths the network. Events arrive on the
   `oai-events` data channel; the model hears an interruption by itself and
   drops what it had not said yet. */
(() => {
  // `on(event)`: {kind: "state", phase} (starting, listening, hearing,
  // thinking, working: the phases of ui/voice.js) | {kind: "turn"} (the user starts
  // speaking) | {kind: "you", id, text, done} |
  // {kind: "reply", id, text, done} | {kind: "speaking", on} |
  // {kind: "error", message} | {kind: "closed"} |
  // {kind: "level", you, them} (each side's loudness, 0 to 1, every frame).
  // `tools` (the Realtime API's function definitions) and `call(name, args)`,
  // which answers a call with text, let the voice hand work to the app.
  async function start({ invoke, instructions, on, tools, call }) {
    let closed = false;
    const tracks = [];
    // Made here, in the tap that started the call: a context made later may
    // stay suspended and hear nothing.
    let ctx = null;
    try { ctx = new (window.AudioContext || window.webkitAudioContext)(); ctx.resume?.(); } catch {}
    const meters = [];
    let raf = 0;
    function tick() {
      raf = requestAnimationFrame(tick);
      const level = { you: 0, them: 0 };
      for (const m of meters) {
        m.a.getFloatTimeDomainData(m.buf);
        let sum = 0;
        for (const x of m.buf) sum += x * x;
        level[m.side] = Math.min(1, Math.sqrt(sum / m.buf.length) * 5);
      }
      on({ kind: "level", ...level });
    }
    function meter(stream, side) {
      if (!ctx) return;
      try {
        const a = ctx.createAnalyser();
        a.fftSize = 512;
        ctx.createMediaStreamSource(stream).connect(a);
        meters.push({ side, a, buf: new Float32Array(a.fftSize) });
        if (!raf) tick();
      } catch {}
    }
    const audio = document.createElement("audio");
    audio.autoplay = true;
    const pc = new RTCPeerConnection();
    const dc = pc.createDataChannel("oai-events");
    const heard = new Map();
    const said = new Map();
    let working = 0;
    const send = (o) => { if (dc.readyState === "open") dc.send(JSON.stringify(o)); };
    // A function the model called: the app answers, and the model goes on from it.
    async function answer(item) {
      working++;
      on({ kind: "state", phase: "working" });
      let output;
      try {
        let args = {};
        try { args = JSON.parse(item.arguments || "{}"); } catch {}
        output = call ? String(await call(item.name, args)) : "There is no such function.";
      } catch (err) {
        output = `It failed: ${err?.message ?? err}`;
      }
      working--;
      if (closed) return;
      send({ type: "conversation.item.create", item: { type: "function_call_output", call_id: item.call_id, output } });
      send({ type: "response.create" });
      on({ kind: "state", phase: "thinking" });
    }

    function stop() {
      if (closed) return;
      closed = true;
      try { dc.close(); } catch {}
      try { pc.close(); } catch {}
      tracks.forEach((t) => t.stop());
      audio.srcObject = null;
      cancelAnimationFrame(raf);
      try { ctx?.close(); } catch {}
      on({ kind: "closed" });
    }

    pc.ontrack = (e) => { audio.srcObject = e.streams[0]; meter(e.streams[0], "them"); };
    pc.onconnectionstatechange = () => {
      if (["failed", "closed"].includes(pc.connectionState)) {
        if (pc.connectionState === "failed" && !closed) on({ kind: "error", message: "The connection to OpenAI dropped." });
        stop();
      }
    };

    dc.onopen = () => {
      if (tools?.length) send({ type: "session.update", session: { type: "realtime", tools, tool_choice: "auto" } });
      on({ kind: "state", phase: "listening" });
    };
    dc.onmessage = (m) => {
      let e;
      try { e = JSON.parse(m.data); } catch { return; }
      switch (e.type) {
        case "input_audio_buffer.speech_started": on({ kind: "turn" }); on({ kind: "state", phase: "hearing" }); break;
        case "input_audio_buffer.speech_stopped": on({ kind: "state", phase: "thinking" }); break;
        case "conversation.item.input_audio_transcription.delta": {
          const t = (heard.get(e.item_id) || "") + (e.delta || "");
          heard.set(e.item_id, t);
          on({ kind: "you", id: e.item_id, text: t, done: false });
          break;
        }
        case "conversation.item.input_audio_transcription.completed":
          heard.set(e.item_id, e.transcript || "");
          on({ kind: "you", id: e.item_id, text: e.transcript || "", done: true });
          break;
        case "response.output_audio_transcript.delta": {
          const t = (said.get(e.item_id) || "") + (e.delta || "");
          said.set(e.item_id, t);
          on({ kind: "reply", id: e.item_id, text: t, done: false });
          break;
        }
        case "response.output_audio_transcript.done":
          on({ kind: "reply", id: e.item_id, text: e.transcript ?? said.get(e.item_id) ?? "", done: true });
          break;
        case "output_audio_buffer.started": on({ kind: "speaking", on: true }); break;
        case "output_audio_buffer.stopped":
        case "output_audio_buffer.cleared":
          on({ kind: "speaking", on: false });
          on({ kind: "state", phase: working ? "working" : "listening" });
          break;
        case "response.done":
          for (const item of e.response?.output || []) if (item.type === "function_call") answer(item);
          break;
        case "error": on({ kind: "error", message: e.error?.message || "OpenAI reported an error." }); break;
      }
    };

    try {
      on({ kind: "state", phase: "starting" });
      if (!navigator.mediaDevices?.getUserMedia || !window.RTCPeerConnection) throw new Error("This window cannot use the microphone for a call.");
      const key = await invoke("cloud_talk_key", { instructions: instructions || null });
      const mic = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (closed) { mic.getTracks().forEach((t) => t.stop()); return null; }
      mic.getTracks().forEach((t) => { tracks.push(t); pc.addTrack(t, mic); });
      meter(mic, "you");
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      const r = await fetch("https://api.openai.com/v1/realtime/calls", {
        method: "POST",
        body: offer.sdp,
        headers: { Authorization: `Bearer ${key.value}`, "Content-Type": "application/sdp" },
      });
      const body = await r.text();
      if (!r.ok) {
        let why = body;
        try { why = JSON.parse(body).error?.message || body; } catch {}
        throw new Error(`OpenAI answered ${r.status}. ${why}`.trim());
      }
      if (closed) return null;
      await pc.setRemoteDescription({ type: "answer", sdp: body });
    } catch (err) {
      const message = err?.name === "NotAllowedError" ? "The app may not use the microphone: allow Tachyon in the system's privacy settings (on a Mac, Privacy & Security, Microphone), then start again." : String(err?.message ?? err);
      on({ kind: "error", message });
      stop();
      return null;
    }

    return {
      stop,
      // Stops the model mid-sentence, as speaking over it does.
      hush() { if (dc.readyState === "open") dc.send(JSON.stringify({ type: "output_audio_buffer.clear" })); },
      mute(off) { tracks.forEach((t) => { t.enabled = !off; }); },
    };
  }

  // The chat so far, for the voice to go on from it.
  // The function a voice gets to hand a request to the phone's agent.
  const ASK_AGENT = {
    type: "function",
    name: "ask_agent",
    description: "Hands a request to the phone's agent, which can use this phone (its screen and apps, files, the web, its location, JavaScript) and answers in text. Use it for anything beyond conversation: doing something, looking something up, or facts you are not sure of.",
    parameters: {
      type: "object",
      properties: { request: { type: "string", description: "What the user wants, in full, in the user's own language." } },
      required: ["request"],
    },
  };
  const AGENT_VOICE = "You are the voice of the user's agent: you hear the user and speak for the agent. For anything beyond conversation, call ask_agent with the user's request in full and, before it answers, say in a few words that you are on it. When it answers, tell the user the result briefly and naturally, in the language the user speaks; do not read long lists, links or code aloud.";

  function context(messages, max = 6000, lead) {
    const lines = messages
      .filter((m) => (m.role === "user" || m.role === "assistant") && m.content)
      .map((m) => `${m.role === "user" ? "User" : "You"}: ${String(m.content).replace(/<think>[\s\S]*?<\/think>/g, "").trim()}`);
    let out = "";
    for (let i = lines.length - 1; i >= 0 && out.length + lines[i].length < max; i--) out = `${lines[i]}\n${out}`;
    const base = lead || "You are talking with the user by voice. Answer briefly and naturally, in the language the user speaks.";
    return out ? `${base}\n\nThe conversation so far, in text:\n${out}` : base;
  }

  window.Realtime = { start, context, ASK_AGENT, AGENT_VOICE };
})();

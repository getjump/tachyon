/* A voice conversation with OpenAI's realtime models (`cloud_talk_key` in
   src/cloud.rs). The app makes a one-minute key with the user's own key; the
   page connects with it over WebRTC, so the browser engine records, plays,
   cancels the echo and smooths the network. Events arrive on the
   `oai-events` data channel; the model hears an interruption by itself and
   drops what it had not said yet. */
(() => {
  // `on(event)`: {kind: "state", text} | {kind: "turn"} (the user starts
  // speaking) | {kind: "you", id, text, done} |
  // {kind: "reply", id, text, done} | {kind: "speaking", on} |
  // {kind: "error", message} | {kind: "closed"}.
  async function start({ invoke, instructions, on }) {
    let closed = false;
    const tracks = [];
    const audio = document.createElement("audio");
    audio.autoplay = true;
    const pc = new RTCPeerConnection();
    const dc = pc.createDataChannel("oai-events");
    const heard = new Map();
    const said = new Map();

    function stop() {
      if (closed) return;
      closed = true;
      try { dc.close(); } catch {}
      try { pc.close(); } catch {}
      tracks.forEach((t) => t.stop());
      audio.srcObject = null;
      on({ kind: "closed" });
    }

    pc.ontrack = (e) => { audio.srcObject = e.streams[0]; };
    pc.onconnectionstatechange = () => {
      if (["failed", "closed"].includes(pc.connectionState)) {
        if (pc.connectionState === "failed" && !closed) on({ kind: "error", message: "The connection to OpenAI dropped." });
        stop();
      }
    };

    dc.onopen = () => on({ kind: "state", text: "Listening" });
    dc.onmessage = (m) => {
      let e;
      try { e = JSON.parse(m.data); } catch { return; }
      switch (e.type) {
        case "input_audio_buffer.speech_started": on({ kind: "turn" }); on({ kind: "state", text: "Hearing you" }); break;
        case "input_audio_buffer.speech_stopped": on({ kind: "state", text: "Thinking" }); break;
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
          on({ kind: "state", text: "Listening" });
          break;
        case "error": on({ kind: "error", message: e.error?.message || "OpenAI reported an error." }); break;
      }
    };

    try {
      on({ kind: "state", text: "Connecting" });
      if (!navigator.mediaDevices?.getUserMedia || !window.RTCPeerConnection) throw new Error("This window cannot use the microphone for a call.");
      const key = await invoke("cloud_talk_key", { instructions: instructions || null });
      const mic = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (closed) { mic.getTracks().forEach((t) => t.stop()); return null; }
      mic.getTracks().forEach((t) => { tracks.push(t); pc.addTrack(t, mic); });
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
      const message = err?.name === "NotAllowedError" ? "The app may not use the microphone." : String(err?.message ?? err);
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
  function context(messages, max = 6000) {
    const lines = messages
      .filter((m) => (m.role === "user" || m.role === "assistant") && m.content)
      .map((m) => `${m.role === "user" ? "User" : "You"}: ${String(m.content).replace(/<think>[\s\S]*?<\/think>/g, "").trim()}`);
    let out = "";
    for (let i = lines.length - 1; i >= 0 && out.length + lines[i].length < max; i--) out = `${lines[i]}\n${out}`;
    const base = "You are talking with the user by voice. Answer briefly and naturally, in the language the user speaks.";
    return out ? `${base}\n\nThe conversation so far, in text:\n${out}` : base;
  }

  window.Realtime = { start, context };
})();

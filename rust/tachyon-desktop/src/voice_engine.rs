//! Tachy's ears and voice on the computer. The microphone and the speakers go
//! through cpal; the voices chosen in `voice.rs` run with sherpa-onnx: Silero
//! cuts the microphone's stream into phrases, the recognizer turns each one
//! into text, and the speaking voice reads sentences aloud. Without a
//! speaking voice macOS's `say` reads; without a listening one Tachy has no
//! ears on the computer and says so.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde_json::Value;
use sherpa_onnx as so;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

type Res<T> = Result<T, String>;

/// What the engine tells the one who listens to it (Tachy's window).
pub trait Ear: Send + Sync + 'static {
    /// The microphone's loudness, 0 to 1, while it is open.
    fn level(&self, level: f32);
    /// Speech started (true) or the phrase ended (false).
    fn hearing(&self, on: bool);
    fn heard(&self, text: String);
    fn speaking(&self, on: bool);
    fn failed(&self, why: String);
    /// The held microphone was let go, after the last of what it heard.
    fn let_go(&self) {}
    /// How loud the voice in the speakers is now, 0 to 1, many times a
    /// second while it reads; 0 once it stops. Tachy's mouth follows it.
    fn mouth(&self, _level: f32) {}
}

const RATE: i32 = 16_000;
pub const NO_EARS: &str =
    "Tachy has no ears on this computer yet: download a listening voice in Settings, Voice.";

pub struct Ears {
    id: String,
    vad: so::VoiceActivityDetector,
    rec: so::OfflineRecognizer,
}

pub struct Mouth {
    id: String,
    tts: so::OfflineTts,
    speaker: i32,
}

fn s(c: &Value, k: &str) -> Option<String> {
    c[k].as_str().map(String::from)
}

/// Loads a listening voice from its config (`voice::Inner::config`).
pub fn ears(c: &Value) -> Res<Ears> {
    let mut rc = so::OfflineRecognizerConfig::default();
    match c["engine"].as_str() {
        Some("transducer") => {
            rc.model_config.transducer = so::OfflineTransducerModelConfig {
                encoder: s(c, "encoder"),
                decoder: s(c, "decoder"),
                joiner: s(c, "joiner"),
            };
            rc.model_config.model_type = Some("nemo_transducer".into());
        }
        Some("whisper") => {
            rc.model_config.whisper.encoder = s(c, "encoder");
            rc.model_config.whisper.decoder = s(c, "decoder");
            rc.model_config.whisper.task = Some("transcribe".into());
            rc.model_config.whisper.tail_paddings = -1;
        }
        other => return Err(format!("Tachy cannot listen with {other:?}.")),
    }
    rc.model_config.tokens = s(c, "tokens");
    rc.model_config.num_threads = 2;
    let rec = so::OfflineRecognizer::create(&rc)
        .ok_or("The listening voice did not load; delete it and download it again.")?;
    let mut vc = so::VadModelConfig::default();
    vc.silero_vad.model = s(c, "vad");
    vc.silero_vad.threshold = 0.5;
    // A pause this long ends a phrase: shorter cuts sentences at commas.
    vc.silero_vad.min_silence_duration = 0.7;
    vc.silero_vad.min_speech_duration = 0.25;
    vc.silero_vad.window_size = 512;
    vc.silero_vad.max_speech_duration = 25.0;
    vc.sample_rate = RATE;
    vc.num_threads = 1;
    let vad = so::VoiceActivityDetector::create(&vc, 60.0)
        .ok_or("The speech detector did not load; download the listening voice again.")?;
    Ok(Ears {
        id: s(c, "id").unwrap_or_default(),
        vad,
        rec,
    })
}

/// Loads a speaking voice from its config.
pub fn mouth(c: &Value) -> Res<Mouth> {
    let mut tc = so::OfflineTtsConfig::default();
    match c["engine"].as_str() {
        Some("piper") => {
            tc.model.vits.model = s(c, "model");
            tc.model.vits.tokens = s(c, "tokens");
            tc.model.vits.data_dir = s(c, "dataDir");
        }
        Some("kokoro") => {
            tc.model.kokoro.model = s(c, "model");
            tc.model.kokoro.voices = s(c, "voices");
            tc.model.kokoro.tokens = s(c, "tokens");
            tc.model.kokoro.data_dir = s(c, "dataDir");
            tc.model.kokoro.lexicon = s(c, "lexicon");
            tc.model.kokoro.lang = Some("en-us".into());
        }
        other => return Err(format!("Tachy cannot speak with {other:?}.")),
    }
    tc.model.num_threads = 2;
    let tts = so::OfflineTts::create(&tc)
        .ok_or("The speaking voice did not load; delete it and download it again.")?;
    Ok(Mouth {
        id: s(c, "id").unwrap_or_default(),
        tts,
        speaker: c["speaker"].as_i64().unwrap_or(0) as i32,
    })
}

impl Ears {
    pub fn recognize(&self, samples: &[f32]) -> String {
        let st = self.rec.create_stream();
        st.accept_waveform(RATE, samples);
        self.rec.decode(&st);
        st.get_result()
            .map(|r| r.text.trim().to_string())
            .unwrap_or_default()
    }

    /// The phrases in `pcm` (16 kHz), as text, the last one ended by `flush`.
    pub fn phrases(&self, pcm: &[f32], flush: bool) -> Vec<String> {
        self.vad.accept_waveform(pcm);
        if flush {
            self.vad.flush();
        }
        let mut out = Vec::new();
        while let Some(seg) = self.vad.front() {
            let text = self.recognize(seg.samples());
            self.vad.pop();
            if !text.is_empty() {
                out.push(text);
            }
        }
        out
    }
}

impl Mouth {
    /// `text` as samples at the voice's rate.
    pub fn speak(&self, text: &str) -> Res<(Vec<f32>, u32)> {
        let g = so::GenerationConfig {
            sid: self.speaker,
            speed: 1.0,
            ..Default::default()
        };
        let a = self
            .tts
            .generate_with_config(text, &g, None::<fn(&[f32], f32) -> bool>)
            .ok_or("The voice could not read that.")?;
        Ok((a.samples().to_vec(), a.sample_rate() as u32))
    }
}

fn resample(pcm: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return pcm.to_vec();
    }
    match so::LinearResampler::create(from as i32, to as i32) {
        Some(r) => r.resample(pcm, true),
        None => pcm.to_vec(),
    }
}

fn rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    (pcm.iter().map(|x| x * x).sum::<f32>() / pcm.len() as f32).sqrt()
}

#[derive(Clone)]
pub struct Engine(Arc<Shared>);

struct Shared {
    ear: Arc<dyn Ear>,
    config: Mutex<Value>,
    ears: Mutex<Option<Arc<Ears>>>,
    mouth: Mutex<Option<Arc<Mouth>>>,
    /// Always listening.
    open: AtomicBool,
    /// Held to talk.
    held: AtomicBool,
    /// The running microphone's stop flag.
    mic: Mutex<Option<Arc<AtomicBool>>>,
    lines: Mutex<mpsc::Sender<(u64, String)>>,
    /// Bumped by [`Engine::hush`]: lines of an older round are dropped.
    round: AtomicU64,
    pending: AtomicUsize,
    talking: AtomicBool,
    /// Microphone failures in a row while listening all the time.
    retries: AtomicUsize,
}

/// Waits before listening all the time tries the microphone again, by
/// failures in a row.
const RETRY: [Duration; 4] = [
    Duration::from_secs(2),
    Duration::from_secs(5),
    Duration::from_secs(15),
    Duration::from_secs(60),
];

impl Engine {
    pub fn new(ear: Arc<dyn Ear>) -> Self {
        let (tx, rx) = mpsc::channel();
        let e = Engine(Arc::new(Shared {
            ear,
            config: Mutex::new(Value::Null),
            ears: Mutex::new(None),
            mouth: Mutex::new(None),
            open: AtomicBool::new(false),
            held: AtomicBool::new(false),
            mic: Mutex::new(None),
            lines: Mutex::new(tx),
            round: AtomicU64::new(0),
            pending: AtomicUsize::new(0),
            talking: AtomicBool::new(false),
            retries: AtomicUsize::new(0),
        }));
        let s = e.0.clone();
        std::thread::spawn(move || speaker(s, rx));
        e
    }

    /// Takes the voices to use (`voice::Inner::engine`); a voice that
    /// changed loads again at its next use.
    pub fn load(&self, config: Value) {
        let s = &self.0;
        let id = |k: &str| config[k]["id"].as_str().map(String::from);
        if s.ears.lock().unwrap().as_ref().map(|e| e.id.clone()) != id("listen") {
            *s.ears.lock().unwrap() = None;
            if let Some(stop) = s.mic.lock().unwrap().take() {
                stop.store(true, Ordering::SeqCst);
            }
        }
        if s.mouth.lock().unwrap().as_ref().map(|m| m.id.clone()) != id("speak") {
            *s.mouth.lock().unwrap() = None;
        }
        *s.config.lock().unwrap() = config;
        self.sync();
    }

    /// Whether the microphone is open now.
    pub fn mic_on(&self) -> bool {
        self.0.mic.lock().unwrap().is_some()
    }

    pub fn can_listen(&self) -> bool {
        !self.0.config.lock().unwrap()["listen"].is_null()
    }

    /// Always listening, or not (the microphone button).
    pub fn set_open(&self, on: bool) {
        self.0.open.store(on, Ordering::SeqCst);
        self.0.retries.store(0, Ordering::SeqCst);
        self.sync();
    }

    /// Held to talk: the phrase ends when it is let go.
    pub fn hold(&self, on: bool) {
        self.0.held.store(on, Ordering::SeqCst);
        if on {
            self.hush();
        }
        self.sync();
    }

    fn sync(&self) {
        let s = &self.0;
        let want = s.open.load(Ordering::SeqCst) || s.held.load(Ordering::SeqCst);
        let mut mic = s.mic.lock().unwrap();
        if want && mic.is_none() {
            if !self.can_listen() {
                s.ear.failed(NO_EARS.into());
                return;
            }
            let stop = Arc::new(AtomicBool::new(false));
            *mic = Some(stop.clone());
            let s = s.clone();
            std::thread::spawn(move || listen(s, stop));
        }
    }

    /// Reads `line` aloud after what is already queued.
    pub fn say(&self, line: &str) {
        let line = line.trim();
        if line.is_empty() {
            return;
        }
        let s = &self.0;
        s.pending.fetch_add(1, Ordering::SeqCst);
        let round = s.round.load(Ordering::SeqCst);
        let _ = s.lines.lock().unwrap().send((round, line.to_string()));
    }

    /// Stops reading and drops what is queued.
    pub fn hush(&self) {
        self.0.round.fetch_add(1, Ordering::SeqCst);
    }
}

impl Shared {
    fn ears(&self) -> Res<Arc<Ears>> {
        if let Some(e) = self.ears.lock().unwrap().clone() {
            return Ok(e);
        }
        let c = self.config.lock().unwrap()["listen"].clone();
        if c.is_null() {
            return Err(NO_EARS.into());
        }
        let e = Arc::new(ears(&c)?);
        *self.ears.lock().unwrap() = Some(e.clone());
        Ok(e)
    }

    fn mouth(&self) -> Res<Option<Arc<Mouth>>> {
        if let Some(m) = self.mouth.lock().unwrap().clone() {
            return Ok(Some(m));
        }
        let c = self.config.lock().unwrap()["speak"].clone();
        if c.is_null() {
            return Ok(None);
        }
        let m = Arc::new(mouth(&c)?);
        *self.mouth.lock().unwrap() = Some(m.clone());
        Ok(Some(m))
    }

    fn set_talking(&self, on: bool) {
        if self.talking.swap(on, Ordering::SeqCst) != on {
            self.ear.speaking(on);
        }
    }
}

/// A microphone stream that delivers exact zeros is not a quiet room (a real
/// microphone always has a noise floor): macOS hands silence to an app it has
/// not allowed, or the device is off. Reopening the stream picks up a
/// permission granted after it was opened.
struct Silence {
    zeros: usize,
}

impl Silence {
    fn new() -> Self {
        Self { zeros: 0 }
    }

    /// Feeds one chunk; true once `chunk` has been zeros for `seconds`.
    fn add(&mut self, chunk: &[f32], rate: u32, seconds: f32) -> bool {
        if chunk.iter().all(|&x| x == 0.0) {
            self.zeros += chunk.len();
        } else {
            self.zeros = 0;
        }
        self.zeros >= (rate as f32 * seconds) as usize
    }

    fn reset(&mut self) {
        self.zeros = 0;
    }
}

/// The microphone, while Tachy listens: phrases to text.
fn listen(s: Arc<Shared>, stop: Arc<AtomicBool>) {
    // A microphone that fails (unplugged, taken by another app) comes back:
    // listening all the time tries again later, telling the first failure
    // of a run only.
    let fail = |s: &Arc<Shared>, why: String| {
        s.mic.lock().unwrap().take();
        if !s.open.load(Ordering::SeqCst) {
            return s.ear.failed(why);
        }
        let n = s.retries.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            s.ear.failed(why);
        }
        let s = s.clone();
        std::thread::spawn(move || {
            std::thread::sleep(RETRY[n.min(RETRY.len() - 1)]);
            Engine(s).sync();
        });
    };
    let ears = match s.ears() {
        Ok(e) => e,
        Err(e) => return fail(&s, e),
    };
    let dev = match cpal::default_host().default_input_device() {
        Some(d) => d,
        None => return fail(&s, "This computer has no microphone.".into()),
    };
    let name = dev
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "the microphone".to_string());
    let cfg = match dev.default_input_config() {
        Ok(c) => c,
        Err(e) => return fail(&s, format!("The microphone {name} cannot open: {e}")),
    };
    let (rate, ch) = (cfg.sample_rate(), cfg.channels().max(1) as usize);
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    // The stream's error callback runs on the audio thread and cannot reach
    // `fail`; it marks the stream instead, and the loop below reports it.
    let broken = Arc::new(AtomicBool::new(false));
    let stream_error = || {
        let (broken, name) = (broken.clone(), name.clone());
        move |e: cpal::Error| {
            eprintln!("tachy microphone {name}: {e}");
            broken.store(true, Ordering::SeqCst);
        }
    };
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_input_stream::<f32, _, _>(
            cfg.config(),
            move |d: &[f32], _| {
                let _ = tx.send(
                    d.chunks(ch)
                        .map(|f| f.iter().sum::<f32>() / ch as f32)
                        .collect(),
                );
            },
            stream_error(),
            None,
        ),
        cpal::SampleFormat::I16 => dev.build_input_stream::<i16, _, _>(
            cfg.config(),
            move |d: &[i16], _| {
                let mono = d
                    .chunks(ch)
                    .map(|f| f.iter().map(|&x| x as f32 / 32768.0).sum::<f32>() / ch as f32);
                let _ = tx.send(mono.collect());
            },
            stream_error(),
            None,
        ),
        other => {
            return fail(
                &s,
                format!("The microphone gives {other} samples, which Tachy cannot read."),
            );
        }
    };
    let stream = match stream {
        Ok(st) => st,
        Err(e) => return fail(&s, format!("The microphone {name} cannot open: {e}")),
    };
    if let Err(e) = stream.play() {
        return fail(&s, format!("The microphone {name} cannot start: {e}"));
    }
    let to16 = so::LinearResampler::create(rate as i32, RATE);
    ears.vad.clear();
    ears.vad.reset();
    let (mut hearing, mut was_held) = (false, false);
    let mut silence = Silence::new();
    let mut dead: Option<String> = None;
    loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        if broken.load(Ordering::SeqCst) {
            dead = Some(format!(
                "The microphone {name} stopped: it was unplugged, went to sleep, or another app took it."
            ));
            break;
        }
        let chunk = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(c) => c,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let held = s.held.load(Ordering::SeqCst);
        // Tachy's own voice in the speakers is not the user talking.
        if s.talking.load(Ordering::SeqCst) && !held {
            silence.reset();
            ears.vad.clear();
            s.ear.level(0.0);
            continue;
        }
        if silence.add(&chunk, rate, 2.0) {
            dead = Some(format!(
                "The microphone {name} gives silence: allow Tachyon in the system's privacy settings (on a Mac, Privacy & Security, Microphone), or check that the input is on and is not another app's device.{}",
                if cfg!(target_os = "macos") {
                    " If Tachyon is already switched on there, macOS holds a grant for an older build of it: run `tccutil reset Microphone me.getjump.tachyon` in Terminal once, then allow the microphone again."
                } else {
                    ""
                }
            ));
            break;
        }
        let pcm = match &to16 {
            Some(r) if rate as i32 != RATE => r.resample(&chunk, false),
            _ => chunk,
        };
        s.ear.level((rms(&pcm) * 8.0).min(1.0));
        let let_go = was_held && !held;
        was_held = held;
        for text in ears.phrases(&pcm, let_go) {
            s.retries.store(0, Ordering::SeqCst);
            s.ear.heard(text);
        }
        if let_go {
            s.ear.let_go();
        }
        let now = ears.vad.detected();
        if now != hearing {
            hearing = now;
            s.ear.hearing(now);
        }
        if !held && !s.open.load(Ordering::SeqCst) {
            break;
        }
    }
    drop(stream);
    if hearing {
        s.ear.hearing(false);
    }
    s.ear.level(0.0);
    let mut mic = s.mic.lock().unwrap();
    if mic.as_ref().is_some_and(|m| Arc::ptr_eq(m, &stop)) {
        mic.take();
    }
    drop(mic);
    if let Some(drop_message) = dead {
        fail(&s, drop_message)
    }
}

/// `pcm` (-1 to 1) as a 16-bit mono WAV file, for a webview to play.
pub fn wav(pcm: &[f32], rate: u32) -> Vec<u8> {
    let data = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for x in pcm {
        out.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    out
}

/// Reads the queued lines aloud, one at a time.
fn speaker(s: Arc<Shared>, rx: mpsc::Receiver<(u64, String)>) {
    while let Ok((round, line)) = rx.recv() {
        if round == s.round.load(Ordering::SeqCst) {
            s.set_talking(true);
            let out = match s.mouth() {
                Ok(Some(m)) => m
                    .speak(&line)
                    .and_then(|(pcm, rate)| play(&s, &pcm, rate, round)),
                Ok(None) => say(&s, &line, round),
                Err(e) => Err(e),
            };
            s.ear.mouth(0.0);
            if let Err(e) = out {
                s.ear.failed(e);
            }
        }
        if s.pending.fetch_sub(1, Ordering::SeqCst) == 1 {
            s.set_talking(false);
        }
    }
}

/// Plays `pcm` (mono at `rate`) on the default speakers until it ends or a
/// newer round starts.
fn play(s: &Shared, pcm: &[f32], rate: u32, round: u64) -> Res<()> {
    let dev = cpal::default_host()
        .default_output_device()
        .ok_or("This computer has no speakers.")?;
    let cfg = dev
        .default_output_config()
        .map_err(|e| format!("The speakers cannot open: {e}"))?;
    let ch = cfg.channels().max(1) as usize;
    let data = Arc::new(resample(pcm, rate, cfg.sample_rate()));
    let pos = Arc::new(AtomicUsize::new(0));
    let (d, p) = (data.clone(), pos.clone());
    let err = |e| eprintln!("tachy speakers: {e}");
    let stream = match cfg.sample_format() {
        cpal::SampleFormat::F32 => dev.build_output_stream::<f32, _, _>(
            cfg.config(),
            move |out: &mut [f32], _| {
                for frame in out.chunks_mut(ch) {
                    let v = d
                        .get(p.fetch_add(1, Ordering::Relaxed))
                        .copied()
                        .unwrap_or(0.0);
                    frame.fill(v);
                }
            },
            err,
            None,
        ),
        cpal::SampleFormat::I16 => dev.build_output_stream::<i16, _, _>(
            cfg.config(),
            move |out: &mut [i16], _| {
                for frame in out.chunks_mut(ch) {
                    let v = d
                        .get(p.fetch_add(1, Ordering::Relaxed))
                        .copied()
                        .unwrap_or(0.0);
                    frame.fill((v.clamp(-1.0, 1.0) * 32767.0) as i16);
                }
            },
            err,
            None,
        ),
        other => {
            return Err(format!(
                "The speakers take {other} samples, which Tachy cannot make."
            ));
        }
    }
    .map_err(|e| format!("The speakers cannot open: {e}"))?;
    stream
        .play()
        .map_err(|e| format!("The speakers cannot start: {e}"))?;
    // A little past the end, so the last samples leave the device's buffer.
    let tail = cfg.sample_rate() as usize / 10;
    let near = cfg.sample_rate() as usize / 20;
    // Speakers that stop taking samples (unplugged, asleep) do not hold Tachy for good.
    let last = std::time::Instant::now()
        + Duration::from_secs_f64((data.len() + tail) as f64 / cfg.sample_rate() as f64 + 2.0);
    loop {
        let at = pos.load(Ordering::Relaxed);
        if at >= data.len() + tail || s.round.load(Ordering::SeqCst) != round {
            break;
        }
        if std::time::Instant::now() > last {
            return Err("The speakers stopped playing Tachy's voice.".into());
        }
        // The loudness of what the speakers play now, not of what is queued.
        let at = at.min(data.len());
        s.ear
            .mouth((rms(&data[at.saturating_sub(near)..at]) * 5.0).min(1.0));
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

/// The system's voice: macOS's `say`, a Russian voice for Cyrillic.
fn say(s: &Shared, line: &str, round: u64) -> Res<()> {
    if !cfg!(target_os = "macos") {
        return Err(
            "Download a speaking voice in Settings, Voice, for Tachy to read aloud.".into(),
        );
    }
    let mut cyrillic = line.chars().any(|c| ('\u{400}'..='\u{4ff}').contains(&c));
    let run = |voice: Option<&str>| {
        let mut cmd = std::process::Command::new("say");
        if let Some(v) = voice {
            cmd.args(["-v", v]);
        }
        cmd.arg(line).stderr(std::process::Stdio::null()).spawn()
    };
    let mut child = run(cyrillic.then_some("Milena")).map_err(|e| format!("say: {e}"))?;
    let t0 = std::time::Instant::now();
    loop {
        if s.round.load(Ordering::SeqCst) != round {
            let _ = child.kill();
            return Ok(());
        }
        match child.try_wait() {
            Ok(Some(st)) if !st.success() && cyrillic => {
                // No Russian voice installed: the default one, then.
                child = run(None).map_err(|e| format!("say: {e}"))?;
                cyrillic = false;
            }
            Ok(Some(_)) => return Ok(()),
            Ok(None) => {
                // `say` tells nothing of its loudness: a mouth that moves while it runs.
                let t = t0.elapsed().as_secs_f32();
                s.ear.mouth(0.35 + 0.45 * (t * 14.0).sin().abs());
                std::thread::sleep(Duration::from_millis(30));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_is_a_16_bit_mono_file_a_webview_plays() {
        let w = wav(&[0.0, 1.0, -1.0, 2.0], 22_050);
        assert_eq!(w.len(), 44 + 8);
        assert_eq!(&w[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(w[4..8].try_into().unwrap()), 36 + 8);
        assert_eq!(u32::from_le_bytes(w[24..28].try_into().unwrap()), 22_050);
        assert_eq!(u32::from_le_bytes(w[40..44].try_into().unwrap()), 8);
        let s = |i: usize| i16::from_le_bytes([w[44 + 2 * i], w[45 + 2 * i]]);
        assert_eq!((s(0), s(1), s(2), s(3)), (0, 32767, -32767, 32767));
    }

    #[test]
    fn two_seconds_of_zeros_are_a_dead_microphone() {
        let mut silence = Silence::new();
        assert!(silence.add(&[0.0; 32_000], 16_000, 2.0));
    }

    #[test]
    fn under_two_seconds_of_zeros_is_a_quiet_room() {
        let mut silence = Silence::new();
        assert!(!silence.add(&[0.0; 30_400], 16_000, 2.0));
    }

    #[test]
    fn a_non_zero_sample_starts_the_count_again() {
        let mut silence = Silence::new();
        assert!(!silence.add(&[0.0; 31_000], 16_000, 2.0));
        assert!(!silence.add(&[0.5], 16_000, 2.0));
        assert!(!silence.add(&[0.0; 31_000], 16_000, 2.0));
        assert!(silence.add(&[0.0; 1_000], 16_000, 2.0));
    }

    #[test]
    fn empty_chunks_add_no_silence() {
        let mut silence = Silence::new();
        for _ in 0..1_000 {
            assert!(!silence.add(&[], 16_000, 2.0));
        }
    }

    /// Reads a phrase with the speaking voice and hears it back with the
    /// listening one, through the speech detector, without devices. Needs
    /// the voices in `TACHYON_VOICE_DIR` (each in a folder named by its id,
    /// the speech detector in `vad`).
    #[test]
    #[ignore]
    fn tachy_hears_what_it_says() {
        let dir = std::path::PathBuf::from(std::env::var("TACHYON_VOICE_DIR").unwrap());
        let voices = crate::voice::Voices::new(dir.clone(), &dir.join("config-test"));
        let speak = voices.config(crate::voice::find("piper-ru-dmitri").unwrap());
        let listen = voices.config(crate::voice::find("gigaam-v4").unwrap());
        let m = mouth(&speak).unwrap();
        let (pcm, rate) = m.speak("Привет! Открой, пожалуйста, календарь.").unwrap();
        let mut pcm16 = vec![0.0; RATE as usize / 2];
        pcm16.extend(resample(&pcm, rate, RATE as u32));
        pcm16.extend(vec![0.0; RATE as usize]);
        let e = ears(&listen).unwrap();
        let mut heard = Vec::new();
        for chunk in pcm16.chunks(1600) {
            heard.extend(e.phrases(chunk, false));
        }
        heard.extend(e.phrases(&[], true));
        let text = heard.join(" ").to_lowercase();
        assert!(
            text.contains("привет") && text.contains("календарь"),
            "{text}"
        );
        let _ = std::fs::remove_dir_all(dir.join("config-test"));
    }
}

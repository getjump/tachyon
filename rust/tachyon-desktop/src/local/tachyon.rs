//! Chats on tachyon's portable runtime: the MLX checkpoints on the
//! phone's CPU, with the same prompt format, sampling defaults and thinking
//! split as the llama.cpp path.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tachyon_engine::worker::DecodeGraph;
use tachyon_ggml::{Message, Split, chatml};
use tachyon_model::tokenizer::Tokenizer;
use tachyon_portable::PortableGraph;

use super::{ANSWER_NOW, Local, LocalChat, Model, Portable, Res, Run, TACHYON, Think, text_of};
use crate::chat::Event;

/// The kernel set for the phone's CPU: int8 dot products where the CPU has
/// them, which every current phone does.
fn kernels() -> &'static str {
    if tachyon_portable::available().contains(&"neon-i8") {
        "neon-i8"
    } else {
        "cpu"
    }
}

/// The runtime's threads: one per core of the phone's fastest cluster, kept
/// on those cores. A decode step runs about 170 parallel matrix products and
/// each waits for its slowest thread; on the test phone (2 cores at 4.6 GHz,
/// 6 at 3.6) Qwen3.5 0.8B decoded 4 tokens/s on 8 threads, 6 on two of the
/// slower cores and 29 on the two fast ones. `None` (a computer, or cores
/// that are all alike) leaves rayon's default pool.
fn pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let fast = fastest_cores()?;
        let n = fast.len();
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("tachyon-{i}"))
            .start_handler(move |_| pin(&fast))
            .build()
            .ok()
    })
    .as_ref()
}

/// The cores with the highest maximum frequency, when some are slower.
fn fastest_cores() -> Option<Vec<usize>> {
    if !cfg!(any(target_os = "android", target_os = "linux")) {
        return None;
    }
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let max: Vec<(usize, u64)> = (0..n)
        .filter_map(|c| {
            let f = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"
            ))
            .ok()?;
            Some((c, f.trim().parse().ok()?))
        })
        .collect();
    fastest(&max)
}

fn fastest(max: &[(usize, u64)]) -> Option<Vec<usize>> {
    let top = max.iter().map(|&(_, f)| f).max()?;
    let fast: Vec<usize> = max
        .iter()
        .filter(|&&(_, f)| f == top)
        .map(|&(c, _)| c)
        .collect();
    (fast.len() < max.len()).then_some(fast)
}

#[cfg(any(target_os = "android", target_os = "linux"))]
fn pin(cores: &[usize]) {
    // SAFETY: a zeroed cpu_set_t is the empty set; the call only reads it.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cores {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(any(target_os = "android", target_os = "linux")))]
fn pin(_: &[usize]) {}

/// Runs `f` on the runtime's threads.
fn on_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    match pool() {
        Some(p) => p.install(f),
        None => f(),
    }
}

fn load(local: &Local, m: &Model, send: &dyn Fn(Event)) -> Res<Portable> {
    send(Event::Status {
        text: format!("Loading {} in tachyon's runtime...", m.name),
    });
    let t0 = Instant::now();
    let dir = local.folder(m);
    let graph =
        PortableGraph::load(&dir, kernels()).map_err(|e| format!("cannot load {}: {e}", m.name))?;
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| format!("cannot load the tokenizer of {}: {e}", m.name))?;
    let mut stops = graph.shape().eos;
    stops.extend(
        ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| tokenizer.token_id(t)),
    );
    Ok(Portable {
        graph,
        tokenizer,
        stops,
        model: m.id.clone(),
        load_ms: t0.elapsed().as_millis() as u64,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn answer_tachyon(
    local: &Local,
    model: &Model,
    req: LocalChat,
    stop: Arc<AtomicI32>,
    cancel: Arc<AtomicBool>,
    send: &dyn Fn(Event),
    progress: &crate::work::Progress,
) -> Res<Run> {
    // One model in memory at a time: llama.cpp's engine or another
    // checkpoint goes first.
    let other = local.engine.lock().unwrap().is_some()
        || local
            .portable
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|p| p.model != model.id);
    if other {
        local.unload();
    }
    let mut slot = local.portable.lock().unwrap();
    if slot.is_none() {
        *slot = Some(load(local, model, send)?);
    }
    let p = slot.as_mut().unwrap();
    let messages: Vec<Message> = req
        .messages
        .iter()
        .filter_map(|m| Some(Message::new(m["role"].as_str()?, &text_of(&m["content"]))))
        .collect();
    if !messages.iter().any(|m| m.role == "user") {
        return Err("There is no question to answer.".into());
    }
    let think = Think::of(req.reasoning.as_deref());
    let thinking = think.on();
    let ids = p.tokenizer.encode(&chatml(&messages, thinking, true));
    // The cache of the full attention layers grows as the chat fills the
    // context (about 200 MB at 8192 tokens on Qwen3.5 0.8B), so the limit is
    // the user's choice of memory against length.
    let context = local.context();
    if ids.len() + 1 >= context {
        return Err(format!(
            "The conversation has {} tokens and the context holds {context}; start a new chat, or pick a longer context on the Models tab.",
            ids.len()
        ));
    }
    let temperature = req
        .temperature
        .map_or(if thinking { 0.6 } else { 0.7 }, |t| t as f32);
    let top_p = if thinking { 0.95 } else { 0.8 };
    let max = req
        .max_tokens
        .filter(|m| *m > 0)
        .map_or(think.max_tokens(), |m| m as usize)
        .min(context - ids.len());
    progress.place("CPU, tachyon runtime");
    p.graph.set_cancel(Some(cancel.clone()));
    let t0 = Instant::now();
    let graph = &mut p.graph;
    let first = on_pool(|| graph.prefill(&ids));
    let ttft = t0.elapsed();
    let reused = p.graph.reused_tokens();
    let mut logits = match first {
        Ok(l) => Some(l),
        Err(tachyon_core::Error::Cancelled) => None,
        Err(e) => return Err(format!("tachyon's runtime failed: {e}")),
    };
    let mut rng = seed();
    let mut out: Vec<u32> = Vec::new();
    let mut detok = Detok::default();
    let mut split = Split::new(thinking);
    let emit = |split: &mut Split, text: &str| {
        let (content, reasoning) = split.push(text);
        if !content.is_empty() || !reasoning.is_empty() {
            send(Event::Delta { content, reasoning });
        }
    };
    // A thinking that reaches its budget is closed by feeding the model the
    // closing words in place of its own next tokens.
    let mut budget = think.budget();
    let mut forced: VecDeque<u32> = VecDeque::new();
    let t1 = Instant::now();
    let mut steps = 0usize;
    while let Some(l) = logits.take() {
        let tok = match forced.pop_front() {
            Some(t) => t,
            None => sample(&l, temperature, 20, top_p, &mut rng),
        };
        if p.stops.contains(&tok) {
            break;
        }
        out.push(tok);
        progress.token();
        emit(&mut split, &detok.next(&p.tokenizer, &out));
        if budget.is_some_and(|b| split.thinking() && out.len() >= b) {
            budget = None;
            forced.extend(p.tokenizer.encode(ANSWER_NOW));
        }
        if out.len() >= max || stop.load(Ordering::Relaxed) != 0 {
            break;
        }
        let graph = &mut p.graph;
        logits = match on_pool(|| graph.decode(tok)) {
            Ok(l) => Some(l),
            Err(tachyon_core::Error::Cancelled) => None,
            Err(e) => return Err(format!("tachyon's runtime failed: {e}")),
        };
        steps += 1;
    }
    let decode_s = t1.elapsed().as_secs_f64();
    emit(&mut split, &detok.finish(&p.tokenizer, &out));
    let (content, reasoning) = split.finish();
    if !content.is_empty() || !reasoning.is_empty() {
        send(Event::Delta { content, reasoning });
    }
    let prefill_s = ttft.as_secs_f64();
    Ok(Run {
        device: TACHYON.into(),
        prompt_device: TACHYON.into(),
        prompt_tokens: ids.len(),
        reused,
        generated: out.len(),
        prefill_tps: (ids.len() > reused && prefill_s > 0.0)
            .then(|| (ids.len() - reused) as f64 / prefill_s),
        decode_tps: (steps > 0 && decode_s > 0.0).then(|| steps as f64 / decode_s),
        ttft_ms: (!out.is_empty()).then_some(ttft.as_millis() as u64),
        context,
        cached: p.graph.cached_tokens(),
        finish: "",
    })
}

fn seed() -> u64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    (t ^ u64::from(std::process::id()).rotate_left(32)) | 1
}

/// xorshift64*: a uniform value in `[0, 1)`.
fn uniform(s: &mut u64) -> f32 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32
}

/// Samples among the `top_k` most likely tokens, cut to the smallest set
/// whose probability reaches `top_p`, at `temperature`; 0 takes the most
/// likely.
fn sample(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, rng: &mut u64) -> u32 {
    let by_logit = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
    let k = top_k.clamp(1, logits.len());
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.select_nth_unstable_by(k - 1, by_logit);
    idx.truncate(k);
    idx.sort_unstable_by(by_logit);
    if temperature <= 0.0 {
        return idx[0];
    }
    let top = logits[idx[0] as usize];
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i as usize] - top) / temperature).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    let mut acc = 0.0;
    let keep = probs
        .iter()
        .position(|p| {
            acc += p / sum;
            acc >= top_p
        })
        .map_or(probs.len(), |n| n + 1);
    probs.truncate(keep);
    let mut r = uniform(rng) * probs.iter().sum::<f32>();
    for (i, p) in idx.iter().zip(&probs) {
        if r < *p {
            return *i;
        }
        r -= p;
    }
    idx[keep - 1]
}

/// Turns generated ids into text as they come. A character split across
/// tokens decodes to U+FFFD until its last byte arrives, so text ending in
/// one waits for the next token.
#[derive(Default)]
struct Detok {
    /// Ids before `prefix` are shown; `prefix..read` give the context that
    /// keeps a token's leading space right.
    prefix: usize,
    read: usize,
}

impl Detok {
    fn next(&mut self, t: &Tokenizer, ids: &[u32]) -> String {
        let before = t.decode(&ids[self.prefix..self.read]);
        let now = t.decode(&ids[self.prefix..]);
        if now.ends_with('\u{FFFD}') || now.len() <= before.len() {
            return String::new();
        }
        let Some(new) = now.get(before.len()..) else {
            return String::new();
        };
        let new = new.to_string();
        self.prefix = self.read;
        self.read = ids.len();
        new
    }

    /// What is still held back at the end.
    fn finish(&mut self, t: &Tokenizer, ids: &[u32]) -> String {
        let before = t.decode(&ids[self.prefix..self.read]);
        let now = t.decode(&ids[self.prefix..]);
        self.prefix = ids.len();
        self.read = ids.len();
        now.get(before.len()..).unwrap_or_default().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_respects_temperature_top_k_and_top_p() {
        let logits = [0.0, 5.0, 4.9, -1.0, 3.0];
        let mut rng = 7;
        assert_eq!(sample(&logits, 0.0, 20, 0.8, &mut rng), 1);
        // top_k 1 is greedy at any temperature.
        for _ in 0..50 {
            assert_eq!(sample(&logits, 1.5, 1, 1.0, &mut rng), 1);
        }
        // top_p cuts the tail: 1 and 2 hold most of the mass.
        for _ in 0..200 {
            assert!(matches!(sample(&logits, 1.0, 20, 0.8, &mut rng), 1 | 2));
        }
        let mut seen = [false; 5];
        for _ in 0..2000 {
            seen[sample(&logits, 1.0, 20, 1.0, &mut rng) as usize] = true;
        }
        assert!(seen.iter().all(|s| *s), "{seen:?}");
    }

    /// A chat on a downloaded checkpoint, end to end:
    /// `TACHYON_CHECKPOINT=<folder with config.json, tokenizer.json and
    /// model.safetensors> cargo test --lib --features tachyon
    /// a_chat_on_a_local_checkpoint -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn a_chat_on_a_local_checkpoint() {
        let src = std::env::var("TACHYON_CHECKPOINT").expect("TACHYON_CHECKPOINT");
        let dir = std::env::temp_dir().join(format!("tachyon-chat-{}", std::process::id()));
        let store = dir.join("store");
        std::fs::create_dir_all(&store).unwrap();
        let local = Local::new(store.clone(), None, &dir);
        let model = super::super::known()
            .into_iter()
            .find(|m| m.tachyon())
            .unwrap();
        std::os::unix::fs::symlink(&src, local.folder(&model)).unwrap();
        let ask = |question: &str, reasoning: &str| {
            let req: LocalChat = serde_json::from_value(serde_json::json!({
                "id": 1,
                "messages": [{"role": "user", "content": question}],
                "temperature": 0.0,
                "max_tokens": 200,
                "reasoning": reasoning,
            }))
            .unwrap();
            let text = std::sync::Mutex::new((String::new(), String::new()));
            let send = |e: Event| {
                if let Event::Delta { content, reasoning } = e {
                    let mut t = text.lock().unwrap();
                    t.0.push_str(&content);
                    t.1.push_str(&reasoning);
                }
            };
            let progress = crate::work::Progress::begin("test", true);
            let stop = Arc::new(AtomicI32::new(0));
            let cancel = Arc::new(AtomicBool::new(false));
            let run = answer_tachyon(&local, &model, req, stop, cancel, &send, &progress).unwrap();
            let (content, reasoning) = text.into_inner().unwrap();
            println!(
                "{question:?} ({reasoning:?}): {content:?} | thought {} chars | {} tokens, {:.1} tok/s, ttft {:?} ms",
                reasoning.len(),
                run.generated,
                run.decode_tps.unwrap_or(0.0),
                run.ttft_ms
            );
            (content, run)
        };
        let (paris, _) = ask(
            "What is the capital of France? Answer in one sentence.",
            "none",
        );
        assert!(paris.contains("Paris"), "{paris}");
        let (cyrillic, _) = ask("Ответь одним словом: столица России?", "none");
        assert!(!cyrillic.contains('\u{FFFD}'), "{cyrillic}");
        let _ = ask("What is 17 * 23?", "low");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn the_fastest_cluster_only_when_cores_differ() {
        let phone = [0, 1, 2, 3, 4, 5]
            .map(|c| (c, 3_628_800))
            .into_iter()
            .chain([(6, 4_608_000), (7, 4_608_000)])
            .collect::<Vec<_>>();
        assert_eq!(fastest(&phone), Some(vec![6, 7]));
        assert_eq!(fastest(&[(0, 3_000_000), (1, 3_000_000)]), None);
        assert_eq!(fastest(&[]), None);
    }

    #[test]
    fn uniform_stays_in_range() {
        let mut rng = seed();
        for _ in 0..10_000 {
            let u = uniform(&mut rng);
            assert!((0.0..1.0).contains(&u));
        }
    }
}

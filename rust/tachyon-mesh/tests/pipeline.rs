//! A head and workers over loopback TCP, on a toy stage with per-layer
//! state whose rows depend on the chunk they were computed in, as a real
//! model's do: the split pipeline must answer exactly what one machine
//! answers (a cold prefill on the engine's chunk plan), continue a later
//! prompt from a snapshot without drifting, and recover after a worker
//! restarts.

use std::net::TcpListener;
use std::ops::Range;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use tachyon_core::Error;
use tachyon_engine::prefill::ChunkPlan;
use tachyon_engine::worker::DecodeGraph;
use tachyon_mesh::plan::{Checkpoint, LayerSizes};
use tachyon_mesh::stage::{MAX_SNAPSHOTS, Stage, check_step};
use tachyon_mesh::wire::{StepIn, StepOut, Tensor, Want, WireDType, WorkerInfo};
use tachyon_mesh::worker::{WorkerConfig, serve};
use tachyon_mesh::{MeshConfig, PipelineGraph, connect};

const LAYERS: usize = 6;
const VOCAB: usize = 50;

/// Layer `l` maps each row `v` of a step to
/// `v * (1 + l/8) + l + mean(outputs of l before this step)`.
struct Toy {
    span: Range<usize>,
    history: Vec<Vec<f32>>,
    snapshots: Vec<(u64, Vec<Vec<f32>>)>,
}

impl Toy {
    fn new(span: Range<usize>) -> Self {
        let history = span.clone().map(|_| Vec::new()).collect();
        Self {
            span,
            history,
            snapshots: Vec::new(),
        }
    }
}

fn f32s(t: &Tensor) -> Vec<f32> {
    t.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

impl Stage for Toy {
    fn span(&self) -> Range<usize> {
        self.span.clone()
    }
    fn n_layers(&self) -> usize {
        LAYERS
    }
    fn position(&self) -> usize {
        self.history.first().map_or(0, Vec::len)
    }
    fn backend(&self) -> &'static str {
        "toy"
    }
    fn step(&mut self, input: StepIn) -> Result<StepOut, Error> {
        check_step(self, &input)?;
        let mut v: Vec<f32> = if self.is_first() {
            input.ids.iter().map(|&id| id as f32 / 10.0).collect()
        } else {
            f32s(&input.act[0])
        };
        for (i, layer) in self.span.clone().enumerate() {
            let h = &mut self.history[i];
            let mean = if h.is_empty() {
                0.0
            } else {
                h.iter().sum::<f32>() / h.len() as f32
            };
            for x in v.iter_mut() {
                *x = *x * (1.0 + layer as f32 / 8.0) + layer as f32 + mean;
                *x = x.rem_euclid(97.0);
            }
            h.extend_from_slice(&v);
        }
        if !self.is_last() {
            return Ok(StepOut::Act(vec![Tensor {
                dtype: WireDType::F32,
                shape: vec![v.len()],
                bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            }]));
        }
        let last = *v.last().unwrap();
        let logits: Vec<f32> = (0..VOCAB).map(|k| -(last - k as f32 * 2.0).abs()).collect();
        Ok(match input.want {
            Want::Nothing => StepOut::Done,
            Want::Greedy => StepOut::Greedy(tachyon_model::sampling::argmax(&logits)),
            Want::Logits => StepOut::Logits(logits),
        })
    }
    fn reset(&mut self) -> Result<(), Error> {
        self.history.iter_mut().for_each(Vec::clear);
        self.snapshots.clear();
        Ok(())
    }
    fn snapshot(&mut self, id: u64) -> Result<(), Error> {
        self.snapshots.retain(|(i, _)| *i != id);
        self.snapshots.push((id, self.history.clone()));
        if self.snapshots.len() > MAX_SNAPSHOTS {
            self.snapshots.remove(0);
        }
        Ok(())
    }
    fn restore(&mut self, id: u64) -> Result<(), Error> {
        if id == 0 {
            self.history.iter_mut().for_each(Vec::clear);
            return Ok(());
        }
        let (_, h) = self
            .snapshots
            .iter()
            .find(|(i, _)| *i == id)
            .ok_or_else(|| Error::InvalidConfig(format!("no snapshot {id}")))?;
        self.history = h.clone();
        Ok(())
    }
}

fn ckpt() -> Checkpoint {
    Checkpoint {
        n_layers: LAYERS,
        fingerprint: "toy".into(),
        sizes: LayerSizes {
            layers: vec![10; LAYERS],
            other: 1,
        },
    }
}

fn spawn_worker(listener: TcpListener, token: &'static [u8]) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let cfg = WorkerConfig {
            token: token.to_vec(),
            info: WorkerInfo {
                backend: "toy".into(),
                host: "loopback".into(),
                fingerprint: "toy".into(),
                n_layers: LAYERS as u32,
                span: None,
                mem_bytes: 1000,
                cache: false,
            },
            fixed_span: None,
            cache: None,
        };
        let _ = serve(listener, cfg, |_, span| Ok(Toy::new(span)));
    })
}

fn listen() -> (TcpListener, String) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    (l, addr)
}

fn mesh(
    peers: Vec<String>,
    split: &str,
    token: &[u8],
    chunk: usize,
) -> Result<PipelineGraph, Error> {
    let cfg = MeshConfig {
        peers,
        split: Some(tachyon_mesh::plan::parse_split(split, LAYERS)?),
        token: token.to_vec(),
        head_mem: 1000,
        balance: None,
        connect_timeout: Duration::from_secs(5),
        chunk,
        dir: None,
    };
    connect(&ckpt(), cfg, |span| Ok(Toy::new(span)))
}

/// Prefill, then greedy decode `n` tokens.
fn generate(g: &mut impl DecodeGraph, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut out = vec![g.prefill_token(prompt).unwrap()];
    while out.len() < n {
        let next = g.decode_token(*out.last().unwrap()).unwrap();
        out.push(next);
    }
    out
}

#[test]
fn split_pipeline_matches_one_stage() {
    let (l1, a1) = listen();
    let (l2, a2) = listen();
    spawn_worker(l1, b"t");
    spawn_worker(l2, b"t");
    let mut split = mesh(vec![a1, a2], "0..2,2..5,5..6", b"t", 3).unwrap();

    let prompt = [3u32, 14, 15, 9, 26, 5, 35];
    let reference = generate(&mut one_machine(3), &prompt, 12);
    assert_eq!(generate(&mut split, &prompt, 12), reference);

    let logits = split.prefill(&prompt).unwrap();
    assert_eq!(logits.len(), VOCAB);
    assert_eq!(tachyon_model::sampling::argmax(&logits), reference[0]);
    let stats = split.stats_json();
    assert_eq!(stats["stages"].as_array().unwrap().len(), 3);
    assert!(stats["stages"][2]["decode"]["steps"].as_u64().unwrap() >= 11);
}

fn balanced(peers: Vec<String>, balance: f64) -> Result<PipelineGraph, Error> {
    let cfg = MeshConfig {
        peers,
        split: None,
        token: b"t".to_vec(),
        head_mem: 1000,
        balance: Some(balance),
        connect_timeout: Duration::from_secs(5),
        chunk: 3,
        dir: None,
    };
    connect(&ckpt(), cfg, |span| Ok(Toy::new(span)))
}

#[test]
fn balance_runs_alone_at_speed_and_hands_layers_off_at_economy() {
    let prompt = [3u32, 14, 15, 9, 26, 5, 35];
    let reference = generate(&mut one_machine(3), &prompt, 8);

    let (l, a) = listen();
    spawn_worker(l, b"t");
    let mut fast = balanced(vec![a], 0.0).unwrap();
    assert_eq!(generate(&mut fast, &prompt, 8), reference);
    assert_eq!(fast.stats_json()["stages"].as_array().unwrap().len(), 1);

    let (l, a) = listen();
    spawn_worker(l, b"t");
    let mut lean = balanced(vec![a], 1.0).unwrap();
    assert_eq!(generate(&mut lean, &prompt, 8), reference);
    let stats = lean.stats_json();
    assert_eq!(stats["stages"].as_array().unwrap().len(), 2);
}

#[test]
fn extending_prompt_continues_the_sequence() {
    let (l1, a1) = listen();
    spawn_worker(l1, b"t");
    let mut split = mesh(vec![a1], "0..3,3..6", b"t", 4).unwrap();
    let mut whole = one_machine(4);

    let first = [1u32, 2, 3, 4, 5];
    let out = generate(&mut split, &first, 4);
    let want = generate(&mut whole, &first, 4);
    assert_eq!(out, want);

    let mut second: Vec<u32> = first.to_vec();
    second.extend_from_slice(&out);
    second.extend_from_slice(&[7, 8]);
    let resident = split.cached_tokens();
    assert_eq!(resident, first.len() + 3);
    assert_eq!(
        generate(&mut split, &second, 5),
        generate(&mut whole, &second, 5)
    );
    assert_eq!(
        split.stats_json()["prefix_hit"],
        4,
        "resumed at the tail grid"
    );
}

#[test]
fn chat_turns_cut_like_one_machine_and_resume_from_snapshots() {
    let (l1, a1) = listen();
    let (l2, a2) = listen();
    spawn_worker(l1, b"t");
    spawn_worker(l2, b"t");
    let mut split = mesh(vec![a1, a2], "0..2,2..4,4..6", b"t", 4).unwrap();
    let mut whole = one_machine(4);

    let first: Vec<u32> = (1..=12).collect();
    let splits = vec![3, 11];
    split.set_prefill_splits(first.len(), splits.clone());
    whole.set_prefill_splits(first.len(), splits);
    let out = generate(&mut split, &first, 6);
    assert_eq!(out, generate(&mut whole, &first, 6));
    assert_eq!(split.stats_json()["prefix_hit"], 0);

    let mut second = first.clone();
    second.extend_from_slice(&out);
    second.extend_from_slice(&[40, 41, 42]);
    let splits = vec![3, 11, second.len() - 1];
    split.set_prefill_splits(second.len(), splits.clone());
    whole.set_prefill_splits(second.len(), splits);
    assert_eq!(
        generate(&mut split, &second, 6),
        generate(&mut whole, &second, 6)
    );
    assert_eq!(
        split.stats_json()["prefix_hit"],
        11,
        "resumed at the last split"
    );

    let other: Vec<u32> = (20..30).collect();
    assert_eq!(
        generate(&mut split, &other, 4),
        generate(&mut whole, &other, 4)
    );
    assert_eq!(split.stats_json()["prefix_hit"], 0);
}

/// One machine: a cold prefill of every prompt on the engine's chunk plan
/// (the prompt but its last token in chunks, then that token alone), then
/// one-row decode steps. The engine's warm prefills reproduce its cold ones,
/// so this is what one machine answers.
fn one_machine(chunk: usize) -> OneMachine {
    OneMachine {
        stage: Toy::new(0..LAYERS),
        pos: 0,
        chunk,
        splits: None,
    }
}

struct OneMachine {
    stage: Toy,
    pos: u64,
    chunk: usize,
    splits: Option<(usize, Vec<usize>)>,
}

impl OneMachine {
    fn run(&mut self, ids: &[u32], want: Want) -> StepOut {
        let out = self
            .stage
            .step(StepIn {
                offset: self.pos,
                ids: ids.to_vec(),
                want,
                act: vec![],
                reserve: 0,
                snapshot: 0,
            })
            .unwrap();
        self.pos += ids.len() as u64;
        out
    }
}

impl DecodeGraph for OneMachine {
    fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, Error> {
        unreachable!()
    }
    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        self.stage.reset()?;
        self.pos = 0;
        let splits = match self.splits.take() {
            Some((n, s)) if n == tokens.len() => s,
            _ => Vec::new(),
        };
        let head = tokens.len() - 1;
        for c in ChunkPlan::new(head, self.chunk, &splits).chunks_from(0) {
            self.run(&tokens[c], Want::Nothing);
        }
        let StepOut::Greedy(t) = self.run(&tokens[head..], Want::Greedy) else {
            panic!()
        };
        Ok(t)
    }
    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
        unreachable!()
    }
    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        let StepOut::Greedy(t) = self.run(&[token], Want::Greedy) else {
            panic!()
        };
        Ok(t)
    }
    fn set_prefill_splits(&mut self, prompt_len: usize, splits: Vec<usize>) {
        self.splits = Some((prompt_len, splits));
    }
}

#[test]
fn wrong_token_is_refused() {
    let (l1, a1) = listen();
    spawn_worker(l1, b"right");
    let err = mesh(vec![a1], "0..3,3..6", b"wrong", 4).err().unwrap();
    assert!(err.to_string().contains("token"), "{err}");
}

/// Forwards one connection to `upstream`; `kill` cuts it.
struct Proxy {
    streams: Arc<std::sync::Mutex<Vec<std::net::TcpStream>>>,
}

impl Proxy {
    fn start(listener: TcpListener, upstream: String) -> Self {
        let streams = Arc::new(std::sync::Mutex::new(Vec::new()));
        let held = Arc::clone(&streams);
        std::thread::spawn(move || {
            let (client, _) = listener.accept().unwrap();
            drop(listener);
            let server = std::net::TcpStream::connect(upstream).unwrap();
            held.lock()
                .unwrap()
                .extend([client.try_clone().unwrap(), server.try_clone().unwrap()]);
            let (mut c_in, mut s_out) = (client.try_clone().unwrap(), server.try_clone().unwrap());
            std::thread::spawn(move || {
                let _ = std::io::copy(&mut c_in, &mut s_out);
            });
            let (mut s_in, mut c_out) = (server, client);
            let _ = std::io::copy(&mut s_in, &mut c_out);
        });
        Self { streams }
    }

    fn kill(&self) {
        for s in self.streams.lock().unwrap().iter() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }
}

#[test]
fn recovers_after_the_link_drops() {
    let (lw, aw) = listen();
    spawn_worker(lw, b"t");
    let (lp, ap) = listen();
    let proxy = Proxy::start(lp, aw.clone());
    let mut split = mesh(vec![ap.clone()], "0..3,3..6", b"t", 4).unwrap();
    let mut whole = one_machine(4);
    let first = [9u32, 8, 7];
    assert_eq!(
        generate(&mut split, &first, 3),
        generate(&mut whole, &first, 3)
    );

    proxy.kill();
    let err = split.decode_token(1).err().unwrap();
    assert!(err.to_string().contains("worker"), "{err}");
    assert_eq!(split.cached_tokens(), 0);

    let _proxy = Proxy::start(TcpListener::bind(&ap).unwrap(), aw);
    let second = [4u32, 4, 2, 1];
    assert_eq!(
        generate(&mut split, &second, 4),
        generate(&mut whole, &second, 4)
    );
}

#[test]
fn probe_measures_without_loading() {
    let (l1, a1) = listen();
    spawn_worker(l1, b"t");
    let report = tachyon_mesh::probe::probe(&a1, b"t", 4096, 20, Duration::from_secs(5)).unwrap();
    assert_eq!(report.rtt_us.len(), 20);
    assert_eq!(report.info.backend, "toy");
    assert!(report.quantile_ms(0.5) <= report.quantile_ms(0.99));
    assert!(tachyon_mesh::probe::probe(&a1, b"x", 16, 2, Duration::from_secs(5)).is_err());
    let mut g = mesh(vec![a1], "0..3,3..6", b"t", 4).unwrap();
    assert_eq!(generate(&mut g, &[1, 2, 3], 2).len(), 2);
}

#[test]
fn a_dead_link_found_at_request_start_reconnects_quietly() {
    let (lw, aw) = listen();
    spawn_worker(lw, b"t");
    let (lp, ap) = listen();
    let proxy = Proxy::start(lp, aw.clone());
    let mut split = mesh(vec![ap.clone()], "0..3,3..6", b"t", 4).unwrap();
    let mut whole = one_machine(4);
    let first = [5u32, 6, 7];
    assert_eq!(
        generate(&mut split, &first, 3),
        generate(&mut whole, &first, 3)
    );

    proxy.kill();
    let _proxy = Proxy::start(TcpListener::bind(&ap).unwrap(), aw);
    let second = [8u32, 1, 2, 3];
    assert_eq!(
        generate(&mut split, &second, 3),
        generate(&mut whole, &second, 3)
    );
}

#[test]
fn a_failed_reconnect_does_not_wedge_the_other_workers() {
    let (l0, a0) = listen();
    spawn_worker(l0, b"t");
    let (l1, a1) = listen();
    spawn_worker(l1, b"t");
    let (lp, ap) = listen();
    let proxy = Proxy::start(lp, a1.clone());
    let mut split = mesh(vec![a0, ap.clone()], "0..2,2..4,4..6", b"t", 4).unwrap();
    let mut whole = one_machine(4);
    let first = [1u32, 9, 9];
    assert_eq!(
        generate(&mut split, &first, 2),
        generate(&mut whole, &first, 2)
    );

    proxy.kill();
    assert!(
        split.prefill_token(&[4, 4]).is_err(),
        "worker 1 is unreachable"
    );
    let _proxy = Proxy::start(TcpListener::bind(&ap).unwrap(), a1);
    let second = [2u32, 7, 1, 8];
    assert_eq!(
        generate(&mut split, &second, 3),
        generate(&mut whole, &second, 3)
    );
}

#[test]
fn a_silent_peer_does_not_hold_the_worker() {
    let (lw, aw) = listen();
    spawn_worker(lw, b"t");
    let _idle = std::net::TcpStream::connect(&aw).unwrap();
    let mut huge = std::net::TcpStream::connect(&aw).unwrap();
    std::io::Write::write_all(&mut huge, &(1u32 << 29).to_le_bytes()).unwrap();
    let mut split = mesh(vec![aw], "0..3,3..6", b"t", 4).unwrap();
    let mut whole = one_machine(4);
    let prompt = [3u32, 3, 3];
    assert_eq!(
        generate(&mut split, &prompt, 2),
        generate(&mut whole, &prompt, 2)
    );
}

#[test]
fn a_second_head_is_told_the_worker_is_busy() {
    let (lw, aw) = listen();
    spawn_worker(lw, b"t");
    let mut first = mesh(vec![aw.clone()], "0..3,3..6", b"t", 4).unwrap();
    let err = mesh(vec![aw], "0..3,3..6", b"t", 4).err().unwrap();
    assert!(err.to_string().contains("another head"), "{err}");
    let prompt = [6u32, 6];
    assert_eq!(generate(&mut first, &prompt, 2).len(), 2);
}

/// A checkpoint of byte tensors over two shards: `model.layers.{i}.w` of
/// `i + 1` bytes each, an embedding, an output head and a vision tower.
fn byte_checkpoint(dir: &std::path::Path) -> Checkpoint {
    use serde_json::{Map, Value, json};
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        br#"{"text_config": {"num_hidden_layers": 6}}"#,
    )
    .unwrap();
    let mut tensors: Vec<(String, Vec<u8>)> = (0..LAYERS)
        .map(|i| (format!("model.layers.{i}.w"), vec![i as u8 + 1; i + 1]))
        .collect();
    tensors.push(("model.embed_tokens.weight".into(), vec![9; 8]));
    tensors.push(("lm_head.weight".into(), vec![8; 8]));
    tensors.push(("model.vision_tower.patch.weight".into(), vec![7; 64]));
    let mut index = Map::new();
    for (k, chunk) in tensors.chunks(5).enumerate() {
        let file = format!("model-{k}.safetensors");
        let mut header = Map::new();
        header.insert("__metadata__".into(), json!({ "format": "mlx" }));
        let mut off = 0;
        for (name, bytes) in chunk {
            header.insert(
                name.clone(),
                json!({ "dtype": "U8", "shape": [bytes.len()], "data_offsets": [off, off + bytes.len()] }),
            );
            off += bytes.len();
            index.insert(name.clone(), json!(file));
        }
        let text = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = (text.len() as u64).to_le_bytes().to_vec();
        out.extend(text);
        for (_, bytes) in chunk {
            out.extend(bytes);
        }
        std::fs::write(dir.join(&file), out).unwrap();
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "weight_map": index })).unwrap(),
    )
    .unwrap();
    Checkpoint {
        n_layers: LAYERS,
        fingerprint: tachyon_mesh::plan::fingerprint(dir).unwrap(),
        sizes: tachyon_mesh::plan::layer_sizes(dir, LAYERS).unwrap(),
    }
}

/// Tensor names in the weight index of the folder a worker loaded from.
fn indexed(dir: &std::path::Path) -> Vec<String> {
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).unwrap())
            .unwrap();
    let mut names: Vec<String> = v["weight_map"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    names.sort();
    names
}

#[test]
fn a_worker_without_the_checkpoint_gets_its_layers_from_the_head() {
    use std::sync::Mutex;
    use tachyon_mesh::deliver::Cache;

    let scratch = std::env::temp_dir().join(format!("tachyon-mesh-deliver-{}", std::process::id()));
    let ckpt = byte_checkpoint(&scratch.join("head"));
    let cache_dir = scratch.join("cache");
    type Loads = Vec<(std::path::PathBuf, Range<usize>)>;
    let loads: Arc<Mutex<Loads>> = Arc::default();
    let (listener, addr) = listen();
    {
        let loads = Arc::clone(&loads);
        let cache = Cache::new(cache_dir.clone(), 1 << 20).unwrap();
        std::thread::spawn(move || {
            let cfg = WorkerConfig {
                token: b"t".to_vec(),
                info: WorkerInfo {
                    backend: "toy".into(),
                    host: "loopback".into(),
                    fingerprint: String::new(),
                    n_layers: 0,
                    span: None,
                    mem_bytes: 1000,
                    cache: false,
                },
                fixed_span: None,
                cache: Some(cache),
            };
            let _ = serve(listener, cfg, move |dir, span| {
                let dir = dir.ok_or_else(|| Error::InvalidConfig("no folder".into()))?;
                loads
                    .lock()
                    .unwrap()
                    .push((dir.to_path_buf(), span.clone()));
                Ok(Toy::new(span))
            });
        });
    }
    let head = |split: &str, dir: Option<std::path::PathBuf>| {
        let cfg = MeshConfig {
            peers: vec![addr.clone()],
            split: Some(tachyon_mesh::plan::parse_split(split, LAYERS).unwrap()),
            token: b"t".to_vec(),
            head_mem: 1000,
            balance: None,
            connect_timeout: Duration::from_secs(5),
            chunk: 3,
            dir,
        };
        connect(&ckpt, cfg, |span| Ok(Toy::new(span)))
    };
    let from = Some(scratch.join("head"));

    let e = head("0..3,3..6", None)
        .err()
        .expect("a head with no folder sends nothing");
    assert!(e.to_string().contains("sends no layers"), "{e}");

    let prompt = [3u32, 14, 15, 9, 26];
    let reference = generate(&mut one_machine(3), &prompt, 6);
    let mut split = head("0..3,3..6", from.clone()).unwrap();
    assert_eq!(generate(&mut split, &prompt, 6), reference);
    drop(split);
    let folder = cache_dir.join(&ckpt.fingerprint);
    assert_eq!(*loads.lock().unwrap(), [(folder.clone(), 3..6)]);
    assert_eq!(
        indexed(&folder),
        [
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.layers.3.w",
            "model.layers.4.w",
            "model.layers.5.w"
        ],
        "the span's layers and the shared tensors, no vision tower"
    );
    assert_eq!(
        std::fs::read(folder.join("config.json")).unwrap(),
        std::fs::read(scratch.join("head/config.json")).unwrap()
    );

    let layer = |i: usize| folder.join(format!("layer-{i:04}.safetensors"));
    let whole4 = std::fs::read(layer(4)).unwrap();
    std::fs::write(
        layer(4).with_extension("safetensors.part"),
        &whole4[..whole4.len() / 2],
    )
    .unwrap();
    std::fs::remove_file(layer(4)).unwrap();
    std::fs::write(
        layer(2).with_extension("safetensors.part"),
        b"not the head's bytes",
    )
    .unwrap();
    let kept3 = std::fs::metadata(layer(3)).unwrap().modified().unwrap();

    let e = head("0..2,2..6", from.clone())
        .err()
        .expect("a damaged part fails the load");
    assert!(e.to_string().contains("arrived damaged"), "{e}");
    let mut split = head("0..2,2..6", from).unwrap();
    assert_eq!(generate(&mut split, &prompt, 6), reference);
    assert_eq!(
        std::fs::read(layer(4)).unwrap(),
        whole4,
        "the interrupted part resumed"
    );
    assert_eq!(
        std::fs::metadata(layer(3)).unwrap().modified().unwrap(),
        kept3,
        "a part held is not sent again"
    );
    assert!(indexed(&folder).contains(&"model.layers.2.w".to_string()));
    assert_eq!(loads.lock().unwrap().last().unwrap().1, 2..6);
    drop(split);
    let _ = std::fs::remove_dir_all(&scratch);
}

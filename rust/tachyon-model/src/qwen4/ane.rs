//! GPU + ANE column split of the big dense projections in the PREFILL rows path (`TACHYON_ANE_PREFILL=1`).
//!
//! A projection `y = x @ W.T` of a chunk with exactly `S` rows (S from the model manifest, 1024 by default) is cut by output
//! column: the GPU runs the checkpoint's own 4-bit `qmm` on columns `[0, n_gpu)` while the Neural Engine (Core ML, fp16,
//! exact dequantised weights) runs columns `[n_gpu, N)`; the halves are concatenated. Which ops: GDN `in_proj_qkv` and
//! `in_proj_z` (one Core ML call, shared input), GDN `out_proj`, full-attention `q_proj` and `o_proj`.
//!
//! The ANE columns are NOT bit-identical to the GPU kernel (fp16 activations and weights). The GPU columns are. Decode,
//! K-row verification, short tails and every `S` outside the manifest stay on the GPU `qmm`. The path is a pure function of
//! `(op, S)`: nothing here looks at timing or readiness, and with the flag on all models are loaded (and checked against the
//! GPU) before the first prefill, or the load fails. An ANE row's value does not depend on the other rows or on the position
//! of the row in the chunk, so a prefix resumed on the chunk grid takes the same path as a cold run.
//!
//! Models come from `tools/ane/build_models.py` (see there); the bridge is `tools/ane/ane_bridge.swift`, opened with dlopen.
//! Flow per call (handoff "A"): produce the fp16 `[K, S]` input and the zeroed output buffer (one eval), queue the GPU half
//! (`async_eval`), run the Core ML call on a worker thread straight into the output buffer, join, build the lazy concat.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use tachyon_core::{DType, Error};
use tachyon_mlx::{Event, MlxArray, async_eval, concatenate, eval};

use super::config::Qwen4Config;
use tachyon_core::config::LayerType;

use super::layers::Mixer;
use super::model::Model;
use super::ops::reshape;
use super::weights::QuantLinear;

type R<T> = Result<T, Error>;

/// Dir name format version; the builder writes the same number into the manifest.
const BUILD_VERSION: u64 = 1;

fn err(msg: impl Into<String>) -> Error {
    Error::InvalidConfig(format!("ANE prefill: {}", msg.into()))
}

// ------------------------------------------------------------------ flag

static ON: AtomicBool = AtomicBool::new(false);

/// `TACHYON_ANE_PREFILL` is `1` / `true` / `on`.
pub fn flag_from_env() -> bool {
    std::env::var("TACHYON_ANE_PREFILL")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(false)
}

/// Runtime switch for benches and tests (the A/B of one process); the engine never calls it. Only has an effect on a model
/// that attached its ANE models.
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn is_enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

static EVENT_HANDOFF: AtomicBool = AtomicBool::new(false);

/// Handoff between the GPU stream and the Core ML worker: `false` (default) drains the GPU to produce the ANE input, `true`
/// uses `mx::Event`s so neither the model thread nor the GPU waits. Fixed per process.
pub fn set_event_handoff(on: bool) {
    EVENT_HANDOFF.store(on, Ordering::Relaxed);
}

pub fn event_handoff() -> bool {
    EVENT_HANDOFF.load(Ordering::Relaxed)
}

// ------------------------------------------------------------------ stats

#[derive(Clone, Copy, Default, Debug)]
pub struct AneStats {
    pub calls: u64,
    /// ms from the start of the call to the Core ML job being sent (input/output eval boundary)
    pub prep_ms: f64,
    /// ms the model thread waited for the Core ML result (GPU half runs meanwhile)
    pub wait_ms: f64,
    /// Core ML predict ms as measured on the worker
    pub predict_ms: f64,
}

static STATS: Mutex<AneStats> = Mutex::new(AneStats {
    calls: 0,
    prep_ms: 0.0,
    wait_ms: 0.0,
    predict_ms: 0.0,
});

pub fn take_stats() -> AneStats {
    std::mem::take(&mut *STATS.lock().unwrap())
}

// ------------------------------------------------------------------ dlopen bridge

unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type OpenFn = unsafe extern "C" fn(
    *const c_char,
    i32,
    i32,
    i32,
    i32,
    *mut f64,
    *mut c_char,
    i32,
) -> *mut c_void;
type RunIntoFn =
    unsafe extern "C" fn(*mut c_void, *const c_void, *const *mut c_void, *mut f64) -> i32;
type NumBlocksFn = unsafe extern "C" fn(*mut c_void) -> i32;
type BlockRowsFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type CloseFn = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct Lib {
    open: OpenFn,
    run_into: RunIntoFn,
    num_blocks: NumBlocksFn,
    block_rows: BlockRowsFn,
    close: CloseFn,
}

fn load_lib(path: &Path) -> R<Lib> {
    let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| err("bad lib path"))?;
    let h = unsafe { dlopen(c.as_ptr(), 2) };
    if h.is_null() {
        let e = unsafe { CStr::from_ptr(dlerror()) };
        return Err(err(format!(
            "dlopen {}: {}",
            path.display(),
            e.to_string_lossy()
        )));
    }
    let sym = |n: &str| -> R<*mut c_void> {
        let c = CString::new(n).unwrap();
        let p = unsafe { dlsym(h, c.as_ptr()) };
        if p.is_null() {
            Err(err(format!("{} lacks symbol {n}", path.display())))
        } else {
            Ok(p)
        }
    };
    unsafe {
        Ok(Lib {
            open: std::mem::transmute::<*mut c_void, OpenFn>(sym("ane_open")?),
            run_into: std::mem::transmute::<*mut c_void, RunIntoFn>(sym("ane_run_into")?),
            num_blocks: std::mem::transmute::<*mut c_void, NumBlocksFn>(sym("ane_num_blocks")?),
            block_rows: std::mem::transmute::<*mut c_void, BlockRowsFn>(sym("ane_block_rows")?),
            close: std::mem::transmute::<*mut c_void, CloseFn>(sym("ane_close")?),
        })
    }
}

/// The dlopen'd Core ML model handle, refcounted so a queued ANE job keeps it
/// open after the owning `Group` is dropped (model detach or shutdown).
struct GroupHandle {
    lib: Lib,
    h: usize,
}

impl Drop for GroupHandle {
    fn drop(&mut self) {
        unsafe { (self.lib.close)(self.h as *mut c_void) };
    }
}

enum Job {
    /// run now on raw addresses, reply on the result channel
    Sync { h: usize, x: usize, dst: Vec<usize> },
    /// wait for `ev_in` (the GPU produced `xt` and `dst`), run, signal `ev_out`; no reply
    Event {
        h: usize,
        x: usize,
        dst: Vec<usize>,
        ev_in: Arc<Event>,
        ev_out: Arc<Event>,
        /// Keeps the Core ML model open until this job has run.
        _keep: Arc<GroupHandle>,
    },
}

/// One worker thread runs every Core ML call (they are strictly sequential, one per projection group).
struct Runtime {
    lib: Lib,
    tx: Mutex<Sender<Job>>,
    rx: Mutex<Receiver<Result<f64, i32>>>,
}

static RUNTIME: OnceLock<Runtime> = OnceLock::new();

fn runtime(lib: Lib) -> &'static Runtime {
    RUNTIME.get_or_init(|| {
        let (tx, jrx) = channel::<Job>();
        let (dtx, rx) = channel::<Result<f64, i32>>();
        std::thread::Builder::new()
            .name("ane-worker".into())
            .spawn(move || {
                while let Ok(job) = jrx.recv() {
                    match job {
                        Job::Sync { h, x, dst } => {
                            let d: Vec<*mut c_void> = dst.iter().map(|p| *p as *mut c_void).collect();
                            let mut ms = 0.0f64;
                            let rc = unsafe { (lib.run_into)(h as *mut c_void, x as *const c_void, d.as_ptr(), &mut ms) };
                            let _ = dtx.send(if rc == 0 { Ok(ms) } else { Err(rc) });
                        }
                        Job::Event { h, x, dst, ev_in, ev_out, _keep } => {
                            let fatal = |what: &str| -> ! {
                                eprintln!("tachyon: ANE prefill: {what}; aborting (the GPU stream cannot be unblocked with valid data)");
                                std::process::abort()
                            };
                            if ev_in.wait_host().is_err() {
                                fatal("event wait failed");
                            }
                            let d: Vec<*mut c_void> = dst.iter().map(|p| *p as *mut c_void).collect();
                            let mut ms = 0.0f64;
                            let rc = unsafe { (lib.run_into)(h as *mut c_void, x as *const c_void, d.as_ptr(), &mut ms) };
                            if rc != 0 {
                                fatal(&format!("Core ML prediction failed (rc {rc})"));
                            }
                            if ev_out.signal_host().is_err() {
                                fatal("event signal failed");
                            }
                        }
                    }
                }
            })
            .expect("spawn ane-worker");
        Runtime { lib, tx: Mutex::new(tx), rx: Mutex::new(rx) }
    })
}

impl Runtime {
    fn run(&self, h: usize, x: usize, dst: Vec<usize>) -> R<f64> {
        let tx = self.tx.lock().unwrap();
        let rx = self.rx.lock().unwrap();
        tx.send(Job::Sync { h, x, dst })
            .map_err(|_| err("worker gone"))?;
        match rx.recv() {
            Ok(Ok(ms)) => Ok(ms),
            Ok(Err(rc)) => Err(err(format!("Core ML prediction failed (rc {rc})"))),
            Err(_) => Err(err("worker gone")),
        }
    }
}

impl Runtime {
    fn submit(&self, job: Job) -> R<()> {
        self.tx
            .lock()
            .unwrap()
            .send(job)
            .map_err(|_| err("worker gone"))
    }
}

// ------------------------------------------------------------------ groups

/// The GPU share of one projection: the leading `ng` output rows of the checkpoint's quantised weight.
struct GpuHalf {
    lin: QuantLinear,
}

struct Part {
    n: usize,
    ng: usize,
    gpu: Option<GpuHalf>,
}

/// One Core ML model: the ANE columns of one projection, or of two that share their input.
pub(crate) struct Group {
    handle: Arc<GroupHandle>,
    k: usize,
    s: usize,
    block_rows: Vec<usize>,
    rows: usize,
    parts: Vec<Part>,
}

fn slice_rows(a: &MlxArray, rows: usize) -> R<MlxArray> {
    let cols = a.shape()[1] as i32;
    let r = a
        .slice(&[0, 0], &[rows as i32, cols], &[1, 1])?
        .contiguous()?;
    r.eval()?;
    Ok(r)
}

impl GpuHalf {
    fn of(l: &QuantLinear, ng: usize) -> R<Self> {
        Ok(Self {
            lin: QuantLinear {
                weight: slice_rows(&l.weight, ng)?,
                scales: slice_rows(&l.scales, ng)?,
                biases: l.biases.as_ref().map(|b| slice_rows(b, ng)).transpose()?,
                group_size: l.group_size,
                bits: l.bits,
                mode: l.mode.clone(),
            },
        })
    }
}

impl Group {
    fn open(lib: Lib, path: &Path, entry: &Entry, lins: &[&QuantLinear]) -> R<Self> {
        let mut timings = [0f64; 3];
        let mut e = vec![0 as c_char; 1024];
        let cp = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe {
            (lib.open)(
                cp.as_ptr(),
                entry.k as i32,
                entry.s as i32,
                0,
                0,
                timings.as_mut_ptr(),
                e.as_mut_ptr(),
                1024,
            )
        };
        if h.is_null() {
            let m = unsafe { CStr::from_ptr(e.as_ptr()) };
            return Err(err(format!(
                "opening {}: {}",
                path.display(),
                m.to_string_lossy()
            )));
        }
        let nb = unsafe { (lib.num_blocks)(h) } as usize;
        let block_rows: Vec<usize> = (0..nb)
            .map(|i| unsafe { (lib.block_rows)(h, i as i32) } as usize)
            .collect();
        let rows: usize = block_rows.iter().sum();
        let mut g = Self {
            handle: Arc::new(GroupHandle { lib, h: h as usize }),
            k: entry.k,
            s: entry.s,
            block_rows,
            rows,
            parts: Vec::new(),
        };
        if rows != entry.ane_rows {
            return Err(err(format!(
                "{}: model has {rows} ANE rows, manifest says {}",
                path.display(),
                entry.ane_rows
            )));
        }
        for (i, l) in lins.iter().enumerate() {
            let (n, ng) = (entry.n[i], entry.n_gpu[i]);
            let w = l.weight.shape();
            if w[0] != n || w[1] * 8 != entry.k || ng > n || ng % 64 != 0 {
                return Err(err(format!(
                    "{}: tensor {i} is {:?}, manifest wants [{n}, {}] split at {ng}",
                    path.display(),
                    w,
                    entry.k / 8
                )));
            }
            g.parts.push(Part {
                n,
                ng,
                gpu: if ng > 0 {
                    Some(GpuHalf::of(l, ng)?)
                } else {
                    None
                },
            });
        }
        Ok(g)
    }

    /// Whether `x` (`[.., K]`) is a chunk of exactly this group's `S` rows.
    fn applies(&self, x: &MlxArray) -> bool {
        let shape = x.shape();
        shape.last() == Some(&self.k) && shape.iter().product::<usize>() == self.s * self.k
    }

    /// The hybrid outputs, one per part, each `[.., N]` in the input's dtype (bf16).
    fn forward(&self, rt: &Runtime, x: &MlxArray) -> R<Vec<MlxArray>> {
        let t0 = Instant::now();
        let shape = x.shape();
        let s = self.s;
        let x2 = reshape(x, &[s, self.k])?;
        let xt = x2.astype(DType::F16)?.transpose(&[1, 0])?.contiguous()?;
        let dst = MlxArray::zeros(&[self.rows, s], DType::F16)?;
        let yg: Vec<Option<MlxArray>> = self
            .parts
            .iter()
            .map(|p| p.gpu.as_ref().map(|g| g.lin.forward(&x2)).transpose())
            .collect::<R<_>>()?;
        let refs: Vec<&MlxArray> = yg.iter().flatten().collect();
        let mut offs = Vec::with_capacity(self.block_rows.len());
        let mut off = 0usize;
        for &r in &self.block_rows {
            offs.push(off * s * 2);
            off += r;
        }
        let mut dst_w;
        let _xt_w;
        let mut pending_job = None;
        if event_handoff() {
            // No drain: the producers are submitted, a signal is queued behind them, the GPU half follows, and the stream is
            // told to wait for the worker's signal before anything that reads `dst`. The model thread never blocks.
            let (ev_in, ev_out) = (Arc::new(Event::new()?), Arc::new(Event::new()?));
            let mut sig = ev_in.signal_after(&[&xt, &dst])?;
            let dst_s = sig.pop().ok_or_else(|| err("signal node"))?;
            let xt_s = sig.pop().ok_or_else(|| err("signal node"))?;
            async_eval(&[&xt_s, &dst_s])?;
            if !refs.is_empty() {
                async_eval(&refs)?;
            }
            let base = dst_s.buffer_id()? as usize;
            let ptrs: Vec<usize> = offs.iter().map(|o| base + o).collect();
            // Defer the handoff until the whole lazy output graph is built:
            // the returned arrays keep `xt` and `dst` alive, so a failure
            // while building them must not leave a queued job on freed memory.
            pending_job = Some(Job::Event {
                h: self.handle.h,
                x: xt_s.buffer_id()? as usize,
                dst: ptrs,
                ev_in,
                ev_out: ev_out.clone(),
                _keep: Arc::clone(&self.handle),
            });
            let mut w = ev_out.wait_before(&[&xt_s, &dst_s])?;
            dst_w = w.pop().ok_or_else(|| err("wait node"))?;
            _xt_w = w.pop().ok_or_else(|| err("wait node"))?;
            // The worker reads `xt`'s raw buffer after `ev_out` is signaled.
            // Make the downstream graph depend on that array so the buffer
            // cannot be recycled before the wait node's consumer runs (which
            // is after the worker signaled `ev_out`).
            dst_w = tachyon_mlx::depends(&[&dst_w], &[&xt])?
                .pop()
                .ok_or_else(|| err("depends node"))?;
            STATS.lock().unwrap().calls += 1;
        } else {
            // One eval boundary produces the Core ML input and the output buffer; then the GPU half is queued.
            eval(&[xt.try_clone()?, dst.try_clone()?])?;
            if !refs.is_empty() {
                async_eval(&refs)?;
            }
            let base = dst.buffer_id()? as usize;
            let ptrs: Vec<usize> = offs.iter().map(|o| base + o).collect();
            let t1 = Instant::now();
            let ms = rt.run(self.handle.h, xt.buffer_id()? as usize, ptrs)?;
            let t2 = Instant::now();
            let mut st = STATS.lock().unwrap();
            st.calls += 1;
            st.prep_ms += (t1 - t0).as_secs_f64() * 1e3;
            st.wait_ms += (t2 - t1).as_secs_f64() * 1e3;
            st.predict_ms += ms;
            dst_w = dst;
        }
        let ya = dst_w.transpose(&[1, 0])?.astype(DType::BF16)?;
        let mut out = Vec::with_capacity(self.parts.len());
        let mut col = 0usize;
        let lead = &shape[..shape.len() - 1];
        for (p, g) in self.parts.iter().zip(&yg) {
            let na = p.n - p.ng;
            let half = ya.slice(&[0, col as i32], &[s as i32, (col + na) as i32], &[1, 1])?;
            col += na;
            let full = match g {
                Some(g) => concatenate(&[g, &half], 1)?,
                None => half,
            };
            let mut os: Vec<usize> = lead.to_vec();
            os.push(p.n);
            out.push(reshape(&full, &os)?);
        }
        if let Some(job) = pending_job {
            rt.submit(job)?;
        }
        Ok(out)
    }
}

/// The ANE groups of one layer, by compiled row count.
#[derive(Default)]
pub(crate) struct LayerAne {
    /// GDN: `in_proj_qkv` + `in_proj_z`; full attention: `q_proj`
    first: HashMap<usize, Group>,
    /// GDN: `out_proj`; full attention: `o_proj`
    second: HashMap<usize, Group>,
}

impl LayerAne {
    fn find<'a>(map: &'a HashMap<usize, Group>, x: &MlxArray) -> Option<&'a Group> {
        if !is_enabled() {
            return None;
        }
        let shape = x.shape();
        let k = *shape.last()?;
        let m = shape.iter().product::<usize>() / k.max(1);
        map.get(&m).filter(|g| g.applies(x))
    }

    /// GDN `(qkv, z)` for a chunk of a compiled size, else `None` (the caller runs the GPU kernels).
    pub(crate) fn qkv_z(&self, x: &MlxArray) -> R<Option<(MlxArray, MlxArray)>> {
        let Some(g) = Self::find(&self.first, x) else {
            return Ok(None);
        };
        let mut v = g.forward(runtime_of(g), x)?;
        let z = v.pop().unwrap();
        let qkv = v.pop().unwrap();
        Ok(Some((qkv, z)))
    }

    /// One projection (`out_proj`, `q_proj`, `o_proj`) of a compiled size.
    pub(crate) fn single(&self, second: bool, x: &MlxArray) -> R<Option<MlxArray>> {
        let map = if second { &self.second } else { &self.first };
        let Some(g) = Self::find(map, x) else {
            return Ok(None);
        };
        Ok(g.forward(runtime_of(g), x)?.pop())
    }
}

fn runtime_of(_g: &Group) -> &'static Runtime {
    RUNTIME.get().expect("ANE runtime exists once a group does")
}

// ------------------------------------------------------------------ manifest

struct Entry {
    layer: usize,
    op: String,
    s: usize,
    file: String,
    k: usize,
    n: Vec<usize>,
    n_gpu: Vec<usize>,
    ane_rows: usize,
}

struct Manifest {
    ident: String,
    pct: u64,
    s: Vec<usize>,
    entries: Vec<Entry>,
}

fn fnv(data: &[u8], mut h: u64) -> u64 {
    for &b in data {
        h = (h ^ b as u64).wrapping_mul(0x100000001B3);
    }
    h
}

/// FNV-1a 64 over `model.safetensors.index.json` then `name:size\n` of every sorted `*.safetensors` shard (tools/ane/ckpt.py).
fn checkpoint_identity(dir: &Path) -> R<u64> {
    let idx = std::fs::read(dir.join("model.safetensors.index.json"))
        .map_err(|e| err(format!("weight index: {e}")))?;
    let mut h = fnv(&idx, 0xCBF29CE484222325);
    let mut shards: Vec<(String, u64)> = std::fs::read_dir(dir)
        .map_err(|e| err(format!("{}: {e}", dir.display())))?
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_str()?.to_string();
            n.ends_with(".safetensors")
                .then(|| (n, e.metadata().map_or(0, |m| m.len())))
        })
        .collect();
    shards.sort();
    for (n, sz) in shards {
        h = fnv(format!("{n}:{sz}\n").as_bytes(), h);
    }
    Ok(h)
}

fn parse_manifest(path: &Path) -> R<Manifest> {
    let v: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path).map_err(|e| err(format!("{}: {e}", path.display())))?,
    )
    .map_err(|e| err(format!("{}: {e}", path.display())))?;
    let u = |v: &serde_json::Value| v.as_u64().map(|x| x as usize);
    let bad = || err(format!("{}: malformed manifest", path.display()));
    if v["version"].as_u64() != Some(BUILD_VERSION) {
        return Err(err(format!(
            "{}: manifest version {:?}, this engine wants {BUILD_VERSION}; rebuild the models",
            path.display(),
            v["version"]
        )));
    }
    let list =
        |a: &serde_json::Value| -> Option<Vec<usize>> { a.as_array()?.iter().map(u).collect() };
    let mut entries = Vec::new();
    for m in v["models"].as_array().ok_or_else(bad)? {
        entries.push(Entry {
            layer: u(&m["layer"]).ok_or_else(bad)?,
            op: m["op"].as_str().ok_or_else(bad)?.to_string(),
            s: u(&m["s"]).ok_or_else(bad)?,
            file: m["file"].as_str().ok_or_else(bad)?.to_string(),
            k: u(&m["k"]).ok_or_else(bad)?,
            n: list(&m["n"]).ok_or_else(bad)?,
            n_gpu: list(&m["n_gpu"]).ok_or_else(bad)?,
            ane_rows: u(&m["ane_rows"]).ok_or_else(bad)?,
        });
    }
    Ok(Manifest {
        ident: v["ckpt_identity"].as_str().ok_or_else(bad)?.to_string(),
        pct: v["ratio_pct"].as_u64().ok_or_else(bad)?,
        s: list(&v["s"]).ok_or_else(bad)?,
        entries,
    })
}

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
}

fn env_list(name: &str, default: &[usize]) -> R<Vec<usize>> {
    match std::env::var(name) {
        Ok(v) if !v.trim().is_empty() => {
            let mut l: Vec<usize> = v
                .split(',')
                .map(|x| {
                    x.trim()
                        .parse::<usize>()
                        .map_err(|_| err(format!("{name}={v:?}")))
                })
                .collect::<R<_>>()?;
            l.sort();
            Ok(l)
        }
        _ => Ok(default.to_vec()),
    }
}

fn model_dir(ckpt: &Path, ident: u64) -> R<PathBuf> {
    if let Some(d) = std::env::var_os("TACHYON_ANE_DIR").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(d));
    }
    let pct = match std::env::var("TACHYON_ANE_RATIO") {
        Ok(v) if !v.trim().is_empty() => (v
            .trim()
            .parse::<f64>()
            .map_err(|_| err(format!("TACHYON_ANE_RATIO={v:?}")))?
            * 100.0)
            .round() as u64,
        _ => 45,
    };
    let ss = env_list("TACHYON_ANE_S", &[1024])?;
    let _ = ckpt;
    Ok(home().join(".cache/tachyon/ane").join(format!(
        "{ident:016x}-r{pct:03}-s{}",
        ss.iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join("_")
    )))
}

/// The bridge library next to the models (`tools/ane/build_models.py` copies it there), else in `~/.cache/tachyon/ane`.
fn lib_path(dir: &Path) -> R<PathBuf> {
    let name = "libane_bridge.dylib";
    let candidates = [dir.join(name), home().join(".cache/tachyon/ane").join(name)];
    candidates
        .iter()
        .find(|p| p.exists())
        .cloned()
        .ok_or_else(|| {
            err(format!(
                "no {name} in {} (tools/ane/build_bridge.sh, then tools/ane/build_models.py)",
                dir.display()
            ))
        })
}

// ------------------------------------------------------------------ attach

#[derive(Clone, Debug, Default)]
pub struct AneInfo {
    pub dir: PathBuf,
    pub models: usize,
    pub s: Vec<usize>,
    pub ratio_pct: u64,
    pub load_ms: f64,
    pub check_ms: f64,
    /// worst relative RMS error of the hybrid output against the GPU kernel on the load-time check
    pub check_rel_rms: f64,
}

/// Relative RMS error bound of the load-time check (hybrid vs full GPU `qmm`, random input).
const CHECK_REL_RMS: f64 = 4e-3;

impl Model {
    pub fn ane_attached(&self) -> bool {
        self.layers.iter().any(|l| match &l.mixer {
            Mixer::Linear(g) => g.ane.is_some(),
            Mixer::Full(a) => a.ane.is_some(),
        })
    }

    /// Drop the ANE models (the GPU kernels run everything again); also what a weight rewrite must do.
    pub fn detach_ane(&mut self) {
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Linear(g) => g.ane = None,
                Mixer::Full(a) => a.ane = None,
            }
        }
    }

    /// Load every ANE model of the manifest synchronously and check each against the GPU kernel. Errors (missing library or
    /// models, a manifest that does not match this checkpoint, a model that disagrees with the GPU) are fatal for the load;
    /// there is no GPU fallback. Switches the path on.
    pub fn attach_ane(&mut self, ckpt: &Path) -> R<AneInfo> {
        let t0 = Instant::now();
        let ident = checkpoint_identity(ckpt)?;
        let dir = model_dir(ckpt, ident)?;
        let man = parse_manifest(&dir.join("manifest.json"))
            .map_err(|e| err(format!("{e} (build with tools/ane/build_models.py)")))?;
        if man.ident != format!("{ident:016x}") {
            return Err(err(format!(
                "{} was built for checkpoint {} but {} is {ident:016x}",
                dir.display(),
                man.ident,
                ckpt.display()
            )));
        }
        let lib = load_lib(&lib_path(&dir)?)?;
        let rt = runtime(lib);
        let _ = rt.lib;
        let cfg: &Qwen4Config = &self.cfg;
        if man.entries.is_empty() {
            return Err(err("manifest lists no models"));
        }
        let mut info = AneInfo {
            dir: dir.clone(),
            s: man.s.clone(),
            ratio_pct: man.pct,
            ..Default::default()
        };
        let mut layer_ane: HashMap<usize, LayerAne> = HashMap::new();
        for e in &man.entries {
            let layer = self
                .layers
                .get(e.layer)
                .ok_or_else(|| err(format!("manifest layer {} out of range", e.layer)))?;
            let path = dir.join(&e.file);
            if !path.exists() {
                return Err(err(format!("missing model {}", path.display())));
            }
            let lt = cfg.layer_types.get(e.layer).copied();
            let (second, lins): (bool, Vec<&QuantLinear>) = match (&layer.mixer, e.op.as_str(), lt)
            {
                (Mixer::Linear(g), "qkvz", Some(LayerType::LinearAttention)) => {
                    (false, vec![&g.in_proj_qkv, &g.in_proj_z])
                }
                (Mixer::Linear(g), "out", Some(LayerType::LinearAttention)) => {
                    (true, vec![&g.out_proj])
                }
                (Mixer::Full(a), "q", Some(LayerType::FullAttention)) => (false, vec![&a.q_proj]),
                (Mixer::Full(a), "o", Some(LayerType::FullAttention)) => (true, vec![&a.o_proj]),
                _ => {
                    return Err(err(format!(
                        "manifest op {} does not fit layer {}",
                        e.op, e.layer
                    )));
                }
            };
            if e.n.len() != lins.len() || e.n_gpu.len() != lins.len() {
                return Err(err(format!(
                    "manifest entry {} has the wrong tensor count",
                    e.file
                )));
            }
            let g = Group::open(lib, &path, e, &lins)?;
            let la = layer_ane.entry(e.layer).or_default();
            let map = if second {
                &mut la.second
            } else {
                &mut la.first
            };
            if map.insert(e.s, g).is_some() {
                return Err(err(format!(
                    "manifest lists {} twice for layer {}",
                    e.op, e.layer
                )));
            }
            info.models += 1;
        }
        info.load_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Check every group against the GPU kernel before the path is on.
        let t1 = Instant::now();
        set_enabled(true);
        for (li, la) in &layer_ane {
            for (second, map) in [(false, &la.first), (true, &la.second)] {
                for (s, g) in map {
                    let worst = self.check_group(*li, second, *s, g, rt)?;
                    info.check_rel_rms = info.check_rel_rms.max(worst);
                }
            }
        }
        info.check_ms = t1.elapsed().as_secs_f64() * 1e3;
        let _ = take_stats();
        for (li, la) in layer_ane {
            match &mut self.layers[li].mixer {
                Mixer::Linear(g) => g.ane = Some(Box::new(la)),
                Mixer::Full(a) => a.ane = Some(Box::new(la)),
            }
        }
        Ok(info)
    }

    fn check_group(&self, li: usize, second: bool, s: usize, g: &Group, rt: &Runtime) -> R<f64> {
        let lins: Vec<&QuantLinear> = match (&self.layers[li].mixer, second) {
            (Mixer::Linear(l), false) => vec![&l.in_proj_qkv, &l.in_proj_z],
            (Mixer::Linear(l), true) => vec![&l.out_proj],
            (Mixer::Full(a), false) => vec![&a.q_proj],
            (Mixer::Full(a), true) => vec![&a.o_proj],
        };
        let mut seed = 0x9E3779B97F4A7C15u64 ^ (li as u64) << 8 ^ s as u64 ^ second as u64;
        let vals: Vec<f32> = (0..s * g.k)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 1.7
            })
            .collect();
        let x = MlxArray::from_f32(&[1, s, g.k], &vals)?.astype(DType::BF16)?;
        check_outputs(g, rt, &x, &lins, li)
    }
}

fn check_outputs(
    g: &Group,
    rt: &Runtime,
    x: &MlxArray,
    lins: &[&QuantLinear],
    li: usize,
) -> R<f64> {
    let s = g.s;
    let x = x.try_clone()?;
    {
        let hy = g.forward(rt, &x)?;
        let mut worst = 0f64;
        for (p, (l, h)) in lins.iter().zip(&hy).enumerate() {
            let full = l.forward(&x)?;
            let ng = g.parts[p].ng;
            let n = g.parts[p].n;
            let a = full.astype(DType::F32)?.reshape(&[s as i64, n as i64])?;
            let b = h.astype(DType::F32)?.reshape(&[s as i64, n as i64])?;
            if ng > 0 {
                let ga = a.slice(&[0, 0], &[s as i32, ng as i32], &[1, 1])?;
                let gb = b.slice(&[0, 0], &[s as i32, ng as i32], &[1, 1])?;
                let d = scalar(&ga.subtract(&gb)?.abs()?.sum(&[0, 1], false)?)?;
                if d != 0.0 {
                    return Err(err(format!(
                        "layer {li}: GPU columns of the hybrid differ from the GPU kernel by {d}"
                    )));
                }
            }
            let d = a.subtract(&b)?;
            let num = scalar(&d.multiply(&d)?.sum(&[0, 1], false)?)?;
            let den = scalar(&a.multiply(&a)?.sum(&[0, 1], false)?)?;
            let rel = (num / den.max(1e-30)).sqrt();
            if !(rel <= CHECK_REL_RMS) {
                return Err(err(format!(
                    "layer {li} {} tensor {p}: hybrid output deviates from the GPU kernel (relative rms {rel:.3e} > {CHECK_REL_RMS:.0e}); stale or wrong models?",
                    if g.parts.len() == 2 {
                        "first"
                    } else {
                        "single"
                    }
                )));
            }
            worst = worst.max(rel);
        }
        Ok(worst)
    }
}

fn scalar(a: &MlxArray) -> R<f64> {
    let v = a.to_vec_f32()?;
    Ok(v[0] as f64)
}

/// Smoke test of one compiled model against the GPU kernel without a `Model`: `lins` are the projections the model covers (in
/// manifest order). Returns the worst relative rms error; errors as `attach_ane` would.
pub fn smoke_group(
    lib: &Path,
    model: &Path,
    s: usize,
    k: usize,
    n: &[usize],
    n_gpu: &[usize],
    lins: &[&QuantLinear],
) -> R<f64> {
    let lib = load_lib(lib)?;
    let rt = runtime(lib);
    let entry = Entry {
        layer: 0,
        op: String::new(),
        s,
        file: String::new(),
        k,
        n: n.to_vec(),
        n_gpu: n_gpu.to_vec(),
        ane_rows: n.iter().zip(n_gpu).map(|(a, b)| a - b).sum(),
    };
    let g = Group::open(lib, model, &entry, lins)?;
    set_enabled(true);
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let vals: Vec<f32> = (0..s * k)
        .map(|_| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 1.7
        })
        .collect();
    let x = MlxArray::from_f32(&[1, s, k], &vals)?.astype(DType::BF16)?;
    let reps: usize = std::env::var("ANE_SMOKE_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut worst = 0.0f64;
    for _ in 0..reps {
        worst = worst.max(check_outputs(&g, rt, &x, lins, 0)?);
    }
    Ok(worst)
}

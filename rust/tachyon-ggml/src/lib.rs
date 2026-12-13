//! On-device inference for the phone app through llama.cpp/ggml, linked
//! statically. On Android the CPU path uses KleidiAI kernels, picked at run
//! time for the CPU's features (dot product, i8mm, SME), and the GPU path the
//! OpenCL backend with Adreno kernels; `libOpenCL.so` is opened at run time,
//! so a phone without it still gets the CPU. With the `hexagon` feature the
//! Hexagon NPU of Snapdragon phones is a third device, `HTP0`, once
//! [`enable_npu`] has set it up.
//!
//! One [`Engine`] holds a model and one context. It keeps the tokens already
//! in the context and evaluates only what a new prompt adds to them.

use std::ffi::{CStr, CString, c_char};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::Once;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

mod chat;
pub use chat::{Message, Split, chatml};

#[repr(C)]
struct Raw {
    _p: [u8; 0],
}

unsafe extern "C" {
    fn tg_init(verbose: i32);
    fn tg_devices(buf: *mut c_char, cap: i32) -> i32;
    fn tg_system_info() -> *const c_char;
    fn tg_probe(path: *const c_char, buf: *mut c_char, cap: i32) -> i32;
    fn tg_load(
        path: *const c_char,
        device: *const c_char,
        n_ctx: i32,
        n_batch: i32,
        n_threads: i32,
        flash_attn: i32,
        err: *mut c_char,
        err_cap: usize,
    ) -> *mut Raw;
    fn tg_free(e: *mut Raw);
    fn tg_set_abort(e: *mut Raw, flag: *const i32);
    fn tg_n_ctx(e: *const Raw) -> i32;
    fn tg_info(e: *const Raw, buf: *mut c_char, cap: i32) -> i32;
    fn tg_tokenize(
        e: *const Raw,
        text: *const c_char,
        len: i32,
        add_special: i32,
        parse_special: i32,
        out: *mut i32,
        cap: i32,
    ) -> i32;
    fn tg_piece(e: *const Raw, token: i32, buf: *mut c_char, cap: i32) -> i32;
    fn tg_is_eog(e: *const Raw, token: i32) -> i32;
    fn tg_eval(e: *mut Raw, tokens: *const i32, n: i32, pos: i32) -> i32;
    fn tg_trim(e: *mut Raw, pos: i32) -> i32;
    fn tg_warmup(e: *mut Raw) -> i32;
    fn tg_copy_state(src: *mut Raw, dst: *mut Raw) -> i32;
    fn tg_sampler(e: *mut Raw, temp: f32, top_p: f32, top_k: i32, min_p: f32, seed: u32);
    fn tg_sample(e: *mut Raw) -> i32;
    fn tg_template(
        e: *const Raw,
        roles: *const *const c_char,
        contents: *const *const c_char,
        n: i32,
        add_assistant: i32,
        buf: *mut c_char,
        cap: i32,
    ) -> i32;
}

#[cfg(target_os = "android")]
unsafe extern "C" {
    fn tg_opencl_loaded() -> i32;
}

#[cfg(tg_npu)]
unsafe extern "C" {
    fn tg_npu_arch() -> i32;
    fn tg_npu_register(err: *mut c_char, err_cap: usize) -> i32;
}

fn text_of(mut fill: impl FnMut(*mut c_char, i32) -> i32) -> Option<String> {
    let mut cap = 4096;
    loop {
        let mut buf = vec![0u8; cap as usize];
        let n = fill(buf.as_mut_ptr().cast(), cap);
        if n == i32::MIN {
            return None;
        }
        if n < 0 {
            cap = -n + 1;
            continue;
        }
        buf.truncate(n as usize);
        return Some(String::from_utf8_lossy(&buf).into_owned());
    }
}

/// Loads the ggml backends once per process; `verbose` passes llama.cpp's
/// debug log to stderr.
pub fn init(verbose: bool) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe { tg_init(verbose as i32) });
}

/// Where the OpenCL backend keeps compiled kernels between runs; without it
/// every start compiles them again, which takes most of a minute on a
/// phone. Call before anything else in this crate.
pub fn set_kernel_cache(dir: &Path) {
    let _ = std::fs::create_dir_all(dir);
    unsafe { std::env::set_var("GGML_OPENCL_KERNEL_CACHE_DIR", dir) };
}

mod htp {
    include!(concat!(env!("OUT_DIR"), "/htp.rs"));
}

/// Whether this build carries the Hexagon NPU backend.
pub const NPU_BUILT: bool = !htp::HTP.is_empty();

fn htp_library(arch: u32) -> Option<(&'static str, &'static [u8])> {
    let name = format!("libggml-htp-v{arch}.so");
    htp::HTP.iter().find(|(n, _)| *n == name).copied()
}

/// The Hexagon version of this phone's NPU, such as 81, when this build has
/// the NPU library for it. Asks the driver, without opening a session.
pub fn npu_arch() -> Option<u32> {
    static ARCH: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ARCH.get_or_init(|| {
        #[cfg(tg_npu)]
        {
            init(false);
            let arch = unsafe { tg_npu_arch() };
            (arch > 0 && htp_library(arch as u32).is_some()).then_some(arch as u32)
        }
        #[cfg(not(tg_npu))]
        {
            None
        }
    })
}

/// The device name the NPU gets once [`enable_npu`] has set it up.
pub const NPU_DEVICE: &str = "HTP0";

/// Sets up the Hexagon NPU as the device [`NPU_DEVICE`]: writes the library
/// that runs on the NPU into `dir`, which the NPU loads it from, and opens a
/// session. Only the first call does the work; later calls return its
/// result. The session stays open until the app exits.
pub fn enable_npu(dir: &Path) -> Result<(), String> {
    static RESULT: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
    RESULT
        .get_or_init(|| {
            let arch =
                npu_arch().ok_or("this phone has no Hexagon NPU that this build supports")?;
            let (name, bytes) = htp_library(arch).ok_or("no NPU library for this phone")?;
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
            let path = dir.join(name);
            if std::fs::read(&path).ok().as_deref() != Some(bytes) {
                let tmp = dir.join(format!("{name}.tmp"));
                std::fs::write(&tmp, bytes)
                    .and_then(|_| std::fs::rename(&tmp, &path))
                    .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            }
            unsafe { std::env::set_var("GGML_HEXAGON_LIBHTP_DIR", dir) };
            register_npu()
        })
        .clone()
}

#[cfg(tg_npu)]
fn register_npu() -> Result<(), String> {
    let mut err = vec![0u8; 512];
    if unsafe { tg_npu_register(err.as_mut_ptr().cast(), err.len()) } == 1 {
        Ok(())
    } else {
        Err(CStr::from_bytes_until_nul(&err)
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default())
    }
}

#[cfg(not(tg_npu))]
fn register_npu() -> Result<(), String> {
    Err("this build has no NPU backend".into())
}

/// Whether the vendor OpenCL driver could be opened (always false off Android).
pub fn opencl_loaded() -> bool {
    #[cfg(target_os = "android")]
    {
        unsafe { tg_opencl_loaded() != 0 }
    }
    #[cfg(not(target_os = "android"))]
    {
        false
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// The ggml name, for example `CPU` or `GPUOpenCL`.
    pub name: String,
    /// `cpu`, `gpu`, `igpu`, `npu`, `accel` or `other`.
    pub kind: String,
    pub description: String,
}

/// The compute devices ggml found, CPU included.
pub fn devices() -> Vec<Device> {
    init(false);
    let text = text_of(|b, c| unsafe { tg_devices(b, c) }).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let mut f = l.splitn(3, '\t');
            let name = f.next()?.to_string();
            let kind = f.next()?;
            let kind = if name.starts_with("HTP") { "npu" } else { kind }.to_string();
            Some(Device {
                name,
                kind,
                description: f.next().unwrap_or("").to_string(),
            })
        })
        .collect()
}

/// Whether this CPU has the instructions the library was built for; calling
/// into ggml on a CPU without them would stop the app with SIGILL.
pub fn cpu_check() -> Result<(), String> {
    #[cfg(all(target_os = "android", target_arch = "aarch64"))]
    {
        unsafe extern "C" {
            fn getauxval(kind: std::ffi::c_ulong) -> std::ffi::c_ulong;
        }
        let hwcap = unsafe { getauxval(16) } as u64;
        let hwcap2 = unsafe { getauxval(26) } as u64;
        let arch = env!("TACHYON_GGML_ARM_ARCH");
        let features = [
            ("dotprod", hwcap & (1 << 20) != 0),
            ("fp16", hwcap & (1 << 10) != 0),
            ("i8mm", hwcap2 & (1 << 13) != 0),
            ("bf16", hwcap2 & (1 << 14) != 0),
        ];
        let missing: Vec<&str> = features
            .iter()
            .filter(|(f, have)| !have && arch.contains(&format!("+{f}")))
            .map(|(f, _)| *f)
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "This phone's CPU lacks {} that this build needs ({arch}); on-device mode needs an Armv8.2 CPU with dot product instructions, such as Snapdragon 855 or newer.",
                missing.join(" and ")
            ));
        }
    }
    Ok(())
}

/// llama.cpp's line about the CPU features it was built with and found.
pub fn system_info() -> String {
    init(false);
    unsafe { CStr::from_ptr(tg_system_info()) }
        .to_string_lossy()
        .into_owned()
}

/// What a GGUF file says about itself, read without loading its tensors.
#[derive(Clone, Debug)]
pub struct Probe {
    pub architecture: String,
    pub name: String,
    pub tensors: u64,
    pub chat_template: String,
}

impl Probe {
    /// Qwen-style ChatML with `<think>` blocks.
    pub fn chatml(&self) -> bool {
        self.chat_template.contains("<|im_start|>")
    }
}

pub fn probe(path: &Path) -> Result<Probe, String> {
    init(false);
    let c = cpath(path)?;
    let text = text_of(|b, cap| unsafe { tg_probe(c.as_ptr(), b, cap) })
        .ok_or_else(|| format!("{} is not a readable GGUF file", path.display()))?;
    let mut f = text.splitn(4, '\t');
    let architecture = f.next().unwrap_or("").to_string();
    if architecture.is_empty() {
        return Err(format!("{} has no general.architecture", path.display()));
    }
    Ok(Probe {
        architecture,
        name: f.next().unwrap_or("").to_string(),
        tensors: f.next().and_then(|t| t.parse().ok()).unwrap_or(0),
        chat_template: f.next().unwrap_or("").to_string(),
    })
}

fn cpath(path: &Path) -> Result<CString, String> {
    CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| format!("bad path {}", path.display()))
}

#[derive(Clone, Debug)]
pub struct Options {
    /// A ggml device name; `None` or `CPU` keeps every layer on the CPU.
    pub device: Option<String>,
    pub context: u32,
    pub batch: u32,
    pub threads: u32,
    /// `None` lets llama.cpp decide.
    pub flash_attention: Option<bool>,
    /// Runs a short batch and one step at load, so the first answer does
    /// not pay for the backend's lazy setup.
    pub warmup: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            device: None,
            context: 8192,
            batch: 512,
            threads: 6,
            flash_attention: Some(true),
            warmup: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Sampling {
    /// Zero or below picks the most likely token.
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: u32,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub description: String,
    pub bytes: u64,
    pub params: u64,
    pub device: String,
    pub context: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    /// Prompt tokens already in the context from the previous turn.
    pub reused: usize,
    pub generated: usize,
    pub prefill: Duration,
    /// From the start of the request to the first generated token.
    pub ttft: Option<Duration>,
    /// From the first generated token to the last.
    pub decode: Duration,
    /// Stopped by [`Engine::stopper`] or by the callback.
    pub stopped: bool,
    /// The prompt went through the [`Prefill`] context.
    pub prefill_device: Option<String>,
    /// Ended because the context is full.
    pub truncated: bool,
}

impl Stats {
    pub fn prefill_tps(&self) -> Option<f64> {
        let n = self.prompt_tokens - self.reused;
        (n > 0 && !self.prefill.is_zero()).then(|| n as f64 / self.prefill.as_secs_f64())
    }

    pub fn decode_tps(&self) -> Option<f64> {
        (self.generated > 1 && !self.decode.is_zero())
            .then(|| (self.generated - 1) as f64 / self.decode.as_secs_f64())
    }
}

fn load_raw(path: &Path, opts: &Options) -> Result<NonNull<Raw>, String> {
    init(false);
    let c = cpath(path)?;
    let device = match opts.device.as_deref().filter(|d| !d.is_empty()) {
        Some(d) => {
            Some(CString::new(d).map_err(|_| "device name contains a NUL byte".to_string())?)
        }
        None => None,
    };
    let mut err = vec![0u8; 512];
    let fa = match opts.flash_attention {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    let raw = unsafe {
        tg_load(
            c.as_ptr(),
            device.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()),
            opts.context as i32,
            opts.batch as i32,
            opts.threads as i32,
            fa,
            err.as_mut_ptr().cast(),
            err.len(),
        )
    };
    let Some(raw) = NonNull::new(raw) else {
        let msg = CStr::from_bytes_until_nul(&err)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(if msg.is_empty() {
            "cannot load the model".into()
        } else {
            msg
        });
    };
    if opts.warmup && unsafe { tg_warmup(raw.as_ptr()) } != 0 {
        unsafe { tg_free(raw.as_ptr()) };
        return Err("the model failed its first run on this device".into());
    }
    Ok(raw)
}

/// A second copy of the model on another device that only reads prompts:
/// a GPU takes long prompts several times faster than the CPU, while the CPU
/// generates faster. [`Engine::set_prefill`] hands it to an engine, which
/// moves the sequence state over and back around each long prompt.
pub struct Prefill {
    raw: NonNull<Raw>,
    pub device: String,
}

unsafe impl Send for Prefill {}

impl Drop for Prefill {
    fn drop(&mut self) {
        unsafe { tg_free(self.raw.as_ptr()) }
    }
}

impl Prefill {
    /// Loads with the same context size, batch and flash attention as the
    /// engine it will serve; the state only moves between equal layouts.
    pub fn load(path: &Path, opts: &Options) -> Result<Self, String> {
        let raw = load_raw(path, opts)?;
        Ok(Self {
            raw,
            device: opts.device.clone().unwrap_or_else(|| "CPU".into()),
        })
    }
}

pub struct Engine {
    raw: NonNull<Raw>,
    prefill: Option<(Prefill, usize)>,
    stop: Arc<AtomicI32>,
    cached: Vec<i32>,
    /// The text the cached tokens came from, while it is known exactly.
    text: Option<String>,
    pub info: ModelInfo,
}

unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { tg_free(self.raw.as_ptr()) }
    }
}

impl Engine {
    pub fn load(path: &Path, opts: &Options) -> Result<Self, String> {
        let raw = load_raw(path, opts)?;
        let stop = Arc::new(AtomicI32::new(0));
        unsafe { tg_set_abort(raw.as_ptr(), stop.as_ptr()) };
        let text = text_of(|b, cap| unsafe { tg_info(raw.as_ptr(), b, cap) }).unwrap_or_default();
        let mut f = text.split('\t');
        let info = ModelInfo {
            description: f.next().unwrap_or("").to_string(),
            bytes: f.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            params: f.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            device: f.next().unwrap_or("").to_string(),
            context: unsafe { tg_n_ctx(raw.as_ptr()) } as usize,
        };
        Ok(Self {
            raw,
            prefill: None,
            stop,
            cached: Vec::new(),
            text: None,
            info,
        })
    }

    /// Store a non-zero value to stop the current prefill or generation from
    /// another thread; [`Engine::generate`] clears it when it returns.
    pub fn stopper(&self) -> Arc<AtomicI32> {
        self.stop.clone()
    }

    /// Replaces the stop flag, so a caller can hand one out before the
    /// engine exists.
    pub fn set_stopper(&mut self, stop: Arc<AtomicI32>) {
        unsafe { tg_set_abort(self.raw.as_ptr(), stop.as_ptr()) };
        if let Some((p, _)) = &self.prefill {
            unsafe { tg_set_abort(p.raw.as_ptr(), stop.as_ptr()) };
        }
        self.stop = stop;
    }

    /// Prompts that add at least `min_tokens` go through `prefill`.
    pub fn set_prefill(&mut self, prefill: Prefill, min_tokens: usize) {
        unsafe { tg_set_abort(prefill.raw.as_ptr(), self.stop.as_ptr()) };
        self.prefill = Some((prefill, min_tokens.max(2)));
    }

    pub fn prefill_device(&self) -> Option<&str> {
        self.prefill.as_ref().map(|(p, _)| p.device.as_str())
    }

    /// Evaluates the prompt tokens `rest` after the first `keep`: through the
    /// prefill context when it is worth it (all but the last token there, the
    /// state back, the last token here for the logits), otherwise here.
    fn eval_prompt(&mut self, keep: usize, rest: &[i32], stats: &mut Stats) -> i32 {
        let main = self.raw.as_ptr();
        if let Some((p, min)) = &self.prefill
            && rest.len() >= *min
        {
            let helper = p.raw.as_ptr();
            let moved = if keep == 0 {
                (unsafe { tg_trim(helper, 0) }) == 1
            } else {
                (unsafe { tg_copy_state(main, helper) }) == 0
            };
            if moved {
                let n = rest.len() - 1;
                let rc = unsafe { tg_eval(helper, rest.as_ptr(), n as i32, keep as i32) };
                if rc == 2 {
                    return 2;
                }
                if rc == 0 && (unsafe { tg_copy_state(helper, main) }) == 0 {
                    stats.prefill_device = Some(p.device.clone());
                    return unsafe { tg_eval(main, &rest[n], 1, (keep + n) as i32) };
                }
            }
            let all: Vec<i32> = self.cached[..keep].iter().chain(rest).copied().collect();
            unsafe { tg_trim(main, 0) };
            return unsafe { tg_eval(main, all.as_ptr(), all.len() as i32, 0) };
        }
        unsafe { tg_eval(main, rest.as_ptr(), rest.len() as i32, keep as i32) }
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>, String> {
        self.tokens(text, true)
    }

    fn tokens(&self, text: &str, start: bool) -> Result<Vec<i32>, String> {
        let len = i32::try_from(text.len()).map_err(|_| "the prompt is too long".to_string())?;
        let mut out = vec![0i32; text.len() + 8];
        let add = start as i32;
        let mut n = unsafe {
            tg_tokenize(
                self.raw.as_ptr(),
                text.as_ptr().cast(),
                len,
                add,
                1,
                out.as_mut_ptr(),
                out.len() as i32,
            )
        };
        if n < 0 {
            out.resize((-n) as usize, 0);
            n = unsafe {
                tg_tokenize(
                    self.raw.as_ptr(),
                    text.as_ptr().cast(),
                    len,
                    add,
                    1,
                    out.as_mut_ptr(),
                    out.len() as i32,
                )
            };
        }
        if n < 0 {
            return Err("cannot tokenize the prompt".into());
        }
        out.truncate(n as usize);
        Ok(out)
    }

    fn piece(&self, token: i32, buf: &mut Vec<u8>) {
        let mut tmp = [0u8; 256];
        let n = unsafe {
            tg_piece(
                self.raw.as_ptr(),
                token,
                tmp.as_mut_ptr().cast(),
                tmp.len() as i32,
            )
        };
        if n >= 0 {
            buf.extend_from_slice(&tmp[..n as usize]);
            return;
        }
        let mut big = vec![0u8; (-n) as usize];
        let n = unsafe {
            tg_piece(
                self.raw.as_ptr(),
                token,
                big.as_mut_ptr().cast(),
                big.len() as i32,
            )
        };
        if n > 0 {
            buf.extend_from_slice(&big[..n as usize]);
        }
    }

    /// The model's own chat template through llama.cpp, for models that are
    /// not ChatML.
    pub fn template(&self, messages: &[Message], add_assistant: bool) -> Result<String, String> {
        let roles: Vec<CString> = messages
            .iter()
            .map(|m| CString::new(m.role.as_str()).unwrap_or_default())
            .collect();
        let contents: Vec<CString> = messages
            .iter()
            .map(|m| CString::new(m.content.replace('\0', "")).unwrap_or_default())
            .collect();
        let rp: Vec<*const c_char> = roles.iter().map(|c| c.as_ptr()).collect();
        let cp: Vec<*const c_char> = contents.iter().map(|c| c.as_ptr()).collect();
        let mut cap = 4096 + messages.iter().map(|m| m.content.len() * 2).sum::<usize>();
        loop {
            let mut buf = vec![0u8; cap];
            let n = unsafe {
                tg_template(
                    self.raw.as_ptr(),
                    rp.as_ptr(),
                    cp.as_ptr(),
                    rp.len() as i32,
                    add_assistant as i32,
                    buf.as_mut_ptr().cast(),
                    cap as i32,
                )
            };
            if n < 0 {
                return Err("the model has no chat template llama.cpp knows".into());
            }
            if n as usize > cap {
                cap = n as usize + 1;
                continue;
            }
            buf.truncate(n as usize);
            return Ok(String::from_utf8_lossy(&buf).into_owned());
        }
    }

    /// Drops everything in the context.
    pub fn reset(&mut self) {
        unsafe { tg_trim(self.raw.as_ptr(), 0) };
        self.cached.clear();
        self.text = None;
    }

    /// Tokens already in the context.
    pub fn cached(&self) -> usize {
        self.cached.len()
    }

    /// What `prompt` adds to the context: the tokens to evaluate after the
    /// first `keep`. A prompt that extends the context's text appends to it;
    /// otherwise the common token prefix stays if the memory can cut there
    /// (recurrent layers cannot, and then everything is evaluated again).
    fn plan(&mut self, prompt: &str) -> Result<(usize, Vec<i32>), String> {
        if let Some(text) = &self.text
            && !self.cached.is_empty()
            && prompt.len() > text.len()
            && prompt.starts_with(text.as_str())
        {
            let add = self.tokens(&prompt[text.len()..], false)?;
            if !add.is_empty() {
                return Ok((self.cached.len(), add));
            }
        }
        let tokens = self.tokenize(prompt)?;
        if tokens.is_empty() {
            return Err("the prompt is empty".into());
        }
        let common = self
            .cached
            .iter()
            .zip(&tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let mut keep = common.min(tokens.len() - 1);
        if keep < self.cached.len() && unsafe { tg_trim(self.raw.as_ptr(), keep as i32) } == 0 {
            self.reset();
            keep = 0;
        }
        self.cached.truncate(keep);
        Ok((keep, tokens[keep..].to_vec()))
    }

    /// Evaluates `prompt`, reusing what the context already holds, and
    /// samples up to `max_tokens`, passing decoded text to `on_text`;
    /// returning false from it stops after that piece.
    pub fn generate(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &Sampling,
        on_text: impl FnMut(&str) -> bool,
    ) -> Result<Stats, String> {
        let out = self.run(prompt, max_tokens, sampling, on_text);
        self.stop.store(0, Ordering::Relaxed);
        out
    }

    fn run(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        sampling: &Sampling,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<Stats, String> {
        if self.stop.load(Ordering::Relaxed) != 0 {
            return Ok(Stats {
                stopped: true,
                ..Stats::default()
            });
        }
        let (keep, rest) = self.plan(prompt)?;
        let limit = self.info.context;
        if keep + rest.len() + 1 >= limit {
            self.reset();
            return Err(format!(
                "The conversation has {} tokens and the context holds {limit}; start a new chat.",
                keep + rest.len()
            ));
        }
        self.text = None;
        let mut stats = Stats {
            prompt_tokens: keep + rest.len(),
            reused: keep,
            ..Stats::default()
        };

        let t0 = Instant::now();
        let rc = self.eval_prompt(keep, &rest, &mut stats);
        stats.prefill = t0.elapsed();
        if rc != 0 {
            self.reset();
            if rc == 2 {
                stats.stopped = true;
                return Ok(stats);
            }
            return Err(format!("the model failed on the prompt (code {rc})"));
        }
        self.cached.extend_from_slice(&rest);
        let mut said = String::new();

        let s = sampling;
        unsafe {
            tg_sampler(
                self.raw.as_ptr(),
                s.temperature,
                s.top_p,
                s.top_k,
                s.min_p,
                s.seed,
            )
        };
        let mut pending: Vec<u8> = Vec::new();
        let mut first: Option<Instant> = None;
        while stats.generated < max_tokens {
            if self.cached.len() + 1 >= limit {
                stats.truncated = true;
                break;
            }
            if self.stop.load(Ordering::Relaxed) != 0 {
                stats.stopped = true;
                break;
            }
            let token = unsafe { tg_sample(self.raw.as_ptr()) };
            if unsafe { tg_is_eog(self.raw.as_ptr(), token) } != 0 {
                break;
            }
            stats.generated += 1;
            if first.is_none() {
                first = Some(Instant::now());
                stats.ttft = Some(t0.elapsed());
            }
            self.piece(token, &mut pending);
            let text = take_utf8(&mut pending);
            let go_on = text.is_empty() || on_text(&text);
            said.push_str(&text);
            let pos = self.cached.len() as i32;
            let rc = unsafe { tg_eval(self.raw.as_ptr(), &token, 1, pos) };
            if rc != 0 {
                self.reset();
                if rc == 2 {
                    stats.stopped = true;
                    break;
                }
                return Err(format!("the model failed while generating (code {rc})"));
            }
            self.cached.push(token);
            if !go_on {
                stats.stopped = true;
                break;
            }
        }
        if pending.is_empty() {
            if !self.cached.is_empty() {
                self.text = Some(format!("{prompt}{said}"));
            }
        } else {
            on_text(&String::from_utf8_lossy(&pending));
        }
        stats.decode = first.map(|f| f.elapsed()).unwrap_or_default();
        Ok(stats)
    }
}

/// The longest complete UTF-8 text at the start of `buf`; an unfinished
/// character stays for the next piece.
fn take_utf8(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let s = s.to_string();
            buf.clear();
            s
        }
        Err(e) if e.error_len().is_none() => {
            let n = e.valid_up_to();
            let s = String::from_utf8_lossy(&buf[..n]).into_owned();
            buf.drain(..n);
            s
        }
        Err(_) => {
            let s = String::from_utf8_lossy(buf).into_owned();
            buf.clear();
            s
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_waits_for_the_rest_of_a_character() {
        let mut b = "при".as_bytes().to_vec();
        b.push(0xd0);
        assert_eq!(take_utf8(&mut b), "при");
        assert_eq!(b, vec![0xd0]);
        b.push(0xb2);
        assert_eq!(take_utf8(&mut b), "в");
        assert!(b.is_empty());
        let mut bad = vec![b'a', 0xff, b'b'];
        assert_eq!(take_utf8(&mut bad), "a\u{fffd}b");
    }

    #[test]
    fn stats_rates_skip_reused_and_first_tokens() {
        let s = Stats {
            prompt_tokens: 110,
            reused: 10,
            generated: 11,
            prefill: Duration::from_secs(1),
            decode: Duration::from_secs(2),
            ..Stats::default()
        };
        assert_eq!(s.prefill_tps(), Some(100.0));
        assert_eq!(s.decode_tps(), Some(5.0));
        assert_eq!(Stats::default().decode_tps(), None);
    }
}

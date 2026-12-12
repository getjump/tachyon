use std::io::Write;
use std::path::PathBuf;
use tachyon_ggml::{Engine, Message, Options, Prefill, Sampling, Split, chatml, devices, probe};

fn main() {
    let mut args = std::env::args().skip(1);
    let usage =
        "usage: run MODEL.gguf [DEVICE|CPU|hybrid:DEVICE] [PROMPT|@long] [MAX_TOKENS] [THREADS]";
    let path = PathBuf::from(args.next().expect(usage));
    let device = args.next().filter(|d| d != "CPU");
    let (device, helper) = match device.as_deref().and_then(|d| d.strip_prefix("hybrid:")) {
        Some(h) => (None, Some(h.to_string())),
        None => (device, None),
    };
    let mut prompt = args
        .next()
        .unwrap_or_else(|| "Explain in three sentences why the sky is blue.".into());
    if prompt == "@long" {
        let para = "The history of computing spans abacus, mechanical calculators, punched cards, vacuum tubes, transistors and integrated circuits, each step making machines smaller, faster and cheaper. ";
        prompt = format!(
            "{}\nSummarize the text above in one sentence.",
            para.repeat(24)
        );
    }
    let max: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(128);
    let threads: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(6);

    if let Some(dir) = std::env::var_os("TACHYON_GGML_KERNEL_CACHE") {
        tachyon_ggml::set_kernel_cache(std::path::Path::new(&dir));
    }
    tachyon_ggml::init(std::env::var_os("TACHYON_GGML_VERBOSE").is_some());
    eprintln!("opencl driver: {}", tachyon_ggml::opencl_loaded());
    if tachyon_ggml::NPU_BUILT {
        let dir = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .join("htp");
        let t = std::time::Instant::now();
        match tachyon_ggml::enable_npu(&dir) {
            Ok(()) => eprintln!("npu ready in {:?}", t.elapsed()),
            Err(e) => eprintln!("npu: {e}"),
        }
    }
    for d in devices() {
        eprintln!("device {} ({}) {}", d.name, d.kind, d.description);
    }
    let p = probe(&path).unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "model {} ({}), {} tensors, chatml {}",
        p.name,
        p.architecture,
        p.tensors,
        p.chatml()
    );

    let opts = Options {
        device,
        threads,
        ..Options::default()
    };
    let t = std::time::Instant::now();
    let mut engine = Engine::load(&path, &opts).unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "loaded on {} in {:?}, context {}",
        engine.info.device,
        t.elapsed(),
        engine.info.context
    );
    if let Some(h) = helper {
        let t = std::time::Instant::now();
        let p = Prefill::load(
            &path,
            &Options {
                device: Some(h),
                threads,
                ..Options::default()
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        eprintln!("prefill on {} loaded in {:?}", p.device, t.elapsed());
        engine.set_prefill(p, 32);
    }

    let mut messages = vec![Message::new("user", &prompt)];
    for turn in 0..2 {
        let text = chatml(&messages, false, true);
        let mut split = Split::new(false);
        let mut answer = String::new();
        let stats = engine
            .generate(
                &text,
                max,
                &Sampling {
                    temperature: 0.0,
                    ..Sampling::default()
                },
                |piece| {
                    let (a, _) = split.push(piece);
                    print!("{a}");
                    let _ = std::io::stdout().flush();
                    answer.push_str(&a);
                    true
                },
            )
            .unwrap_or_else(|e| panic!("{e}"));
        println!();
        eprintln!(
            "turn {turn}: prompt {} (reused {}) on {}, prefill {:.1} tok/s, ttft {:?}, {} tokens at {:.1} tok/s",
            stats.prompt_tokens,
            stats.reused,
            stats.prefill_device.as_deref().unwrap_or("main"),
            stats.prefill_tps().unwrap_or(0.0),
            stats.ttft.unwrap_or_default(),
            stats.generated,
            stats.decode_tps().unwrap_or(0.0)
        );
        messages.push(Message::new("assistant", &answer));
        messages.push(Message::new("user", "Now say it in one sentence."));
    }
}

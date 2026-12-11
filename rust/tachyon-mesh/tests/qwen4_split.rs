//! Opt-in (`TACHYON_RUN_QWEN4=1`, loads the 32 GB checkpoint): the stage
//! API with the boundary copied out to bytes and back at `TACHYON_MESH_CUT`
//! (default 20) generates the same greedy tokens as the model's own cached
//! forward, and the per-token cost of that boundary is printed. Both paths
//! run interleaved on one copy of the weights, each with its own cache.

#![cfg(feature = "mlx")]

use std::time::Instant;

use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::{Cache, Model, StageIo};

const PROMPT: [u32; 16] = [
    785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13, 576, 3974, 13876, 38835, 34208, 916,
];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn greedy(logits: &MlxArray) -> u32 {
    logits.argmax().unwrap().to_vec_i32().unwrap()[0] as u32
}

fn commit(cache: &Cache, outputs: &[&MlxArray]) {
    let owned: Vec<MlxArray> = outputs
        .iter()
        .copied()
        .chain(cache.arrays())
        .map(|a| a.try_clone().unwrap())
        .collect();
    tachyon_mlx::eval(&owned).unwrap();
}

/// One step through the stage API, cut at `cut` with a byte round trip.
fn staged(model: &Model, cache: &mut Cache, ids: &[u32], cut: usize) -> u32 {
    let n = model.cfg.n_layers;
    let offset = cache.len;
    let io = model.stage_embed(ids).unwrap();
    let io = model.stage_layers(cache, 0..cut, io, ids, offset).unwrap();
    let parts = io.to_parts().unwrap();
    let io = StageIo::from_parts(&parts).unwrap();
    let io = model.stage_layers(cache, cut..n, io, ids, offset).unwrap();
    let logits = model.stage_head(io, ids.len(), true).unwrap();
    cache.len = offset + ids.len();
    commit(cache, &[&logits]);
    greedy(&logits)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
fn split_at_a_layer_matches_the_whole_model() {
    if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
        eprintln!("qwen4 split: set TACHYON_RUN_QWEN4=1 to load the 32 GB checkpoint");
        return;
    }
    let dir = tachyon_model::default_checkpoint_dir();
    if !dir.join("model.safetensors.index.json").is_file() {
        eprintln!("qwen4 split: checkpoint absent, skipped");
        return;
    }
    tachyon_mlx::memory_set_cache_limit(env_usize("TACHYON_CACHE_LIMIT_MB", 256) << 20);
    let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
    let cut = env_usize("TACHYON_MESH_CUT", 20);
    let steps = env_usize("TACHYON_MESH_STEPS", 48);
    assert!(0 < cut && cut < model.cfg.n_layers);

    let mut whole = model.new_cache();
    let mut split = model.new_cache();
    let first = {
        let logits = model.forward_cached_last(&mut whole, &PROMPT).unwrap();
        commit(&whole, &[&logits]);
        greedy(&logits)
    };
    assert_eq!(
        staged(&model, &mut split, &PROMPT, cut),
        first,
        "prefill token"
    );

    let (mut a, mut b) = (vec![first], vec![first]);
    let (mut t_whole, mut t_split) = (Vec::new(), Vec::new());
    for i in 0..steps {
        let run_whole = |a: &mut Vec<u32>, whole: &mut Cache| {
            let t = Instant::now();
            let logits = model.forward_cached(whole, &[*a.last().unwrap()]).unwrap();
            commit(whole, &[&logits]);
            a.push(greedy(&logits));
            t.elapsed().as_secs_f64() * 1e3
        };
        let run_split = |b: &mut Vec<u32>, split: &mut Cache| {
            let t = Instant::now();
            let next = staged(&model, split, &[*b.last().unwrap()], cut);
            b.push(next);
            t.elapsed().as_secs_f64() * 1e3
        };
        if i % 2 == 0 {
            t_whole.push(run_whole(&mut a, &mut whole));
            t_split.push(run_split(&mut b, &mut split));
        } else {
            t_split.push(run_split(&mut b, &mut split));
            t_whole.push(run_whole(&mut a, &mut whole));
        }
    }
    let skip = steps.min(4);
    let mw = median(&mut t_whole[skip..]);
    let ms = median(&mut t_split[skip..]);
    eprintln!(
        "qwen4 split at {cut}: {} tokens identical={}; median decode {mw:.2} ms whole, \
         {ms:.2} ms staged with byte boundary (+{:.2} ms)",
        a.len(),
        a == b,
        ms - mw
    );
    assert_eq!(a, b, "greedy tokens of the split and the whole model");
}

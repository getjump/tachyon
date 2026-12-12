//! Activation taps and interventions for introspection (the serve MCP tools).
//!
//! The op-by-op layer path calls [`tap`] and [`edit`] at named points. While
//! nothing is armed each call is one relaxed atomic load; the fused kernels
//! have no taps, so callers that need them run the op-by-op path
//! ([`crate::qwen4::Model::set_fused`]). State is per thread: the engine thread
//! that owns the model arms, runs and collects.
//!
//! Points: `attn_out` / `gdn_out` (mixer output), `resid_mid` (hyper streams
//! after the mixer), `moe_out` (MoE block output), `resid_post` (hyper streams
//! after the layer), `gdn_state` (recurrent state), `moe_router` (router
//! logits, recorded as the chosen experts and their weights).

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "mlx")]
use tachyon_core::{DType, Error};
#[cfg(feature = "mlx")]
use tachyon_mlx::MlxArray;

/// Threads with an active capture or edit.
static ARMED: AtomicUsize = AtomicUsize::new(0);

/// Whether any capture or edit is active on some thread.
#[inline]
pub fn armed() -> bool {
    ARMED.load(Ordering::Relaxed) != 0
}

/// What to record.
#[derive(Clone, Debug, Default)]
pub struct CaptureSpec {
    /// Point names to record; empty records every point.
    pub points: Vec<String>,
    /// Layers to record; `None` records every layer.
    pub layers: Option<Vec<usize>>,
    /// How many leading values of the last position to keep per tensor.
    pub values: usize,
    /// Split the last axis into this many streams for per-stream norms
    /// (the hyper-connection width); 0 or 1 disables.
    pub streams: usize,
    /// Experts to keep per position for `moe_router`.
    pub top_experts: usize,
    /// Positions (from the end) to report router choices for.
    pub router_positions: usize,
}

/// Summary statistics over a tensor (or one position of it).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub count: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub std: f64,
    pub l2: f64,
    pub abs_max: f32,
    pub nan: usize,
    pub inf: usize,
}

impl Stats {
    pub fn of(values: &[f32]) -> Self {
        let mut s = Stats {
            count: values.len(),
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            ..Stats::default()
        };
        let (mut sum, mut sq, mut n) = (0f64, 0f64, 0usize);
        for &v in values {
            if v.is_nan() {
                s.nan += 1;
                continue;
            }
            if v.is_infinite() {
                s.inf += 1;
                continue;
            }
            s.min = s.min.min(v);
            s.max = s.max.max(v);
            s.abs_max = s.abs_max.max(v.abs());
            sum += v as f64;
            sq += (v as f64) * (v as f64);
            n += 1;
        }
        if n > 0 {
            s.mean = sum / n as f64;
            s.std = (sq / n as f64 - s.mean * s.mean).max(0.0).sqrt();
            s.l2 = sq.sqrt();
        } else {
            s.min = 0.0;
            s.max = 0.0;
        }
        s
    }
}

/// One recorded tap.
#[derive(Clone, Debug, Default)]
pub struct Record {
    pub point: &'static str,
    pub layer: usize,
    pub shape: Vec<usize>,
    pub all: Stats,
    pub last: Stats,
    /// Leading values of the last position.
    pub values: Vec<f32>,
    /// L2 norm of each stream of the last position (see [`CaptureSpec::streams`]).
    pub stream_norms: Vec<f32>,
    /// `moe_router`: per reported position, `(expert, weight)` pairs.
    pub experts: Vec<Vec<(u32, f32)>>,
}

/// An intervention applied at a point while armed.
#[derive(Clone, Debug)]
pub struct Edit {
    pub point: String,
    /// `None` applies at every layer.
    pub layer: Option<usize>,
    pub kind: EditKind,
}

#[derive(Clone, Debug)]
pub enum EditKind {
    /// `x += alpha * v` along the last axis (`v` tiles if it is a divisor).
    Add { vector: Vec<f32>, alpha: f32 },
    /// `x -= (x . u) u` with `u` unit-normalised (directional ablation).
    Ablate { direction: Vec<f32> },
}

#[derive(Default)]
struct State {
    layer: usize,
    capture: Option<CaptureSpec>,
    records: Vec<Record>,
    edits: Vec<Edit>,
    /// Edits applied since the last [`take_edit_count`].
    applied: u64,
    /// Expert hit counts for every routed token while capturing.
    expert_hits: Vec<u64>,
    /// This thread is counted in [`ARMED`].
    counted: bool,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::default());
}

fn refresh_armed(state: &mut State) {
    let on = state.capture.is_some() || !state.edits.is_empty();
    if on && !state.counted {
        ARMED.fetch_add(1, Ordering::Relaxed);
    } else if !on && state.counted {
        ARMED.fetch_sub(1, Ordering::Relaxed);
    }
    state.counted = on;
}

/// Start recording on this thread.
pub fn arm_capture(spec: CaptureSpec) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.capture = Some(spec);
        s.records.clear();
        s.expert_hits.clear();
        refresh_armed(&mut s);
    });
}

/// Stop recording and return what was captured, plus expert hit counts.
pub fn take_capture() -> (Vec<Record>, Vec<u64>) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.capture = None;
        let records = std::mem::take(&mut s.records);
        let hits = std::mem::take(&mut s.expert_hits);
        refresh_armed(&mut s);
        (records, hits)
    })
}

/// Replace the active interventions on this thread.
pub fn set_edits(edits: Vec<Edit>) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.edits = edits;
        refresh_armed(&mut s);
    });
}

pub fn edits() -> Vec<Edit> {
    STATE.with(|s| s.borrow().edits.clone())
}

/// How many times an edit was applied since the last call.
pub fn take_edit_count() -> u64 {
    STATE.with(|s| std::mem::take(&mut s.borrow_mut().applied))
}

/// The layer the following taps belong to.
#[inline]
pub fn set_layer(layer: usize) {
    if armed() {
        STATE.with(|s| s.borrow_mut().layer = layer);
    }
}

#[cfg(feature = "mlx")]
fn wanted(spec: &CaptureSpec, point: &str, layer: usize) -> bool {
    (spec.points.is_empty() || spec.points.iter().any(|p| p == point))
        && spec.layers.as_ref().is_none_or(|l| l.contains(&layer))
}

/// Record `x` at `point` if a capture wants it. Errors are swallowed: a
/// failed tap must not fail the forward pass.
#[inline]
#[cfg(feature = "mlx")]
pub fn tap(point: &'static str, x: &MlxArray) {
    if armed() {
        let _ = tap_slow(point, x);
    }
}

#[cfg(feature = "mlx")]
fn tap_slow(point: &'static str, x: &MlxArray) -> Result<(), Error> {
    let (spec, layer) = match STATE.with(|s| {
        let s = s.borrow();
        s.capture
            .as_ref()
            .filter(|c| wanted(c, point, s.layer))
            .map(|c| (c.clone(), s.layer))
    }) {
        Some(found) => found,
        None => return Ok(()),
    };
    let shape = x.shape();
    let values = x.to_vec_f32()?;
    let last_dim = *shape.last().unwrap_or(&1).max(&1);
    let last = &values[values.len().saturating_sub(last_dim)..];
    let mut record = Record {
        point,
        layer,
        shape: shape.clone(),
        all: Stats::of(&values),
        last: Stats::of(last),
        values: last.iter().take(spec.values).copied().collect(),
        ..Record::default()
    };
    if spec.streams > 1 && last_dim.is_multiple_of(spec.streams) {
        let d = last_dim / spec.streams;
        record.stream_norms = last
            .chunks(d)
            .map(|c| c.iter().map(|v| v * v).sum::<f32>().sqrt())
            .collect();
    }
    STATE.with(|s| s.borrow_mut().records.push(record));
    Ok(())
}

/// Record MoE routing from router logits `[.., n_experts]`: the top `k`
/// experts the model routes to and their softmax weights over those `k`.
#[inline]
#[cfg(feature = "mlx")]
pub fn tap_router(logits: &MlxArray, k: usize) {
    if armed() {
        let _ = tap_router_slow(logits, k);
    }
}

#[cfg(feature = "mlx")]
fn tap_router_slow(logits: &MlxArray, k: usize) -> Result<(), Error> {
    let (spec, layer) = match STATE.with(|s| {
        let s = s.borrow();
        s.capture.as_ref().map(|c| (c.clone(), s.layer))
    }) {
        Some(found) => found,
        None => return Ok(()),
    };
    let shape = logits.shape();
    let n = *shape.last().unwrap_or(&1);
    let values = logits.to_vec_f32()?;
    let rows = values.len() / n.max(1);
    let mut chosen = Vec::with_capacity(rows);
    for row in values.chunks(n) {
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.sort_unstable_by(|a, b| row[*b as usize].total_cmp(&row[*a as usize]));
        idx.truncate(k);
        let max = row[idx[0] as usize];
        let exps: Vec<f32> = idx.iter().map(|&i| (row[i as usize] - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        chosen.push(
            idx.into_iter()
                .zip(exps)
                .map(|(i, e)| (i, e / total))
                .collect::<Vec<_>>(),
        );
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if s.expert_hits.len() < n {
            s.expert_hits.resize(n, 0);
        }
        for row in &chosen {
            for &(e, _) in row {
                s.expert_hits[e as usize] += 1;
            }
        }
        if wanted(&spec, "moe_router", layer) {
            let keep = spec.router_positions.max(1).min(chosen.len());
            let experts = chosen[chosen.len() - keep..]
                .iter()
                .map(|row| row.iter().take(spec.top_experts.max(1)).copied().collect())
                .collect();
            s.records.push(Record {
                point: "moe_router",
                layer,
                shape,
                all: Stats::of(&values),
                last: Stats::of(&values[values.len() - n..]),
                experts,
                ..Record::default()
            });
        }
    });
    Ok(())
}

/// Apply the interventions registered for `point` at the current layer.
#[inline]
#[cfg(feature = "mlx")]
pub fn edit(point: &'static str, x: MlxArray) -> Result<MlxArray, Error> {
    if !armed() {
        return Ok(x);
    }
    let (layer, edits) = STATE.with(|s| {
        let s = s.borrow();
        let edits: Vec<Edit> = s
            .edits
            .iter()
            .filter(|e| e.point == point && e.layer.is_none_or(|l| l == s.layer))
            .cloned()
            .collect();
        (s.layer, edits)
    });
    let _ = layer;
    if edits.is_empty() {
        return Ok(x);
    }
    let mut x = x;
    for e in &edits {
        x = apply(&x, &e.kind)?;
    }
    STATE.with(|s| s.borrow_mut().applied += edits.len() as u64);
    Ok(x)
}

#[cfg(feature = "mlx")]
fn tiled(v: &[f32], d: usize) -> Result<Vec<f32>, Error> {
    if v.len() == d {
        return Ok(v.to_vec());
    }
    if v.is_empty() || !d.is_multiple_of(v.len()) {
        return Err(Error::InvalidConfig(format!(
            "vector of {} values does not fit a last axis of {d}",
            v.len()
        )));
    }
    Ok(v.iter().copied().cycle().take(d).collect())
}

#[cfg(feature = "mlx")]
fn dtype_of(x: &MlxArray) -> DType {
    match x.dtype().as_str() {
        "float16" => DType::F16,
        "float32" => DType::F32,
        _ => DType::BF16,
    }
}

#[cfg(feature = "mlx")]
fn apply(x: &MlxArray, kind: &EditKind) -> Result<MlxArray, Error> {
    let d = *x.shape().last().unwrap_or(&0);
    let dtype = dtype_of(x);
    match kind {
        EditKind::Add { vector, alpha } => {
            let v: Vec<f32> = tiled(vector, d)?.iter().map(|v| v * alpha).collect();
            let v = MlxArray::from_f32(&[d], &v)?.astype(dtype)?;
            x.add(&v)
        }
        EditKind::Ablate { direction } => {
            // A direction shorter than the axis is removed from every chunk
            // separately: each hyper-connection stream loses it on its own.
            let k = direction.len();
            if k == 0 || !d.is_multiple_of(k) {
                return Err(Error::InvalidConfig(format!(
                    "direction of {k} values does not fit a last axis of {d}"
                )));
            }
            let norm = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm == 0.0 {
                return x.try_clone();
            }
            let u: Vec<f32> = direction.iter().map(|v| v / norm).collect();
            let u = MlxArray::from_f32(&[k], &u)?;
            let shape = x.shape();
            let mut chunked: Vec<i64> =
                shape[..shape.len() - 1].iter().map(|&v| v as i64).collect();
            chunked.extend([(d / k) as i64, k as i64]);
            let original: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
            let xf = x.astype(DType::F32)?.reshape(&chunked)?;
            let last = chunked.len() as i32 - 1;
            let dot = xf.multiply(&u)?.sum(&[last], true)?;
            xf.subtract(&dot.multiply(&u)?)?
                .reshape(&original)?
                .astype(dtype)
        }
    }
}

#[cfg(all(test, feature = "mlx"))]
mod tests {
    use super::*;

    #[test]
    fn stats_handle_nan_and_inf() {
        let s = Stats::of(&[1.0, -3.0, f32::NAN, f32::INFINITY, 2.0]);
        assert_eq!(s.count, 5);
        assert_eq!((s.nan, s.inf), (1, 1));
        assert_eq!((s.min, s.max, s.abs_max), (-3.0, 2.0, 3.0));
        assert!((s.mean - 0.0).abs() < 1e-9);
    }

    #[test]
    fn disarmed_edit_is_identity_and_ablation_removes_direction() {
        let x = MlxArray::from_f32(&[1, 2, 4], &[1.0, 2.0, 3.0, 4.0, 0.5, 0.0, 0.0, 1.0]).unwrap();
        let same = edit("resid_post", x.try_clone().unwrap()).unwrap();
        assert_eq!(same.to_vec_f32().unwrap(), x.to_vec_f32().unwrap());

        set_edits(vec![Edit {
            point: "resid_post".into(),
            layer: None,
            kind: EditKind::Ablate {
                direction: vec![1.0, 0.0],
            },
        }]);
        let out = edit("resid_post", x.astype(DType::F32).unwrap()).unwrap();
        let v = out.to_vec_f32().unwrap();
        assert_eq!(v, vec![0.0, 2.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(take_edit_count(), 1);
        set_edits(Vec::new());
    }

    #[test]
    fn capture_records_wanted_points() {
        arm_capture(CaptureSpec {
            points: vec!["resid_post".into()],
            values: 2,
            streams: 2,
            ..CaptureSpec::default()
        });
        set_layer(3);
        let x = MlxArray::from_f32(&[1, 1, 4], &[3.0, 4.0, 0.0, 0.0]).unwrap();
        tap("resid_post", &x);
        tap("moe_out", &x);
        let logits = MlxArray::from_f32(&[1, 1, 4], &[0.0, 5.0, 1.0, 5.0]).unwrap();
        tap_router(&logits, 2);
        let (records, hits) = take_capture();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].layer, 3);
        assert_eq!(records[0].values, vec![3.0, 4.0]);
        assert_eq!(records[0].stream_norms, vec![5.0, 0.0]);
        assert_eq!(hits, vec![0, 1, 0, 1]);
    }
}

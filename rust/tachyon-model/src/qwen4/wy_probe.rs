//! Real-input capture for the chunkwise (WY) GDN reference.
//!
//! Diagnostic, off by default. The block-substitution solve was first checked
//! only on synthetic inputs. This
//! module arms a thread-local capture inside [`super::layers::GatedDeltaNet`]
//! so the WY recurrence can be replayed on the exact tensors the production
//! fused kernel sees at three GDN layers (ordinals 0/15/29 of the 30 linear
//! layers, i.e. decoder layers 0/20/38 on the 3:1 linear:full pattern).
//!
//! Captured per layer: `q,k,v,g,beta` (kernel inputs), `a_proj,dt_bias,exp_a`
//! (the gate's ingredients), `state_in`, and the fused kernel's `y,state_out`.
//! The gate is reconstructed as `a_raw = -(softplus(a + dt_bias) * exp_a)` and
//! checked against the captured `g = exp(a_raw)`; the WY path then consumes
//! `a_raw`, never `log(g)` (the model underflows `g` to exactly 0).
//!
//! The same module also holds the flag-gated WY substitute used by the
//! `qwen4_wy` bench to compare greedy tokens end-to-end: same model graph, the
//! fused kernel swapped for the chunkwise recurrence.

use std::cell::RefCell;

use tachyon_core::{DType, Error};
use tachyon_mlx::{MlxArray, concatenate, where_scalar};

use super::ops::{repeat_heads, reshape, softplus};

pub type R<T> = Result<T, Error>;

/// One captured GDN layer: the exact kernel inputs plus the fused kernel's
/// outputs, so the WY replay can be compared against both the fused state and
/// a sequential f32 oracle.
pub struct Capture {
    /// GDN ordinal since arming (0-based over the model's 30 linear layers).
    pub ordinal: usize,
    pub b: usize,
    pub s: usize,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
    pub q: MlxArray,
    pub k: MlxArray,
    pub v: MlxArray,
    pub g: MlxArray,
    pub beta: MlxArray,
    pub a_proj: MlxArray,
    pub dt_bias: MlxArray,
    pub exp_a: MlxArray,
    pub state_in: MlxArray,
    pub state_out: MlxArray,
    pub y: MlxArray,
}

#[derive(Default)]
struct ProbeState {
    armed: bool,
    layers: Vec<usize>,
    seen: usize,
    captures: Vec<Capture>,
    wy_on: bool,
}

thread_local! {
    static PROBE: RefCell<ProbeState> = RefCell::new(ProbeState::default());
}

/// Start capturing at the given GDN ordinals; resets the ordinal counter.
pub fn arm(layers: &[usize]) {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        p.armed = true;
        p.layers = layers.to_vec();
        p.seen = 0;
        p.captures.clear();
    });
}

pub fn disarm() {
    PROBE.with(|p| p.borrow_mut().armed = false);
}

pub fn armed() -> bool {
    PROBE.with(|p| p.borrow().armed)
}

/// Take the accumulated captures (leaves the probe armed and counting).
pub fn take() -> Vec<Capture> {
    PROBE.with(|p| std::mem::take(&mut p.borrow_mut().captures))
}

/// Runtime switch for the WY substitute; the bench flips it between the
/// baseline and WY greedy runs.
pub fn wy_enabled() -> bool {
    static ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("TACHYON_WY")
            .map(|v| v == "1")
            .unwrap_or(false)
    });
    PROBE.with(|p| p.borrow().wy_on) || *ENV
}

pub fn set_wy(on: bool) {
    PROBE.with(|p| p.borrow_mut().wy_on = on);
}

/// Called by the production GDN forward once per layer. Captures only when
/// armed and the ordinal is selected; returns `Ok(())` otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record(
    b: usize,
    s: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    g: &MlxArray,
    beta: &MlxArray,
    a_proj: &MlxArray,
    dt_bias: &MlxArray,
    exp_a: &MlxArray,
    state_in: &MlxArray,
    state_out: &MlxArray,
    y: &MlxArray,
) -> R<()> {
    PROBE.with(|p| {
        let mut p = p.borrow_mut();
        if !p.armed {
            return Ok(());
        }
        let ordinal = p.seen;
        p.seen += 1;
        if !p.layers.contains(&ordinal) {
            return Ok(());
        }
        p.captures.push(Capture {
            ordinal,
            b,
            s,
            hk,
            hv,
            dk,
            dv,
            q: q.try_clone()?,
            k: k.try_clone()?,
            v: v.try_clone()?,
            g: g.try_clone()?,
            beta: beta.try_clone()?,
            a_proj: a_proj.try_clone()?,
            dt_bias: dt_bias.try_clone()?,
            exp_a: exp_a.try_clone()?,
            state_in: state_in.try_clone()?,
            state_out: state_out.try_clone()?,
            y: y.try_clone()?,
        });
        Ok(())
    })
}

/// `a_raw = -(softplus(a_proj + dt_bias) * exp_a)`, the model's log gate
/// before `exp`. f32 `[b,s,hv]`.
pub fn reconstruct_a_raw(a_proj: &MlxArray, dt_bias: &MlxArray, exp_a: &MlxArray) -> R<MlxArray> {
    let x = a_proj.add(dt_bias)?;
    let sp = softplus(&x)?;
    sp.astype(DType::F32)?
        .multiply(exp_a)?
        .multiply_scalar(-1.0)
}

/// `max |exp(a_raw) - g|` for one capture, evaluated on the host.
pub fn gate_roundtrip_error(c: &Capture) -> R<f64> {
    let a_raw = reconstruct_a_raw(&c.a_proj, &c.dt_bias, &c.exp_a)?;
    let g_rec = a_raw.exp()?;
    let a = g_rec.to_vec_f32()?;
    let b = c.g.to_vec_f32()?;
    let mut worst = 0.0f32;
    for (x, y) in a.iter().zip(&b) {
        worst = worst.max((*x - *y).abs());
    }
    Ok(worst as f64)
}

/// `max |a - b|` over `f32` buffers; non-finite differences become `inf`.
pub fn max_abs(a: &MlxArray, b: &MlxArray) -> R<f64> {
    let av = a.to_vec_f32()?;
    let bv = b.to_vec_f32()?;
    let mut worst = 0.0f32;
    for (x, y) in av.iter().zip(&bv) {
        let d = (*x - *y).abs();
        worst = if d.is_finite() {
            worst.max(d)
        } else {
            f32::INFINITY
        };
    }
    Ok(worst as f64)
}

// ---------------------------------------------------------------------------
// The chunkwise recurrence.
// ---------------------------------------------------------------------------

fn t_slice4(x: &MlxArray, b: usize, hv: usize, c0: usize, c: usize, d: usize) -> R<MlxArray> {
    x.slice(
        &[0, 0, c0 as i32, 0],
        &[b as i32, hv as i32, (c0 + c) as i32, d as i32],
        &[1, 1, 1, 1],
    )
}

fn t_slice3(x: &MlxArray, b: usize, hv: usize, c0: usize, c: usize) -> R<MlxArray> {
    x.slice(
        &[0, 0, c0 as i32],
        &[b as i32, hv as i32, (c0 + c) as i32],
        &[1, 1, 1],
    )
}

/// Inclusive `t >= j`, strict `t > j`, identity masks over `C×C`, each
/// broadcast-ready `[1,1,C,C]`.
fn tri_masks(c: usize) -> R<(MlxArray, MlxArray, MlxArray)> {
    let idx = MlxArray::arange(0.0, c as f64, 1.0, DType::F32)?;
    let ti = reshape(&idx, &[c, 1])?;
    let tj = reshape(&idx, &[1, c])?;
    let inc = reshape(&ti.greater_equal(&tj)?, &[1, 1, c, c])?;
    let strict = reshape(&ti.greater(&tj)?, &[1, 1, c, c])?;
    let eye = reshape(&ti.equal(&tj)?.astype(DType::F32)?, &[1, 1, c, c])?;
    Ok((inc, strict, eye))
}

/// `(I + N)^-1` for unit lower-triangular `I+N` via balanced Schur merges.
fn block_inverse(n: &MlxArray, c: usize) -> R<MlxArray> {
    let (b, hv) = (n.shape()[0], n.shape()[1]);
    if c <= 1 {
        return MlxArray::ones(&[b, hv, c, c], DType::F32);
    }
    let c1 = c / 2;
    let c2 = c - c1;
    let (bi, hi) = (b as i32, hv as i32);
    let a = n.slice(
        &[0, 0, 0, 0],
        &[bi, hi, c1 as i32, c1 as i32],
        &[1, 1, 1, 1],
    )?;
    let d = n.slice(
        &[0, 0, c1 as i32, c1 as i32],
        &[bi, hi, c as i32, c as i32],
        &[1, 1, 1, 1],
    )?;
    let lo = n.slice(
        &[0, 0, c1 as i32, 0],
        &[bi, hi, c as i32, c1 as i32],
        &[1, 1, 1, 1],
    )?;
    let xi_a = block_inverse(&a, c1)?;
    let xi_d = block_inverse(&d, c2)?;
    let bl = xi_d.matmul(&lo)?.matmul(&xi_a)?.multiply_scalar(-1.0)?;
    let zero = MlxArray::zeros(&[b, hv, c1, c2], DType::F32)?;
    let top = concatenate(&[&xi_a, &zero], 3)?;
    let bottom = concatenate(&[&bl, &xi_d], 3)?;
    concatenate(&[&top, &bottom], 2)
}

/// Chunkwise GDN recurrence. `q,k: [b,s,hk,dk]`, `v: [b,s,hv,dv]`,
/// `a_proj: [b,s,hv]`, `dt_bias/exp_a: [hv]`, `beta: [b,s,hv]`,
/// `state: [b,hv,dv,dk]` f32. Returns `y: [b,s,hv,dv]` (f32) and the new
/// state. `g` is not needed: `a_raw` is reconstructed and exponentiated in
/// log space, so underflowed gates stay exact.
#[allow(clippy::too_many_arguments)]
pub fn wy_gdn(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    a_proj: &MlxArray,
    dt_bias: &MlxArray,
    exp_a: &MlxArray,
    beta: &MlxArray,
    state: &MlxArray,
    b: usize,
    s: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    chunk: usize,
) -> R<(MlxArray, MlxArray)> {
    let chunk = chunk.max(1);
    let q = repeat_heads(&q.astype(DType::F32)?, b, s, hk, dk, hv / hk)?;
    let k = repeat_heads(&k.astype(DType::F32)?, b, s, hk, dk, hv / hk)?;
    let v = v.astype(DType::F32)?;
    let beta = beta.astype(DType::F32)?;
    let a_raw = reconstruct_a_raw(a_proj, dt_bias, exp_a)?;
    let qh = q.transpose(&[0, 2, 1, 3])?;
    let kh = k.transpose(&[0, 2, 1, 3])?;
    let vh = v.transpose(&[0, 2, 1, 3])?;
    let gh = a_raw.transpose(&[0, 2, 1])?;
    let bh = beta.transpose(&[0, 2, 1])?;

    let mut state = state.try_clone()?;
    let mut ys: Vec<MlxArray> = Vec::new();
    for i in 0..s.div_ceil(chunk) {
        let c0 = i * chunk;
        let c = chunk.min(s - c0);
        let (m_inc, m_str, _) = tri_masks(c)?;
        let qc = t_slice4(&qh, b, hv, c0, c, dk)?;
        let kc = t_slice4(&kh, b, hv, c0, c, dk)?;
        let vc = t_slice4(&vh, b, hv, c0, c, dv)?;
        let bc = t_slice3(&bh, b, hv, c0, c)?;
        let kct = kc.transpose(&[0, 1, 3, 2])?;

        let cl = t_slice3(&gh, b, hv, c0, c)?.cumsum(2, false, true)?;
        let b_vec = cl.exp()?;
        let cl_col = reshape(&cl, &[b, hv, c, 1])?;
        let cl_row = reshape(&cl, &[b, hv, 1, c])?;
        let a = where_scalar(&m_inc, &cl_col.subtract(&cl_row)?.exp()?, 0.0)?;

        let kk = kc.matmul(&kct)?;
        let b_rows = reshape(&bc, &[b, hv, c, 1])?;
        let n = where_scalar(&m_str, &a.multiply(&kk)?.multiply(&b_rows)?, 0.0)?;
        let xi = block_inverse(&n, c)?;

        let u0 = state.matmul(&kct)?;
        let b_col = reshape(&b_vec, &[b, hv, c, 1])?;
        let rhs = vc
            .subtract(&b_col.multiply(&u0.transpose(&[0, 1, 3, 2])?)?)?
            .multiply(&b_rows)?;
        let delta = xi.matmul(&rhs)?;

        let s0q = state.matmul(&qc.transpose(&[0, 1, 3, 2])?)?;
        let y_state = b_col.multiply(&s0q.transpose(&[0, 1, 3, 2])?)?;
        let qk = qc.matmul(&kct)?;
        let y_intra = a.multiply(&qk)?.matmul(&delta)?;
        ys.push(y_state.add(&y_intra)?);

        let cl_last = cl.slice(
            &[0, 0, (c - 1) as i32],
            &[b as i32, hv as i32, c as i32],
            &[1, 1, 1],
        )?;
        let cl_last4 = reshape(&cl_last, &[b, hv, 1, 1])?;
        let scale = cl_last4.subtract(&cl_col)?.exp()?;
        let ds = delta.multiply(&scale)?;
        let upd = ds.transpose(&[0, 1, 3, 2])?.matmul(&kc)?;
        state = state.multiply(&cl_last4.exp()?)?.add(&upd)?;
    }
    let refs: Vec<&MlxArray> = ys.iter().collect();
    let y = concatenate(&refs, 2)?.transpose(&[0, 2, 1, 3])?;
    Ok((y, state))
}

/// The sequential f32 oracle for one capture: `y` and final `state` with the
/// same per-token recurrence the eager module path uses.
pub fn seq_gdn(c: &Capture) -> R<(MlxArray, MlxArray)> {
    let (b, s, hk, hv, dk, dv) = (c.b, c.s, c.hk, c.hv, c.dk, c.dv);
    let q =
        repeat_heads(&c.q.astype(DType::F32)?, b, s, hk, dk, hv / hk)?.transpose(&[0, 2, 1, 3])?;
    let k =
        repeat_heads(&c.k.astype(DType::F32)?, b, s, hk, dk, hv / hk)?.transpose(&[0, 2, 1, 3])?;
    let v = c.v.astype(DType::F32)?.transpose(&[0, 2, 1, 3])?;
    let beta = c.beta.astype(DType::F32)?.transpose(&[0, 2, 1])?;
    let g = c.g.astype(DType::F32)?.transpose(&[0, 2, 1])?;
    let mut state = c.state_in.try_clone()?;
    let mut ys: Vec<MlxArray> = Vec::with_capacity(s);
    for t in 0..s {
        let qt = q.slice(
            &[0, 0, t as i32, 0],
            &[b as i32, hv as i32, t as i32 + 1, dk as i32],
            &[1, 1, 1, 1],
        )?;
        let kt = k.slice(
            &[0, 0, t as i32, 0],
            &[b as i32, hv as i32, t as i32 + 1, dk as i32],
            &[1, 1, 1, 1],
        )?;
        let vt = v.slice(
            &[0, 0, t as i32, 0],
            &[b as i32, hv as i32, t as i32 + 1, dv as i32],
            &[1, 1, 1, 1],
        )?;
        let gt = g.slice(
            &[0, 0, t as i32],
            &[b as i32, hv as i32, t as i32 + 1],
            &[1, 1, 1],
        )?;
        let bt = beta.slice(
            &[0, 0, t as i32],
            &[b as i32, hv as i32, t as i32 + 1],
            &[1, 1, 1],
        )?;
        let decay = reshape(&gt, &[b, hv, 1, 1])?;
        state = state.multiply(&decay)?;
        let ktt = kt.transpose(&[0, 1, 3, 2])?;
        let kv_mem = state.matmul(&ktt)?.transpose(&[0, 1, 3, 2])?;
        let delta = vt
            .subtract(&kv_mem)?
            .multiply(&reshape(&bt, &[b, hv, 1, 1])?)?;
        state = state.add(&delta.transpose(&[0, 1, 3, 2])?.matmul(&kt).map_err(|e| {
            Error::Mlx(format!(
                "t={t} update delta={:?} kt={:?}: {e}",
                delta.shape(),
                kt.shape()
            ))
        })?)?;
        let y = state
            .matmul(&qt.transpose(&[0, 1, 3, 2])?)
            .map_err(|e| {
                Error::Mlx(format!(
                    "t={t} readout state={:?} qt={:?}: {e}",
                    state.shape(),
                    qt.shape()
                ))
            })?
            .transpose(&[0, 1, 3, 2])?;
        ys.push(y);
    }
    let refs: Vec<&MlxArray> = ys.iter().collect();
    let y = concatenate(&refs, 2)?.transpose(&[0, 2, 1, 3])?;
    Ok((y, state))
}

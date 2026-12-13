use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::Mutex;

use tachyon_core::{DType, Error};
use tachyon_formats::GgmlType;

use crate::kernels::ProjectionKind;
use crate::kernels::{Kernels, Linear, LinearJob, Weights};
use crate::reference;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Slot {
    bank: u32,
    index: u32,
}

#[repr(C)]
struct Product {
    weights: *const u8,
    x: *const f32,
    y: *mut f32,
    slot: Slot,
}

#[repr(C)]
struct Route {
    gate: Slot,
    up: Slot,
    down: Slot,
    scale: f32,
}

#[repr(C)]
struct Projection {
    data: *const u8,
    bytes: usize,
    key: u64,
    ty: u32,
    rows: u32,
    cols: u32,
}

impl Projection {
    fn checked(w: &Linear) -> Option<Self> {
        let Weights::Gguf(q) = &w.weights else {
            return None;
        };
        let block = q.ty.block_size() as usize;
        if !(1..=65535).contains(&w.rows)
            || !(1..=65535).contains(&w.cols)
            || !w.cols.is_multiple_of(block)
            || q.bytes.len() > 128 << 20
            || w.cols / block * q.ty.block_bytes() as usize * w.rows != q.bytes.len()
            || w.id >= u32::MAX as usize
        {
            return None;
        }
        Some(Self {
            data: q.bytes.as_slice().as_ptr(),
            bytes: q.bytes.len(),
            key: (w.id as u64 + 1) << 32,
            ty: q.ty.id(),
            rows: w.rows as u32,
            cols: w.cols as u32,
        })
    }
}

unsafe extern "C" {
    fn tv_pair(
        ctx: *mut c_void,
        a: *const Projection,
        b: *const Projection,
        streams: u32,
        x: *const f32,
        y: *mut f32,
        inject: *mut f32,
        err: *mut c_char,
        cap: usize,
    ) -> i32;

    fn tv_moe(
        ctx: *mut c_void,
        routes: *const Route,
        count: u32,
        x: *const f32,
        y: *mut f32,
        width: u32,
        hidden: u32,
        gate_type: u32,
        down_type: u32,
        err: *mut c_char,
        cap: usize,
    ) -> i32;

    fn tv_create(
        code: *const u8,
        len: usize,
        shuffle: *const u8,
        shuffle_len: usize,
        name: *mut c_char,
        name_cap: usize,
        err: *mut c_char,
        cap: usize,
    ) -> *mut c_void;
    fn tv_upload_experts(
        ctx: *mut c_void,
        id: u32,
        weights: *const *const u8,
        bytes: usize,
        count: u32,
    ) -> bool;
    fn tv_destroy(ctx: *mut c_void);
    fn tv_linear(
        ctx: *mut c_void,
        jobs: *const Product,
        bytes: usize,
        count: u32,
        cols: u32,
        rows: u32,
        batch: u32,
        ty: u32,
        cache_id: u64,
        err: *mut c_char,
        cap: usize,
    ) -> i32;
}

struct Context(NonNull<c_void>);

// SAFETY: Vulkan handles are not thread-affine. The mutex serializes queue and buffer use.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this owns the sole handle returned by tv_create.
        unsafe { tv_destroy(self.0.as_ptr()) }
    }
}

pub(crate) struct Vulkan {
    ctx: Mutex<Context>,
    name: String,
    fused: bool,
    experts: Option<HashMap<usize, Slot>>,
}

fn message(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

impl Vulkan {
    pub(crate) fn new() -> Result<Self, Error> {
        let code = include_bytes!(concat!(env!("OUT_DIR"), "/matvec.spv"));
        let shuffle = include_bytes!(concat!(env!("OUT_DIR"), "/matvec_shuffle.spv"));
        let mut name = [0u8; 256];
        let mut err = [0u8; 512];
        // SAFETY: all buffers are live for this call and their lengths are supplied.
        let handle = unsafe {
            tv_create(
                code.as_ptr(),
                code.len(),
                shuffle.as_ptr(),
                shuffle.len(),
                name.as_mut_ptr().cast(),
                name.len(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        let ctx = NonNull::new(handle).ok_or_else(|| Error::Io(message(&err)))?;
        Ok(Self {
            ctx: Mutex::new(Context(ctx)),
            name: message(&name),
            fused: false,
            experts: None,
        })
    }

    pub(crate) fn resident() -> Result<Self, Error> {
        let mut gpu = Self::new()?;
        gpu.fused = std::env::var("TACHYON_VULKAN_FUSED").as_deref() == Ok("1");
        gpu.experts = Some(HashMap::new());
        Ok(gpu)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        id: Option<u32>,
        ty: GgmlType,
        bytes: &[u8],
        cols: usize,
        x: &[f32],
        batch: usize,
        y: &mut [f32],
    ) -> Result<(), Error> {
        let invalid = || Error::InvalidConfig("invalid Vulkan linear dimensions".into());
        let block = ty.block_size() as usize;
        if cols == 0
            || !cols.is_multiple_of(block)
            || batch == 0
            || batch > 65535
            || !y.len().is_multiple_of(batch)
            || cols.checked_mul(batch) != Some(x.len())
            || x.len() > u32::MAX as usize / 4
        {
            return Err(invalid());
        }
        let rows = y.len() / batch;
        let stride = (cols / block)
            .checked_mul(ty.block_bytes() as usize)
            .ok_or_else(invalid)?;
        if rows == 0 || stride.checked_mul(rows) != Some(bytes.len()) {
            return Err(invalid());
        }
        // Stay within Vulkan's minimum guaranteed storage range and dispatch count.
        const LIMIT: usize = 128 << 20;
        let chunk = 65535.min(LIMIT / stride).min(LIMIT / (batch * 4));
        if chunk == 0 || x.len() > LIMIT / 4 {
            return Err(invalid());
        }
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| Error::Io("Vulkan context poisoned".into()))?;
        let mut tmp = Vec::new();
        for start in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - start);
            let w = &bytes[start * stride..(start + n) * stride];
            let scatter = batch > 1 && rows > chunk;
            let dst = if scatter {
                tmp.resize(batch * n, 0.0);
                &mut tmp[..]
            } else {
                &mut y[start..start + batch * n]
            };
            let mut err = [0u8; 512];
            // The loader assigns stable matrix IDs. Above 512 inputs the output
            // buffer limit can change chunk boundaries, so use staging instead.
            let slot = id
                .and_then(|id| self.experts.as_ref()?.get(&(id as usize)))
                .copied()
                .unwrap_or_default();
            let key = match (id, u32::try_from(start)) {
                (Some(id), Ok(start)) if slot.bank == 0 && batch <= 512 && id < u32::MAX => {
                    ((id as u64 + 1) << 32) | start as u64
                }
                _ => 0,
            };
            // SAFETY: sizes are checked above. The synchronous call retains no slice pointers.
            let status = unsafe {
                tv_linear(
                    ctx.0.as_ptr(),
                    &Product {
                        weights: w.as_ptr(),
                        x: x.as_ptr(),
                        y: dst.as_mut_ptr(),
                        slot: if n == rows { slot } else { Slot::default() },
                    },
                    w.len(),
                    1,
                    cols as u32,
                    n as u32,
                    batch as u32,
                    ty.id(),
                    key,
                    err.as_mut_ptr().cast(),
                    err.len(),
                )
            };
            if status != 0 {
                return Err(Error::Io(message(&err)));
            }
            if scatter {
                for (row, part) in y.chunks_exact_mut(rows).zip(tmp.chunks_exact(n)) {
                    row[start..start + n].copy_from_slice(part);
                }
            }
        }
        Ok(())
    }
}

impl Vulkan {
    fn product(
        &self,
        id: Option<u32>,
        w: &Linear,
        x: &[f32],
        batch: usize,
        y: &mut [f32],
    ) -> Result<(), Error> {
        if w.rows.checked_mul(batch) != Some(y.len()) {
            return Err(Error::InvalidConfig("Vulkan output shape mismatch".into()));
        }
        let (ty, bytes) = match &w.weights {
            Weights::Gguf(g) => (g.ty, &g.bytes),
            Weights::Dense(f) => (
                match f.dtype {
                    DType::F16 => GgmlType::F16,
                    DType::BF16 => GgmlType::Bf16,
                    DType::F32 => GgmlType::F32,
                    other => return Err(Error::UnsupportedDType(other)),
                },
                &f.bytes,
            ),
            Weights::Quantized(_) => {
                reference::linear(w, x, batch, y);
                return Ok(());
            }
        };
        if !matches!(
            ty,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Bf16
                | GgmlType::Q8_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Iq4Nl
                | GgmlType::Iq4Xs
        ) {
            return Err(Error::InvalidQuant(format!(
                "unsupported Vulkan type {ty:?}"
            )));
        }
        if self.fused
            && ty == GgmlType::F32
            && w.rows == 1
            && batch == 1
            && !x.is_empty()
            && x.len() == w.cols
            && bytes.len() == w.cols * 4
        {
            y[0] = scalar_gate(bytes.as_slice(), x);
            return Ok(());
        }
        self.dispatch(id, ty, bytes.as_slice(), w.cols, x, batch, y)
    }
}

// The shared-expert gate has a single output. Keep the shader's lane
// accumulation and binary reduction order, avoiding a one-workgroup submit.
fn scalar_gate(weights: &[u8], x: &[f32]) -> f32 {
    let mut sums = [0.0; 64];
    for (i, (w, &v)) in weights.as_chunks::<4>().0.iter().zip(x).enumerate() {
        let a = f32::from_le_bytes(*w);
        sums[i % 64] = a.mul_add(v, sums[i % 64]);
    }
    for stride in [32, 16, 8, 4, 2, 1] {
        for i in 0..stride {
            sums[i] += sums[i + stride];
        }
    }
    sums[0]
}

impl Kernels for Vulkan {
    fn pack_projections(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        if self.experts.is_some() {
            "vulkan-resident"
        } else {
            "vulkan"
        }
    }

    fn prepare_experts(&mut self, bank: &crate::device::ExpertBank) -> Result<(), Error> {
        let Some(slots) = &mut self.experts else {
            return Ok(());
        };
        // Gate and up products share a dispatch. Down products use a separate bank.
        for (left, right) in [
            (bank.gate.as_slice(), bank.up.as_slice()),
            (bank.down.as_slice(), &[][..]),
        ] {
            let matrices = left.iter().chain(right);
            let Some(first) = matrices.clone().next() else {
                continue;
            };
            let Weights::Gguf(g) = &first.weights else {
                continue;
            };
            let Ok(capacity) = u32::try_from(matrices.clone().count()) else {
                continue;
            };
            let Some(id) = u32::try_from(first.id).ok().and_then(|v| v.checked_add(1)) else {
                continue;
            };
            let Some(ptrs) = matrices
                .clone()
                .map(|w| match &w.weights {
                    Weights::Gguf(other)
                        if other.ty == g.ty && other.bytes.len() == g.bytes.len() =>
                    {
                        Some(other.bytes.as_slice().as_ptr())
                    }
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let ctx = self
                .ctx
                .get_mut()
                .map_err(|_| Error::Io("Vulkan context poisoned".into()))?;
            // SAFETY: the mapped matrices have equal byte lengths and stay live
            // through the synchronous copy. No host pointers are retained.
            if !unsafe {
                tv_upload_experts(ctx.0.as_ptr(), id, ptrs.as_ptr(), g.bytes.len(), capacity)
            } {
                continue;
            }
            for (index, w) in matrices.enumerate() {
                slots.insert(
                    w.id,
                    Slot {
                        bank: id,
                        index: index as u32,
                    },
                );
            }
        }
        Ok(())
    }
    fn projection_pair(
        &self,
        first: &Linear,
        second: &Linear,
        input: &[f32],
        kind: ProjectionKind,
    ) -> crate::kernels::PairOutput<Vec<f32>> {
        if (!self.fused && kind != ProjectionKind::Parallel)
            || first.cols != input.len()
            || first.id == second.id
        {
            return Ok(None);
        }
        let (Some(a), Some(b)) = (Projection::checked(first), Projection::checked(second)) else {
            return Ok(None);
        };
        let (mode, rows, extra) = match kind {
            ProjectionKind::Parallel if second.cols == input.len() => {
                (u32::MAX, first.rows, second.rows)
            }
            ProjectionKind::SharedExpert if first.rows == 2 * second.cols => (0, second.rows, 0),
            ProjectionKind::Hyper(n)
                if n > 0
                    && n <= first.rows
                    && first.rows == second.cols + n
                    && second.rows == input.len()
                    && second.rows.is_multiple_of(n) =>
            {
                (n as u32, second.rows / n, n)
            }
            _ => return Ok(None),
        };
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| Error::Io("Vulkan context poisoned".into()))?;
        let mut y = vec![0.; rows];
        let mut inject = vec![0.; extra];
        let mut err = [0u8; 512];
        // SAFETY: the two validated matrices live through submission. The
        // output and optional injection buffers have the checked dimensions.
        let status = unsafe {
            tv_pair(
                ctx.0.as_ptr(),
                &a,
                &b,
                mode,
                input.as_ptr(),
                y.as_mut_ptr(),
                inject.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        match status {
            0 => {
                if let ProjectionKind::Hyper(streams) = kind {
                    for v in &mut inject {
                        *v = 2.0 * reference::sigmoid(*v / streams as f32);
                    }
                }
                Ok(Some((y, inject)))
            }
            -1 => Ok(None),
            _ => Err(Error::Io(message(&err))),
        }
    }

    fn routed_token(
        &self,
        bank: &crate::device::ExpertBank,
        x: &[f32],
        groups: &[Vec<(usize, f32)>],
    ) -> Result<Option<Vec<f32>>, Error> {
        if !self.fused || x.is_empty() || x.len() > 65535 || !(1..=14).contains(&bank.top_k) {
            return Ok(None);
        }
        let Some(slots) = &self.experts else {
            return Ok(None);
        };
        let mut routes = Vec::with_capacity(bank.top_k);
        let mut shape = None;
        for (i, members) in groups.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let [(0, scale)] = members.as_slice() else {
                return Ok(None);
            };
            let (g, u, d) = (&bank.gate[i], &bank.up[i], &bank.down[i]);
            let (Some(&gate), Some(&up), Some(&down)) =
                (slots.get(&g.id), slots.get(&u.id), slots.get(&d.id))
            else {
                return Ok(None);
            };
            let (Weights::Gguf(a), Weights::Gguf(b), Weights::Gguf(c)) =
                (&g.weights, &u.weights, &d.weights)
            else {
                return Ok(None);
            };
            let hidden = g.rows;
            let current = (hidden, a.ty.id(), c.ty.id());
            if !(1..=65535).contains(&hidden)
                || a.ty != b.ty
                || g.cols != x.len()
                || u.rows != hidden
                || u.cols != x.len()
                || d.rows != x.len()
                || d.cols != hidden
                || shape.is_some_and(|s| s != current)
            {
                return Ok(None);
            }
            for (w, q) in [(g, a), (u, b), (d, c)] {
                let block = q.ty.block_size() as usize;
                if !w.cols.is_multiple_of(block)
                    || w.cols / block * q.ty.block_bytes() as usize * w.rows != q.bytes.len()
                {
                    return Err(Error::InvalidConfig("invalid routed matrix extent".into()));
                }
            }
            shape = Some(current);
            routes.push(Route {
                gate,
                up,
                down,
                scale: *scale,
            });
        }
        let Some((hidden, gate_type, down_type)) = shape else {
            return Ok(None);
        };
        if routes.len() != bank.top_k {
            return Ok(None);
        }
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| Error::Io("Vulkan context poisoned".into()))?;
        let mut err = [0u8; 512];
        let mut y = vec![0.; x.len()];
        // SAFETY: all extents were checked against the uploaded matrices. The
        // runtime reads the routes and finishes writing y before returning.
        let status = unsafe {
            tv_moe(
                ctx.0.as_ptr(),
                routes.as_ptr(),
                routes.len() as u32,
                x.as_ptr(),
                y.as_mut_ptr(),
                x.len() as u32,
                hidden as u32,
                gate_type,
                down_type,
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        match status {
            0 => Ok(Some(y)),
            -1 => Ok(None),
            _ => Err(Error::Io(message(&err))),
        }
    }

    fn expert_resident(&self, id: usize) -> bool {
        self.experts.as_ref().is_some_and(|m| m.contains_key(&id))
    }

    fn device(&self) -> String {
        match &self.experts {
            Some(slots) => format!(
                "{}, {} resident expert matrices{}",
                self.name,
                slots.len(),
                if self.fused {
                    ", fused projections"
                } else {
                    ""
                }
            ),
            None => self.name.clone(),
        }
    }

    fn linear(&self, w: &Linear, x: &[f32], batch: usize, y: &mut [f32]) -> Result<(), Error> {
        self.product(u32::try_from(w.id).ok(), w, x, batch, y)
    }

    fn linears(&self, jobs: &mut [LinearJob<'_>]) -> Result<(), Error> {
        // Repeated prompt routes can use the same bank offset for several
        // rows. Keep staged weights grouped so they are only uploaded once.
        if jobs.len() > 1
            && jobs.iter().any(|j| j.rows > 1)
            && jobs.iter().all(|j| {
                self.expert_resident(j.w.id)
                    && j.w.cols > 0
                    && j.w.rows > 0
                    && j.w.cols.checked_mul(j.rows) == Some(j.x.len())
                    && j.w.rows.checked_mul(j.rows) == Some(j.y.len())
            })
        {
            let mut batch = Vec::with_capacity(28);
            for j in jobs {
                for (x, y) in
                    j.x.chunks_exact(j.w.cols)
                        .zip(j.y.chunks_exact_mut(j.w.rows))
                {
                    batch.push(LinearJob {
                        w: j.w,
                        x,
                        y,
                        rows: 1,
                    });
                    if batch.len() == 28 {
                        self.linears(&mut batch)?;
                        batch.clear();
                    }
                }
            }
            return self.linears(&mut batch);
        }
        // A decode step sends many independent matrices of the same shape.
        // Use the second dispatch axis for experts instead of prompt rows.
        let mut remaining = jobs;
        while let Some(first) = remaining.first() {
            let (cols, rows) = (first.w.cols, first.w.rows);
            let count = match &first.w.weights {
                Weights::Gguf(g)
                    if cols > 0
                        && rows > 0
                        && rows <= 65535
                        && cols.is_multiple_of(g.ty.block_size() as usize)
                        && matches!(
                            g.ty,
                            GgmlType::Q4K
                                | GgmlType::Q5K
                                | GgmlType::Q6K
                                | GgmlType::Iq4Xs
                                | GgmlType::Iq4Nl
                                | GgmlType::Q8_0
                        ) =>
                {
                    let bytes = g.bytes.len();
                    let expected = (cols / g.ty.block_size() as usize)
                        .checked_mul(g.ty.block_bytes() as usize)
                        .and_then(|n| n.checked_mul(rows));
                    if expected != Some(bytes) {
                        return Err(Error::InvalidConfig("invalid expert shape".into()));
                    }
                    let limit = (128 << 20) / bytes.max(cols.saturating_mul(4)).max(rows * 4);
                    remaining
                        .iter()
                        .take(limit.min(28))
                        .take_while(|j| {
                            j.rows == 1
                                && j.w.rows == rows
                                && j.w.cols == cols
                                && j.x.len() == cols
                                && j.y.len() == rows
                                && matches!(&j.w.weights, Weights::Gguf(other)
                            if other.ty == g.ty && other.bytes.len() == bytes)
                        })
                        .count()
                }
                _ => 0,
            };
            let (group, rest) = remaining.split_at_mut(count.max(1));
            remaining = rest;
            if count < 2 {
                let job = &mut group[0];
                let id = u32::try_from(job.w.id)
                    .ok()
                    .filter(|_| self.expert_resident(job.w.id));
                self.product(id, job.w, job.x, job.rows, job.y)?;
                continue;
            }
            let Weights::Gguf(g) = &group[0].w.weights else {
                unreachable!()
            };
            let (ty, bytes) = (g.ty.id(), g.bytes.len());
            let products: Vec<_> = group
                .iter_mut()
                .map(|j| {
                    let Weights::Gguf(g) = &j.w.weights else {
                        unreachable!()
                    };
                    Product {
                        weights: g.bytes.as_slice().as_ptr(),
                        x: j.x.as_ptr(),
                        y: j.y.as_mut_ptr(),
                        slot: self
                            .experts
                            .as_ref()
                            .and_then(|m| m.get(&j.w.id))
                            .copied()
                            .unwrap_or_default(),
                    }
                })
                .collect();
            let ctx = self
                .ctx
                .lock()
                .map_err(|_| Error::Io("Vulkan context poisoned".into()))?;
            let mut err = [0u8; 512];
            // SAFETY: every matrix and distinct output above has the checked shape.
            // The job slices outlive the synchronous queue submission.
            let status = unsafe {
                tv_linear(
                    ctx.0.as_ptr(),
                    products.as_ptr(),
                    bytes,
                    count as u32,
                    cols as u32,
                    rows as u32,
                    count as u32,
                    ty,
                    0,
                    err.as_mut_ptr().cast(),
                    err.len(),
                )
            };
            if status != 0 {
                return Err(Error::Io(message(&err)));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GgmlType::*;

    fn test_matrix(id: usize, rows: usize, cols: usize) -> Linear {
        use crate::kernels::GgufWeights;
        use crate::weights::Bytes;

        let data: Vec<_> = (0..rows * cols)
            .flat_map(|i| (((i * 29 + id * 17) % 41) as f32 / 100. - 0.2).to_le_bytes())
            .collect();
        Linear {
            id,
            rows,
            cols,
            weights: Weights::Gguf(GgufWeights {
                ty: F32,
                bytes: Bytes::from_slice(&data),
            }),
        }
    }
    #[test]
    fn scalar_gate_matches_single_workgroup() {
        let mut gpu = Vulkan::new().unwrap();
        for n in [1, 63, 64, 65, 2048] {
            let w = test_matrix(n, 1, n);
            let x: Vec<_> = (0..n).map(|i| (i % 71) as f32 / 57. - 0.5).collect();
            let mut expected = [0.];
            let mut actual = [0.];
            gpu.fused = false;
            gpu.linear(&w, &x, 1, &mut expected).unwrap();
            gpu.fused = true;
            gpu.linear(&w, &x, 1, &mut actual).unwrap();
            assert!((actual[0] - expected[0]).abs() < 1e-5);
        }
    }

    #[test]
    fn independent_projections_share_input_and_preserve_outputs() {
        let gpu = Vulkan::new().unwrap();
        let a = test_matrix(1, 71, 129);
        let b = test_matrix(2, 9, 129);
        let x = vec![0.35; 129];
        let (y, z) = gpu
            .projection_pair(&a, &b, &x, ProjectionKind::Parallel)
            .unwrap()
            .unwrap();
        for (w, actual) in [(&a, y), (&b, z)] {
            let mut expected = vec![0.; w.rows];
            gpu.linear(w, &x, 1, &mut expected).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn fused_dense_pairs_match_separate_projections() {
        let mut gpu = Vulkan::resident().unwrap();
        gpu.fused = true;
        let x = (0..132).map(|i| (i as f32 - 66.) / 50.).collect::<Vec<_>>();
        for streams in [0, 4] {
            let a = test_matrix(11 + streams, if streams == 0 { 66 } else { 37 }, 132);
            let b = test_matrix(12 + streams, 132, 33);
            let mut first = vec![0.; a.rows];
            gpu.linear(&a, &x, 1, &mut first).unwrap();
            let (low, inject) = if streams == 0 {
                let (g, u) = first.split_at_mut(33);
                reference::mul_act(u, g, crate::device::Act::Silu);
                (u.to_vec(), None)
            } else {
                reference::hc_gates(&first, 1, 33, 4, true)
            };
            let mut out = vec![0.; 132];
            gpu.linear(&b, &low, 1, &mut out).unwrap();
            if streams != 0 {
                out = reference::hc_mix(&out, &x, 1, 4, 33);
            }
            for _ in 0..2 {
                let (actual, gate) = gpu
                    .projection_pair(
                        &a,
                        &b,
                        &x,
                        if streams == 0 {
                            ProjectionKind::SharedExpert
                        } else {
                            ProjectionKind::Hyper(streams)
                        },
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(gate, inject.clone().unwrap_or_default());
                assert_eq!(actual.len(), out.len());
                for (v, w) in actual.iter().zip(&out) {
                    assert!((v - w).abs() < 1e-5, "{v} vs {w}");
                }
            }
            assert!(
                gpu.projection_pair(&a, &b, &x, ProjectionKind::Hyper(2))
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn fused_routes_preserve_expert_order_and_handle_tail_columns() {
        use crate::device::ExpertBank;
        let bank = ExpertBank {
            layer: 0,
            router: vec![0.; 3 * 67],
            top_k: 2,
            gate: (1..4).map(|id| test_matrix(id, 39, 67)).collect(),
            up: (4..7).map(|id| test_matrix(id, 39, 67)).collect(),
            down: (7..10).map(|id| test_matrix(id, 67, 39)).collect(),
        };
        let mut gpu = Vulkan::resident().unwrap();
        gpu.fused = true;
        let x: Vec<_> = (0..67).map(|i| i as f32 / 23. - 1.).collect();
        let groups = [vec![(0, 0.3)], vec![], vec![(0, 0.7)]];
        assert!(gpu.routed_token(&bank, &x, &groups).unwrap().is_none());
        gpu.prepare_experts(&bank).unwrap();
        if !gpu.expert_resident(1) || !gpu.expert_resident(7) {
            return; // Discrete GPUs use the staged path.
        }
        for groups in [groups, [vec![], vec![(0, 0.8)], vec![(0, 0.2)]]] {
            let expected =
                reference::moe_routed(&bank, &x, 1, &groups, |jobs| gpu.linears(jobs)).unwrap();
            let actual = gpu.routed_token(&bank, &x, &groups).unwrap().unwrap();
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() <= 1e-5, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn quantized_and_dense_products_match_reference() {
        let gpu = Vulkan::new().unwrap();
        for ty in [Q4K, Q5K, Q6K, Q8_0, Iq4Nl, Iq4Xs, F16, Bf16, F32] {
            let cols = 3 * ty.block_size() as usize;
            let stride = 3 * ty.block_bytes() as usize;
            let mut bytes: Vec<_> = (0..5 * stride)
                .map(|i| ((i * 137 + i / 7) % 251) as u8)
                .collect();
            for block in bytes.chunks_exact_mut(ty.block_bytes() as usize) {
                let off = if ty == Q6K { 208 } else { 0 };
                block[off..off + 2].copy_from_slice(&0x1800u16.to_le_bytes());
                match ty {
                    Q4K | Q5K => block[2..4].copy_from_slice(&0x2400u16.to_le_bytes()),
                    F32 => block.copy_from_slice(&0.125f32.to_le_bytes()),
                    Bf16 => block.copy_from_slice(&0x3e00u16.to_le_bytes()),
                    _ => {}
                }
            }
            for batch in [3, 1, 2, 4, 5, 6, 7, 8, 9] {
                let id = (batch != 3).then_some(ty.id());
                let x: Vec<_> = (0..batch * cols)
                    .map(|i| ((i % 37) as f32 - 18.) / 37.)
                    .collect();
                let mut y = vec![f32::NAN; batch * 5];
                gpu.dispatch(id, ty, &bytes, cols, &x, batch, &mut y)
                    .unwrap();
                for (i, &actual) in y.iter().enumerate() {
                    let mut row = vec![0.; cols];
                    let start = (i % 5) * stride;
                    tachyon_formats::dequantize_row_into(
                        ty,
                        &bytes[start..start + stride],
                        &mut row,
                    )
                    .unwrap();
                    let offset = (i / 5) * cols;
                    let expected = reference::dot(&row, &x[offset..offset + cols]);
                    assert!(
                        (actual - expected).abs() < 0.0005 + expected.abs() * 1e-5,
                        "{ty:?} output {i}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn specialized_shaders_decode_each_column_and_tail() {
        let gpu = Vulkan::new().unwrap();
        for ty in [Q4K, Q5K, Q6K, Iq4Xs, Iq4Nl, Q8_0, F16, Bf16, F32] {
            let blocks = match ty {
                Q4K | Q5K | Q6K | Iq4Xs => 1,
                Q8_0 | Iq4Nl => 9,
                _ => 321,
            };
            let cols = blocks * ty.block_size() as usize;
            let stride = blocks * ty.block_bytes() as usize;
            let mut bytes = vec![0u8; 3 * stride];
            for (i, b) in bytes
                .chunks_exact_mut(ty.block_bytes() as usize)
                .enumerate()
            {
                for (j, v) in b.iter_mut().enumerate() {
                    *v = (i * 71 + j * 29 + j / 16) as u8;
                }
                let scale = if ty == Q6K { 208 } else { 0 };
                b[scale..scale + 2].copy_from_slice(&(0x3000 + (i % 256) as u16).to_le_bytes());
                if matches!(ty, Q4K | Q5K) {
                    b[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
                } else if ty == F32 {
                    b.copy_from_slice(&(i as f32 - 400.).to_le_bytes());
                }
            }
            // A basis vector isolates one decoded weight, including both halves
            // of a packed byte and the last incomplete group of 64 lanes.
            let mut inputs = vec![0.; cols * cols];
            for i in 0..cols {
                inputs[i * cols + i] = 1.;
            }
            let mut outputs = vec![f32::NAN; cols * 3];
            gpu.dispatch(None, ty, &bytes, cols, &inputs, cols, &mut outputs)
                .unwrap();
            let mut row = vec![0.; cols];
            for (r, raw) in bytes.chunks_exact(stride).enumerate() {
                tachyon_formats::dequantize_row_into(ty, raw, &mut row).unwrap();
                for (col, &expected) in row.iter().enumerate() {
                    assert_eq!(outputs[col * 3 + r], expected, "{ty:?} row {r} col {col}");
                }
            }
        }
    }

    #[test]
    fn oversized_output_scattered_across_dispatches() {
        let gpu = Vulkan::new().unwrap();
        let rows = 65537;
        let bytes: Vec<_> = (0..rows).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let mut out = vec![0.; 2 * rows];
        gpu.dispatch(Some(0), F32, &bytes, 1, &[1., -1.], 2, &mut out)
            .unwrap();
        for i in 0..rows {
            assert_eq!((out[i], out[i + rows]), (i as f32, -(i as f32)));
        }
        assert!(
            gpu.dispatch(None, Q4K, &bytes, 1, &[1.], 1, &mut out)
                .is_err()
        );
    }
}

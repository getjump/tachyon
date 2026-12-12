//! Which layers go where: per-layer weight bytes from the checkpoint headers,
//! the checkpoint fingerprint both sides must agree on, and contiguous
//! splits (given explicitly or derived from what each device offers).

use std::collections::BTreeSet;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

use sha2::{Digest, Sha256};
use tachyon_core::Error;

/// What a head and its workers must agree on about the checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    pub n_layers: usize,
    pub fingerprint: String,
    pub sizes: LayerSizes,
}

impl Checkpoint {
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        let n_layers = tachyon_model::qwen4::Qwen4Config::from_dir(dir)?.n_layers;
        Ok(Self {
            n_layers,
            fingerprint: fingerprint(dir)?,
            sizes: layer_sizes(dir, n_layers)?,
        })
    }
}

/// Weight bytes per decoder layer, and of everything else (embedding,
/// final mixer, LM head), which every stage loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerSizes {
    pub layers: Vec<u64>,
    pub other: u64,
}

impl LayerSizes {
    pub fn total(&self) -> u64 {
        self.layers.iter().sum::<u64>() + self.other
    }

    /// Weight bytes a stage holding `span` loads.
    pub fn stage_bytes(&self, span: &Range<usize>) -> u64 {
        self.layers[span.clone()].iter().sum::<u64>() + self.other
    }
}

fn io(path: &Path, e: impl std::fmt::Display) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

pub(crate) fn shards(dir: &Path) -> Result<Vec<String>, Error> {
    let index = dir.join("model.safetensors.index.json");
    let text = std::fs::read_to_string(&index).map_err(|e| io(&index, e))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| io(&index, e))?;
    let map = v["weight_map"]
        .as_object()
        .ok_or_else(|| io(&index, "no weight_map"))?;
    let files: BTreeSet<String> = map
        .values()
        .filter_map(|f| f.as_str().map(str::to_string))
        .collect();
    Ok(files.into_iter().collect())
}

/// `model.layers.{i}.` -> `i`.
pub(crate) fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("model.layers.")?
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// The JSON header of a safetensors file.
pub(crate) fn shard_header(path: &Path) -> Result<Vec<u8>, Error> {
    let mut f = std::fs::File::open(path).map_err(|e| io(path, e))?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).map_err(|e| io(path, e))?;
    let len = u64::from_le_bytes(len);
    if len > 100 << 20 {
        return Err(io(path, format!("header of {len} bytes")));
    }
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header).map_err(|e| io(path, e))?;
    Ok(header)
}

/// Sum tensor bytes per layer from the safetensors headers (no tensor data
/// is read).
pub fn layer_sizes(dir: &Path, n_layers: usize) -> Result<LayerSizes, Error> {
    let mut sizes = LayerSizes {
        layers: vec![0; n_layers],
        other: 0,
    };
    for file in shards(dir)? {
        let path = dir.join(&file);
        let header = shard_header(&path)?;
        let v: serde_json::Value = serde_json::from_slice(&header).map_err(|e| io(&path, e))?;
        let tensors = v
            .as_object()
            .ok_or_else(|| io(&path, "header is not an object"))?;
        for (name, t) in tensors {
            if name == "__metadata__" {
                continue;
            }
            let offs = t["data_offsets"]
                .as_array()
                .and_then(|a| Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?)))
                .ok_or_else(|| io(&path, format!("{name}: no data_offsets")))?;
            let bytes = offs.1.saturating_sub(offs.0);
            match layer_of(name) {
                Some(i) if i < n_layers => sizes.layers[i] += bytes,
                Some(_) => {}
                None => sizes.other += bytes,
            }
        }
    }
    Ok(sizes)
}

/// A short id of the checkpoint: its config, its shard index, and each
/// shard's size and header (tensor names, dtypes, shapes, offsets). Tensor
/// bytes are not hashed. A head and a worker refuse each other when these
/// differ.
pub fn fingerprint(dir: &Path) -> Result<String, Error> {
    let mut h = Sha256::new();
    for name in ["config.json", "model.safetensors.index.json"] {
        let path = dir.join(name);
        let bytes = std::fs::read(&path).map_err(|e| io(&path, e))?;
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    }
    for file in shards(dir)? {
        let path = dir.join(&file);
        let size = std::fs::metadata(&path).map_err(|e| io(&path, e))?.len();
        let header = shard_header(&path)?;
        h.update((file.len() as u64).to_le_bytes());
        h.update(file.as_bytes());
        h.update(size.to_le_bytes());
        h.update((header.len() as u64).to_le_bytes());
        h.update(&header);
    }
    Ok(h.finalize().as_slice()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Parse `0..20,20..40` and check it covers `0..n_layers` in order without
/// gaps.
pub fn parse_split(text: &str, n_layers: usize) -> Result<Vec<Range<usize>>, Error> {
    let bad = |why: String| Error::InvalidConfig(format!("split {text:?}: {why}"));
    let mut spans = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (a, b) = part
            .split_once("..")
            .ok_or_else(|| bad(format!("{part:?} is not A..B")))?;
        let a: usize = a.trim().parse().map_err(|_| bad(format!("{a:?}")))?;
        let b: usize = b.trim().parse().map_err(|_| bad(format!("{b:?}")))?;
        spans.push(a..b);
    }
    check_cover(&spans, n_layers).map_err(bad)?;
    Ok(spans)
}

fn check_cover(spans: &[Range<usize>], n_layers: usize) -> Result<(), String> {
    let mut next = 0;
    for s in spans {
        if s.start != next || s.end <= s.start {
            return Err(format!(
                "{}..{} does not continue at {next}",
                s.start, s.end
            ));
        }
        next = s.end;
    }
    if next != n_layers {
        return Err(format!("covers 0..{next}, the model has {n_layers} layers"));
    }
    Ok(())
}

/// Contiguous spans, one per device in order, each device's share of the
/// layer bytes proportional to what it offers beyond the bytes every stage
/// loads. Every device gets at least one layer; a stage that would not fit
/// its budget is an error.
pub fn split_by_memory(sizes: &LayerSizes, budgets: &[u64]) -> Result<Vec<Range<usize>>, Error> {
    let n = sizes.layers.len();
    let k = budgets.len();
    if k == 0 || k > n {
        return Err(Error::InvalidConfig(format!("{k} devices for {n} layers")));
    }
    let room: Vec<u64> = budgets
        .iter()
        .map(|b| b.saturating_sub(sizes.other))
        .collect();
    let room_total: u64 = room.iter().sum();
    let layer_total: u64 = sizes.layers.iter().sum();
    if layer_total == 0 {
        return Err(Error::InvalidConfig(
            "no decoder layer weights found (tensor names outside model.layers.N)".into(),
        ));
    }
    if room_total < layer_total {
        return Err(Error::InvalidConfig(format!(
            "the layers need {:.1} GB, the devices offer {:.1} GB beyond the {:.1} GB each stage loads",
            gb(layer_total),
            gb(room_total),
            gb(sizes.other)
        )));
    }
    let mut spans = Vec::with_capacity(k);
    let mut start = 0;
    let mut acc_room = 0u64;
    let mut acc_bytes = 0u64;
    for (i, r) in room.iter().enumerate() {
        acc_room += r;
        let left_devices = k - i - 1;
        let target = (layer_total as u128 * acc_room as u128 / room_total as u128) as u64;
        let mut end = start;
        while end < n - left_devices
            && (end == start || acc_bytes + sizes.layers[end] / 2 <= target || i + 1 == k)
        {
            acc_bytes += sizes.layers[end];
            end += 1;
        }
        spans.push(start..end);
        start = end;
    }
    for (span, budget) in spans.iter().zip(budgets) {
        let need = sizes.stage_bytes(span);
        if need > *budget {
            return Err(Error::InvalidConfig(format!(
                "layers {}..{} need {:.1} GB, the device offers {:.1} GB",
                span.start,
                span.end,
                gb(need),
                gb(*budget)
            )));
        }
    }
    Ok(spans)
}

/// Spans for a head and its workers from a speed/economy `balance` in
/// `0..=1`. At 0 (speed) the head keeps as many leading layers as its budget
/// holds; at 1 (economy) as few as leave the rest within the workers'
/// budgets; in between, its layer bytes move linearly from one to the other.
/// The workers split what the head leaves in proportion to their offers. A
/// worker can get an empty span: it then holds nothing and stays out of the
/// pipeline, so at speed a model that fits the head runs on the head alone.
pub fn split_balanced(
    sizes: &LayerSizes,
    head: u64,
    workers: &[u64],
    balance: f64,
) -> Result<Vec<Range<usize>>, Error> {
    let n = sizes.layers.len();
    let balance = if balance.is_finite() {
        balance.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let prefix = |h: usize| sizes.layers[..h].iter().sum::<u64>();
    let fits =
        |h: usize| sizes.stage_bytes(&(0..h)) <= head && split_rest(sizes, h, workers).is_ok();
    let feasible: Vec<usize> = (1..=n).filter(|&h| fits(h)).collect();
    let (Some(&lo), Some(&hi)) = (feasible.first(), feasible.last()) else {
        return Err(Error::InvalidConfig(format!(
            "the model needs {:.1} GB; this head offers {:.1} GB and the workers {:.1} GB, \
             with {:.1} GB loaded by every stage",
            gb(sizes.total()),
            gb(head),
            gb(workers.iter().sum()),
            gb(sizes.other)
        )));
    };
    let target = prefix(hi) as f64 - balance * (prefix(hi) - prefix(lo)) as f64;
    let h = feasible
        .iter()
        .copied()
        .filter(|&h| prefix(h) as f64 <= target + 0.5)
        .max()
        .unwrap_or(lo);
    let rest = split_rest(sizes, h, workers)?;
    Ok(std::iter::once(0..h).chain(rest).collect())
}

/// The layers `h..` split over `workers` in proportion to their offers,
/// empty spans for the workers left without a layer.
fn split_rest(sizes: &LayerSizes, h: usize, workers: &[u64]) -> Result<Vec<Range<usize>>, Error> {
    let n = sizes.layers.len();
    let m = n - h;
    if m == 0 {
        return Ok(vec![n..n; workers.len()]);
    }
    let used = workers.len().min(m);
    if used == 0 {
        return Err(Error::InvalidConfig(
            "no worker for the remaining layers".into(),
        ));
    }
    let rest = LayerSizes {
        layers: sizes.layers[h..].to_vec(),
        other: sizes.other,
    };
    let mut spans: Vec<Range<usize>> = split_by_memory(&rest, &workers[..used])?
        .into_iter()
        .map(|r| r.start + h..r.end + h)
        .collect();
    spans.resize(workers.len(), n..n);
    Ok(spans)
}

pub fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(n: usize, each: u64, other: u64) -> LayerSizes {
        LayerSizes {
            layers: vec![each; n],
            other,
        }
    }

    #[test]
    fn parses_and_checks_splits() {
        assert_eq!(
            parse_split("0..20,20..40", 40).unwrap(),
            vec![0..20, 20..40]
        );
        assert_eq!(parse_split(" 0..40 ", 40).unwrap(), vec![0..40]);
        assert!(parse_split("0..20,21..40", 40).is_err());
        assert!(parse_split("0..20", 40).is_err());
        assert!(parse_split("0..20,20..20,20..40", 40).is_err());
        assert!(parse_split("0-20", 40).is_err());
    }

    #[test]
    fn balance_moves_layers_from_the_head_to_the_workers() {
        let s = sizes(40, 10, 5);
        assert_eq!(
            split_balanced(&s, 1000, &[205], 0.0).unwrap(),
            vec![0..40, 40..40],
            "at speed a model that fits stays on the head"
        );
        assert_eq!(
            split_balanced(&s, 1000, &[205], 1.0).unwrap(),
            vec![0..20, 20..40],
            "at economy the worker takes all it offers"
        );
        assert_eq!(split_balanced(&s, 1000, &[205], 0.5).unwrap()[0], 0..30);
        assert_eq!(
            split_balanced(&s, 205, &[1000], 0.0).unwrap(),
            vec![0..20, 20..40],
            "at speed the head still keeps only what fits"
        );
        assert_eq!(split_balanced(&s, 205, &[1000], 1.0).unwrap()[0], 0..1);
        assert_eq!(
            split_balanced(&s, 1000, &[105, 105], 1.0).unwrap(),
            vec![0..20, 20..30, 30..40]
        );
        assert!(split_balanced(&s, 100, &[100], 0.0).is_err());
        assert_eq!(
            split_balanced(&s, 1000, &[205], f64::NAN).unwrap()[0],
            0..40
        );
    }

    #[test]
    fn splits_in_proportion_to_room() {
        let s = sizes(40, 10, 5);
        assert_eq!(
            split_by_memory(&s, &[205, 205]).unwrap(),
            vec![0..20, 20..40]
        );
        let spans = split_by_memory(&s, &[305, 105]).unwrap();
        assert_eq!(spans, vec![0..30, 30..40]);
        let spans = split_by_memory(&s, &[1000, 1000, 1000]).unwrap();
        assert_eq!(spans.len(), 3);
        assert_eq!(spans.last().unwrap().end, 40);
        assert!(spans.iter().all(|r| r.len() >= 13 && r.len() <= 14));
    }

    #[test]
    fn every_device_gets_a_layer_and_limits_hold() {
        let s = sizes(4, 10, 0);
        let err = split_by_memory(&s, &[1000, 1]).unwrap_err().to_string();
        assert!(err.contains("need"), "{err}");
        let spans = split_by_memory(&s, &[1000, 10]).unwrap();
        assert_eq!(spans, vec![0..3, 3..4]);
        assert!(split_by_memory(&s, &[10, 10]).is_err());
        assert!(split_by_memory(&s, &[]).is_err());
    }

    #[test]
    fn layer_names() {
        assert_eq!(layer_of("model.layers.12.mlp.gate.weight"), Some(12));
        assert_eq!(layer_of("model.embed_tokens.weight"), None);
        assert_eq!(layer_of("mtp.layers.0.weight"), None);
    }
}

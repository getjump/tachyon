use super::{BackendError, CancelToken, DecodeGraph, GenerateRequest, Sampled, map_core};

const HORIZON: usize = 4;
const MAX_FORKS: usize = 4;

pub(super) struct Search {
    pub width: usize,
    pub forks: usize,
    pub previews: usize,
    next: usize,
    limit: usize,
    cancel: CancelToken,
}

impl Search {
    pub fn new(
        req: &GenerateRequest,
        graph: &impl DecodeGraph,
    ) -> Result<Option<Self>, BackendError> {
        let Some(width) = req.sampling.trajectory_width else {
            return Ok(None);
        };
        if !(2..=8).contains(&width) || !graph.preview_supported() {
            return Err(BackendError::Unavailable(
                "token search requires an MLX graph with rollback and trajectory_width 2..=8"
                    .into(),
            ));
        }
        Ok(Some(Self {
            width: width as usize,
            forks: 0,
            previews: 0,
            next: 0,
            limit: req.max_tokens,
            cancel: req.cancel.clone(),
        }))
    }

    pub fn uncertain(&self, step: usize, logits: &[f32], vocab: usize) -> bool {
        if self.forks >= MAX_FORKS
            || step < self.next
            || self.limit - step < 2
            || self.cancel.is_cancelled()
        {
            return false;
        }
        let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &x in logits.iter().take(vocab) {
            if x > first {
                second = first;
                first = x;
            } else if x > second {
                second = x;
            }
        }
        first - second <= std::f32::consts::LN_2
    }

    pub fn rerank(
        &mut self,
        graph: &mut impl DecodeGraph,
        step: usize,
        vocab: usize,
        eos: &[u32],
        sampled: &mut Sampled,
    ) -> Result<(), BackendError> {
        if eos.contains(&sampled.token) {
            return Ok(());
        }
        let depth = HORIZON.min(self.limit - step);
        let mut best = f32::NEG_INFINITY;
        let mut winner = (sampled.token, sampled.logprob);
        let mut alternatives = sampled
            .top
            .iter()
            .take(self.width)
            .copied()
            .filter(|&(t, _)| t != sampled.token && (t as usize) < vocab && !eos.contains(&t))
            .peekable();
        if alternatives.peek().is_none() {
            return Ok(());
        }
        for (root, lp) in std::iter::once(winner).chain(alternatives).take(self.width) {
            if self.cancel.is_cancelled() {
                return Ok(());
            }
            let mut score = lp;
            let mut len = 1;
            graph
                .preview(root, &mut |row| {
                    self.previews += 1;
                    let row = &row[..row.len().min(vocab)];
                    let Some((token, logprob)) = greedy_logprob(row) else {
                        score = f32::NEG_INFINITY;
                        return None;
                    };
                    score += logprob;
                    len += 1;
                    (len < depth && !eos.contains(&token) && !self.cancel.is_cancelled())
                        .then_some(token)
                })
                .map_err(map_core)?;
            score /= len as f32;
            if score > best {
                best = score;
                winner = (root, lp);
            }
        }
        self.next = step + depth;
        self.forks += 1;
        (sampled.token, sampled.logprob) = winner;
        Ok(())
    }
}

fn greedy_logprob(row: &[f32]) -> Option<(u32, f32)> {
    let (mut token, mut max) = (0, f32::NEG_INFINITY);
    for (i, &x) in row.iter().enumerate() {
        if x.is_finite() && x > max {
            token = i as u32;
            max = x;
        }
    }
    if !max.is_finite() {
        return None;
    }
    let sum: f64 = row
        .iter()
        .filter(|x| x.is_finite())
        .map(|x| f64::from(x - max).exp())
        .sum();
    Some((token, -sum.ln() as f32))
}

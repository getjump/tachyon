//! Qwen3.5 dense text forward, op for op with `mlx_lm/models/qwen3_5`:
//! pre-norm residual layers of gated full attention or GatedDeltaNet, each
//! followed by a dense SwiGLU MLP, then the final norm and the head.
//!
//! The mixers are the Qwen4 ones ([`crate::model::attention`],
//! [`crate::model::delta_net`]); only the residual stream and the MLP differ,
//! so both families share every device operation and kernel.

use tachyon_core::Error;
use tachyon_model::qwen3_5::Qwen35Config;

use crate::device::{Act, Device};
use crate::kernels::Linear;
use crate::model::{
    AttnGeom, Lin, Loader, Mixer, MixerState, State, attention, delta_net, inv_freq, load_mixer,
};
use crate::reference::dequant_row;
use crate::weights::{Access, Checkpoint, advise};
use crate::{Net, Shape, prefetch};

struct Layer<D: Device> {
    input_norm: D::Buf,
    mixer: Mixer<D>,
    post_norm: D::Buf,
    gate: Lin<D::Weight>,
    up: Lin<D::Weight>,
    down: Lin<D::Weight>,
}

pub(crate) struct Qwen35<D: Device> {
    cfg: Qwen35Config,
    /// Host table: a step reads one row per token.
    embed: Linear,
    lm_head: Lin<D::Weight>,
    norm: D::Buf,
    layers: Vec<Layer<D>>,
    inv_freq: D::Buf,
    linears: usize,
    resident: bool,
}

impl<D: Device> Qwen35<D> {
    pub(crate) fn load(ck: &Checkpoint, cfg: Qwen35Config, dev: &mut D) -> Result<Self, Error> {
        let c = &cfg;
        let group = match &c.quant {
            Some(q) if q.mode == "affine" => q.group_size,
            Some(q) => {
                return Err(Error::InvalidConfig(format!(
                    "the portable backend reads affine-quantized checkpoints, got {:?}",
                    q.mode
                )));
            }
            // Unquantized linears load as dense f32; the group is unused.
            None => 64,
        };
        if !c.n_heads.is_multiple_of(c.n_kv_heads)
            || !c
                .linear
                .num_value_heads
                .is_multiple_of(c.linear.num_key_heads)
        {
            return Err(Error::InvalidConfig("head counts do not divide".into()));
        }
        // mlx-vlm conversions, mlx_lm conversions and text-only checkpoints
        // each name the text model differently.
        let (root, head) = [
            ("language_model.model", "language_model.lm_head"),
            ("model.language_model", "lm_head"),
            ("model", "lm_head"),
        ]
        .into_iter()
        .find(|(root, _)| ck.has(&format!("{root}.embed_tokens.weight")))
        .ok_or_else(|| Error::InvalidConfig("checkpoint has no embed_tokens".into()))?;
        let mut ld = Loader::new(ck, dev, group);
        let embed = ld.host(&format!("{root}.embed_tokens"))?;
        let own_head = ck.has(&format!("{head}.weight"));
        let lm_head = if own_head {
            ld.linear(head)?
        } else if c.tie_word_embeddings {
            ld.prepare(embed.clone())?
        } else {
            return Err(Error::InvalidConfig("checkpoint has no lm_head".into()));
        };
        if own_head && prefetch::enabled() {
            // One row a token. Tied, the same bytes are the dense head.
            advise(&embed.ranges(), Access::Random);
        }
        let mut layers = Vec::with_capacity(c.n_layers);
        for i in 0..c.n_layers {
            let p = format!("{root}.layers.{i}");
            layers.push(Layer {
                input_norm: ld.vector_len(&format!("{p}.input_layernorm.weight"), c.hidden)?,
                mixer: load_mixer(&mut ld, &p, c.layer_types[i], &c.linear)?,
                post_norm: ld
                    .vector_len(&format!("{p}.post_attention_layernorm.weight"), c.hidden)?,
                gate: ld.linear(&format!("{p}.mlp.gate_proj"))?,
                up: ld.linear(&format!("{p}.mlp.up_proj"))?,
                down: ld.linear(&format!("{p}.mlp.down_proj"))?,
            });
        }
        let norm = ld.vector_len(&format!("{root}.norm.weight"), c.hidden)?;
        let resident = ld.resident();
        let linears = ld.linears();
        let inv_freq = ld.device().upload(&inv_freq(c.rope_theta, c.rope_dim))?;
        Ok(Self {
            cfg,
            embed,
            lm_head,
            norm,
            layers,
            inv_freq,
            linears,
            resident,
        })
    }

    fn embed_rows(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.hidden;
        let mut rows = vec![0f32; ids.len() * d];
        for (r, &t) in ids.iter().enumerate() {
            dequant_row(&self.embed, t as usize, &mut rows[r * d..(r + 1) * d]);
        }
        rows
    }

    /// Hints the weights of layer `stage`, or the head after the last layer.
    fn prefetch(&self, dev: &D, stage: usize, head: bool) {
        if self.resident {
            return;
        }
        if let Some(l) = self.layers.get(stage) {
            let mut w = l.mixer.weights();
            w.extend([&l.gate.w, &l.up.w, &l.down.w]);
            dev.prefetch(&w);
        } else if stage == self.layers.len() && head {
            dev.prefetch(&[&self.lm_head.w]);
        }
    }

    fn layer(
        &self,
        dev: &D,
        l: &Layer<D>,
        st: &mut MixerState<D::Buf>,
        h: &mut D::Buf,
        rows: usize,
        offset: usize,
    ) -> Result<(), Error> {
        let c = &self.cfg;
        let x = dev.rms_norm(h, &l.input_norm, c.hidden, c.eps)?;
        let y = match (&l.mixer, st) {
            (Mixer::Attn(a), MixerState::Attn { k, v }) => {
                let geom = AttnGeom {
                    heads: c.n_heads,
                    kv_heads: c.n_kv_heads,
                    head_dim: c.head_dim,
                    eps: c.eps,
                    gated: c.attn_output_gate,
                };
                attention(dev, a, &geom, &self.inv_freq, k, v, &x, rows, offset)?
            }
            (Mixer::DeltaNet(g), MixerState::DeltaNet { conv, rec }) => {
                delta_net(dev, g, &c.linear, c.eps, Act::Silu, conv, rec, &x, rows)?
            }
            _ => return Err(Error::InvalidConfig("layer state of another kind".into())),
        };
        dev.add(h, &y)?;
        let x = dev.rms_norm(h, &l.post_norm, c.hidden, c.eps)?;
        let gate = dev.linear(&l.gate.w, &x, rows)?;
        let mut up = dev.linear(&l.up.w, &x, rows)?;
        dev.mul_act(&mut up, &gate, Act::Silu)?;
        let y = dev.linear(&l.down.w, &up, rows)?;
        dev.add(h, &y)
    }
}

impl<D: Device> Net<D> for Qwen35<D> {
    fn new_state(&self, dev: &D) -> Result<State<D::Buf>, Error> {
        let mixers = self
            .layers
            .iter()
            .map(|l| l.mixer.new_state(dev, &self.cfg.linear))
            .collect::<Result<_, _>>()?;
        Ok(State::of_mixers(mixers))
    }

    fn forward(
        &self,
        dev: &D,
        st: &mut State<D::Buf>,
        ids: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, Error> {
        let (rows, d) = (ids.len(), self.cfg.hidden);
        let mut h = dev.upload(&self.embed_rows(ids))?;
        let offset = st.len;
        self.prefetch(dev, 0, want_logits);
        self.prefetch(dev, 1, want_logits);
        for (i, (l, ms)) in self.layers.iter().zip(st.mixers_mut()).enumerate() {
            self.prefetch(dev, i + 2, want_logits);
            self.layer(dev, l, ms, &mut h, rows, offset)?;
        }
        st.len += rows;
        if !want_logits {
            dev.sync()?;
            return Ok(None);
        }
        let last = dev.slice(&h, (rows - 1) * d, d)?;
        let x = dev.rms_norm(&last, &self.norm, d, self.cfg.eps)?;
        let logits = dev.linear(&self.lm_head.w, &x, 1)?;
        Ok(Some(dev.download(&logits)?))
    }

    fn linears(&self) -> usize {
        self.linears
    }

    fn shape(&self) -> Shape {
        let c = &self.cfg;
        Shape {
            family: "qwen3_5",
            layers: c.n_layers,
            hidden: c.hidden,
            experts: 0,
            top_k: 0,
            vocab: c.vocab,
            eos: c.eos.clone(),
        }
    }
}

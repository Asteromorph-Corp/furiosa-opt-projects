//! The diffusion module's parameters, named after the checkpoint's modules and uploaded once per token bucket into the
//! parameter cache: the score model and the atom part of `diffusion_conditioning` ([`Weights`]), the pair conditioning
//! ([`PairConditioner`]) and the faithful score model ([`FaithfulWeights`]). [`HostPrecision`] is the packing the fast
//! and faithful weights share. Fast Linear weights round to BF16; LayerNorm parameters stay FP32.
use super::shape::{AlignTables, AtomRows, AtomRowsBf16, AtomWindows, Chip, Hbm, TokenBucket, upload, zeros};
use super::tables;
use crate::host::pairformer::{ArchiveLayer, NamedWeights};
use crate::host::values::bf16_values;
use crate::kernel::ops_atom::{
    self as atom, BiasHeads, Block, BridgeChannels, FeatureWeights, Flits, FourBlocks, HalfBlock, Lanes, PairChannels,
    PairMlpWeights, PairOutputs, PairProjectionWeights, PairTableWeights, Position, PositionProjectionWeights,
    SingleChannels, SingleWeights, Terms, Two, TwoBlocks, Update as UpdateLanes, Vectors,
};
use crate::kernel::ops_diffusion_conditioning::{In, Layer, Pack};
use crate::kernel::ops_diffusion_step::{
    FaithfulSToA, FaithfulSingleConditioner, FaithfulTransition, ScParams, Vec768, W768, W1536, WDown,
};
use crate::kernel::ops_diffusion_step_layout::{Ach, Head};
use crate::model::atom::{padded_feature_weights, padded_position_weights, round};
use crate::model::runtime::WeightSource;
use crate::model::weights::{WeightArchive, WeightFormat};
use crate::ops_transition_layer::n128::{C as TransitionChannels, H as TransitionHidden, P as TransitionPack};
use eyre::Result;
use fb_k_diffusion::transformer::transition::{self, Bucketed, Replicated, TransitionPlan};
use fb_k_diffusion::transformer::faithful::{FaithfulAdaLn, FaithfulGate, FaithfulLayer};
use fb_k_diffusion::transformer::{
    self, AdaLnWeights, AttentionWeights, ConditioningWeights, LayerWeights, LinearWeights, TransitionWeights,
    projection,
};
use fb_k_diffusion::kernel::ops_diffusion_attention::window::{Channels, Dim, Head as AtomHead, Query};
use fb_k_atom::kernel::ops_atom::{AttentionTableAt, StoredRows, WeightAt};
use fb_k_atom::kernel::precision::{AtomPrecision, CoordinateWeights, PositionWeights};
use fb_prim::nn::precision::{Faithful, Fast, Halves};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub const SCORE_MODEL: &str = "structure_module.score_model";
pub const CONDITIONING: &str = "diffusion_conditioning";

/// `value − bf16(value)`: what the BF16 half of an FP32 `value` drops, which the low half rounds.
pub(super) fn bf16_remainder(value: f32) -> f32 {
    value - round(value)
}

pub struct Module<'a>(pub ArchiveLayer<'a>);

impl<'a> Module<'a> {
    pub fn new(archive: &'a WeightArchive, prefix: &'a str) -> Self {
        Self(ArchiveLayer { archive, prefix })
    }
    pub fn get(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.0.weight(name)?.values)
    }
}

impl crate::model::atom::Weights for Module<'_> {
    fn get(&self, name: &str) -> Vec<f32> {
        Module::get(self, name).unwrap_or_else(|e| panic!("diffusion weight {}.{name}: {e}", self.0.prefix))
    }
}

pub struct Weights<B: TokenBucket> {
    pub token: TokenWeights<B>,
    pub atoms: AtomWeights,
}

impl<B: TokenBucket> Weights<B> {
    pub async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        Ok(Self { token: TokenWeights::load(device, archive).await?, atoms: AtomWeights::load(device, archive).await? })
    }
}

/// `single_conditioner` (`SingleConditioning`) in the kernel's tuple order.
pub struct SingleConditioner(pub ScParams);

pub struct TokenWeights<B: TokenBucket> {
    pub single_conditioner: SingleConditioner,
    pub s_to_a_linear: (Vec768, Vec768, W768),
    pub layers: Vec<TokenLayer<B>>,
    pub a_norm: (Vec768, Vec768),
}

/// One token transformer layer's weights (`token_transformer.layers.{l}`).
pub struct TokenLayer<B: TokenBucket> {
    pub weights: transformer::Layer<B::Tok>,
    pub conditioning: ConditioningWeights,
}

/// How a transition plan stores the weights of its format `Weight`: plain BF16 rows for the replicated plan (128
/// tokens), the weight-streaming order for the bucketed one.
pub trait PlanWeight: TransitionPlan<Weight: Hbm<Scalar = bf16> + Send + Sync + 'static> {
    fn pack(values: Vec<f32>) -> Result<Vec<bf16>>;
}

impl PlanWeight for Replicated {
    fn pack(values: Vec<f32>) -> Result<Vec<bf16>> {
        Ok(bf16_values(values))
    }
}

impl<Groups: transition::RowGroups> PlanWeight for Bucketed<Groups> {
    fn pack(values: Vec<f32>) -> Result<Vec<bf16>> {
        Ok(bf16_values(projection::pack_weights(&values)?))
    }
}

/// A Linear `name` at precision `D`: its weight packed by `pack`, its bias as `D`'s kernels add it.
async fn linear_at<D: HostPrecision, W: Hbm<Scalar = bf16>>(
    device: &mut Device, module: &Module<'_>, name: &str, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
) -> Result<(WeightAt<W, D>, Vec768)> {
    let weight = D::weight(device, module.get(&format!("{name}.weight"))?, pack).await?;
    let bias = upload(device, D::bias(module.get(&format!("{name}.bias"))?)).await?;
    Ok((weight, bias))
}

/// An `AdaptiveLayerNorm` under `prefix` at precision `D`, the weights packed by `pack`.
async fn adaln_at<D: HostPrecision, W: Hbm<Scalar = bf16>>(
    device: &mut Device, module: &Module<'_>, prefix: &str, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
) -> Result<(Vec768, WeightAt<W, D>, Vec768, WeightAt<W, D>)> {
    let s_norm = upload(device, module.get(&format!("{prefix}.s_norm.weight"))?).await?;
    let (s_scale, s_scale_bias) = linear_at::<D, W>(device, module, &format!("{prefix}.s_scale"), pack).await?;
    let s_bias = D::weight(device, module.get(&format!("{prefix}.s_bias.weight"))?, pack).await?;
    Ok((s_norm, s_scale, s_scale_bias, s_bias))
}

async fn linear<W: Hbm<Scalar = bf16>>(
    device: &mut Device, module: &Module<'_>, name: &str, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
) -> Result<LinearWeights<W>> {
    let (weight, bias) = linear_at::<Fast, W>(device, module, name, pack).await?;
    Ok(LinearWeights { weight, bias })
}

async fn adaln<W: Hbm<Scalar = bf16>>(
    device: &mut Device, module: &Module<'_>, prefix: &str, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
) -> Result<AdaLnWeights<W>> {
    let (s_norm, weight, bias, s_bias) = adaln_at::<Fast, W>(device, module, prefix, pack).await?;
    Ok(AdaLnWeights { s_norm, s_scale: LinearWeights { weight, bias }, s_bias })
}

/// A weight in the row-cache contraction's weight-streaming order.
fn streamed(values: Vec<f32>) -> Result<Vec<bf16>> {
    Ok(bf16_values(projection::pack_weights(&values)?))
}

pub(super) fn plain(values: Vec<f32>) -> Result<Vec<bf16>> {
    Ok(bf16_values(values))
}

fn gathered(values: Vec<f32>) -> Result<Vec<bf16>> {
    Ok(bf16_values(projection::pack_gathered_weights(&values)?))
}

/// A 768 → 1536 transition weight in its streaming order, as BF16.
fn up(values: Vec<f32>) -> Result<Vec<bf16>> {
    Ok(bf16_values(transition::pack_up(&values)?))
}

/// The 1536 → 768 transition weight in its streaming order, as BF16.
fn down(values: Vec<f32>) -> Result<Vec<bf16>> {
    Ok(bf16_values(transition::pack_down(&values)?))
}

/// An `AdaptiveLayerNorm` under `prefix` in faithful: halves in the row-cache format, the bias of `s_scale` in FP32.
async fn faithful_adaln(device: &mut Device, module: &Module<'_>, prefix: &str) -> Result<FaithfulAdaLn> {
    let (s_norm, s_scale, s_scale_bias, s_bias) =
        adaln_at::<Faithful, projection::Weight>(device, module, prefix, streamed).await?;
    Ok(FaithfulAdaLn { s_norm, s_scale, s_scale_bias, s_bias })
}

async fn faithful_gate(device: &mut Device, module: &Module<'_>, name: &str) -> Result<FaithfulGate> {
    let (weight, bias) = linear_at::<Faithful, projection::Weight>(device, module, name, streamed).await?;
    Ok(FaithfulGate { weight, bias })
}

/// `proj_q`, `proj_k`, `proj_v` and `proj_g` of a token layer's `pair_bias_attn`, stacked.
fn attention_projections(module: &Module<'_>) -> Result<Vec<f32>> {
    let mut projections = Vec::new();
    for name in ["proj_q", "proj_k", "proj_v", "proj_g"] {
        projections.extend(projection::pack_weights(&module.get(&format!("pair_bias_attn.{name}.weight"))?)?);
    }
    Ok(projections)
}

/// A token layer's `transition.swish_gate.0.weight` as its two halves of 1536 outputs: the values and the gates.
fn swish_halves(module: &Module<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut values = module.get("transition.swish_gate.0.weight")?;
    let gates = values.split_off(values.len() / 2);
    Ok((values, gates))
}

async fn faithful_layer(device: &mut Device, module: &Module<'_>) -> Result<FaithfulLayer> {
    let projections = attention_projections(module)?;
    let (swish_values, swish_gates) = swish_halves(module)?;
    Ok(FaithfulLayer {
        adaln: faithful_adaln(device, module, "adaln").await?,
        output_gate: faithful_gate(device, module, "output_projection_linear").await?,
        transition_adaln: faithful_adaln(device, module, "transition.adaln").await?,
        transition_gate: faithful_gate(device, module, "transition.output_projection.0").await?,
        projections: weight_halves(device, projections, plain).await?,
        query_bias: upload(device, module.get("pair_bias_attn.proj_q.bias")?).await?,
        output: weight_halves(device, module.get("pair_bias_attn.proj_o.weight")?, gathered).await?,
        swish_values: weight_halves(device, swish_values, up).await?,
        swish_gates: weight_halves(device, swish_gates, up).await?,
        a_to_b: weight_halves(device, module.get("transition.a_to_b.weight")?, up).await?,
        b_to_a: weight_halves(device, module.get("transition.b_to_a.weight")?, down).await?,
    })
}

impl<B: TokenBucket> TokenLayer<B> {
    async fn load(device: &mut Device, module: &Module<'_>) -> Result<Self> {
        let conditioning = ConditioningWeights {
            adaln: adaln(device, module, "adaln", streamed).await?,
            output_projection_linear: linear(device, module, "output_projection_linear", streamed).await?,
            transition_adaln: adaln(device, module, "transition.adaln", streamed).await?,
            transition_output_projection: linear(device, module, "transition.output_projection.0", streamed).await?,
        };
        let pair_bias_attn = AttentionWeights {
            proj_qkvg: upload(device, bf16_values(attention_projections(module)?)).await?,
            proj_q_bias: upload(device, bf16_values(module.get("pair_bias_attn.proj_q.bias")?)).await?,
            proj_o: upload(device, gathered(module.get("pair_bias_attn.proj_o.weight")?)?).await?,
        };
        let (values, gates) = swish_halves(module)?;
        let swish_gate_values = upload(device, up(values)?).await?;
        let swish_gate_gates = upload(device, up(gates)?).await?;
        let a_to_b = upload(device, up(module.get("transition.a_to_b.weight")?)?).await?;
        let b_to_a = upload(device, down(module.get("transition.b_to_a.weight")?)?).await?;
        let pack = <<B::Tok as transformer::TokenBucket>::Transition as PlanWeight>::pack;
        let output_projection = linear(device, module, "transition.output_projection.0", pack).await?;
        let layer_adaln = adaln(device, module, "adaln", plain).await?;
        let output_projection_linear = linear(device, module, "output_projection_linear", plain).await?;
        let transition_adaln = adaln(device, module, "transition.adaln", pack).await?;
        let weights = LayerWeights {
            adaln: layer_adaln,
            pair_bias_attn,
            output_projection_linear,
            transition: TransitionWeights {
                adaln: transition_adaln,
                swish_gate_values,
                swish_gate_gates,
                a_to_b,
                b_to_a,
                output_projection,
            },
        };
        Ok(Self { weights, conditioning })
    }
}

impl<B: TokenBucket> TokenWeights<B> {
    async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        let prefix = format!("{SCORE_MODEL}.single_conditioner");
        let single_conditioner = SingleConditioner::load(device, &Module::new(archive, &prefix)).await?;
        let score = Module::new(archive, SCORE_MODEL);
        let s_to_a_linear = (
            upload(device, score.get("s_to_a_linear.0.weight")?).await?,
            upload(device, score.get("s_to_a_linear.0.bias")?).await?,
            upload(device, bf16_values(score.get("s_to_a_linear.1.weight")?)).await?,
        );
        let a_norm =
            (upload(device, score.get("a_norm.weight")?).await?, upload(device, score.get("a_norm.bias")?).await?);
        let mut layers = Vec::with_capacity(24);
        for l in 0..24 {
            let prefix = format!("{SCORE_MODEL}.token_transformer.layers.{l}");
            layers.push(TokenLayer::load(device, &Module::new(archive, &prefix)).await?);
        }
        Ok(Self { single_conditioner, s_to_a_linear, layers, a_norm })
    }
}

impl SingleConditioner {
    async fn load(device: &mut Device, w: &Module<'_>) -> Result<Self> {
        // `fourier_embed.proj` as the kernel's `[256, 32]` time weight: column 0 the weight, column 1 the bias.
        let (weight, bias) = (w.get("fourier_embed.proj.weight")?, w.get("fourier_embed.proj.bias")?);
        let mut time = vec![0f32; 256 * 32];
        for j in 0..256 {
            time[j * 32] = weight[j];
            time[j * 32 + 1] = bias[j];
        }
        let norm_single =
            (upload(device, w.get("norm_single.weight")?).await?, upload(device, w.get("norm_single.bias")?).await?);
        let single_embed = upload(device, bf16_values(w.get("single_embed.weight")?)).await?;
        let single_embed_bias = upload(device, Fast::bias(w.get("single_embed.bias")?)).await?;
        let time = upload(device, bf16_values(time)).await?;
        let norm_fourier =
            (upload(device, w.get("norm_fourier.weight")?).await?, upload(device, w.get("norm_fourier.bias")?).await?);
        let fourier_to_single = upload(device, bf16_values(w.get("fourier_to_single.weight")?)).await?;
        let mut transitions = Vec::with_capacity(2);
        for l in 0..2 {
            let t = |name: &str| w.get(&format!("transitions.{l}.{name}"));
            transitions.push((
                upload(device, t("norm.weight")?).await?,
                upload(device, t("norm.bias")?).await?,
                upload(device, bf16_values(t("fc1.weight")?)).await?,
                upload(device, bf16_values(t("fc2.weight")?)).await?,
                upload(device, bf16_values(t("fc3.weight")?)).await?,
            ));
        }
        let [first, second] = <[_; 2]>::try_from(transitions).ok().expect("two transitions");
        Ok(Self((norm_single, single_embed, single_embed_bias, time, norm_fourier, fourier_to_single, first, second)))
    }
}

/// The score model's atom side and the atom part of the diffusion conditioning; one copy serves every window count.
pub struct AtomWeights {
    pub encoder: AtomTransformer,
    pub decoder: AtomTransformer,
    pub r_to_q_trans: HbmTensor<bf16, Chip, m![TwoBlocks, Block, Position]>,
    pub atom_to_token_trans: atom::AtomToTokenWeights,
    pub a_to_q_trans: HbmTensor<bf16, Chip, m![FourBlocks, HalfBlock, BridgeChannels]>,
    pub position_head: PositionHead,
    pub conditioning: AtomConditioning,
    pub alignment: AlignTables,
}

type AttentionInput<W> = HbmTensor<bf16, Chip, m![W, Query, Channels]>;

/// What the host uploads and allocates for a precision's atom kernels.
#[allow(async_fn_in_trait)]
pub trait HostPrecision: AtomPrecision + Sized {
    async fn attention_table<W: atom::AtomWindows>(device: &mut Device) -> Result<AttentionTableAt<W, Self>>;
    async fn weight<W: Hbm<Scalar = bf16>>(
        device: &mut Device, values: Vec<f32>, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
    ) -> Result<WeightAt<W, Self>>;
    /// An FP32 operand the host computes, as the kernels read it where CPU autocast rounds it to BF16 and upstream on
    /// CUDA keeps it: rounded ([`Fast`]), unrounded ([`Faithful`]).
    fn autocast_operand(value: f32) -> f32;
    fn bias(values: Vec<f32>) -> Vec<f32> {
        values.into_iter().map(Self::autocast_operand).collect()
    }
    /// The conditioning's queries `q` as the encoder's FP32 rows: widened from BF16 ([`Fast`]), as they are
    /// ([`Faithful`]).
    async fn queries<W: AtomWindows>(device: &mut Device, queries: StoredRows<W, m![Channels], Self>) -> Result<AtomRows<W>>;
}

impl HostPrecision for Fast {
    async fn attention_table<W: atom::AtomWindows>(device: &mut Device) -> Result<AttentionInput<W>> {
        zeros(device).await
    }
    async fn weight<W: Hbm<Scalar = bf16>>(
        device: &mut Device, values: Vec<f32>, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
    ) -> Result<W> {
        upload(device, pack(values)?).await
    }
    fn autocast_operand(value: f32) -> f32 {
        round(value)
    }
    async fn queries<W: AtomWindows>(device: &mut Device, queries: AtomRowsBf16<W>) -> Result<AtomRows<W>> {
        W::widen(device, queries).await
    }
}

impl HostPrecision for Faithful {
    async fn attention_table<W: atom::AtomWindows>(device: &mut Device) -> Result<Halves<AttentionInput<W>>> {
        Ok(Halves { high: zeros(device).await?, low: zeros(device).await? })
    }
    async fn weight<W: Hbm<Scalar = bf16>>(
        device: &mut Device, values: Vec<f32>, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
    ) -> Result<Halves<W>> {
        weight_halves(device, values, pack).await
    }
    fn autocast_operand(value: f32) -> f32 {
        value
    }
    async fn queries<W: AtomWindows>(_: &mut Device, queries: AtomRows<W>) -> Result<AtomRows<W>> {
        Ok(queries)
    }
}

/// One atom transformer at precision `D`: three `DiffusionTransformerLayer`s of 128 channels and 4 heads.
pub struct AtomTransformer<D: AtomPrecision = Fast> {
    pub terms_weights: WeightAt<atom::TermWeights, D>,
    pub terms_vectors: HbmTensor<f32, Chip, m![Terms, Channels]>,
    pub pair_bias_attn: [AtomAttention<D>; 3],
    pub transition: AtomTransition<D>,
}

pub struct AtomAttention<D: AtomPrecision = Fast> {
    pub qkvg: WeightAt<atom::AttentionWeights, D>,
    pub q_bias: HbmTensor<f32, Chip, m![AtomHead, Dim]>,
    pub proj_o: WeightAt<atom::OutputWeights, D>,
}

/// The three layers' `transition` weights at precision `D`, layer-stacked in the weight-streaming order.
pub struct AtomTransition<D: AtomPrecision = Fast> {
    pub swish_gate: WeightAt<atom::StreamedSwish, D>,
    pub a_to_b: WeightAt<atom::StreamedAToB, D>,
    pub b_to_a: WeightAt<atom::StreamedBToA, D>,
}

fn stacked_streaming(values: &[f32], outputs: usize, inputs: usize) -> Vec<bf16> {
    values.chunks_exact(outputs * inputs).flat_map(|layer| tables::weight_streaming(layer, outputs, inputs)).collect()
}

/// `atom_feat_to_atom_pos_update`: LayerNorm `[γ, β]`, then a Linear to 3 outputs padded to 8.
pub struct PositionHead {
    pub norm: HbmTensor<f32, Chip, m![Two, Channels]>,
    pub linear: HbmTensor<bf16, Chip, m![UpdateLanes, Channels]>,
}

/// The structure-mode `AtomEncoder` and the six pair-bias heads at precision `D`; the bias heads run in BF16 at either
/// precision.
pub struct AtomConditioning<D: AtomPrecision = Fast> {
    pub embed_atom_features: WeightAt<FeatureWeights, D>,
    pub embed_atom_features_bias: HbmTensor<f32, Chip, m![Channels]>,
    pub embed_atompair_ref_pos: WeightAt<PositionProjectionWeights, D>,
    pub c_to_p: WeightAt<PairProjectionWeights, D>,
    pub pair_vectors: HbmTensor<f32, Chip, m![Vectors, PairChannels]>,
    pub geometry_select: HbmTensor<f32, Chip, m![Two, Lanes]>,
    pub p_mlp: WeightAt<PairMlpWeights, D>,
    pub proj_z: HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]>,
    pub s_to_c_norm: HbmTensor<f32, Chip, m![Two, SingleChannels]>,
    pub s_to_c: WeightAt<SingleWeights, D>,
    pub z_to_p_norm: HbmTensor<f32, Chip, m![Two, Channels]>,
    pub z_to_p: WeightAt<PairTableWeights, D>,
}

impl AtomWeights {
    async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        let (encoder_prefix, decoder_prefix) =
            (format!("{SCORE_MODEL}.atom_attention_encoder"), format!("{SCORE_MODEL}.atom_attention_decoder"));
        let (encoder_module, decoder_module) =
            (Module::new(archive, &encoder_prefix), Module::new(archive, &decoder_prefix));
        let encoder =
            AtomTransformer::load(device, &encoder_module, "atom_encoder.diffusion_transformer.layers").await?;
        let decoder =
            AtomTransformer::load(device, &decoder_module, "atom_decoder.diffusion_transformer.layers").await?;
        let r_to_q = padded_coordinate_weights(&encoder_module)?;
        let mut head_norm = decoder_module.get("atom_feat_to_atom_pos_update.0.weight")?;
        head_norm.extend(decoder_module.get("atom_feat_to_atom_pos_update.0.bias")?);
        let head = padded_position_head(&decoder_module)?;
        let conditioning_prefix = CONDITIONING.to_string();
        let conditioning = Module::new(archive, &conditioning_prefix);
        let r_to_q_trans = upload(device, bf16_values(r_to_q)).await?;
        let atom_to_token_trans = upload(
            device,
            tables::weight_streaming(&encoder_module.get("atom_to_token_trans.0.weight")?, 768, 128),
        )
        .await?;
        let a_to_q_trans = upload(device, bf16_values(decoder_module.get("a_to_q_trans.weight")?)).await?;
        let position_head =
            PositionHead { norm: upload(device, head_norm).await?, linear: upload(device, bf16_values(head)).await? };
        Ok(Self {
            encoder,
            decoder,
            r_to_q_trans,
            atom_to_token_trans,
            a_to_q_trans,
            position_head,
            conditioning: AtomConditioning::load(device, &conditioning).await?,
            alignment: tables::rigid_align_tables(device).await?,
        })
    }
}

fn padded_coordinate_weights(encoder: &Module<'_>) -> Result<Vec<f32>> {
    let mut padded = vec![0f32; 128 * 32];
    for (output, row) in encoder.get("r_to_q_trans.weight")?.chunks_exact(3).enumerate() {
        padded[output * 32..output * 32 + 3].copy_from_slice(row);
    }
    Ok(padded)
}

fn padded_position_head(decoder: &Module<'_>) -> Result<Vec<f32>> {
    let mut padded = vec![0f32; 8 * 128];
    padded[..3 * 128].copy_from_slice(&decoder.get("atom_feat_to_atom_pos_update.1.weight")?);
    Ok(padded)
}

impl<D: HostPrecision> AtomTransformer<D> {
    async fn load(device: &mut Device, w: &Module<'_>, layers: &str) -> Result<Self> {
        let layer = |l: usize, name: &str| w.get(&format!("{layers}.{l}.{name}"));
        let (mut terms_weights, mut terms_vectors) = (Vec::new(), Vec::new());
        let (mut qkvg, mut q_bias, mut proj_o) = (Vec::new(), Vec::new(), Vec::new());
        let (mut swish_gate, mut a_to_b, mut b_to_a) = (Vec::new(), Vec::new(), Vec::new());
        for l in 0..3 {
            for (adaln, gate) in
                [("adaln", "output_projection_linear"), ("transition.adaln", "transition.output_projection.0")]
            {
                terms_weights.extend(layer(l, &format!("{adaln}.s_scale.weight"))?);
                terms_weights.extend(layer(l, &format!("{adaln}.s_bias.weight"))?);
                terms_weights.extend(layer(l, &format!("{gate}.weight"))?);
                terms_vectors.extend(layer(l, &format!("{adaln}.s_norm.weight"))?);
                terms_vectors.extend(D::bias(layer(l, &format!("{adaln}.s_scale.bias"))?));
                terms_vectors.extend(D::bias(layer(l, &format!("{gate}.bias"))?));
            }
            let mut projections = Vec::new();
            for p in ["proj_q", "proj_k", "proj_v", "proj_g"] {
                projections.extend(layer(l, &format!("pair_bias_attn.{p}.weight"))?);
            }
            qkvg.push(projections);
            q_bias.push(D::bias(layer(l, "pair_bias_attn.proj_q.bias")?));
            proj_o.push(layer(l, "pair_bias_attn.proj_o.weight")?);
            swish_gate.extend(layer(l, "transition.swish_gate.0.weight")?);
            a_to_b.extend(layer(l, "transition.a_to_b.weight")?);
            b_to_a.extend(layer(l, "transition.b_to_a.weight")?);
        }
        let terms_weights = D::weight(device, terms_weights, plain).await?;
        let terms_vectors = upload(device, terms_vectors).await?;
        let mut qkvg_hbm = Vec::with_capacity(3);
        for q in qkvg {
            qkvg_hbm.push(D::weight(device, q, plain).await?);
        }
        let mut q_bias_hbm = Vec::with_capacity(3);
        for b in q_bias {
            q_bias_hbm.push(upload(device, b).await?);
        }
        let mut pair_bias_attn = Vec::with_capacity(3);
        for ((qkvg, q_bias), o) in qkvg_hbm.into_iter().zip(q_bias_hbm).zip(proj_o) {
            pair_bias_attn.push(AtomAttention { qkvg, q_bias, proj_o: D::weight(device, o, plain).await? });
        }
        let transition = AtomTransition {
            swish_gate: D::weight(device, swish_gate, |values| Ok(stacked_streaming(&values, 512, 128))).await?,
            a_to_b: D::weight(device, a_to_b, |values| Ok(stacked_streaming(&values, 256, 128))).await?,
            b_to_a: D::weight(device, b_to_a, |values| Ok(stacked_streaming(&values, 128, 256))).await?,
        };
        let pair_bias_attn = <[_; 3]>::try_from(pair_bias_attn).ok().expect("three layers");
        Ok(Self { terms_weights, terms_vectors, pair_bias_attn, transition })
    }
}

impl AtomTransformer<Faithful> {
    fn bytes() -> usize {
        const HALVES: usize = 2;
        let attention = HALVES * (<atom::AttentionWeights as Hbm>::bytes() + <atom::OutputWeights as Hbm>::bytes())
            + <HbmTensor<f32, Chip, m![AtomHead, Dim]> as Hbm>::bytes();
        let transition = HALVES
            * (<atom::StreamedSwish as Hbm>::bytes()
                + <atom::StreamedAToB as Hbm>::bytes()
                + <atom::StreamedBToA as Hbm>::bytes());
        HALVES * <atom::TermWeights as Hbm>::bytes()
            + <HbmTensor<f32, Chip, m![Terms, Channels]> as Hbm>::bytes()
            + 3 * attention
            + transition
    }
}

impl<D: HostPrecision> AtomConditioning<D> {
    const UPLOADS: usize = 12;

    async fn load(device: &mut Device, conditioning: &Module<'_>) -> Result<Self> {
        let encoder = |name: &str| conditioning.get(&format!("atom_encoder.{name}"));
        let pairs = tables::PairWeights::pack(conditioning, D::autocast_operand)?;
        Ok(Self {
            embed_atom_features: D::weight::<FeatureWeights>(
                device,
                padded_feature_weights(&encoder("embed_atom_features.weight")?),
                plain,
            )
            .await?,
            embed_atom_features_bias: upload(device, D::bias(encoder("embed_atom_features.bias")?)).await?,
            embed_atompair_ref_pos: D::weight::<PositionProjectionWeights>(
                device,
                padded_position_weights(&encoder("embed_atompair_ref_pos.weight")?),
                plain,
            )
            .await?,
            c_to_p: D::weight::<PairProjectionWeights>(device, pairs.c_to_p, plain).await?,
            pair_vectors: upload(device, pairs.vectors).await?,
            geometry_select: upload(device, pairs.geometry_select).await?,
            p_mlp: D::weight::<PairMlpWeights>(device, pairs.p_mlp, plain).await?,
            proj_z: upload(device, pairs.proj_z).await?,
            s_to_c_norm: upload(device, pairs.s_to_c_norm).await?,
            s_to_c: D::weight::<SingleWeights>(device, pairs.s_to_c, plain).await?,
            z_to_p_norm: upload(device, pairs.z_to_p_norm).await?,
            z_to_p: D::weight::<PairTableWeights>(device, pairs.z_to_p, plain).await?,
        })
    }
}

impl AtomConditioning<Faithful> {
    fn bytes() -> usize {
        const HALVES: usize = 2;
        HALVES
            * (<FeatureWeights as Hbm>::bytes()
                + <PositionProjectionWeights as Hbm>::bytes()
                + <PairProjectionWeights as Hbm>::bytes()
                + <PairMlpWeights as Hbm>::bytes()
                + <SingleWeights as Hbm>::bytes()
                + <PairTableWeights as Hbm>::bytes())
            + <HbmTensor<f32, Chip, m![Channels]> as Hbm>::bytes()
            + <HbmTensor<f32, Chip, m![Vectors, PairChannels]> as Hbm>::bytes()
            + <HbmTensor<f32, Chip, m![Two, Lanes]> as Hbm>::bytes()
            + <HbmTensor<bf16, Chip, m![BiasHeads, PairOutputs, Flits, PairChannels]> as Hbm>::bytes()
            + <HbmTensor<f32, Chip, m![Two, SingleChannels]> as Hbm>::bytes()
            + <HbmTensor<f32, Chip, m![Two, Channels]> as Hbm>::bytes()
    }
}

/// The archive bytes the diffusion module's slot reads (the score model and the atom conditioning), as BF16.
pub fn source_bytes(archive: &WeightArchive) -> usize {
    archive
        .tensor_names()
        .into_iter()
        .filter(|n| n.starts_with("structure_module.score_model.") || n.starts_with("diffusion_conditioning.atom_"))
        .filter_map(|n| archive.shape(n).ok())
        .map(|s| s.iter().product::<usize>() * 2)
        .sum::<usize>()
}

pub fn sources(archive: &WeightArchive) -> Vec<WeightSource> {
    archive
        .tensor_names()
        .into_iter()
        .filter(|n| {
            n.starts_with("structure_module.score_model.")
                || n.starts_with("diffusion_conditioning.atom_encoder.")
                || n.starts_with("diffusion_conditioning.atom_enc_proj_z.")
                || n.starts_with("diffusion_conditioning.atom_dec_proj_z.")
        })
        .map(|n| WeightSource::new(n, WeightFormat::Native))
        .collect()
}

/// `value` as its two BF16 halves, `bf16(value)` and `bf16(value − bf16(value))`.
fn halves(value: f32) -> (bf16, bf16) {
    (bf16::from_f32(value), bf16::from_f32(bf16_remainder(value)))
}

/// `r_to_q_trans`'s FP32 `padded` weight ([`padded_coordinate_weights`]) on the encoder rows' lane groups of eight,
/// `[W_hi | 0 | W_lo | 0 | W_hi | 0]` (`SamplerPrecision::encoder_rows`).
fn coordinate_halves(padded: &[f32]) -> Vec<bf16> {
    let mut lanes = vec![bf16::from_f32(0.0); padded.len()];
    for (output, row) in padded.chunks_exact(32).enumerate() {
        for (input, &value) in row[..3].iter().enumerate() {
            let (high, low) = halves(value);
            lanes[output * 32 + input] = high;
            lanes[output * 32 + 8 + input] = low;
            lanes[output * 32 + 16 + input] = high;
        }
    }
    lanes
}

async fn weight_halves<W: Hbm<Scalar = bf16>>(
    device: &mut Device, values: Vec<f32>, pack: fn(Vec<f32>) -> Result<Vec<bf16>>,
) -> Result<Halves<W>> {
    let low: Vec<f32> = values.iter().copied().map(bf16_remainder).collect();
    Ok(Halves { high: upload(device, pack(values)?).await?, low: upload(device, pack(low)?).await? })
}

/// `fourier_embed`, `norm_fourier` and `fourier_to_single` of `single_conditioner` in FP32 on the host: each step's
/// term of the single conditioning, the same for every token.
pub struct FourierTerms {
    weight: Vec<f32>,
    bias: Vec<f32>,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    to_single: Vec<f32>,
}

impl FourierTerms {
    fn load(module: &Module<'_>) -> Result<Self> {
        Ok(Self {
            weight: module.get("fourier_embed.proj.weight")?,
            bias: module.get("fourier_embed.proj.bias")?,
            gamma: module.get("norm_fourier.weight")?,
            beta: module.get("norm_fourier.bias")?,
            to_single: module.get("fourier_to_single.weight")?,
        })
    }

    /// `fourier_to_single(norm_fourier(cos(2π · (c_noise · w + b))))` (upstream `FourierEmbedding`, then LayerNorm
    /// with ε 10⁻⁵ and the Linear without bias), accumulated in FP64.
    pub fn term(&self, c_noise: f64) -> Vec<f32> {
        let fourier: Vec<f64> = self
            .weight
            .iter()
            .zip(&self.bias)
            .map(|(&weight, &bias)| (std::f64::consts::TAU * (c_noise * weight as f64 + bias as f64)).cos())
            .collect();
        let count = fourier.len() as f64;
        let mean = fourier.iter().sum::<f64>() / count;
        let variance = fourier.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / count;
        let deviation = (variance + 1e-5).sqrt();
        let normed: Vec<f64> = fourier
            .iter()
            .zip(self.gamma.iter().zip(&self.beta))
            .map(|(value, (&gamma, &beta))| (value - mean) / deviation * gamma as f64 + beta as f64)
            .collect();
        self.to_single
            .chunks_exact(normed.len())
            .map(|row| row.iter().zip(&normed).map(|(&weight, value)| weight as f64 * value).sum::<f64>() as f32)
            .collect()
    }
}

/// The weights the faithful score model reads beyond the bucket's [`Weights`]: each Linear it computes in FP32 as two
/// BF16 halves of the FP32 checkpoint ([`Halves`]). A cache slot of its own, loaded only for a faithful run.
pub struct FaithfulWeights<B: TokenBucket> {
    pub single_conditioner: FaithfulSingleConditioner,
    pub fourier: FourierTerms,
    pub s_to_a: FaithfulSToA,
    pub layers: Vec<FaithfulLayer>,
    pub encoder: AtomTransformer<Faithful>,
    pub decoder: AtomTransformer<Faithful>,
    pub atom_to_token_trans: Halves<atom::AtomToTokenWeights>,
    pub a_to_q_trans: Halves<atom::TokenToAtomWeights>,
    pub r_to_q_trans: CoordinateWeights,
    pub position_head: Halves<PositionWeights>,
    pub conditioning: AtomConditioning<Faithful>,
    bucket: PhantomData<fn() -> B>,
}

impl<B: TokenBucket> FaithfulWeights<B> {
    pub const UPLOADS: usize = 21 + 4 + 24 * 31 + 2 * 24 + 4 + 3 + AtomConditioning::<Faithful>::UPLOADS;
    pub const PACKING: &'static str = "faithful-v2/bf16-halves,f32-bias,host-fourier,r-to-q-lane-groups,\
        position-head-rows,atom-transformers,bridges,fp32-atom-encoder";
    const SOURCES: [&'static str; 12] = [
        "structure_module.score_model.single_conditioner.",
        "structure_module.score_model.s_to_a_linear.",
        "structure_module.score_model.token_transformer.",
        "structure_module.score_model.atom_attention_encoder.atom_encoder.",
        "structure_module.score_model.atom_attention_decoder.atom_decoder.",
        "structure_module.score_model.atom_attention_encoder.atom_to_token_trans.",
        "structure_module.score_model.atom_attention_decoder.a_to_q_trans.weight",
        "structure_module.score_model.atom_attention_encoder.r_to_q_trans.weight",
        "structure_module.score_model.atom_attention_decoder.atom_feat_to_atom_pos_update.1.weight",
        "diffusion_conditioning.atom_encoder.",
        "diffusion_conditioning.atom_enc_proj_z.",
        "diffusion_conditioning.atom_dec_proj_z.",
    ];

    pub fn slot() -> String {
        format!("denoiser-faithful/v2/{}", B::BUCKET)
    }

    pub fn sources(archive: &WeightArchive) -> Vec<WeightSource> {
        archive
            .tensor_names()
            .into_iter()
            .filter(|name| Self::SOURCES.iter().any(|source| name.starts_with(source)))
            .map(|name| WeightSource::new(name, WeightFormat::Native))
            .collect()
    }

    pub fn bytes() -> usize {
        let vector = <Vec768 as Hbm>::bytes();
        let transition = 2 * vector + 2 * (2 * <W1536 as Hbm>::bytes() + <WDown as Hbm>::bytes());
        let single_conditioner = 3 * vector + 2 * <W768 as Hbm>::bytes() + 2 * transition;
        let s_to_a = 2 * vector + 2 * <W768 as Hbm>::bytes();
        let square = 2 * <projection::Weight as Hbm>::bytes();
        let adaln = 2 * vector + 2 * square;
        let layer = 2 * adaln + 2 * (square + vector) + 4 * square + vector + square + 8 * <W1536 as Hbm>::bytes();
        let bridges = 2 * (<atom::AtomToTokenWeights as Hbm>::bytes() + <atom::TokenToAtomWeights as Hbm>::bytes());
        single_conditioner + s_to_a + 24 * layer + 2 * AtomTransformer::<Faithful>::bytes() + bridges
            + <CoordinateWeights as Hbm>::bytes() + 2 * <PositionWeights as Hbm>::bytes()
            + AtomConditioning::<Faithful>::bytes()
    }

    pub async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        let conditioner_prefix = format!("{SCORE_MODEL}.single_conditioner");
        let conditioner = Module::new(archive, &conditioner_prefix);
        let score = Module::new(archive, SCORE_MODEL);
        let single_conditioner = FaithfulSingleConditioner {
            norm_single: (
                upload(device, conditioner.get("norm_single.weight")?).await?,
                upload(device, conditioner.get("norm_single.bias")?).await?,
            ),
            embed: weight_halves(device, conditioner.get("single_embed.weight")?, plain).await?,
            embed_bias: upload(device, conditioner.get("single_embed.bias")?).await?,
            transitions: (
                faithful_transition(device, &conditioner, 0).await?,
                faithful_transition(device, &conditioner, 1).await?,
            ),
        };
        let s_to_a = (
            upload(device, score.get("s_to_a_linear.0.weight")?).await?,
            upload(device, score.get("s_to_a_linear.0.bias")?).await?,
            weight_halves(device, score.get("s_to_a_linear.1.weight")?, plain).await?,
        );
        let mut layers = Vec::with_capacity(24);
        for layer in 0..24 {
            let prefix = format!("{SCORE_MODEL}.token_transformer.layers.{layer}");
            layers.push(faithful_layer(device, &Module::new(archive, &prefix)).await?);
        }
        let encoder_prefix = format!("{SCORE_MODEL}.atom_attention_encoder");
        let decoder_prefix = format!("{SCORE_MODEL}.atom_attention_decoder");
        let (encoder_module, decoder_module) =
            (Module::new(archive, &encoder_prefix), Module::new(archive, &decoder_prefix));
        let encoder =
            AtomTransformer::load(device, &encoder_module, "atom_encoder.diffusion_transformer.layers").await?;
        let decoder =
            AtomTransformer::load(device, &decoder_module, "atom_decoder.diffusion_transformer.layers").await?;
        let r_to_q = coordinate_halves(&padded_coordinate_weights(&encoder_module)?);
        let head = padded_position_head(&decoder_module)?;
        Ok(Self {
            single_conditioner,
            fourier: FourierTerms::load(&conditioner)?,
            s_to_a,
            layers,
            encoder,
            decoder,
            atom_to_token_trans: weight_halves(device, encoder_module.get("atom_to_token_trans.0.weight")?, |values| {
                Ok(tables::weight_streaming(&values, 768, 128))
            })
            .await?,
            a_to_q_trans: weight_halves(device, decoder_module.get("a_to_q_trans.weight")?, plain).await?,
            r_to_q_trans: upload(device, r_to_q).await?,
            position_head: weight_halves(device, head, plain).await?,
            conditioning: AtomConditioning::load(device, &Module::new(archive, CONDITIONING)).await?,
            bucket: PhantomData,
        })
    }
}

async fn faithful_transition(device: &mut Device, conditioner: &Module<'_>, index: usize) -> Result<FaithfulTransition> {
    let tensor = |name: &str| conditioner.get(&format!("transitions.{index}.{name}"));
    Ok(FaithfulTransition {
        norm: (upload(device, tensor("norm.weight")?).await?, upload(device, tensor("norm.bias")?).await?),
        fc1: weight_halves(device, tensor("fc1.weight")?, plain).await?,
        fc2: weight_halves(device, tensor("fc2.weight")?, plain).await?,
        fc3: weight_halves(device, tensor("fc3.weight")?, plain).await?,
    })
}

pub struct PairConditioner {
    pub init_norm: HbmTensor<f32, Chip, m![Pack, In]>,
    pub init: HbmTensor<bf16, Chip, m![Ach, In]>,
    pub transitions: [PairTransition; 2],
    pub bias_norms: HbmTensor<f32, Chip, m![Layer, Pack, Ach]>,
    pub bias_weights: HbmTensor<bf16, Chip, m![Layer, Head, Ach]>,
}

/// One of the pair conditioning's `Transition`s, its 256 hidden units padded with zeros to the pair transition's 512.
pub struct PairTransition {
    pub norm: HbmTensor<f32, Chip, m![TransitionPack, TransitionChannels]>,
    pub fc1: HbmTensor<bf16, Chip, m![TransitionHidden, TransitionChannels]>,
    pub fc2: HbmTensor<bf16, Chip, m![TransitionHidden, TransitionChannels]>,
    pub fc3: HbmTensor<bf16, Chip, m![TransitionChannels, TransitionHidden]>,
}

impl PairConditioner {
    pub fn sources() -> Vec<WeightSource> {
        let mut names = vec![
            "pairwise_conditioner.dim_pairwise_init_proj.0.weight".to_string(),
            "pairwise_conditioner.dim_pairwise_init_proj.0.bias".into(),
            "pairwise_conditioner.dim_pairwise_init_proj.1.weight".into(),
        ];
        for l in 0..2 {
            for suffix in ["norm.weight", "norm.bias", "fc1.weight", "fc2.weight", "fc3.weight"] {
                names.push(format!("pairwise_conditioner.transitions.{l}.{suffix}"));
            }
        }
        for l in 0..24 {
            for suffix in ["0.weight", "0.bias", "1.weight"] {
                names.push(format!("token_trans_proj_z.{l}.{suffix}"));
            }
        }
        names
            .into_iter()
            .map(|name| WeightSource::new(format!("{CONDITIONING}.{name}"), WeightFormat::Native))
            .collect()
    }

    pub const UPLOADS: usize = 12;
    pub fn bytes() -> usize {
        <HbmTensor<f32, Chip, m![Pack, In]> as Hbm>::bytes()
            + <HbmTensor<bf16, Chip, m![Ach, In]> as Hbm>::bytes()
            + 2 * (<HbmTensor<f32, Chip, m![TransitionPack, TransitionChannels]> as Hbm>::bytes()
                + 2 * <HbmTensor<bf16, Chip, m![TransitionHidden, TransitionChannels]> as Hbm>::bytes()
                + <HbmTensor<bf16, Chip, m![TransitionChannels, TransitionHidden]> as Hbm>::bytes())
            + <HbmTensor<f32, Chip, m![Layer, Pack, Ach]> as Hbm>::bytes()
            + <HbmTensor<bf16, Chip, m![Layer, Head, Ach]> as Hbm>::bytes()
    }

    pub async fn load(device: &mut Device, archive: &WeightArchive) -> Result<Self> {
        let get = |key: &str, shape: &[usize]| archive.f32(&format!("{CONDITIONING}.{key}"), shape);
        let mut init_norm = get("pairwise_conditioner.dim_pairwise_init_proj.0.weight", &[256])?;
        init_norm.extend(get("pairwise_conditioner.dim_pairwise_init_proj.0.bias", &[256])?);
        let init_norm = upload(device, init_norm).await?;
        let init =
            upload(device, bf16_values(get("pairwise_conditioner.dim_pairwise_init_proj.1.weight", &[128, 256])?))
                .await?;
        let mut transitions = Vec::with_capacity(2);
        for l in 0..2 {
            let prefix = format!("pairwise_conditioner.transitions.{l}");
            let mut norm = get(&format!("{prefix}.norm.weight"), &[128])?;
            norm.extend(get(&format!("{prefix}.norm.bias"), &[128])?);
            let norm = upload(device, norm).await?;
            // The 256 hidden units padded with zeros to 512: the extra units contribute exact zeros.
            let mut fc1 = get(&format!("{prefix}.fc1.weight"), &[256, 128])?;
            fc1.resize(512 * 128, 0.);
            let mut fc2 = get(&format!("{prefix}.fc2.weight"), &[256, 128])?;
            fc2.resize(512 * 128, 0.);
            let down = get(&format!("{prefix}.fc3.weight"), &[128, 256])?;
            let mut fc3 = vec![0.; 128 * 512];
            for c in 0..128 {
                fc3[c * 512..c * 512 + 256].copy_from_slice(&down[c * 256..(c + 1) * 256]);
            }
            transitions.push(PairTransition {
                norm,
                fc1: upload(device, bf16_values(fc1)).await?,
                fc2: upload(device, bf16_values(fc2)).await?,
                fc3: upload(device, bf16_values(fc3)).await?,
            });
        }
        let (mut bias_norms, mut bias_weights) = (Vec::new(), Vec::new());
        for l in 0..24 {
            bias_norms.extend(get(&format!("token_trans_proj_z.{l}.0.weight"), &[128])?);
            bias_norms.extend(get(&format!("token_trans_proj_z.{l}.0.bias"), &[128])?);
            bias_weights.extend(get(&format!("token_trans_proj_z.{l}.1.weight"), &[16, 128])?);
        }
        Ok(Self {
            init_norm,
            init,
            transitions: <[_; 2]>::try_from(transitions).ok().expect("two transitions"),
            bias_norms: upload(device, bias_norms).await?,
            bias_weights: upload(device, bf16_values(bias_weights)).await?,
        })
    }
}

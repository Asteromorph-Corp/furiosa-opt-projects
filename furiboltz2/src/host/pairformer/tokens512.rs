//! The Pairformer layer at 512 tokens: its sublayers' weight packing and kernel launches, as a [`Bucket`].
use super::sublayers::{
    PairTransitionWeights, SingleAttentionWeights, SingleTransitionWeights,
    WaveTriangleAttentionWeights,
};
use super::{
    Bucket, Direction, Masks, NamedWeights, Node, expand_triangle_masks, load_bf16, load_f32,
    parameter_bytes, upload_f32, zeros_bf16,
};
use crate::ops_transition_integration::single_shard512_f32 as ts_kernel;
use crate::ops_transition_layer::n512 as tz_kernel;
use crate::pairformer::attention_pair_bias::tokens512 as single_kernel;
use crate::pairformer::residual_stream::pair512 as pio;
use crate::pairformer::residual_stream::single512 as sio;
use att::{I as AttentionRows, K as AttentionKeys};
use eyre::Result;
use fb_prim::nn::attention_pair_bias::{Channels as SingleChannels, PairChannels};
use furiosa_opt_std::prelude::*;
use pio::Values as PairValues;
use single_kernel::{Key as Keys, Pairs as PairRows, Tokens as SingleRows};
use sio::Values as SingleValues;
use std::sync::Arc;

mod tri {
    use super::*;
    use crate::pairformer::triangle_multiplication::tokens512::*;
    use eyre::Result;
    use std::sync::Arc;
    axes![GR = 262144, GD = 8];
    pub type Mask = HbmTensor<f32, m![1], m![P,1 #8]>;
    pub type MaskIn = Mask;
    pub(super) struct Parameters {
        norm_in_weight: HbmTensor<f32, m![1], m![C]>,
        norm_in_bias: HbmTensor<f32, m![1], m![C]>,
        norm_out_weight: HbmTensor<f32, m![1], m![C]>,
        norm_out_bias: HbmTensor<f32, m![1], m![C]>,
        proj_in: HbmTensor<bf16, m![1], m![D, C]>,
        gate_in: HbmTensor<bf16, m![1], m![D, C]>,
        proj_out: HbmTensor<bf16, m![1], m![E, C]>,
        gate_out: HbmTensor<bf16, m![1], m![E, C]>,
    }
    pub struct Weights {
        parameters: Arc<Parameters>,
        norm_input: HbmTensor<bf16, m![1], m![I, K, C]>,
        left: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
        right: Option<HbmTensor<bf16, m![1], m![C, I, K]>>,
        contracted: Option<HbmTensor<bf16, m![1], m![C, J / 128, I, J % 128]>>,
    }
    impl Parameters {
        pub async fn new(
            device: &mut Device,
            source: &impl NamedWeights,
            name: &str,
        ) -> Result<Self> {
            let norm_in_weight = load_f32(device, source, name, "norm_in.weight").await?;
            let norm_in_bias = load_f32(device, source, name, "norm_in.bias").await?;
            let norm_out_weight = load_f32(device, source, name, "norm_out.weight").await?;
            let norm_out_bias = load_f32(device, source, name, "norm_out.bias").await?;
            let proj_in = load_bf16(device, source, name, "p_in.weight").await?;
            let gate_in = load_bf16(device, source, name, "g_in.weight").await?;
            let proj_out = load_bf16(device, source, name, "p_out.weight").await?;
            let gate_out = load_bf16(device, source, name, "g_out.weight").await?;
            Ok(Self {
                norm_in_weight,
                norm_in_bias,
                norm_out_weight,
                norm_out_bias,
                proj_in,
                gate_in,
                proj_out,
                gate_out,
            })
        }
        pub(super) fn packed_bytes(&self) -> usize {
            parameter_bytes(&self.norm_in_weight)
                + parameter_bytes(&self.norm_in_bias)
                + parameter_bytes(&self.norm_out_weight)
                + parameter_bytes(&self.norm_out_bias)
                + parameter_bytes(&self.proj_in)
                + parameter_bytes(&self.gate_in)
                + parameter_bytes(&self.proj_out)
                + parameter_bytes(&self.gate_out)
        }
    }
    impl Weights {
        pub(super) fn bind_parameters(&mut self, parameters: Arc<Parameters>) {
            self.parameters = parameters;
        }
        pub(super) async fn from_parameters_on(
            device: &mut Device,
            parameters: Arc<Parameters>,
        ) -> Result<Self> {
            let norm_input = zeros_bf16(device).await?;
            let left = Some(zeros_bf16(device).await?);
            let right = Some(zeros_bf16(device).await?);
            let contracted = Some(zeros_bf16(device).await?);
            Ok(Self {
                parameters,
                norm_input,
                left,
                right,
                contracted,
            })
        }
    }
    pub fn recycle(_weights: &mut Weights, _state: pio::State) {} // Allocation-return API retained; input drops after its consumer.
    pub async fn run(
        device: &mut Device,
        weights: &mut Weights,
        pair: pio::State,
        mask: &Mask,
        _mask_in: &MaskIn,
        is_incoming: bool,
    ) -> Result<(pio::State, pio::State)> {
        let params = &weights.parameters;
        let pair: HbmTensor<f32, m![1], m![P, C]> = unsafe { pair.reshape() };
        let mut left = weights.left.take().unwrap();
        let mut right = weights.right.take().unwrap();
        if is_incoming {
            let mut left_in: HbmTensor<bf16, m![1], m![C, K, I]> = unsafe { left.reshape() };
            let mut right_in: HbmTensor<bf16, m![1], m![C, K, I]> = unsafe { right.reshape() };
            launch(
                crate::pairformer::triangle_multiplication::tokens512::incoming_front,
                (
                    &mut *device,
                    &pair,
                    &params.norm_in_weight,
                    &params.norm_in_bias,
                    &params.proj_in,
                    &params.gate_in,
                    mask,
                    &mut weights.norm_input,
                    &mut left_in,
                    &mut right_in,
                ),
            )
            .await?;
            left = unsafe { left_in.reshape() };
            right = unsafe { right_in.reshape() };
        } else {
            launch(
                crate::pairformer::triangle_multiplication::tokens512::outgoing_front,
                (
                    &mut *device,
                    &pair,
                    &params.norm_in_weight,
                    &params.norm_in_bias,
                    &params.proj_in,
                    &params.gate_in,
                    mask,
                    &mut weights.norm_input,
                    &mut left,
                    &mut right,
                ),
            )
            .await?;
        }
        use crate::pairformer::triangle_multiplication::planar_contraction as core;
        use crate::pairformer::triangle_multiplication::planar_contraction::{
            C as BC, I as BI, J as BJ, K as BK,
        };
        let contraction_a: HbmTensor<bf16, m![1], m![BC, BI, BK]> = unsafe { left.reshape() };
        let contraction_b: HbmTensor<bf16, m![1], m![BC, BI, BK]> = unsafe { right.reshape() };
        let mut contracted: HbmTensor<bf16, m![1], m![BC, BJ / 128, BI, BJ % 128]> =
            unsafe { weights.contracted.take().unwrap().reshape() };
        launch(
            core::contraction,
            (&mut *device, &contraction_a, &contraction_b, &mut contracted),
        )
        .await?;
        weights.left = Some(unsafe { contraction_a.reshape() });
        weights.right = Some(unsafe { contraction_b.reshape() });
        let contracted: HbmTensor<bf16, m![1], m![C, J / 128, I, J % 128]> =
            unsafe { contracted.reshape() };
        let update = launch(
            crate::pairformer::triangle_multiplication::tokens512::epilogue,
            (
                &mut *device,
                &contracted,
                &weights.norm_input,
                &params.norm_out_weight,
                &params.norm_out_bias,
                &params.proj_out,
                &params.gate_out,
            ),
        )
        .await?;
        weights.contracted = Some(contracted);
        let old: pio::State = unsafe { pair.reshape() };
        let update: pio::Update = unsafe { update.reshape() };
        let output = launch(pio::add, (&mut *device, &old, &update)).await?;
        Ok((old, output))
    }

    pub(super) async fn masks(device: &mut Device, pairs: &[f32]) -> Result<(Mask, MaskIn)> {
        let (outgoing_values, incoming_values) =
            expand_triangle_masks(pairs, super::Tokens512::TOKENS);
        let outgoing_mask = upload_f32::<m![GR, GD]>(device, outgoing_values).await?;
        let incoming_mask = upload_f32::<m![GR, GD]>(device, incoming_values).await?;
        // SAFETY: `[pairs, 8 lanes]` is the kernels' mask layout under their names.
        Ok((unsafe { outgoing_mask.reshape() }, unsafe {
            incoming_mask.reshape()
        }))
    }
}

mod att {
    use super::*;
    pub use crate::pairformer::triangle_attention::tokens512::{C, D, H, H2, I, J, K, O, P4};
    pub type Mask = HbmTensor<f32, m![1], m![I, K]>;
    pub(super) type Weights = WaveTriangleAttentionWeights<C, H, P4, D, m![H2, H, C], O>;

    pub(super) async fn load(
        device: &mut Device,
        source: &impl NamedWeights,
        end: bool,
    ) -> Result<Weights> {
        Weights::new_with_bias_pad(device, source, end, |original_bias| {
            let mut padded_bias = vec![0.; 2 * 4 * 128];
            for head in 0..4 {
                padded_bias[head * 128..(head + 1) * 128]
                    .copy_from_slice(&original_bias[head * 128..(head + 1) * 128]);
            }
            padded_bias
        })
        .await
    }

    pub async fn run(
        device: &mut Device,
        weights: &Weights,
        pair: pio::State,
        mask: &Mask,
        end: bool,
    ) -> Result<(pio::State, pio::State)> {
        let pair: HbmTensor<f32, m![1], m![I, J, C]> = unsafe { pair.reshape() };
        use crate::pairformer::triangle_attention::tokens512 as a;
        let out = if end {
            let transposed = unsafe { pair.reshape::<m![1], m![J, I, C]>() };
            let output = launch(a::ending_node, weights.arguments(device, &transposed, mask)).await?;
            return Ok((unsafe { transposed.reshape() }, unsafe { output.reshape() }));
        } else {
            launch(a::starting_node, weights.arguments(device, &pair, mask)).await?
        };
        Ok((unsafe { pair.reshape() }, unsafe { out.reshape() }))
    }
}

type PairTransition = PairTransitionWeights<tz_kernel::P, tz_kernel::C, tz_kernel::H>;
type SingleTransition = SingleTransitionWeights<ts_kernel::C, ts_kernel::H>;
type TokenMask = HbmTensor<f32, m![1], m![Keys]>;

pub struct Tokens512;

pub struct PairParameters {
    tri_mul_out: Arc<tri::Parameters>,
    tri_mul_in: Arc<tri::Parameters>,
    tri_att_start: Arc<att::Weights>,
    tri_att_end: Arc<att::Weights>,
    transition_z: Arc<PairTransition>,
}

pub struct Parameters {
    pair: Arc<PairParameters>,
    attention: Arc<SingleAttentionWeights>,
    transition_s: Arc<SingleTransition>,
}

pub struct Workspace {
    tri_mul_out: tri::Weights,
    tri_mul_in: tri::Weights,
    transition_z: Arc<PairTransition>,
}

impl Bucket for Tokens512 {
    const TOKENS: usize = 512;
    const SLOT: &'static str = "layer512";
    const PACKING: &'static str = "layer512-v1:native-norm,bf16-ce,head24-pad32,qbias-bf16";
    const UPLOADS: usize = 43;
    type SingleState = sio::State;
    type PairState = pio::State;
    type AttentionMask = att::Mask;
    type TokenMask = TokenMask;
    type OutgoingMask = tri::Mask;
    type IncomingMask = tri::MaskIn;
    type PairParameters = PairParameters;
    type Parameters = Parameters;
    type Workspace = Workspace;

    async fn load_pair(device: &mut Device, source: &impl NamedWeights) -> Result<PairParameters> {
        Ok(PairParameters {
            tri_mul_out: Arc::new(tri::Parameters::new(device, source, "tri_mul_out").await?),
            tri_mul_in: Arc::new(tri::Parameters::new(device, source, "tri_mul_in").await?),
            tri_att_start: Arc::new(att::load(device, source, false).await?),
            tri_att_end: Arc::new(att::load(device, source, true).await?),
            transition_z: Arc::new(PairTransition::new(device, source).await?),
        })
    }

    async fn load(device: &mut Device, source: &impl NamedWeights) -> Result<Parameters> {
        let pair = Arc::new(Self::load_pair(device, source).await?);
        let transition_s = Arc::new(SingleTransition::new(device, source).await?);
        let attention = Arc::new(SingleAttentionWeights::new(device, source).await?);
        Ok(Parameters {
            pair,
            attention,
            transition_s,
        })
    }

    fn pair(parameters: &Parameters) -> &Arc<PairParameters> {
        &parameters.pair
    }

    fn pair_packed_bytes(parameters: &PairParameters) -> usize {
        parameters.tri_mul_out.packed_bytes()
            + parameters.tri_mul_in.packed_bytes()
            + parameters.tri_att_start.packed_bytes()
            + parameters.tri_att_end.packed_bytes()
            + parameters.transition_z.packed_bytes()
    }

    fn packed_bytes(parameters: &Parameters) -> usize {
        Self::pair_packed_bytes(&parameters.pair)
            + parameters.transition_s.packed_bytes()
            + parameters.attention.packed_bytes()
    }

    async fn workspace(device: &mut Device, parameters: &PairParameters) -> Result<Workspace> {
        Ok(Workspace {
            tri_mul_out: tri::Weights::from_parameters_on(device, parameters.tri_mul_out.clone())
                .await?,
            tri_mul_in: tri::Weights::from_parameters_on(device, parameters.tri_mul_in.clone())
                .await?,
            transition_z: parameters.transition_z.clone(),
        })
    }

    fn bind(workspace: &mut Workspace, parameters: &PairParameters) {
        workspace
            .tri_mul_out
            .bind_parameters(parameters.tri_mul_out.clone());
        workspace
            .tri_mul_in
            .bind_parameters(parameters.tri_mul_in.clone());
        workspace.transition_z = parameters.transition_z.clone();
    }

    async fn upload(
        device: &mut Device,
        single: &[f32],
        pair: &[f32],
    ) -> Result<(sio::State, pio::State)> {
        let single = upload_f32::<m![SingleValues]>(device, single.to_vec()).await?;
        let pair = upload_f32::<m![PairValues]>(device, pair.to_vec()).await?;
        Ok((single, pair))
    }

    async fn upload_masks(
        device: &mut Device,
        tokens: &[f32],
        pairs: &[f32],
        attention: &[f32],
        logical: usize,
    ) -> Result<Masks<Self>> {
        use crate::pairformer::triangle_attention::transposed_mask::tokens512::{
            self as transposed, I as MI, K as MK,
        };
        let attention: att::Mask =
            upload_f32::<m![AttentionRows, AttentionKeys]>(device, attention.to_vec()).await?;
        // SAFETY: `[I, K]` read as the transposing kernel's `[K, I]` input names the same values.
        let attention: HbmTensor<f32, m![1], m![MK, MI]> = unsafe { attention.reshape() };
        let transposed = launch(transposed::forward, (&mut *device, &attention)).await?;
        // SAFETY: as above, back to the attention kernels' names.
        let attention: att::Mask = unsafe { attention.reshape() };
        // SAFETY: the transposed mask `[I, K]` under the attention kernels' names.
        let attention_transposed: att::Mask = unsafe { transposed.reshape() };
        let tokens = upload_f32::<m![Keys]>(device, tokens.to_vec()).await?;
        let (outgoing, incoming) = tri::masks(device, pairs).await?;
        Ok(Masks {
            logical,
            attention: Arc::new(attention),
            attention_transposed: Arc::new(attention_transposed),
            tokens: Some(Arc::new(tokens)),
            outgoing: Arc::new(outgoing),
            incoming: Arc::new(incoming),
        })
    }

    async fn triangle_multiplication(
        device: &mut Device,
        workspace: &mut Workspace,
        pair: pio::State,
        masks: &Masks<Self>,
        direction: Direction,
    ) -> Result<(pio::State, pio::State)> {
        let weights = match direction {
            Direction::Outgoing => &mut workspace.tri_mul_out,
            Direction::Incoming => &mut workspace.tri_mul_in,
        };
        tri::run(
            device,
            weights,
            pair,
            &masks.outgoing,
            &masks.incoming,
            direction == Direction::Incoming,
        )
        .await
    }

    fn recycle(workspace: &mut Workspace, direction: Direction, buffer: pio::State) {
        match direction {
            Direction::Outgoing => tri::recycle(&mut workspace.tri_mul_out, buffer),
            Direction::Incoming => tri::recycle(&mut workspace.tri_mul_in, buffer),
        }
    }

    async fn triangle_attention(
        device: &mut Device,
        parameters: &PairParameters,
        pair: pio::State,
        masks: &Masks<Self>,
        node: Node,
    ) -> Result<(pio::State, pio::State)> {
        match node {
            Node::Starting => {
                att::run(
                    device,
                    &parameters.tri_att_start,
                    pair,
                    &masks.attention,
                    false,
                )
                .await
            }
            Node::Ending => {
                att::run(
                    device,
                    &parameters.tri_att_end,
                    pair,
                    &masks.attention_transposed,
                    true,
                )
                .await
            }
        }
    }

    async fn pair_transition(
        device: &mut Device,
        workspace: &Workspace,
        pair: pio::State,
    ) -> Result<pio::State> {
        use tz_kernel::{C, R};
        let weights = &workspace.transition_z;
        let rows: HbmTensor<f32, m![1], m![R, C]> = unsafe { pair.reshape() };
        let output = launch(
            tz_kernel::forward_cached_amp,
            (
                &mut *device,
                &rows,
                &weights.norm,
                &weights.fc1,
                &weights.fc2,
                &weights.fc3,
            ),
        )
        .await?;
        Ok(unsafe { output.reshape() })
    }

    async fn attention_pair_bias(
        device: &mut Device,
        parameters: &Parameters,
        single: sio::State,
        pair: pio::State,
        masks: &Masks<Self>,
    ) -> Result<(sio::State, pio::State)> {
        let tokens = masks.tokens.as_ref().ok_or_else(|| {
            eyre::eyre!("these masks have no token mask: the single track needs Masks::upload")
        })?;
        let weights = &parameters.attention;
        let single: HbmTensor<f32, m![1], m![SingleRows, SingleChannels]> =
            unsafe { single.reshape() };
        let pair: HbmTensor<f32, m![1], m![PairRows, PairChannels]> = unsafe { pair.reshape() };
        let delta = launch(
            single_kernel::forward,
            (
                &mut *device,
                &single,
                &pair,
                tokens.as_ref(),
                &weights.single_norm_weight,
                &weights.single_norm_bias,
                &weights.pair_norm_weight,
                &weights.pair_norm_bias,
                &weights.proj_qkvg,
                &weights.proj_q_bias,
                &weights.proj_pair_bias,
                &weights.proj_out,
            ),
        )
        .await?;
        let old: sio::State = unsafe { single.reshape() };
        let update: sio::Update = unsafe { delta.reshape() };
        let next = launch(sio::add, (&mut *device, &old, &update)).await?;
        Ok((next, unsafe { pair.reshape() }))
    }

    async fn single_transition(
        device: &mut Device,
        parameters: &Parameters,
        single: sio::State,
    ) -> Result<sio::State> {
        use ts_kernel::{C, R};
        let weights = &parameters.transition_s;
        let rows: HbmTensor<f32, m![1], m![R, C]> = unsafe { single.reshape() };
        let delta = launch(
            ts_kernel::forward,
            (
                &mut *device,
                &rows,
                &weights.norm_weight,
                &weights.norm_bias,
                &weights.fc1,
                &weights.fc2,
                &weights.fc3,
            ),
        )
        .await?;
        let old: sio::State = unsafe { rows.reshape() };
        let update: sio::Update = unsafe { delta.reshape() };
        let next = launch(sio::add, (&mut *device, &old, &update)).await?;
        Ok(next)
    }
}

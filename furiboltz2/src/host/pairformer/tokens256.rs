//! The Pairformer layer at 256 tokens: its sublayers' weight packing and kernel launches, as a [`Bucket`].
use super::sublayers::{
    PairTransitionWeights, SingleAttentionWeights, SingleLaunchTriangleParams,
    SingleLaunchTriangleScratch, SingleTransitionWeights, WaveTriangleAttentionWeights,
};
use super::{Bucket, Direction, Masks, NamedWeights, Node, expand_triangle_masks, upload_f32};
use crate::ops_transition_integration::single_shard256_f32 as ts_kernel;
use crate::ops_transition_layer::n256 as tz_kernel;
use crate::pairformer::attention_pair_bias::tokens256 as single_kernel;
use crate::pairformer::residual_stream::pair256 as pio;
use crate::pairformer::residual_stream::single256 as sio;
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
    use crate::pairformer::triangle_multiplication::tokens256::*;
    use eyre::Result;
    axes![GR = 65536, GD = 8];
    pub type MaskIn = HbmTensor<f32, m![1], m![K,I,1 #8]>;
    pub type Mask = HbmTensor<f32, m![1], m![I,K,1 #8]>;
    pub(super) type Parameters = SingleLaunchTriangleParams<F, T, C>;
    pub(super) type Scratch = SingleLaunchTriangleScratch<I, J, K, C, F, T>;

    pub async fn run(
        device: &mut Device,
        weights: &mut Scratch,
        pair: pio::State,
        mask: &Mask,
        mask_in: &MaskIn,
        is_incoming: bool,
    ) -> Result<(pio::State, pio::State)> {
        let params = &weights.parameters;
        let pair: HbmTensor<f32, m![1], m![I, K, F]> = unsafe { pair.reshape() };
        let mut left = weights.a.take().unwrap();
        let mut right = weights.b.take().unwrap();
        let mut output = weights
            .output
            .take()
            .ok_or_else(|| eyre::eyre!("triangle output still owned by consumer"))?;
        if is_incoming {
            let mut left_in: HbmTensor<bf16, m![1], m![C, K, I]> = unsafe { left.reshape() };
            let mut right_in: HbmTensor<bf16, m![1], m![C, K, I]> = unsafe { right.reshape() };
            launch(
                crate::pairformer::triangle_multiplication::tokens256::incoming,
                (
                    &mut *device,
                    &pair,
                    &params.norm_in_weight,
                    &params.norm_in_bias,
                    &params.front,
                    &params.gate_out,
                    mask_in,
                    &mut left_in,
                    &mut right_in,
                    &mut weights.gate,
                    &params.norm_out_weight,
                    &params.norm_out_bias,
                    &params.proj_out,
                    &mut output,
                ),
            )
            .await?;
            left = unsafe { left_in.reshape() };
            right = unsafe { right_in.reshape() };
        } else {
            launch(
                crate::pairformer::triangle_multiplication::tokens256::outgoing,
                (
                    &mut *device,
                    &pair,
                    &params.norm_in_weight,
                    &params.norm_in_bias,
                    &params.front,
                    &params.gate_out,
                    mask,
                    &mut left,
                    &mut right,
                    &mut weights.gate,
                    &params.norm_out_weight,
                    &params.norm_out_bias,
                    &params.proj_out,
                    &mut output,
                ),
            )
            .await?;
        }
        weights.a = Some(left);
        weights.b = Some(right);
        Ok((unsafe { pair.reshape() }, unsafe { output.reshape() }))
    }

    pub(super) async fn masks(device: &mut Device, pairs: &[f32]) -> Result<(Mask, MaskIn)> {
        let (outgoing_values, incoming_values) =
            expand_triangle_masks(pairs, super::Tokens256::TOKENS);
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
    pub use crate::pairformer::triangle_attention::tokens256::{C, D, H, I, J, K, L8, O, P4};
    pub type Mask = HbmTensor<f32, m![1], m![I, K]>;
    pub(super) type Weights = WaveTriangleAttentionWeights<C, H, P4, D, m![H, L8, C], O>;

    pub(super) async fn load(
        device: &mut Device,
        source: &impl NamedWeights,
        end: bool,
    ) -> Result<Weights> {
        Weights::new_with_bias_pad(device, source, end, |original_bias| {
            let mut padded_bias = vec![0.; 4 * 8 * 128];
            for head in 0..4 {
                padded_bias[head * 8 * 128..head * 8 * 128 + 128]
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
        use crate::pairformer::triangle_attention::tokens256 as a;
        let pair: HbmTensor<f32, m![1], m![I, J, C]> = unsafe { pair.reshape() };
        let update: HbmTensor<bf16, m![1], m![I, J, O]> = if end {
            let transposed: HbmTensor<f32, m![1], m![J, I, C]> = unsafe { pair.reshape() };
            let update = launch(a::ending_node, weights.arguments(device, &transposed, mask)).await?;
            let old: pio::State = unsafe { transposed.reshape() };
            let delta: pio::Update = unsafe { update.reshape() };
            let output = launch(pio::add, (&mut *device, &old, &delta)).await?;
            return Ok((old, output));
        } else {
            launch(a::starting_node, weights.arguments(device, &pair, mask)).await?
        };
        let old: pio::State = unsafe { pair.reshape() };
        let delta: pio::Update = unsafe { update.reshape() };
        let output = launch(pio::add, (&mut *device, &old, &delta)).await?;
        Ok((old, output))
    }
}

type PairTransition = PairTransitionWeights<tz_kernel::P, tz_kernel::C, tz_kernel::H>;
type SingleTransition = SingleTransitionWeights<ts_kernel::C, ts_kernel::H>;
type TokenMask = HbmTensor<f32, m![1], m![Keys]>;

pub struct Tokens256;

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
    tri_mul_out: tri::Scratch,
    tri_mul_in: tri::Scratch,
    transition_z: Arc<PairTransition>,
}

impl Bucket for Tokens256 {
    const TOKENS: usize = 256;
    const SLOT: &'static str = "layer256";
    const PACKING: &'static str = "layer256-v1:native-norm,bf16-ce,head24-pad32,qbias-bf16";
    const UPLOADS: usize = 41;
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
            tri_mul_out: tri::Scratch::from_parameters_on(device, parameters.tri_mul_out.clone())
                .await?,
            tri_mul_in: tri::Scratch::from_parameters_on(device, parameters.tri_mul_in.clone())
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
        use crate::pairformer::triangle_attention::transposed_mask::tokens256::{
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
            Direction::Outgoing => workspace.tri_mul_out.recycle(buffer),
            Direction::Incoming => workspace.tri_mul_in.recycle(buffer),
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
        let updated = launch(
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
        Ok((unsafe { updated.reshape() }, unsafe { pair.reshape() }))
    }

    async fn single_transition(
        device: &mut Device,
        parameters: &Parameters,
        single: sio::State,
    ) -> Result<sio::State> {
        use ts_kernel::{C, R};
        let weights = &parameters.transition_s;
        let rows: HbmTensor<f32, m![1], m![R, C]> = unsafe { single.reshape() };
        let output = launch(
            ts_kernel::forward_residual,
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
        Ok(unsafe { output.reshape() })
    }
}

impl Masks<Tokens256> {
    pub async fn from_pair_mask(
        device: &mut Device,
        pairs: HbmTensor<f32, m![1], m![AttentionRows, AttentionKeys]>,
        logical: usize,
    ) -> Result<Self> {
        use crate::pairformer::triangle_attention::transposed_mask::tokens256::{
            self as transposed, I as MI, K as MK,
        };
        use crate::pairformer::triangle_multiplication::tokens256::expand_mask;
        // SAFETY: `[i, k]` read as the transposing kernel's `[k, i]` input names the same values.
        let pairs: HbmTensor<f32, m![1], m![MK, MI]> = unsafe { pairs.reshape() };
        let transposed = launch(transposed::forward, (&mut *device, &pairs)).await?;
        // SAFETY: as above, back to the attention kernels' names.
        let attention: att::Mask = unsafe { pairs.reshape() };
        // SAFETY: the transposed mask `[i, k]` under the attention kernels' names.
        let attention_transposed: att::Mask = unsafe { transposed.reshape() };
        let outgoing = launch(expand_mask, (&mut *device, &attention)).await?;
        let incoming = launch(expand_mask, (&mut *device, &attention_transposed)).await?;
        // SAFETY: the expanded masks under the triangle multiplication kernels' names.
        let (outgoing, incoming): (tri::Mask, tri::MaskIn) =
            unsafe { (outgoing.reshape(), incoming.reshape()) };
        Ok(Masks {
            logical,
            attention: Arc::new(attention),
            attention_transposed: Arc::new(attention_transposed),
            tokens: None,
            outgoing: Arc::new(outgoing),
            incoming: Arc::new(incoming),
        })
    }
}

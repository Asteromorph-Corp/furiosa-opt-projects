//! The MSA module's five shapes: the kernels each sublayer launches, in order, and the names those kernels give their
//! tensors; each relabel (`reshape`) renames the same row-major values for the next kernel.
use crate::host::pairformer::{Staged, PairState, Tokens128, Tokens256, Tokens512, Triangles};
use crate::model::trunk::TrunkBucket;
use core::marker::PhantomData;
use fb_k_msa::shallow::{BiasedProjection, ChipTensor, Projection, ShallowKernels};
use crate::model::pair_stack::Streamed;
use crate::host::values::HbmValues;
use super::tiled::{PairBias, TiledShape};
use super::{Input, LayerWeights, Shape};
use eyre::Result;
use furiosa_opt_std::prelude::*;

pub struct ShallowShape<K, B>(PhantomData<(K, B)>);

/// 128 tokens of at most 128 MSA rows.
pub type Tokens128Msa128 = ShallowShape<crate::tokens128_msa128::Kernels, Tokens128>;
/// 256 tokens of at most 128 MSA rows.
pub type Tokens256Msa128 = ShallowShape<crate::tokens256_msa128::Kernels, Tokens256>;

impl<K: ShallowKernels + 'static, B: TrunkBucket> Shape for ShallowShape<K, B>
where
    Staged: Triangles<B, Weights: Send, Masks: Send>,
{
    const TOKENS: usize = K::TOKENS;
    const DEPTH: usize = K::DEPTH;
    type Bucket = B;
    type Triangles = Staged;
    type Channels = K::Channels;
    type PairChannels = K::PairChannels;
    type Features = K::Sequences;
    type Single = K::Single;
    type Pairs = K::Pairs;
    type SoftmaxMask = K::SoftmaxMask;
    type SequenceMask = K::SequenceMask;
    type FeatureWeight = <K::FeatureProjection as Projection>::Weight;
    type SingleWeight = <K::SingleProjection as Projection>::Weight;
    type UpWeight = K::UpWeight;
    type DownWeight = <K::DownProjection as Projection>::Weight;
    type BiasWeight = <K::BiasProjection as Projection>::Weight;
    type OperandWeight = <K::OperandProjection as Projection>::Weight;
    type ProductWeight = <K::ProductProjection as BiasedProjection>::Weight;
    type ProductBias = <K::ProductProjection as BiasedProjection>::Bias;
    type Sequences = ChipTensor<f32, K::Sequences>;

    async fn embed(
        device: &mut Device,
        input: &Input<Self>,
        features: &HbmTensor<f32, m![1], Self::Features>,
        single: HbmTensorView<'_, f32, m![1], Self::Single>,
    ) -> Result<Self::Sequences> {
        let features = launch(K::cast_features(), (&mut *device, features)).await?;
        let single = launch(K::cast_single(), (&mut *device, single)).await?;
        let features =
            launch(K::FeatureProjection::forward(), (&mut *device, &features.relabel(), &input.features)).await?;
        let single = launch(K::SingleProjection::forward(), (&mut *device, &single.relabel(), &input.single)).await?;
        Ok(launch(K::initialize_sequences(), (&mut *device, &features.relabel(), &single.relabel())).await?)
    }

    async fn pair_weighted_averaging(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: Self::Sequences,
        pair: &HbmTensor<f32, m![1], Self::Pairs>,
        mask: &HbmTensor<f32, m![1], Self::SoftmaxMask>,
        _: usize,
    ) -> Result<Self::Sequences> {
        let norm = &layer.averaging_norm;
        let (values, gate) = launch(
            K::averaging_front(),
            (&mut *device, &sequences, &norm.weight, &norm.bias, layer.values.view(), layer.gate.view()),
        )
        .await?;
        let norm = &layer.pair_norm;
        let pairs = launch(K::norm_pairs(), (&mut *device, pair, &norm.weight, &norm.bias)).await?;
        let bias = launch(K::BiasProjection::forward(), (&mut *device, &pairs.relabel(), &layer.bias)).await?;
        let weights = launch(K::pair_softmax(), (&mut *device, &bias.relabel(), mask)).await?;
        let average =
            launch(K::pair_weighted_average(), (&mut *device, &weights, &values.relabel(), &gate.relabel())).await?;
        let delta =
            launch(K::DownProjection::forward(), (&mut *device, &average.relabel(), &layer.averaging_output)).await?;
        Ok(launch(K::add_to_sequences(), (&mut *device, &sequences, &delta.relabel())).await?)
    }

    async fn transition(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: Self::Sequences,
        _: usize,
    ) -> Result<Self::Sequences> {
        let norm = &layer.transition_norm;
        let down = layer.transition_down.view_as::<K::TransitionDownWeight>();
        Ok(launch(
            K::fused_transition(),
            (
                &mut *device,
                &sequences,
                &norm.weight,
                &norm.bias,
                layer.transition_gate.view(),
                layer.transition_up.view(),
                down,
            ),
        )
        .await?)
    }

    async fn outer_product_mean(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
        pair: &HbmTensor<f32, m![1], Self::Pairs>,
        mask: &HbmTensor<f32, m![1], Self::SequenceMask>,
        _: usize,
    ) -> Result<HbmTensor<f32, m![1], Self::Pairs>> {
        let norm = &layer.product_norm;
        let normalized = launch(K::norm_sequences(), (&mut *device, sequences, &norm.weight, &norm.bias)).await?;
        let projected =
            launch(K::OperandProjection::forward(), (&mut *device, &normalized.relabel(), &layer.operands)).await?;
        let projected = projected.relabel();
        let left = launch(K::left_operands(), (&mut *device, &projected, mask)).await?;
        let right = launch(K::right_operands(), (&mut *device, &projected, mask)).await?;
        let product = launch(K::outer_product(), (&mut *device, &left, &right)).await?;
        let delta = launch(
            K::ProductProjection::forward(),
            (&mut *device, &product.relabel(), &layer.product, &layer.product_bias),
        )
        .await?;
        Ok(launch(K::add_to_pairs(), (&mut *device, pair, &delta.relabel())).await?)
    }

    fn into_stack(pair: HbmTensor<f32, m![1], Self::Pairs>) -> PairState<B> {
        PairState::<B>::relabeled(pair)
    }

    fn from_stack(pair: PairState<B>) -> HbmTensor<f32, m![1], Self::Pairs> {
        pair.relabel()
    }
}

impl<K: ShallowKernels + 'static, B: TrunkBucket> TiledShape for ShallowShape<K, B>
where
    Staged: Triangles<B, Weights: Send, Masks: Send>,
{
    type Values = ChipTensor<bf16, K::Values>;
    type Gates = ChipTensor<bf16, K::Averages>;
    type AveragingWeights = K::AveragingWeights;
    type QueryOperands = ChipTensor<bf16, K::MaskedOperands>;
    type PartnerOperands = ChipTensor<bf16, K::MaskedOperands>;

    async fn averaging_front(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
    ) -> Result<(Self::Values, Self::Gates)> {
        let norm = &layer.averaging_norm;
        let (values, gate) = launch(
            K::averaging_front(),
            (&mut *device, sequences, &norm.weight, &norm.bias, layer.values.view(), layer.gate.view()),
        )
        .await?;
        Ok((values.relabel(), gate.relabel()))
    }

    async fn pair_bias(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        pair: &HbmTensor<f32, m![1], Self::Pairs>,
    ) -> Result<PairBias> {
        let norm = &layer.pair_norm;
        let pairs = launch(K::norm_pairs(), (&mut *device, pair, &norm.weight, &norm.bias)).await?;
        let bias = launch(K::BiasProjection::forward(), (&mut *device, &pairs.relabel(), &layer.bias)).await?;
        Ok(bias.relabel())
    }

    async fn add_average(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
        weights: &HbmTensor<bf16, m![1], Self::AveragingWeights>,
        values: &Self::Values,
        gates: &Self::Gates,
    ) -> Result<Self::Sequences> {
        let average = launch(K::pair_weighted_average(), (&mut *device, weights, values, gates)).await?;
        let delta =
            launch(K::DownProjection::forward(), (&mut *device, &average.relabel(), &layer.averaging_output)).await?;
        Ok(launch(K::add_to_sequences(), (&mut *device, sequences, &delta.relabel())).await?)
    }

    async fn operands(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        sequences: &Self::Sequences,
        mask: &HbmTensor<f32, m![1], Self::SequenceMask>,
    ) -> Result<(Self::QueryOperands, Self::PartnerOperands)> {
        let norm = &layer.product_norm;
        let normalized = launch(K::norm_sequences(), (&mut *device, sequences, &norm.weight, &norm.bias)).await?;
        let projected =
            launch(K::OperandProjection::forward(), (&mut *device, &normalized.relabel(), &layer.operands)).await?;
        let projected = projected.relabel();
        let left = launch(K::left_operands(), (&mut *device, &projected, mask)).await?;
        let right = launch(K::right_operands(), (&mut *device, &projected, mask)).await?;
        Ok((left, right))
    }

    async fn add_product(
        device: &mut Device,
        layer: &LayerWeights<Self>,
        query: &Self::QueryOperands,
        partner: &Self::PartnerOperands,
        pair: &HbmTensor<f32, m![1], Self::Pairs>,
    ) -> Result<HbmTensor<f32, m![1], Self::Pairs>> {
        let product = launch(K::outer_product(), (&mut *device, query, partner)).await?;
        let delta = launch(
            K::ProductProjection::forward(),
            (&mut *device, &product.relabel(), &layer.product, &layer.product_bias),
        )
        .await?;
        Ok(launch(K::add_to_pairs(), (&mut *device, pair, &delta.relabel())).await?)
    }
}

/// The input embedding, fused pair-weighted averaging and fused transition shared by the deep shapes and the 512-token
/// shape; `$chunked` is a condition on the logical token count `tokens` that selects the chunked down projections.
macro_rules! fused_layers {
    ($bucket:ty, |$tokens:ident| $chunked:expr) => {
        async fn embed(
            device: &mut Device,
            input: &Input<Self>,
            features: &HbmTensor<f32, m![1], m![M, N, C]>,
            single: HbmTensorView<'_, f32, m![1], m![SharedTokens, SharedFeatures]>,
        ) -> Result<a::SequenceState> {
            let features = launch(a::cast_features, (&mut *device, features)).await?;
            let single = launch(sa::cast_single, (&mut *device, single)).await?;
            let features: HbmTensor<bf16, m![1], m![FeatureRows, FeatureInputs]> =
                features.relabel();
            let features = launch(
                k::linear_64_to_64::forward,
                (&mut *device, &features, &input.features),
            )
            .await?;
            let single: HbmTensor<bf16, m![1], m![SingleRows, SingleInputs]> =
                single.relabel();
            let single =
                launch(s::linear_384_to_64::forward, (&mut *device, &single, &input.single)).await?;
            let features: HbmTensor<bf16, m![1], m![M, N, C]> = features.relabel();
            let single: HbmTensor<bf16, m![1], m![N, C]> = single.relabel();
            Ok(launch(a::initialize_sequences, (&mut *device, &features, &single)).await?)
        }

        async fn pair_weighted_averaging(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: a::SequenceState,
            pair: &sa::PairState,
            mask: &HbmTensor<f32, m![1], m![SharedQuery, SharedKey]>,
            $tokens: usize,
        ) -> Result<a::SequenceState> {
            let values = layer.values.view_as::<m![O, C]>();
            let gate = layer.gate.view_as::<m![O, C]>();
            let norm = &layer.averaging_norm;
            let (values, gate) = launch(
                a::averaging_front,
                (&mut *device, &sequences, &norm.weight, &norm.bias, values, gate),
            )
            .await?;
            let norm = &layer.pair_norm;
            let pairs = launch(sa::norm_pairs, (&mut *device, pair, &norm.weight, &norm.bias)).await?;
            let pairs: HbmTensor<bf16, m![1], m![BiasRows, BiasInputs]> =
                pairs.relabel();
            let bias = launch(s::linear_128_to_128::forward, (&mut *device, &pairs, &layer.bias)).await?;
            let bias: sa::PairUpdate = bias.relabel();
            let weights = launch(sa::pair_softmax, (&mut *device, &bias, mask)).await?;
            let weights: HbmTensor<bf16, m![1], m![H, I, J]> = weights.relabel();
            let values: HbmTensor<bf16, m![1], m![M, J, H, D]> = values.relabel();
            let gate: HbmTensor<bf16, m![1], m![M, I, H, D]> = gate.relabel();
            let average =
                launch(a::pair_weighted_average, (&mut *device, &weights, &values, &gate)).await?;
            let average: HbmTensor<bf16, m![1], m![DownRows, DownInputs]> =
                average.relabel();
            let delta = if $chunked {
                down_chunked(device, &average, &layer.averaging_output).await?
            } else {
                launch(
                    k::linear_256_to_64::forward,
                    (&mut *device, &average, &layer.averaging_output),
                )
                .await?
            };
            let delta: a::SequenceValues = delta.relabel();
            Ok(launch(a::add_to_sequences, (&mut *device, &sequences, &delta)).await?)
        }

        async fn transition(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: a::SequenceState,
            $tokens: usize,
        ) -> Result<a::SequenceState> {
            let gate = layer.transition_gate.view_as::<m![O, C]>();
            let up = layer.transition_up.view_as::<m![O, C]>();
            let down = layer.transition_down.view_as::<m![C, O]>();
            let norm = &layer.transition_norm;
            let arguments = (&mut *device, &sequences, &norm.weight, &norm.bias, gate, up, down);
            Ok(if $chunked {
                transition_chunked(arguments).await?
            } else {
                launch(a::fused_transition, arguments).await?
            })
        }

        fn into_stack(pair: sa::PairState) -> PairState<$bucket> {
            pair.relabel()
        }

        fn from_stack(pair: PairState<$bucket>) -> sa::PairState {
            pair.relabel()
        }
    };
}

macro_rules! fused_mappings {
    ($tokens:literal, $depth:literal, $bucket:ty, $stack:ty) => {
        const TOKENS: usize = $tokens;
        const DEPTH: usize = $depth;
        type Bucket = $bucket;
        type Triangles = $stack;
        type Channels = m![C];
        type PairChannels = m![SharedChannels];
        type Features = m![M, N, C];
        type Single = m![SharedTokens, SharedFeatures];
        type Pairs = m![SharedQuery, SharedKey, SharedChannels];
        type SoftmaxMask = m![SharedQuery, SharedKey];
type SequenceMask = m![M, I, 1 # 8];
        type FeatureWeight = m![FeatureOutputs, FeatureInputs];
        type SingleWeight = m![SingleOutputs, SingleInputs];
        type UpWeight = m![UpOutputs, UpInputs];
        type DownWeight = m![DownOutputs, DownInputs];
        type BiasWeight = m![BiasOutputs, BiasInputs];
        type OperandWeight = m![OperandOutputs, OperandInputs];
        type Sequences = a::SequenceState;
    };
}

macro_rules! fused_axes {
    ($kernels:path, $shared:path) => {
        use $kernels as k;
        use k as a;
        use a::{C, D, H, I, J, M, N, O, Z};
        use $shared as s;
        use s as sa;
        use sa::{
            F as SharedFeatures, I as SharedQuery, J as SharedKey, N as SharedTokens,
            Z as SharedChannels,
        };
        use k::linear_64_to_64::{K as FeatureInputs, O as FeatureOutputs, R as FeatureRows};
        use s::linear_384_to_64::{K as SingleInputs, O as SingleOutputs, R as SingleRows};
        use k::linear_64_to_256::{K as UpInputs, O as UpOutputs};
        use k::linear_256_to_64::{K as DownInputs, O as DownOutputs, R as DownRows};
        use s::linear_128_to_128::{K as BiasInputs, O as BiasOutputs, R as BiasRows};
        use k::linear_64_to_128::{K as OperandInputs, O as OperandOutputs};
    };
}

/// 128 tokens of up to 8192 MSA rows.
mod tokens128_msa8192 {
    use super::*;
    fused_axes!(crate::tokens128_msa8192, crate::tokens128_msa128);
    use k::linear_1024_to_128::{K as ProductInputs, O as ProductOutputs};

    /// 128 tokens of up to 8192 MSA rows: the outer product is one contraction over the rows, its pair counts a
    /// kernel of their own.
    pub struct Tokens128Msa8192;

    impl Shape for Tokens128Msa8192 {
        fused_mappings!(128, 8192, Tokens128, Staged);
        type ProductWeight = m![ProductOutputs, ProductInputs];
        type ProductBias = m![ProductOutputs];
        fused_layers!(Tokens128, |_tokens| false);

        async fn outer_product_mean(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: &a::SequenceState,
            pair: &sa::PairState,
            mask: &HbmTensor<f32, m![1], m![M, I, 1 # 8]>,
            _: usize,
        ) -> Result<sa::PairState> {
            let operands = layer.operands.view_as::<m![Z, C]>();
            let norm = &layer.product_norm;
            let (left, right) = launch(
                a::operand_front,
                (&mut *device, sequences, &norm.weight, &norm.bias, operands, mask),
            )
            .await?;
            let left = launch(a::relayout_operands, (&mut *device, &left)).await?;
            let right = launch(a::relayout_operands, (&mut *device, &right)).await?;
            let counts = launch(a::pair_counts, (&mut *device, &left, &right)).await?;
            let mut products = a::DbRaw::alloc(device)?;
            launch(
                a::contract_products,
                (&mut *device, &left, &right, &mut products),
            )
            .await?;
            let delta = launch(
                a::project_products,
                (
                    &mut *device,
                    &products,
                    &counts,
                    &layer.product,
                    &layer.product_bias,
                ),
            )
            .await?;
            let delta: sa::PairUpdate = delta.relabel();
            Ok(launch(sa::add_to_pairs, (&mut *device, pair, &delta)).await?)
        }
    }

    /// Never selected: the deep shapes have no chunked forms.
    async fn down_chunked<A, B, C>(_: &mut Device, _: A, _: B) -> Result<C> {
        unreachable!("no chunked projection at 128 tokens")
    }

    async fn transition_chunked<A, B>(_: A) -> Result<B> {
        unreachable!("no chunked transition at 128 tokens")
    }
}
pub use tokens128_msa8192::Tokens128Msa8192;

/// 256 tokens of up to 8192 MSA rows.
mod tokens256_msa8192 {
    use super::*;
    fused_axes!(crate::tokens256_msa8192, crate::tokens256_msa128);
    use k::outer_product_mean as product;
    use product::{HC as Left, HD as Right, I as Query, J as Partner, M as Rows, U as Products, Z as ProductOutputs};

    /// 256 tokens of up to 8192 MSA rows: the outer product and its output projection are one kernel.
    pub struct Tokens256Msa8192;

    impl Shape for Tokens256Msa8192 {
        fused_mappings!(256, 8192, Tokens256, Staged);
        type ProductWeight = m![ProductOutputs, Products];
        type ProductBias = m![ProductOutputs];
        fused_layers!(Tokens256, |_tokens| false);

        async fn outer_product_mean(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: &a::SequenceState,
            pair: &sa::PairState,
            mask: &HbmTensor<f32, m![1], m![M, I, 1 # 8]>,
            _: usize,
        ) -> Result<sa::PairState> {
            let operands = layer.operands.view_as::<m![Z, C]>();
            let norm = &layer.product_norm;
            let (left, right) = launch(
                a::operand_front,
                (&mut *device, sequences, &norm.weight, &norm.bias, operands, mask),
            )
            .await?;
            let left = launch(a::relayout_operands, (&mut *device, &left)).await?;
            let right = launch(a::relayout_operands, (&mut *device, &right)).await?;
            let left: HbmTensor<bf16, m![1], m![Query, Left, Rows]> = left.relabel();
            let right: HbmTensor<bf16, m![1], m![Partner, Right, Rows]> =
                right.relabel();
            let delta = launch(
                product::forward,
                (
                    &mut *device,
                    &left,
                    &right,
                    &layer.product,
                    &layer.product_bias,
                ),
            )
            .await?;
            let delta: sa::PairUpdate = delta.relabel();
            Ok(launch(sa::add_to_pairs, (&mut *device, pair, &delta)).await?)
        }
    }

    impl TiledShape for Tokens256Msa8192 {
        type Values = HbmTensor<bf16, m![1], m![M, J, H, D]>;
        type Gates = HbmTensor<bf16, m![1], m![M, I, H, D]>;
        type AveragingWeights = m![H, I, J];
        type QueryOperands = HbmTensor<bf16, m![1], m![Query, Left, Rows]>;
        type PartnerOperands = HbmTensor<bf16, m![1], m![Partner, Right, Rows]>;

        async fn averaging_front(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: &a::SequenceState,
        ) -> Result<(Self::Values, Self::Gates)> {
            let values = layer.values.view_as::<m![O, C]>();
            let gate = layer.gate.view_as::<m![O, C]>();
            let norm = &layer.averaging_norm;
            let (values, gate) = launch(
                a::averaging_front,
                (&mut *device, sequences, &norm.weight, &norm.bias, values, gate),
            )
            .await?;
            Ok((values.relabel(), gate.relabel()))
        }

        async fn pair_bias(device: &mut Device, layer: &LayerWeights<Self>, pair: &sa::PairState) -> Result<PairBias> {
            let norm = &layer.pair_norm;
            let pairs = launch(sa::norm_pairs, (&mut *device, pair, &norm.weight, &norm.bias)).await?;
            let pairs: HbmTensor<bf16, m![1], m![BiasRows, BiasInputs]> = pairs.relabel();
            let bias = launch(s::linear_128_to_128::forward, (&mut *device, &pairs, &layer.bias)).await?;
            Ok(bias.relabel())
        }

        async fn add_average(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: &a::SequenceState,
            weights: &HbmTensor<bf16, m![1], m![H, I, J]>,
            values: &Self::Values,
            gates: &Self::Gates,
        ) -> Result<a::SequenceState> {
            let average = launch(a::pair_weighted_average, (&mut *device, weights, values, gates)).await?;
            let average: HbmTensor<bf16, m![1], m![DownRows, DownInputs]> = average.relabel();
            let delta =
                launch(k::linear_256_to_64::forward, (&mut *device, &average, &layer.averaging_output)).await?;
            let delta: a::SequenceValues = delta.relabel();
            Ok(launch(a::add_to_sequences, (&mut *device, sequences, &delta)).await?)
        }

        async fn operands(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: &a::SequenceState,
            mask: &HbmTensor<f32, m![1], m![M, I, 1 # 8]>,
        ) -> Result<(Self::QueryOperands, Self::PartnerOperands)> {
            let operands = layer.operands.view_as::<m![Z, C]>();
            let norm = &layer.product_norm;
            let (left, right) = launch(
                a::operand_front,
                (&mut *device, sequences, &norm.weight, &norm.bias, operands, mask),
            )
            .await?;
            let left = launch(a::relayout_operands, (&mut *device, &left)).await?;
            let right = launch(a::relayout_operands, (&mut *device, &right)).await?;
            Ok((left.relabel(), right.relabel()))
        }

        async fn add_product(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            query: &Self::QueryOperands,
            partner: &Self::PartnerOperands,
            pair: &sa::PairState,
        ) -> Result<sa::PairState> {
            let delta = launch(
                product::forward,
                (&mut *device, query, partner, &layer.product, &layer.product_bias),
            )
            .await?;
            let delta: sa::PairUpdate = delta.relabel();
            Ok(launch(sa::add_to_pairs, (&mut *device, pair, &delta)).await?)
        }
    }

    /// Never selected: the deep shapes have no chunked forms.
    async fn down_chunked<A, B, C>(_: &mut Device, _: A, _: B) -> Result<C> {
        unreachable!("no chunked projection at 256 tokens")
    }

    async fn transition_chunked<A, B>(_: A) -> Result<B> {
        unreachable!("no chunked transition at 256 tokens")
    }
}
pub use tokens256_msa8192::Tokens256Msa8192;

/// 512 tokens of at most 128 MSA rows.
mod tokens512_msa128 {
    use super::*;
    fused_axes!(crate::tokens512_msa128, crate::tokens512_msa128);
    use k::linear_64_to_128::R as OperandRows;
    use k::linear_1024_to_128::{K as ProductInputs, O as ProductOutputs, R as ProductRows};

    /// Above this many logical tokens the down projections walk their contraction in chunks.
    const UNCHUNKED_TOKENS: usize = 384;

    pub struct Tokens512Msa128;

    impl Shape for Tokens512Msa128 {
        fused_mappings!(512, 128, Tokens512, Streamed);
        type ProductWeight = m![ProductOutputs, ProductInputs];
        type ProductBias = m![ProductOutputs];
        fused_layers!(Tokens512, |tokens| tokens > UNCHUNKED_TOKENS);

        async fn outer_product_mean(
            device: &mut Device,
            layer: &LayerWeights<Self>,
            sequences: &a::SequenceState,
            pair: &sa::PairState,
            mask: &HbmTensor<f32, m![1], m![M, I, 1 # 8]>,
            tokens: usize,
        ) -> Result<sa::PairState> {
            let norm = &layer.product_norm;
            let normalized = launch(a::norm_sequences, (&mut *device, sequences, &norm.weight, &norm.bias)).await?;
            let normalized: HbmTensor<bf16, m![1], m![OperandRows, OperandInputs]> =
                normalized.relabel();
            let projected = launch(
                k::linear_64_to_128::forward,
                (&mut *device, &normalized, &layer.operands),
            )
            .await?;
            let projected: HbmTensor<bf16, m![1], m![M, I, Z]> = projected.relabel();
            let left = launch(a::left_operands, (&mut *device, &projected, mask)).await?;
            let right = launch(a::right_operands, (&mut *device, &projected, mask)).await?;
            let product = launch(a::outer_product, (&mut *device, &left, &right)).await?;
            let product: HbmTensor<bf16, m![1], m![ProductRows, ProductInputs]> =
                product.relabel();
            if tokens > UNCHUNKED_TOKENS {
                let delta = launch(
                    k::linear_1024_to_128::forward_chunked,
                    (&mut *device, &product, &layer.product),
                )
                .await?;
                let delta: a::PairUpdate = delta.relabel();
                Ok(launch(
                    a::add_outer_product,
                    (&mut *device, pair, &delta, &layer.product_bias_f32),
                )
                .await?)
            } else {
                let delta = launch(
                    k::linear_1024_to_128::forward,
                    (&mut *device, &product, &layer.product, &layer.product_bias),
                )
                .await?;
                let delta: a::PairUpdate = delta.relabel();
                Ok(launch(a::add_to_pairs, (&mut *device, pair, &delta)).await?)
            }
        }
    }

    async fn down_chunked(
        device: &mut Device,
        average: &HbmTensor<bf16, m![1], m![DownRows, DownInputs]>,
        weight: &HbmTensor<bf16, m![1], m![DownOutputs, DownInputs]>,
    ) -> Result<HbmTensor<bf16, m![1], m![DownRows, DownOutputs]>> {
        Ok(launch(k::linear_256_to_64::forward_chunked, (&mut *device, average, weight)).await?)
    }

    async fn transition_chunked(
        arguments: (
            &mut Device,
            &a::SequenceState,
            &HbmTensor<f32, m![1], m![C]>,
            &HbmTensor<f32, m![1], m![C]>,
            HbmTensorView<'_, bf16, m![1], m![O, C]>,
            HbmTensorView<'_, bf16, m![1], m![O, C]>,
            HbmTensorView<'_, bf16, m![1], m![C, O]>,
        ),
    ) -> Result<a::SequenceState> {
        Ok(launch(a::fused_transition_in_chunks, arguments).await?)
    }
}
pub use tokens512_msa128::Tokens512Msa128;

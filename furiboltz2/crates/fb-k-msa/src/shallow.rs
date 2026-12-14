//! The shallow shapes, 128 and 256 tokens of at most 128 MSA rows: fused averaging front and transition, with the
//! per-pair outer product. `shallow_entries!` declares each shape module's remaining entries and its
//! [`ShallowKernels`].
use furiosa_opt_std::prelude::*;

pub type ChipTensor<D, Mapping> = HbmTensor<D, m![1], Mapping>;

/// A projection `x · wᵀ` of a shape module, implemented by the projection module's row axis.
pub trait Projection {
    type Input: M;
    type Weight: M + Send;
    type Output: M;
    fn forward() -> impl for<'a> DeviceFn<ProjectionArguments<'a, Self>, Output = ChipTensor<bf16, Self::Output>>;
}

pub type ProjectionArguments<'a, P> = (
    &'a mut Device,
    &'a ChipTensor<bf16, <P as Projection>::Input>,
    &'a ChipTensor<bf16, <P as Projection>::Weight>,
);

/// A projection `x · wᵀ + b`, as [`Projection`].
pub trait BiasedProjection {
    type Input: M;
    type Weight: M + Send;
    type Bias: M + Send;
    type Output: M;
    fn forward() -> impl for<'a> DeviceFn<BiasedProjectionArguments<'a, Self>, Output = ChipTensor<bf16, Self::Output>>;
}

pub type BiasedProjectionArguments<'a, P> = (
    &'a mut Device,
    &'a ChipTensor<bf16, <P as BiasedProjection>::Input>,
    &'a ChipTensor<bf16, <P as BiasedProjection>::Weight>,
    &'a ChipTensor<bf16, <P as BiasedProjection>::Bias>,
);

pub type NormArguments<'a, Rows, Channels> =
    (&'a mut Device, &'a ChipTensor<f32, Rows>, &'a ChipTensor<f32, Channels>, &'a ChipTensor<f32, Channels>);

pub type AddArguments<'a, Values> = (&'a mut Device, &'a ChipTensor<f32, Values>, &'a ChipTensor<bf16, Values>);

pub type CastArguments<'a, Values> = (&'a mut Device, &'a ChipTensor<f32, Values>);

pub type SingleArguments<'a, Single> = (&'a mut Device, HbmTensorView<'a, f32, m![1], Single>);

pub type SoftmaxArguments<'a, K> = (
    &'a mut Device,
    &'a ChipTensor<bf16, <K as ShallowKernels>::Pairs>,
    &'a ChipTensor<f32, <K as ShallowKernels>::SoftmaxMask>,
);

pub type AverageArguments<'a, K> = (
    &'a mut Device,
    &'a ChipTensor<bf16, <K as ShallowKernels>::AveragingWeights>,
    &'a ChipTensor<bf16, <K as ShallowKernels>::Values>,
    &'a ChipTensor<bf16, <K as ShallowKernels>::Averages>,
);

pub type PairArguments<'a, Left, Right> = (&'a mut Device, &'a ChipTensor<bf16, Left>, &'a ChipTensor<bf16, Right>);

pub type OperandArguments<'a, K> = (
    &'a mut Device,
    &'a ChipTensor<bf16, <K as ShallowKernels>::Operands>,
    &'a ChipTensor<f32, <K as ShallowKernels>::SequenceMask>,
);

pub type AveragingFrontArguments<'a, K> = (
    &'a mut Device,
    &'a ChipTensor<f32, <K as ShallowKernels>::Sequences>,
    &'a ChipTensor<f32, <K as ShallowKernels>::Channels>,
    &'a ChipTensor<f32, <K as ShallowKernels>::Channels>,
    HbmTensorView<'a, bf16, m![1], <K as ShallowKernels>::UpWeight>,
    HbmTensorView<'a, bf16, m![1], <K as ShallowKernels>::UpWeight>,
);

pub type FusedTransitionArguments<'a, K> = (
    &'a mut Device,
    &'a ChipTensor<f32, <K as ShallowKernels>::Sequences>,
    &'a ChipTensor<f32, <K as ShallowKernels>::Channels>,
    &'a ChipTensor<f32, <K as ShallowKernels>::Channels>,
    HbmTensorView<'a, bf16, m![1], <K as ShallowKernels>::UpWeight>,
    HbmTensorView<'a, bf16, m![1], <K as ShallowKernels>::UpWeight>,
    HbmTensorView<'a, bf16, m![1], <K as ShallowKernels>::TransitionDownWeight>,
);

/// The kernels of a shallow shape, which the host launches in turn for each sublayer.
pub trait ShallowKernels {
    const TOKENS: usize;
    const DEPTH: usize;
    /// The MSA state and the input features `[msa, token, 64]`.
    type Sequences: M + Send;
    /// The MSA channels `[64]`.
    type Channels: M + Send;
    /// The single input `[token, 384]`.
    type Single: M + Send;
    /// The single input projected to the MSA channels `[token, 64]`.
    type SingleChannels: M;
    /// The pair state `[token, partner, 128]`.
    type Pairs: M + Send;
    /// The pair channels `[128]`.
    type PairChannels: M + Send;
    /// The pair-softmax mask `[token, partner]`.
    type SoftmaxMask: M + Send;
    /// The averaging weights `[head, token, partner]`.
    type AveragingWeights: M;
    /// The projected values or gates `[msa, token, 256]` of the averaging front.
    type Projected: M;
    /// The values `[msa, partner, head, 32]`.
    type Values: M;
    /// The gates and the gated average `[msa, token, head, 32]`.
    type Averages: M;
    /// The outer product's projected operands `[msa, token, 128]`, `a` and `b` stacked.
    type Operands: M;
    /// The MSA row mask `[msa, token, 8]`.
    type SequenceMask: M + Send;
    /// One side's masked operands, transposed for the contraction over MSA rows `[token, 64, msa]`.
    type MaskedOperands: M;
    /// The channel products of every pair `[token, partner, 1024]`.
    type Products: M;
    type UpWeight: M + Send;
    type TransitionDownWeight: M + Send;
    type FeatureProjection: Projection;
    type SingleProjection: Projection;
    type DownProjection: Projection;
    type BiasProjection: Projection;
    type OperandProjection: Projection;
    type ProductProjection: BiasedProjection;

    fn cast_features() -> impl for<'a> DeviceFn<
        CastArguments<'a, Self::Sequences>,
        Output = ChipTensor<bf16, Self::Sequences>,
    >;
    fn cast_single() -> impl for<'a> DeviceFn<
        SingleArguments<'a, Self::Single>,
        Output = ChipTensor<bf16, Self::Single>,
    >;
    fn initialize_sequences() -> impl for<'a> DeviceFn<
        PairArguments<'a, Self::Sequences, Self::SingleChannels>,
        Output = ChipTensor<f32, Self::Sequences>,
    >;
    fn averaging_front() -> impl for<'a> DeviceFn<
        AveragingFrontArguments<'a, Self>,
        Output = (
            ChipTensor<bf16, Self::Projected>,
            ChipTensor<bf16, Self::Projected>,
        ),
    >;
    fn fused_transition() -> impl for<'a> DeviceFn<
        FusedTransitionArguments<'a, Self>,
        Output = ChipTensor<f32, Self::Sequences>,
    >;
    fn norm_sequences() -> impl for<'a> DeviceFn<
        NormArguments<'a, Self::Sequences, Self::Channels>,
        Output = ChipTensor<bf16, Self::Sequences>,
    >;
    fn norm_pairs() -> impl for<'a> DeviceFn<
        NormArguments<'a, Self::Pairs, Self::PairChannels>,
        Output = ChipTensor<bf16, Self::Pairs>,
    >;
    fn pair_softmax() -> impl for<'a> DeviceFn<
        SoftmaxArguments<'a, Self>,
        Output = ChipTensor<bf16, Self::AveragingWeights>,
    >;
    fn pair_weighted_average() -> impl for<'a> DeviceFn<
        AverageArguments<'a, Self>,
        Output = ChipTensor<bf16, Self::Averages>,
    >;
    fn add_to_sequences() -> impl for<'a> DeviceFn<
        AddArguments<'a, Self::Sequences>,
        Output = ChipTensor<f32, Self::Sequences>,
    >;
    fn left_operands() -> impl for<'a> DeviceFn<
        OperandArguments<'a, Self>,
        Output = ChipTensor<bf16, Self::MaskedOperands>,
    >;
    fn right_operands() -> impl for<'a> DeviceFn<
        OperandArguments<'a, Self>,
        Output = ChipTensor<bf16, Self::MaskedOperands>,
    >;
    fn outer_product() -> impl for<'a> DeviceFn<
        PairArguments<'a, Self::MaskedOperands, Self::MaskedOperands>,
        Output = ChipTensor<bf16, Self::Products>,
    >;
    fn add_to_pairs() -> impl for<'a> DeviceFn<AddArguments<'a, Self::Pairs>, Output = ChipTensor<f32, Self::Pairs>>;
}

/// Declares a shallow shape module's entries and its `Kernels`; the module declares the axes, placements and
/// fused entries (`averaging_front`, `fused_transition`) and the six `linear_*` projection modules it uses.
macro_rules! shallow_entries {
    () => {
        use $crate::shallow::{
            AddArguments, AverageArguments, AveragingFrontArguments, BiasedProjectionArguments, CastArguments,
            ChipTensor, FusedTransitionArguments, NormArguments, OperandArguments, PairArguments, ProjectionArguments,
            SingleArguments, SoftmaxArguments,
        };
        use fb_prim::nn::ops::{
            AddHalves, Cast, Direct, Divided, LayerNorm, MaskedOperands, OuterProduct, PairWeightedAverage,
            ScaledFirstReciprocalPass,
        };
        use fb_prim::nn::rows::{AsRows, Rowwise};

        pub type SequenceState = HbmTensor<f32, Chip, m![M, N, C]>;
        pub type PairState = HbmTensor<f32, Chip, m![I, J, Z]>;
        pub type PairUpdate = HbmTensor<bf16, Chip, m![I, J, Z]>;
        pub type SequenceValues = HbmTensor<bf16, Chip, m![M, N, C]>;

        pub struct Kernels;

        impl $crate::shallow::ShallowKernels for Kernels {
            const TOKENS: usize = <N as AxisName>::SIZE;
            const DEPTH: usize = <M as AxisName>::SIZE;
            type Sequences = m![M, N, C];
            type Channels = m![C];
            type Single = m![N, F];
            type SingleChannels = m![N, C];
            type Pairs = m![I, J, Z];
            type PairChannels = m![Z];
            type SoftmaxMask = m![I, J];
            type AveragingWeights = m![H, I, J];
            type Projected = m![M, I, O];
            type Values = m![M, J, H, D];
            type Averages = m![M, I, H, D];
            type Operands = m![M, I, Z];
            type SequenceMask = m![M, I, 1 # 8];
            type MaskedOperands = m![I, HC, M];
            type Products = m![I, J, U];
            type UpWeight = m![O, C];
            type TransitionDownWeight = m![C, O];
            type FeatureProjection = linear_64_to_64::R;
            type SingleProjection = linear_384_to_64::R;
            type DownProjection = linear_256_to_64::R;
            type BiasProjection = linear_128_to_128::R;
            type OperandProjection = linear_64_to_128::R;
            type ProductProjection = linear_1024_to_128::R;

            fn cast_features() -> impl for<'a> DeviceFn<
                CastArguments<'a, Self::Sequences>,
                Output = ChipTensor<bf16, Self::Sequences>,
            > {
                cast_features
            }
            fn cast_single() -> impl for<'a> DeviceFn<
                SingleArguments<'a, Self::Single>,
                Output = ChipTensor<bf16, Self::Single>,
            > {
                cast_single
            }
            fn initialize_sequences() -> impl for<'a> DeviceFn<
                PairArguments<'a, Self::Sequences, Self::SingleChannels>,
                Output = ChipTensor<f32, Self::Sequences>,
            > {
                initialize_sequences
            }
            fn averaging_front() -> impl for<'a> DeviceFn<
                AveragingFrontArguments<'a, Self>,
                Output = (
                    ChipTensor<bf16, Self::Projected>,
                    ChipTensor<bf16, Self::Projected>,
                ),
            > {
                averaging_front
            }
            fn fused_transition() -> impl for<'a> DeviceFn<
                FusedTransitionArguments<'a, Self>,
                Output = ChipTensor<f32, Self::Sequences>,
            > {
                fused_transition
            }
            fn norm_sequences() -> impl for<'a> DeviceFn<
                NormArguments<'a, Self::Sequences, Self::Channels>,
                Output = ChipTensor<bf16, Self::Sequences>,
            > {
                norm_sequences
            }
            fn norm_pairs() -> impl for<'a> DeviceFn<
                NormArguments<'a, Self::Pairs, Self::PairChannels>,
                Output = ChipTensor<bf16, Self::Pairs>,
            > {
                norm_pairs
            }
            fn pair_softmax() -> impl for<'a> DeviceFn<
                SoftmaxArguments<'a, Self>,
                Output = ChipTensor<bf16, Self::AveragingWeights>,
            > {
                pair_softmax
            }
            fn pair_weighted_average() -> impl for<'a> DeviceFn<
                AverageArguments<'a, Self>,
                Output = ChipTensor<bf16, Self::Averages>,
            > {
                pair_weighted_average
            }
            fn add_to_sequences() -> impl for<'a> DeviceFn<
                AddArguments<'a, Self::Sequences>,
                Output = ChipTensor<f32, Self::Sequences>,
            > {
                add_to_sequences
            }
            fn left_operands() -> impl for<'a> DeviceFn<
                OperandArguments<'a, Self>,
                Output = ChipTensor<bf16, Self::MaskedOperands>,
            > {
                left_operands
            }
            fn right_operands() -> impl for<'a> DeviceFn<
                OperandArguments<'a, Self>,
                Output = ChipTensor<bf16, Self::MaskedOperands>,
            > {
                right_operands
            }
            fn outer_product() -> impl for<'a> DeviceFn<
                PairArguments<'a, Self::MaskedOperands, Self::MaskedOperands>,
                Output = ChipTensor<bf16, Self::Products>,
            > {
                outer_product
            }
            fn add_to_pairs() -> impl for<'a> DeviceFn<
                AddArguments<'a, Self::Pairs>,
                Output = ChipTensor<f32, Self::Pairs>,
            > {
                add_to_pairs
            }
        }

        $crate::shallow::shallow_entries!(@projection linear_64_to_64);
        $crate::shallow::shallow_entries!(@projection linear_384_to_64);
        $crate::shallow::shallow_entries!(@projection linear_256_to_64);
        $crate::shallow::shallow_entries!(@projection linear_128_to_128);
        $crate::shallow::shallow_entries!(@projection linear_64_to_128);
        $crate::shallow::shallow_entries!(@biased_projection linear_1024_to_128);

        /// `norm_m(m)`, the pair-weighted averaging's LayerNorm of the MSA state, rounded to BF16.
        #[device(chip = 1)]
        pub fn norm_sequences(
            device: &mut Device,
            input: &HbmTensor<f32, Chip, m![M, N, C]>,
            gamma: &HbmTensor<f32, Chip, m![C]>,
            beta: &HbmTensor<f32, Chip, m![C]>,
        ) -> HbmTensor<bf16, Chip, m![M, N, C]> {
            let rows = Rowwise::<_, R, C, Walk>::of(LayerNorm::<_, Divided>::new(Direct {
                weight: gamma,
                bias: beta,
            }));
            unsafe { rows.forward(device, AsRows::new(input)).reshape() }
        }
        /// `norm_z(z)`, the pair-weighted averaging's LayerNorm of the pair state, rounded to BF16.
        #[device(chip = 1)]
        pub fn norm_pairs(
            device: &mut Device,
            input: &HbmTensor<f32, Chip, m![I, J, Z]>,
            gamma: &HbmTensor<f32, Chip, m![Z]>,
            beta: &HbmTensor<f32, Chip, m![Z]>,
        ) -> HbmTensor<bf16, Chip, m![I, J, Z]> {
            let rows = Rowwise::<_, PairRows, Z, Walk>::of(LayerNorm::<_, ScaledFirstReciprocalPass>::new(Direct {
                weight: gamma,
                bias: beta,
            }));
            unsafe { rows.forward(device, AsRows::new(input)).reshape() }
        }
        /// The MSA input features rounded to BF16 for `msa_proj`.
        #[device(chip = 1)]
        pub fn cast_features(d: &mut Device, x: &HbmTensor<f32, Chip, m![M, N, C]>) -> SequenceValues {
            let rows = Rowwise::<_, R, C, Walk>::of(Cast);
            unsafe { rows.forward(d, AsRows::new(x)).reshape() }
        }
        /// The single input `s_inputs` rounded to BF16 for `s_proj`.
        #[device(chip = 1)]
        pub fn cast_single(
            d: &mut Device,
            x: HbmTensorView<'_, f32, Chip, m![N, F]>,
        ) -> HbmTensor<bf16, Chip, m![N, F]> {
            $crate::msa::CastSingle::<SingleCluster, SingleSlice>::new().forward(d, x)
        }
        /// `m = msa_proj(features) + s_proj(s_inputs)`, the single projection broadcast over the MSA rows.
        #[device(chip = 1)]
        pub fn initialize_sequences(
            d: &mut Device,
            a: &SequenceValues,
            s: &HbmTensor<bf16, Chip, m![N, C]>,
        ) -> SequenceState {
            $crate::msa::Initialize::<SingleCluster, SingleSlice>::new().forward(d, (a, s))
        }
        /// `m + update`, the update widened to FP32.
        #[device(chip = 1)]
        pub fn add_to_sequences(
            d: &mut Device,
            base: &HbmTensor<f32, Chip, m![M, N, C]>,
            update: &HbmTensor<bf16, Chip, m![M, N, C]>,
        ) -> HbmTensor<f32, Chip, m![M, N, C]> {
            let rows = Rowwise::<_, R, C, Walk>::of(AddHalves);
            unsafe { rows.forward(d, (AsRows::new(base), AsRows::new(update))).reshape() }
        }
        /// `z + update`, the update widened to FP32.
        #[device(chip = 1)]
        pub fn add_to_pairs(
            d: &mut Device,
            base: &HbmTensor<f32, Chip, m![I, J, Z]>,
            update: &HbmTensor<bf16, Chip, m![I, J, Z]>,
        ) -> HbmTensor<f32, Chip, m![I, J, Z]> {
            let rows = Rowwise::<_, PairRows, Z, Walk>::of(AddHalves);
            unsafe { rows.forward(d, (AsRows::new(base), AsRows::new(update))).reshape() }
        }
        /// The pair-weighted averaging's softmax over partners of the pair bias, masked.
        #[device(chip = 1)]
        pub fn pair_softmax(
            d: &mut Device,
            bias: &HbmTensor<bf16, Chip, m![I, J, Z]>,
            mask: &HbmTensor<f32, Chip, m![I, J]>,
        ) -> HbmTensor<bf16, Chip, m![H, I, J]> {
            $crate::msa::PairSoftmax::<Cl, Sl, H>::new().forward(d, (bias, mask))
        }
        /// `sigmoid(g) · Σ_j p_ij v_j`, the pair-weighted average of the values, gated.
        #[device(chip = 1)]
        pub fn pair_weighted_average(
            d: &mut Device,
            w: &HbmTensor<bf16, Chip, m![H, I, J]>,
            v: &HbmTensor<bf16, Chip, m![M, J, H, D]>,
            gate: &HbmTensor<bf16, Chip, m![M, I, H, D]>,
        ) -> HbmTensor<bf16, Chip, m![M, I, H, D]> {
            PairWeightedAverage::<Averaging>::new().forward(d, (w, v, gate))
        }
        /// The outer product's left operands `a · mask` and the mask, transposed for the contraction over MSA rows.
        #[device(chip = 1)]
        pub fn left_operands(
            d: &mut Device,
            p: &HbmTensor<bf16, Chip, m![M, I, Z]>,
            mask: &HbmTensor<f32, Chip, m![M,I,1 #8]>,
        ) -> HbmTensor<bf16, Chip, m![I, HC, M]> {
            MaskedOperands::<Cl, Sl, HC>::new().forward(d, (p, mask, 0))
        }
        /// The outer product's right operands `b · mask` and the mask, transposed for the contraction over MSA rows.
        #[device(chip = 1)]
        pub fn right_operands(
            d: &mut Device,
            p: &HbmTensor<bf16, Chip, m![M, I, Z]>,
            mask: &HbmTensor<f32, Chip, m![M,I,1 #8]>,
        ) -> HbmTensor<bf16, Chip, m![I, HC, M]> {
            MaskedOperands::<Cl, Sl, HC>::new().forward(d, (p, mask, 1))
        }
        /// `Σ_m a_i ⊗ b_j / max(Σ_m mask, 1)` of every pair, rounded to BF16.
        #[device(chip = 1)]
        pub fn outer_product(
            d: &mut Device,
            a: &HbmTensor<bf16, Chip, m![I, HC, M]>,
            b: &HbmTensor<bf16, Chip, m![I, HC, M]>,
        ) -> HbmTensor<bf16, Chip, m![I, J, U]> {
            OuterProduct::<Cl, ProductSlice, J, HD, U>::new().forward(d, (a, b))
        }
    };
    (@projection $module:ident) => {
        const _: () = {
            use $module::{forward, K, O, R};
            impl $crate::shallow::Projection for R {
                type Input = m![R, K];
                type Weight = m![O, K];
                type Output = m![R, O];
                fn forward() -> impl for<'a> DeviceFn<
                    ProjectionArguments<'a, Self>,
                    Output = ChipTensor<bf16, Self::Output>,
                > {
                    forward
                }
            }
        };
    };
    (@biased_projection $module:ident) => {
        const _: () = {
            use $module::{forward, K, O, R};
            impl $crate::shallow::BiasedProjection for R {
                type Input = m![R, K];
                type Weight = m![O, K];
                type Bias = m![O];
                type Output = m![R, O];
                fn forward() -> impl for<'a> DeviceFn<
                    BiasedProjectionArguments<'a, Self>,
                    Output = ChipTensor<bf16, Self::Output>,
                > {
                    forward
                }
            }
        };
    };
}
pub(crate) use shallow_entries;

//! What the score model's precision ([`fb_prim::nn::precision`]) changes in the atom kernels: the generic bodies call
//! [`AtomPrecision`] and [`ConditioningPrecision`] for the passes that round to BF16 ([`Fast`]) or keep FP32 from two
//! BF16 halves per operand ([`Faithful`]).
use super::atom_conditioning::{
    AtomMask, BlockTerms, ChannelVector, PairTableRegisters, PairTableRows, add_single, atom_features, block_terms,
    faithful_add_single, faithful_atom_features, faithful_block_terms, faithful_pair_table_chunk,
    faithful_single_projection, pair_table_chunk, pair_table_registers, single_projection,
};
use super::atom_transformer::{self, AttentionInput, AttentionWeights, KeyRange, OutputWeights, QueryBias, StreamedStack};
use super::bridge::{faithful_project_to_tokens, project_to_tokens};
use super::ops_atom::{
    AtomRows, AtomToTokenWeights, AtomWindows, Block, BridgeChannels, FeatureRows, FeatureWeights, Features, Hidden,
    HiddenOutputs, PairChannels, PairProjectionLayout, PairProjectionWeights, PairTableWeights, Position, RowCluster,
    RowSlice, SingleChannels, SingleWeights, SwishOutputs, Terms, TermWeights, TokenPlacement, TokenRows, Two,
    TwoBlocks, Update,
};
use super::ops_diffusion_attention::window::{self, BiasDm, Channels, Chip, Head, Key, MaskDm, Query};
use super::pairs::{
    ChannelMajor, KeyIndex, KeyMask, KeyWindow, PairMajor, PairTermRows, PairWeights, gather_keys, gather_keys_bf16,
    load_all, load_slot, masked_key_conditioning, masked_key_conditioning_f32, pair_mlp, pair_mlp_halves,
    position_projections, position_projections_halves, project_pair_channels, project_pair_channels_halves,
    query_channel_registers, to_channel_major, to_channel_major_f32,
};
use super::rows::{
    BlockWeights, Rows, StreamedWeights, add_rows, halves, low_half, project, project_streamed,
    project_streamed_halves, project_sums, relu, relu_f32, round, silu, silu_f32, widen, zip, zip_rounded,
};
use fb_prim::nn::precision::{Faithful, Fast, Halves, Precision};
use furiosa_opt_std::prelude::*;

/// `r_to_q_trans`'s weight, 128 outputs in two blocks by the 32 lanes of the encoder rows: `[W | 0]` for [`Fast`],
/// `[W_hi | 0 | W_lo | 0 | W_hi | 0]` on the rows' lane groups of eight for [`Faithful`]
/// (`fb_k_diffusion::sampler::SamplerPrecision::encoder_rows`).
pub type CoordinateWeights = HbmTensor<bf16, Chip, m![TwoBlocks, Block, Position]>;
/// `atom_feat_to_atom_pos_update.1`'s weight `[Update, Channels]`, its rows past 3 zero.
pub type PositionWeights = HbmTensor<bf16, Chip, m![Update, Channels]>;
type PositionRegisters<Window> =
    TrfTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![Update], m![Channels]>;

/// One diffusion layer's weights at precision `P`: its attention's, then its transitions stacked over the layers.
pub struct LayerWeights<'a, P: AtomPrecision> {
    pub attention: &'a P::Weight<AttentionWeights>,
    pub query_bias: &'a QueryBias,
    pub output: &'a P::Weight<OutputWeights>,
    pub swish: &'a P::Weight<StreamedStack<SwishOutputs, Channels>>,
    pub a_to_b: &'a P::Weight<StreamedStack<HiddenOutputs, Channels>>,
    pub b_to_a: &'a P::Weight<StreamedStack<Channels, Hidden>>,
}

/// The atom kernels' passes that differ between the two precisions.
pub trait AtomPrecision: Precision {
    type PositionHead;
    /// A contraction's weight `W` as this precision's kernels read it: `W` for [`Fast`], its two halves for
    /// [`Faithful`].
    type Weight<W>;
    /// A layer's attention input `b = AdaLN(a)` as one launch hands it to the next: its BF16 rounding for [`Fast`],
    /// its two BF16 halves for [`Faithful`].
    type AttentionTable<Window: AtomWindows>;
    /// FP32 rows `[Query % 8, Width]` as a contraction reads them: their BF16 rounding for [`Fast`], their two BF16
    /// halves for [`Faithful`].
    type Operand<Window: AtomWindows, Width: AxisName>;
    /// The window attention's operands as [`attention_operands`](Self::attention_operands) builds them: the queries
    /// and the masked keys of each window and head, rounded for [`Fast`], as halves for [`Faithful`].
    type AttentionOperands<Window: AtomWindows>;

    fn widen_term<Window: AtomWindows>(
        device: &mut Device,
        term: AtomRows<Window, Self::Stored, m![Channels]>,
    ) -> AtomRows<Window, f32, m![Channels]>;

    /// The operand of FP32 rows: `bf16(rows)` for [`Fast`], the halves of `rows` for [`Faithful`].
    fn operand<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Width]>,
    ) -> Self::Operand<Window, Width>;

    /// The operand of rows a previous step stored: those rows themselves for [`Fast`], whose results round to BF16
    /// already, and their halves for [`Faithful`].
    fn operand_of_stored<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: AtomRows<Window, Self::Stored, m![Width]>,
    ) -> Self::Operand<Window, Width>;

    fn store_attention_rows<Window: AtomWindows>(
        device: &mut Device,
        rows: Self::Operand<Window, Channels>,
        table: &mut Self::AttentionTable<Window>,
    );

    fn streamed_slot<Window: AtomWindows, Outputs: AxisName, Inputs: AxisName>(
        device: &mut Device,
        stack: &Self::Weight<StreamedStack<Outputs, Inputs>>,
        layer: usize,
    ) -> Self::Weight<StreamedWeights<RowCluster<Window>, Outputs, Inputs>>;

    /// `operand · Wᵀ` with the streamed weights of one projection: [`project_streamed`] for [`Fast`],
    /// [`project_streamed_halves`] for [`Faithful`].
    fn project_streamed<Window: AtomWindows, Inputs: AxisName, Outputs: AxisName>(
        device: &mut Device,
        operand: &Self::Operand<Window, Inputs>,
        weights: &Self::Weight<StreamedWeights<RowCluster<Window>, Outputs, Inputs>>,
    ) -> AtomRows<Window, Self::Stored, m![Outputs]>;

    /// `lhs · rhs`, rounded to BF16 for [`Fast`], where autocast rounds a BF16 × BF16 product.
    fn product<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        lhs: &AtomRows<Window, Self::Stored, m![Width]>,
        rhs: &AtomRows<Window, Self::Stored, m![Width]>,
    ) -> AtomRows<Window, Self::Stored, m![Width]>;

    /// One of the two halves of the SwiGLU projection `[Query % 8, 2, Hidden]`: 0 the value, 1 the gate.
    fn swiglu_half<Window: AtomWindows>(
        device: &mut Device,
        projected: &AtomRows<Window, Self::Stored, m![Two, Hidden]>,
        which: usize,
    ) -> AtomRows<Window, Self::Stored, m![Hidden]>;

    /// `silu(rows)`, rounded to BF16 for [`Fast`] as torch computes SiLU on BF16.
    fn silu<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: &AtomRows<Window, Self::Stored, m![Width]>,
    ) -> AtomRows<Window, Self::Stored, m![Width]>;

    /// The window attention's queries and masked keys from the attention input table, keys gathered at host offsets.
    fn attention_operands<Window: AtomWindows>(
        device: &mut Device,
        attention_input: &Self::AttentionTable<Window>,
        key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
        key_in_range: &KeyRange<Window>,
    ) -> Self::AttentionOperands<Window>;

    /// The window attention of one layer on [`attention_operands`](Self::attention_operands), as atom rows: rounded to
    /// BF16 for [`Fast`], FP32 for [`Faithful`].
    fn window_attention<Window: AtomWindows>(
        device: &mut Device,
        operands: &Self::AttentionOperands<Window>,
        bias: &BiasDm<Window>,
        key_valid: &MaskDm<Window>,
        attention: &Self::Weight<AttentionWeights>,
        query_bias: &QueryBias,
        output: &Self::Weight<OutputWeights>,
    ) -> AtomRows<Window, Self::Stored, m![Channels]>;

    fn block_terms<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, Self::Stored, m![Channels]>,
        weights: &Self::Weight<TermWeights>,
        vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
        slot: usize,
    ) -> BlockTerms<Window, Self>
    where
        Self: Sized;

    fn token_rows<Window: AtomWindows>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Channels]>,
        weights: &Self::Weight<AtomToTokenWeights>,
    ) -> AtomRows<Window, Self::Stored, m![BridgeChannels]>;

    /// `W_r · r` of the encoder's coordinate rows `r` (`c_in · noisy`), FP32.
    fn coordinate_update<Window: AtomWindows>(
        device: &mut Device,
        coordinates: &AtomRows<Window, f32, m![Position]>,
        weights: &CoordinateWeights,
    ) -> AtomRows<Window, f32, m![Channels]>;

    /// The position update `W · x` of the decoder's normalized rows `x = LN(a) · γ + β`, lanes past 3 zero.
    fn position_update<Window: AtomWindows>(
        device: &mut Device,
        normalized: &AtomRows<Window, f32, m![Channels]>,
        head: &Self::PositionHead,
    ) -> AtomRows<Window, Self::Stored, m![Update]>;
}

/// `W · x` of BF16 rows `$operand`, FP32 sums in the lanes; `$weights` are the position head's tensor registers.
macro_rules! position_sums {
    ($device:expr, $operand:expr, $weights:expr) => {
        $device
            .main
            .begin($operand.view())
            .fetch::<m![Query % 8, Channels / 16], m![Channels % 16]>()
            .collect::<m![Query % 8, Channels / 16], m![Channels % 16]>()
            .contract_outer::<m![Query % 8, Channels / 32], m![Channels % 32], _, _, _>($weights)
            .contract_packet::<m![1]>()
            .contract_time::<m![Query % 8]>()
            .contract_lane::<m![Query % 8], m![Update]>(LaneMode::Interleaved)
    };
}

impl AtomPrecision for Fast {
    type PositionHead = PositionWeights;
    type Weight<W> = W;
    type AttentionTable<Window: AtomWindows> = AttentionInput<Window>;
    type Operand<Window: AtomWindows, Width: AxisName> = AtomRows<Window, bf16, m![Width]>;
    type AttentionOperands<Window: AtomWindows> = (window::InputDm<Window>, window::KeyInputDm<Window>);

    fn widen_term<Window: AtomWindows>(
        device: &mut Device,
        term: AtomRows<Window, bf16, m![Channels]>,
    ) -> AtomRows<Window, f32, m![Channels]> {
        widen(device, &term)
    }

    fn operand<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Width]>,
    ) -> AtomRows<Window, bf16, m![Width]> {
        round(device, rows)
    }

    fn operand_of_stored<Window: AtomWindows, Width: AxisName>(
        _: &mut Device,
        rows: AtomRows<Window, bf16, m![Width]>,
    ) -> AtomRows<Window, bf16, m![Width]> {
        rows
    }

    fn store_attention_rows<Window: AtomWindows>(
        device: &mut Device,
        rows: AtomRows<Window, bf16, m![Channels]>,
        table: &mut AttentionInput<Window>,
    ) {
        rows.view().to_hbm_view(&mut device.tdma, table.view_mut());
    }

    fn streamed_slot<Window: AtomWindows, Outputs: AxisName, Inputs: AxisName>(
        device: &mut Device,
        stack: &StreamedStack<Outputs, Inputs>,
        layer: usize,
    ) -> StreamedWeights<RowCluster<Window>, Outputs, Inputs> {
        atom_transformer::streamed_slot::<Window, _, _>(device, stack, layer)
    }

    fn project_streamed<Window: AtomWindows, Inputs: AxisName, Outputs: AxisName>(
        device: &mut Device,
        operand: &AtomRows<Window, bf16, m![Inputs]>,
        weights: &StreamedWeights<RowCluster<Window>, Outputs, Inputs>,
    ) -> AtomRows<Window, bf16, m![Outputs]> {
        project_streamed(device, operand, weights)
    }

    fn product<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        lhs: &AtomRows<Window, bf16, m![Width]>,
        rhs: &AtomRows<Window, bf16, m![Width]>,
    ) -> AtomRows<Window, bf16, m![Width]> {
        zip_rounded(device, lhs, rhs, FpBinaryOp::MulF(FpMulAlu::Mul0))
    }

    fn swiglu_half<Window: AtomWindows>(
        device: &mut Device,
        projected: &AtomRows<Window, bf16, m![Two, Hidden]>,
        which: usize,
    ) -> AtomRows<Window, bf16, m![Hidden]> {
        atom_transformer::half(device, projected, which)
    }

    fn silu<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: &AtomRows<Window, bf16, m![Width]>,
    ) -> AtomRows<Window, bf16, m![Width]> {
        silu(device, rows)
    }

    fn attention_operands<Window: AtomWindows>(
        device: &mut Device,
        attention_input: &AttentionInput<Window>,
        key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
        key_in_range: &KeyRange<Window>,
    ) -> (window::InputDm<Window>, window::KeyInputDm<Window>) {
        atom_transformer::attention_operands::<Window>(device, attention_input, key_index, key_in_range)
    }

    fn window_attention<Window: AtomWindows>(
        device: &mut Device,
        operands: &(window::InputDm<Window>, window::KeyInputDm<Window>),
        bias: &BiasDm<Window>,
        key_valid: &MaskDm<Window>,
        attention: &AttentionWeights,
        query_bias: &QueryBias,
        output: &OutputWeights,
    ) -> AtomRows<Window, bf16, m![Channels]> {
        atom_transformer::window_attention::<Window>(device, operands, bias, key_valid, attention, query_bias, output)
    }

    fn block_terms<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, bf16, m![Channels]>,
        weights: &TermWeights,
        vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
        slot: usize,
    ) -> BlockTerms<Window, Fast> {
        block_terms::<Window>(device, conditioning, weights, vectors, slot)
    }

    fn token_rows<Window: AtomWindows>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Channels]>,
        weights: &AtomToTokenWeights,
    ) -> AtomRows<Window, bf16, m![BridgeChannels]> {
        project_to_tokens::<Window>(device, rows, weights)
    }

    fn coordinate_update<Window: AtomWindows>(
        device: &mut Device,
        coordinates: &AtomRows<Window, f32, m![Position]>,
        weights: &CoordinateWeights,
    ) -> AtomRows<Window, f32, m![Channels]> {
        let (coordinates, weights) = coordinate_operands::<Window>(device, coordinates, weights);
        let update = project(device, &coordinates, &weights);
        widen(device, &blocks_as_channels::<Window, bf16>(update))
    }

    fn position_update<Window: AtomWindows>(
        device: &mut Device,
        normalized: &AtomRows<Window, f32, m![Channels]>,
        head: &PositionWeights,
    ) -> AtomRows<Window, bf16, m![Update]> {
        let normalized = round(device, normalized);
        let weights = position_registers::<Window>(device, head);
        position_sums!(device, normalized, &weights)
            .cast::<bf16, m![Update # 16]>()
            .commit_trim::<m![Update]>()
            .commit()
    }
}

impl AtomPrecision for Faithful {
    type PositionHead = Halves<PositionWeights>;
    type Weight<W> = Halves<W>;
    type AttentionTable<Window: AtomWindows> = Halves<AttentionInput<Window>>;
    type Operand<Window: AtomWindows, Width: AxisName> =
        (AtomRows<Window, bf16, m![Width]>, AtomRows<Window, bf16, m![Width]>);
    type AttentionOperands<Window: AtomWindows> = (
        (window::InputHalfDm<Window>, window::InputHalfDm<Window>),
        (window::KeyInputHalfDm<Window>, window::KeyInputHalfDm<Window>),
    );

    fn widen_term<Window: AtomWindows>(
        _: &mut Device,
        term: AtomRows<Window, f32, m![Channels]>,
    ) -> AtomRows<Window, f32, m![Channels]> {
        term
    }

    fn operand<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Width]>,
    ) -> (AtomRows<Window, bf16, m![Width]>, AtomRows<Window, bf16, m![Width]>) {
        halves(device, rows)
    }

    fn operand_of_stored<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: AtomRows<Window, f32, m![Width]>,
    ) -> (AtomRows<Window, bf16, m![Width]>, AtomRows<Window, bf16, m![Width]>) {
        halves(device, &rows)
    }

    fn store_attention_rows<Window: AtomWindows>(
        device: &mut Device,
        (high, low): (AtomRows<Window, bf16, m![Channels]>, AtomRows<Window, bf16, m![Channels]>),
        table: &mut Halves<AttentionInput<Window>>,
    ) {
        high.view().to_hbm_view(&mut device.tdma, table.high.view_mut());
        low.view().to_hbm_view(&mut device.tdma, table.low.view_mut());
    }

    fn streamed_slot<Window: AtomWindows, Outputs: AxisName, Inputs: AxisName>(
        device: &mut Device,
        stack: &Halves<StreamedStack<Outputs, Inputs>>,
        layer: usize,
    ) -> Halves<StreamedWeights<RowCluster<Window>, Outputs, Inputs>> {
        atom_transformer::halves_slot::<Window, _, _>(device, stack, layer)
    }

    fn project_streamed<Window: AtomWindows, Inputs: AxisName, Outputs: AxisName>(
        device: &mut Device,
        (high, low): &(AtomRows<Window, bf16, m![Inputs]>, AtomRows<Window, bf16, m![Inputs]>),
        weights: &Halves<StreamedWeights<RowCluster<Window>, Outputs, Inputs>>,
    ) -> AtomRows<Window, f32, m![Outputs]> {
        project_streamed_halves(device, (high, low), (&weights.high, &weights.low))
    }

    fn product<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        lhs: &AtomRows<Window, f32, m![Width]>,
        rhs: &AtomRows<Window, f32, m![Width]>,
    ) -> AtomRows<Window, f32, m![Width]> {
        zip(device, lhs, rhs, FpBinaryOp::MulF(FpMulAlu::Mul0))
    }

    fn swiglu_half<Window: AtomWindows>(
        device: &mut Device,
        projected: &AtomRows<Window, f32, m![Two, Hidden]>,
        which: usize,
    ) -> AtomRows<Window, f32, m![Hidden]> {
        atom_transformer::half_f32(device, projected, which)
    }

    fn silu<Window: AtomWindows, Width: AxisName>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Width]>,
    ) -> AtomRows<Window, f32, m![Width]> {
        silu_f32(device, rows)
    }

    fn attention_operands<Window: AtomWindows>(
        device: &mut Device,
        attention_input: &Halves<AttentionInput<Window>>,
        key_index: &HbmTensor<i32, Chip, m![Window, Head, Key / 16]>,
        key_in_range: &KeyRange<Window>,
    ) -> (
        (window::InputHalfDm<Window>, window::InputHalfDm<Window>),
        (window::KeyInputHalfDm<Window>, window::KeyInputHalfDm<Window>),
    ) {
        atom_transformer::faithful_attention_operands::<Window>(device, attention_input, key_index, key_in_range)
    }

    fn window_attention<Window: AtomWindows>(
        device: &mut Device,
        operands: &(
            (window::InputHalfDm<Window>, window::InputHalfDm<Window>),
            (window::KeyInputHalfDm<Window>, window::KeyInputHalfDm<Window>),
        ),
        bias: &BiasDm<Window>,
        key_valid: &MaskDm<Window>,
        attention: &Halves<AttentionWeights>,
        query_bias: &QueryBias,
        output: &Halves<OutputWeights>,
    ) -> AtomRows<Window, f32, m![Channels]> {
        atom_transformer::faithful_window_attention::<Window>(
            device, operands, bias, key_valid, attention, query_bias, output,
        )
    }

    fn block_terms<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, f32, m![Channels]>,
        weights: &Halves<TermWeights>,
        vectors: &HbmTensor<f32, Chip, m![Terms, Channels]>,
        slot: usize,
    ) -> BlockTerms<Window, Faithful> {
        faithful_block_terms::<Window>(device, conditioning, weights, vectors, slot)
    }

    fn token_rows<Window: AtomWindows>(
        device: &mut Device,
        rows: &AtomRows<Window, f32, m![Channels]>,
        weights: &Halves<AtomToTokenWeights>,
    ) -> AtomRows<Window, f32, m![BridgeChannels]> {
        faithful_project_to_tokens::<Window>(device, rows, weights)
    }

    /// One contraction of the rows' BF16 rounding `[r_hi, r_hi, r_lo]` against `[W_hi | W_lo | W_hi]`, unrounded.
    fn coordinate_update<Window: AtomWindows>(
        device: &mut Device,
        coordinates: &AtomRows<Window, f32, m![Position]>,
        weights: &CoordinateWeights,
    ) -> AtomRows<Window, f32, m![Channels]> {
        let (coordinates, weights) = coordinate_operands::<Window>(device, coordinates, weights);
        let update = project_sums(device, &coordinates, &weights);
        blocks_as_channels::<Window, f32>(update)
    }

    /// `W_hi · x_hi + W_hi · x_lo + W_lo · x_hi` in FP32.
    fn position_update<Window: AtomWindows>(
        device: &mut Device,
        normalized: &AtomRows<Window, f32, m![Channels]>,
        head: &Halves<PositionWeights>,
    ) -> AtomRows<Window, f32, m![Update]> {
        let high = round(device, normalized);
        let low = low_half(device, normalized, &high);
        let high_weights = position_registers::<Window>(device, &head.high);
        let low_weights = position_registers::<Window>(device, &head.low);
        three_product_sum!(
            device,
            (&high, &low),
            (&high_weights, &low_weights),
            position_head_sums::<Window>,
            add_rows
        )
    }
}

/// What the precision changes in the diffusion conditioning's `AtomEncoder`: [`Fast`] rounds every Linear's operands
/// and outputs to BF16, as CPU autocast does; [`Faithful`] computes each in FP32 from two BF16 halves, as CUDA does.
pub trait ConditioningPrecision: AtomPrecision {
    /// `c = f · Wᵀ + b` of the atom features, which the precision reads as it reads a weight: BF16 for [`Fast`], their
    /// two halves for [`Faithful`] (the reference positions do not fit BF16).
    fn atom_features<Window: AtomWindows>(
        device: &mut Device,
        features: &Self::Weight<FeatureRows<Window>>,
        weights: &Self::Weight<FeatureWeights>,
        bias: &HbmTensor<f32, Chip, m![Channels]>,
    ) -> AtomRows<Window, Self::Stored, m![Channels]>;

    fn add_single<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, Self::Stored, m![Channels]>,
        gathered: &AtomRows<Window, Self::Stored, m![Channels]>,
        mask: &AtomMask<Window>,
    ) -> AtomRows<Window, Self::Stored, m![Channels]>;

    fn single_projection<Tok: TokenPlacement>(
        device: &mut Device,
        single: &TokenRows<Tok, f32, m![SingleChannels]>,
        norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
        weights: &Self::Weight<SingleWeights>,
    ) -> TokenRows<Tok, Self::Stored, m![Channels]>;

    fn pair_table_registers<Window: AtomWindows>(
        device: &mut Device,
        weights: &Self::Weight<PairTableWeights>,
    ) -> Self::Weight<PairTableRegisters<Window>>;

    fn pair_table_chunk<Window: AtomWindows>(
        device: &mut Device,
        rows: &AtomRows<Window, bf16, m![Channels]>,
        norm: (&ChannelVector<Window>, &ChannelVector<Window>),
        weights: &Self::Weight<PairTableRegisters<Window>>,
        out: &mut PairTableRows<Window, Self::Stored>,
        chunk: usize,
    );

    /// `(c_to_p_trans_q(c), c_to_p_trans_k(c))`: `relu(c)` projected by slots 0 and 1 of `weights`.
    fn pair_projections<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, Self::Stored, m![Channels]>,
        weights: &Self::Weight<PairProjectionWeights>,
    ) -> (AtomRows<Window, Self::Stored, m![PairChannels]>, AtomRows<Window, Self::Stored, m![PairChannels]>);

    fn load_all_weights<Window: AtomWindows, Item: M>(
        device: &mut Device,
        weights: &Self::Weight<HbmTensor<bf16, Chip, Item>>,
    ) -> Self::Weight<DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, Item>>;

    fn load_weight_slot<Window: AtomWindows, Stack: AxisName, Item: M>(
        device: &mut Device,
        weights: &Self::Weight<HbmTensor<bf16, Chip, m![Stack, { Item }]>>,
        slot: usize,
    ) -> Self::Weight<DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, Item>>;

    fn position_projections<Cluster: M, Slice: M>(
        device: &mut Device,
        position: &Rows<Cluster, Slice, f32, m![Position]>,
        weights: &Self::Weight<DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Position]>>,
    ) -> (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>);

    fn gather_key_conditioning<Window: AtomWindows>(
        device: &mut Device,
        table: &PairTermRows<Window, Self::Stored>,
        index: &KeyIndex<Window>,
    ) -> KeyWindow<RowCluster<Window>, RowSlice<Window>, Self::Stored, m![PairChannels]>;

    fn key_conditioning_pairs<Cluster: M, Slice: M>(
        device: &mut Device,
        keys: &KeyWindow<Cluster, Slice, Self::Stored, m![PairChannels]>,
        in_range: &KeyMask<Cluster, Slice>,
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]>;

    fn query_conditioning_registers<Cluster: M, Slice: M>(
        device: &mut Device,
        rows: &Rows<Cluster, Slice, Self::Stored, m![PairChannels]>,
    ) -> VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, PairChannels]>;

    fn token_pairs_channel_major<Cluster: M, Slice: M>(
        device: &mut Device,
        pairs: &PairMajor<Cluster, Slice, Self::Stored, m![PairChannels]>,
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]>;

    fn pair_mlp<Cluster: M, Slice: M>(
        device: &mut Device,
        p0: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
        weights: [&Self::Weight<PairWeights<Cluster, Slice>>; 3],
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]>;
}

impl ConditioningPrecision for Fast {
    fn atom_features<Window: AtomWindows>(
        device: &mut Device,
        features: &FeatureRows<Window>,
        weights: &FeatureWeights,
        bias: &HbmTensor<f32, Chip, m![Channels]>,
    ) -> AtomRows<Window, bf16, m![Channels]> {
        let features: AtomRows<Window, bf16, m![Features]> = features.to_dm(&mut device.tdma);
        atom_features::<Window>(device, &features, weights, bias)
    }

    fn add_single<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, bf16, m![Channels]>,
        gathered: &AtomRows<Window, bf16, m![Channels]>,
        mask: &AtomMask<Window>,
    ) -> AtomRows<Window, bf16, m![Channels]> {
        add_single::<Window>(device, conditioning, gathered, mask)
    }

    fn single_projection<Tok: TokenPlacement>(
        device: &mut Device,
        single: &TokenRows<Tok, f32, m![SingleChannels]>,
        norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
        weights: &SingleWeights,
    ) -> TokenRows<Tok, bf16, m![Channels]> {
        single_projection::<Tok>(device, single, norm, weights)
    }

    fn pair_table_registers<Window: AtomWindows>(
        device: &mut Device,
        weights: &PairTableWeights,
    ) -> PairTableRegisters<Window> {
        pair_table_registers::<Window>(device, weights)
    }

    fn pair_table_chunk<Window: AtomWindows>(
        device: &mut Device,
        rows: &AtomRows<Window, bf16, m![Channels]>,
        norm: (&ChannelVector<Window>, &ChannelVector<Window>),
        weights: &PairTableRegisters<Window>,
        out: &mut PairTableRows<Window, bf16>,
        chunk: usize,
    ) {
        pair_table_chunk::<Window>(device, rows, norm, weights, out, chunk)
    }

    /// `bf16(W · relu(c))`: ReLU commutes with the rounding of `c`.
    fn pair_projections<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, bf16, m![Channels]>,
        weights: &PairProjectionWeights,
    ) -> (AtomRows<Window, bf16, m![PairChannels]>, AtomRows<Window, bf16, m![PairChannels]>) {
        let relu_conditioning = relu(device, conditioning);
        let query_weights = load_slot::<Window, _, _, _>(device, weights, 0);
        let key_weights = load_slot::<Window, _, _, _>(device, weights, 1);
        let query = project_pair_channels(device, &relu_conditioning, &query_weights);
        let key = project_pair_channels(device, &relu_conditioning, &key_weights);
        (query, key)
    }

    fn load_all_weights<Window: AtomWindows, Item: M>(
        device: &mut Device,
        weights: &HbmTensor<bf16, Chip, Item>,
    ) -> DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, Item> {
        load_all::<Window, _, _>(device, weights)
    }

    fn load_weight_slot<Window: AtomWindows, Stack: AxisName, Item: M>(
        device: &mut Device,
        weights: &HbmTensor<bf16, Chip, m![Stack, { Item }]>,
        slot: usize,
    ) -> DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, Item> {
        load_slot::<Window, _, _, _>(device, weights, slot)
    }

    fn position_projections<Cluster: M, Slice: M>(
        device: &mut Device,
        position: &Rows<Cluster, Slice, f32, m![Position]>,
        weights: &DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Position]>,
    ) -> (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>) {
        position_projections(device, position, weights)
    }

    fn gather_key_conditioning<Window: AtomWindows>(
        device: &mut Device,
        table: &PairTermRows<Window, bf16>,
        index: &KeyIndex<Window>,
    ) -> KeyWindow<RowCluster<Window>, RowSlice<Window>, bf16, m![PairChannels]> {
        gather_keys_bf16::<Window>(device, table, index)
    }

    fn key_conditioning_pairs<Cluster: M, Slice: M>(
        device: &mut Device,
        keys: &KeyWindow<Cluster, Slice, bf16, m![PairChannels]>,
        in_range: &KeyMask<Cluster, Slice>,
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
        masked_key_conditioning(device, keys, in_range)
    }

    fn query_conditioning_registers<Cluster: M, Slice: M>(
        device: &mut Device,
        rows: &Rows<Cluster, Slice, bf16, m![PairChannels]>,
    ) -> VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, PairChannels]> {
        let rows = widen(device, rows);
        query_channel_registers(device, &rows)
    }

    fn token_pairs_channel_major<Cluster: M, Slice: M>(
        device: &mut Device,
        pairs: &PairMajor<Cluster, Slice, bf16, m![PairChannels]>,
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
        to_channel_major(device, pairs)
    }

    fn pair_mlp<Cluster: M, Slice: M>(
        device: &mut Device,
        p0: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
        weights: [&PairWeights<Cluster, Slice>; 3],
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
        pair_mlp(device, p0, weights)
    }
}

impl ConditioningPrecision for Faithful {
    fn atom_features<Window: AtomWindows>(
        device: &mut Device,
        features: &Halves<FeatureRows<Window>>,
        weights: &Halves<FeatureWeights>,
        bias: &HbmTensor<f32, Chip, m![Channels]>,
    ) -> AtomRows<Window, f32, m![Channels]> {
        faithful_atom_features::<Window>(device, features, weights, bias)
    }

    fn add_single<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, f32, m![Channels]>,
        gathered: &AtomRows<Window, f32, m![Channels]>,
        mask: &AtomMask<Window>,
    ) -> AtomRows<Window, f32, m![Channels]> {
        faithful_add_single::<Window>(device, conditioning, gathered, mask)
    }

    fn single_projection<Tok: TokenPlacement>(
        device: &mut Device,
        single: &TokenRows<Tok, f32, m![SingleChannels]>,
        norm: &HbmTensor<f32, Chip, m![Two, SingleChannels]>,
        weights: &Halves<SingleWeights>,
    ) -> TokenRows<Tok, f32, m![Channels]> {
        faithful_single_projection::<Tok>(device, single, norm, weights)
    }

    fn pair_table_registers<Window: AtomWindows>(
        device: &mut Device,
        weights: &Halves<PairTableWeights>,
    ) -> Halves<PairTableRegisters<Window>> {
        Halves {
            high: pair_table_registers::<Window>(device, &weights.high),
            low: pair_table_registers::<Window>(device, &weights.low),
        }
    }

    fn pair_table_chunk<Window: AtomWindows>(
        device: &mut Device,
        rows: &AtomRows<Window, bf16, m![Channels]>,
        norm: (&ChannelVector<Window>, &ChannelVector<Window>),
        weights: &Halves<PairTableRegisters<Window>>,
        out: &mut PairTableRows<Window, f32>,
        chunk: usize,
    ) {
        faithful_pair_table_chunk::<Window>(device, rows, norm, weights, out, chunk)
    }

    fn pair_projections<Window: AtomWindows>(
        device: &mut Device,
        conditioning: &AtomRows<Window, f32, m![Channels]>,
        weights: &Halves<PairProjectionWeights>,
    ) -> (AtomRows<Window, f32, m![PairChannels]>, AtomRows<Window, f32, m![PairChannels]>) {
        let relu_conditioning = relu_f32(device, conditioning);
        let (high, low) = halves(device, &relu_conditioning);
        let query_weights = Self::load_weight_slot::<Window, Two, PairProjectionLayout>(device, weights, 0);
        let key_weights = Self::load_weight_slot::<Window, Two, PairProjectionLayout>(device, weights, 1);
        let query = project_pair_channels_halves(device, (&high, &low), &query_weights);
        let key = project_pair_channels_halves(device, (&high, &low), &key_weights);
        (query, key)
    }

    fn load_all_weights<Window: AtomWindows, Item: M>(
        device: &mut Device,
        weights: &Halves<HbmTensor<bf16, Chip, Item>>,
    ) -> Halves<DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, Item>> {
        Halves { high: load_all::<Window, _, _>(device, &weights.high), low: load_all::<Window, _, _>(device, &weights.low) }
    }

    fn load_weight_slot<Window: AtomWindows, Stack: AxisName, Item: M>(
        device: &mut Device,
        weights: &Halves<HbmTensor<bf16, Chip, m![Stack, { Item }]>>,
        slot: usize,
    ) -> Halves<DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, Item>> {
        Halves {
            high: load_slot::<Window, _, _, _>(device, &weights.high, slot),
            low: load_slot::<Window, _, _, _>(device, &weights.low, slot),
        }
    }

    fn position_projections<Cluster: M, Slice: M>(
        device: &mut Device,
        position: &Rows<Cluster, Slice, f32, m![Position]>,
        weights: &Halves<DmTensor<bf16, Chip, Cluster, Slice, m![PairChannels, Position]>>,
    ) -> (Rows<Cluster, Slice, f32, m![PairChannels]>, Rows<Cluster, Slice, f32, m![PairChannels]>) {
        position_projections_halves(device, position, weights)
    }

    fn gather_key_conditioning<Window: AtomWindows>(
        device: &mut Device,
        table: &PairTermRows<Window, f32>,
        index: &KeyIndex<Window>,
    ) -> KeyWindow<RowCluster<Window>, RowSlice<Window>, f32, m![PairChannels]> {
        gather_keys::<Window>(device, table, index)
    }

    fn key_conditioning_pairs<Cluster: M, Slice: M>(
        device: &mut Device,
        keys: &KeyWindow<Cluster, Slice, f32, m![PairChannels]>,
        in_range: &KeyMask<Cluster, Slice>,
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
        masked_key_conditioning_f32(device, keys, in_range)
    }

    fn query_conditioning_registers<Cluster: M, Slice: M>(
        device: &mut Device,
        rows: &Rows<Cluster, Slice, f32, m![PairChannels]>,
    ) -> VrfTensor<f32, Chip, Cluster, Slice, m![Query % 8, PairChannels]> {
        query_channel_registers(device, rows)
    }

    fn token_pairs_channel_major<Cluster: M, Slice: M>(
        device: &mut Device,
        pairs: &PairMajor<Cluster, Slice, f32, m![PairChannels]>,
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
        to_channel_major_f32(device, pairs)
    }

    fn pair_mlp<Cluster: M, Slice: M>(
        device: &mut Device,
        p0: &ChannelMajor<Cluster, Slice, f32, m![PairChannels]>,
        weights: [&Halves<PairWeights<Cluster, Slice>>; 3],
    ) -> ChannelMajor<Cluster, Slice, f32, m![PairChannels]> {
        pair_mlp_halves(device, p0, weights)
    }
}

fn position_registers<Window: AtomWindows>(device: &mut Device, weights: &PositionWeights) -> PositionRegisters<Window> {
    let weights: DmTensor<bf16, Chip, RowCluster<Window>, RowSlice<Window>, m![Update, Channels]> =
        load_all::<Window, _, _>(device, weights);
    device
        .sub
        .begin(weights.view())
        .fetch::<m![Update, Channels / 16], m![Channels % 16]>()
        .collect::<m![Update, Channels / 16], m![Channels % 16]>()
        .to_trf()
}

fn position_head_sums<Window: AtomWindows>(
    device: &mut Device,
    operand: &AtomRows<Window, bf16, m![Channels]>,
    weights: &PositionRegisters<Window>,
) -> AtomRows<Window, f32, m![Update]> {
    position_sums!(device, operand, weights).commit_trim::<m![Update]>().commit()
}

/// The coordinate rows' BF16 rounding and `r_to_q_trans`'s weight in every slice, the operands of its contraction.
fn coordinate_operands<Window: AtomWindows>(
    device: &mut Device,
    coordinates: &AtomRows<Window, f32, m![Position]>,
    weights: &CoordinateWeights,
) -> (
    AtomRows<Window, bf16, m![Position]>,
    BlockWeights<RowCluster<Window>, RowSlice<Window>, TwoBlocks, Position>,
) {
    let coordinates = round(device, coordinates);
    let weights = load_all::<Window, _, _>(device, weights);
    (coordinates, weights)
}

fn blocks_as_channels<Window: AtomWindows, T: MaterializableScalar>(
    update: DmTensor<T, Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, TwoBlocks, Block]>,
) -> AtomRows<Window, T, m![Channels]> {
    // SAFETY: the two blocks of 64 outputs are the 128 channels.
    unsafe { update.reshape::<Chip, RowCluster<Window>, RowSlice<Window>, m![Query % 8, Channels]>() }
}

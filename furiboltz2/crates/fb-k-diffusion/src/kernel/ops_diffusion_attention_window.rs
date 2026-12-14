//! Boltz-2's `AttentionPairBias` (`boltz/model/layers/attentionv2.py`) inside the atom transformer's windows: 32 query
//! atoms attend to 128 key atoms, 4 heads of 32 channels. Inputs and weights round to BF16 before each contraction,
//! sums stay FP32, and every Linear result, the scores, the probabilities and the gated context round to BF16, held in
//! FP32 between passes. Softmax runs in FP32 with `l = bf16(q · k / sqrt(32)) + bias + (mask - 1) · 10^6`. The faithful
//! forms (`faithful_*`) split each FP32 operand into two BF16 halves (`x_hi·y_hi + x_lo·y_hi + x_hi·y_lo`, summed in
//! FP32) and round nothing.
use super::super::ops_diffusion_step::{halves_product, zip_rows};
use fb_prim::{ve_cast_bf16, ve_widen_f32, ve_zip_to_bf16};
use furiosa_opt_std::prelude::*;

axes![Query = 32, Key = 128, Head = 4, Dim = 32, Channels = 128, Output = 128, Sect = 4, Residual2 = 2];

pub use fb_prim::nn::Chip;

pub trait WindowPlacement: AxisName {
    type Cluster: M;
    type Slice: M;
    type KeySlice: M;
    type OutputCluster: M;
    type OutputSlice: M;
}

type Cl<Window> = <Window as WindowPlacement>::Cluster;
type Sl<Window> = <Window as WindowPlacement>::Slice;
type KSl<Window> = <Window as WindowPlacement>::KeySlice;
type OutCl<Window> = <Window as WindowPlacement>::OutputCluster;
type OutSl<Window> = <Window as WindowPlacement>::OutputSlice;

pub type InputDm<Window> = DmTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Query / 1, Channels]>;
pub type KeyInputDm<Window> = DmTensor<f32, Chip, Cl<Window>, KSl<Window>, m![Key / 1, Channels]>;
pub type ProjectedDm<Window> = DmTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Query / 1, Dim]>;
pub type KeyProjectedDm<Window> = DmTensor<f32, Chip, Cl<Window>, KSl<Window>, m![Key / 1, Dim]>;
pub type KvDm<Window> = DmTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Key, Dim]>;
pub type BiasDm<Window> = DmTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Query / 1, Key]>;
pub type MaskDm<Window> = DmTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Key]>;
pub type OutputDm<Window> = DmTensor<f32, Chip, OutCl<Window>, OutSl<Window>, m![Query / 1, Output % 32]>;
pub type Weights<'a> = HbmTensorView<'a, bf16, Chip, m![Sect, Head, Dim, Channels]>;
pub type QBias<'a> = HbmTensorView<'a, f32, Chip, m![Head, Dim]>;
pub type OutWeights<'a> = HbmTensorView<'a, bf16, Chip, m![Output, Head, Dim]>;
type QXB<Window> = DmTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Query / 1, Channels]>;
type KXB<Window> = DmTensor<bf16, Chip, Cl<Window>, KSl<Window>, m![Key / 1, Channels]>;
pub type InputHalfDm<Window> = QXB<Window>;
pub type KeyInputHalfDm<Window> = KXB<Window>;
type QWB<Window> = DmTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Dim % 8, Channels]>;
type KWB<Window> = DmTensor<bf16, Chip, Cl<Window>, KSl<Window>, m![Dim % 8, Channels]>;
type QB<Window> = DmTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Query / 1, Dim]>;
type KVB<Window> = DmTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Key, Dim]>;
type PROBB<Window> = DmTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Query / 1, Key]>;
type OX<Window> = DmTensor<f32, Chip, OutCl<Window>, OutSl<Window>, m![Head, Query / 1, Dim]>;
type OXB<Window> = DmTensor<bf16, Chip, OutCl<Window>, OutSl<Window>, m![Head, Query / 1, Dim]>;
type OWB<Window> = DmTensor<bf16, Chip, OutCl<Window>, OutSl<Window>, m![Output % 32, Head, Dim]>;
type KvOperandDm<Window> = KVB<Window>;

/// `AttentionPairBias` of one window: `o · W_o` with `o = sigmoid(g) · softmax(q kᵀ / sqrt(32) + bias, mask) v`.
pub fn forward_dm<Window: WindowPlacement>(
    device: &mut Device,
    input: &InputDm<Window>,
    kin: &KeyInputDm<Window>,
    bias: &BiasDm<Window>,
    mask: &MaskDm<Window>,
    weight_table: Weights<'_>,
    qb: QBias<'_>,
    wo: OutWeights<'_>,
) -> OutputDm<Window> {
    let weights = weight_table;
    let qb = qb;
    let queries = project_queries::<Window>(device, input, &weights, &qb);
    let kp = project_keys::<Window>(device, kin, &weights, &qb);
    let keys = key_operand::<Window>(device, &kp);
    let vp = project_values::<Window>(device, kin, &weights, &qb);
    let values = key_operand::<Window>(device, &vp);
    let gates = project_gates::<Window>(device, input, &weights, &qb);
    let score = scores::<Window>(device, &queries, &keys);
    let prob = softmax::<Window>(device, &score, bias, mask);
    let context = context::<Window>(device, &prob, &values);
    let gated = gate::<Window>(device, &context, &gates);
    output_projection::<Window>(device, &gated, wo)
}

macro_rules! def_round_bf16 {
    (
        $(#[$meta:meta])*
        $name:ident($cl:ident, $sl:ident, [$($outer:tt)+], $inner:ident)
    ) => {
        $(#[$meta])*
        fn $name<Window: WindowPlacement>(
            device: &mut Device,
            input: &DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]>,
        ) -> DmTensor<bf16, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]> {
            device
                .main
                .begin(input.view())
                .fetch::<m![$($outer)+, $inner / 8], m![$inner % 8]>()
                .collect::<m![$($outer)+, $inner / 8], m![$inner % 8]>()
                .cast::<bf16, m![$inner % 8 # 16]>()
                .commit_trim::<m![$inner % 8]>()
                .commit()
        }
    };
}

def_round_bf16!(
    round_queries_in(Cl, Sl, [Query / 1], Channels)
);
def_round_bf16!(
    round_keys_in(Cl, KSl, [Key / 1], Channels)
);
def_round_bf16!(
    round_queries(Cl, Sl, [Query / 1], Dim)
);
def_round_bf16!(
    round_probabilities(Cl, Sl, [Query / 1], Key)
);
def_round_bf16!(
    round_context(OutCl, OutSl, [Head, Query / 1], Dim)
);

macro_rules! def_ce_proj {
    (
        $(#[$meta:meta])*
        $name:ident($sl:ident, $row:ident, $xb:ident, $wb:ident)
    ) => {
        $(#[$meta])*
        fn $name<Window: WindowPlacement>(
            device: &mut Device,
            input: &$xb<Window>,
            weights: &$wb<Window>,
        ) -> DmTensor<f32, Chip, Cl<Window>, $sl<Window>, m![$row / 1, Dim % 8]> {
            let wt: TrfTensor<bf16, Chip, Cl<Window>, $sl<Window>, m![Dim % 8], m![Channels]> = device
                .sub
                .begin(weights.view())
                .fetch::<m![Dim % 8, Channels / 16], m![Channels % 16]>()
                .collect::<m![Dim % 8, Channels / 16], m![Channels % 16]>()
                .to_trf();
            device
                .main
                .begin(input.view())
                .fetch::<m![$row / 1, Channels / 16], m![Channels % 16]>()
                .collect::<m![$row / 1, Channels / 16], m![Channels % 16]>()
                .contract_outer::<m![$row / 1, Channels / 32], m![Channels % 32], _, _, _>(&wt)
                .contract_packet::<m![1]>()
                .contract_time::<m![$row / 1]>()
                .contract_lane::<m![$row / 1], m![Dim % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Dim % 8]>()
                .commit()
        }
    };
}

def_ce_proj!(
    ce_q(Sl, Query, QXB, QWB)
);
def_ce_proj!(
    ce_k(KSl, Key, KXB, KWB)
);

/// `sums + b_q` of FP32 query sums, the bias added by the vector engine's clip stage.
fn add_query_bias<Window: WindowPlacement, Element: M, Bias: M, Chunks: M, BiasChunks: M>(
    device: &mut Device,
    sums: &DmTensor<f32, Chip, Cl<Window>, Sl<Window>, Element>,
    bias: &DmTensor<f32, Chip, Cl<Window>, Sl<Window>, Bias>,
) -> DmTensor<f32, Chip, Cl<Window>, Sl<Window>, Element> {
    let bias: VrfTensor<f32, Chip, Cl<Window>, Sl<Window>, Bias> = device
        .sub
        .begin(bias.view())
        .fetch::<BiasChunks, m![Dim % 8]>()
        .collect::<BiasChunks, m![Dim % 8]>()
        .to_vrf();
    device
        .main
        .begin(sums.view())
        .fetch::<Chunks, m![Dim % 8]>()
        .collect::<Chunks, m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit()
}

macro_rules! project_block {
    ($window:ty, $device:expr, $xh:expr, $weights:expr, $sect:literal, $wb:ident, $ce:ident, $idx:literal) => {{
        let wh: $wb<$window> = $weights
            .tile::<m![Sect], 1, m![1 #4, Head, Dim, Channels]>($sect)
            .tile::<m![Dim / 8], 1, m![1 #4, Head, 1 #4, Dim % 8, Channels]>($idx)
            .to_dm(&mut $device.tdma);
        $ce::<$window>($device, &$xh, &wh)
    }};
    ($window:ty, $device:expr, $xh:expr, $weights:expr, $qb:expr, $sect:literal, $wb:ident, $ce:ident, $idx:literal) => {{
        let wh: $wb<$window> = $weights
            .tile::<m![Sect], 1, m![1 #4, Head, Dim, Channels]>($sect)
            .tile::<m![Dim / 8], 1, m![1 #4, Head, 1 #4, Dim % 8, Channels]>($idx)
            .to_dm(&mut $device.tdma);
        let dot = $ce::<$window>($device, &$xh, &wh);
        let bias: DmTensor<f32, Chip, Cl<$window>, Sl<$window>, m![Dim % 8]> = $qb
            .tile::<m![Dim / 8], 1, m![Head, 1 #4, Dim % 8]>($idx)
            .to_dm(&mut $device.tdma);
        let bias = round_qbias::<$window>($device, &bias);
        add_query_bias::<$window, m![Query / 1, Dim % 8], m![Dim % 8], m![Query / 1], m![1]>($device, &dot, &bias)
    }};
}

macro_rules! project_four_blocks {
    ($window:ty, $device:expr, $xh:expr, $weights:expr, $sect:literal, $wb:ident, $ce:ident, $join8:ident, $join16:ident) => {{
        let p0 = project_block!($window, $device, $xh, $weights, $sect, $wb, $ce, 0);
        let p1 = project_block!($window, $device, $xh, $weights, $sect, $wb, $ce, 1);
        let p2 = project_block!($window, $device, $xh, $weights, $sect, $wb, $ce, 2);
        let p3 = project_block!($window, $device, $xh, $weights, $sect, $wb, $ce, 3);
        let j8_0 = $join8::<$window>($device, &p0, &p1);
        let j8_1 = $join8::<$window>($device, &p2, &p3);
        $join16::<$window>($device, &j8_0, &j8_1)
    }};
    ($window:ty, $device:expr, $xh:expr, $weights:expr, $qb:expr, $sect:literal, $wb:ident, $ce:ident, $join8:ident, $join16:ident) => {{
        let p0 = project_block!($window, $device, $xh, $weights, $qb, $sect, $wb, $ce, 0);
        let p1 = project_block!($window, $device, $xh, $weights, $qb, $sect, $wb, $ce, 1);
        let p2 = project_block!($window, $device, $xh, $weights, $qb, $sect, $wb, $ce, 2);
        let p3 = project_block!($window, $device, $xh, $weights, $qb, $sect, $wb, $ce, 3);
        let j8_0 = $join8::<$window>($device, &p0, &p1);
        let j8_1 = $join8::<$window>($device, &p2, &p3);
        $join16::<$window>($device, &j8_0, &j8_1)
    }};
}

pub fn gate_projection_sums<Window: WindowPlacement>(
    device: &mut Device,
    input: &InputDm<Window>,
    weights: &Weights<'_>,
    _qb: &QBias<'_>,
) -> ProjectedDm<Window> {
    let xh = round_queries_in::<Window>(device, input);
    project_four_blocks!(Window, device, xh, weights, 3, QWB, ce_q, join_q_8, join_q_16)
}

pub fn key_projection_sums<Window: WindowPlacement>(
    device: &mut Device,
    input: &KeyInputDm<Window>,
    weights: &Weights<'_>,
    _qb: &QBias<'_>,
) -> KeyProjectedDm<Window> {
    let xh = round_keys_in::<Window>(device, input);
    project_four_blocks!(Window, device, xh, weights, 1, KWB, ce_k, join_k_8, join_k_16)
}

pub fn value_projection_sums<Window: WindowPlacement>(
    device: &mut Device,
    input: &KeyInputDm<Window>,
    weights: &Weights<'_>,
    _qb: &QBias<'_>,
) -> KeyProjectedDm<Window> {
    let xh = round_keys_in::<Window>(device, input);
    project_four_blocks!(Window, device, xh, weights, 2, KWB, ce_k, join_k_8, join_k_16)
}

fn ce_qk<Window: WindowPlacement>(device: &mut Device, queries: &QB<Window>, keys: &KVB<Window>) -> BiasDm<Window> {
    let kt: TrfTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Key % 8], m![Key / 8, Dim]> = device
        .sub
        .begin(keys.view())
        .fetch::<m![Key % 8, Key / 8, Dim / 16], m![Dim % 16]>()
        .collect::<m![Key % 8, Key / 8, Dim / 16], m![Dim % 16]>()
        .to_trf();
    device
        .main
        .begin(queries.view())
        .fetch::<m![Query / 1, Dim / 16], m![Dim % 16]>()
        .collect::<m![Query / 1, Dim / 16], m![Dim % 16]>()
        .contract_outer::<m![Query / 1, Dim / 32, Key / 8], m![Dim % 32], _, _, _>(&kt)
        .contract_packet::<m![1]>()
        .contract_time::<m![Query / 1, Key / 8]>()
        .contract_lane::<m![Query / 1, Key / 8], m![Key % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Key % 8]>()
        .commit()
}

fn ce_av<Window: WindowPlacement>(device: &mut Device, probs: &PROBB<Window>, values: &KVB<Window>) -> ProjectedDm<Window> {
    let vt_dm: DmTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Dim, Key]> = device
        .sub
        .begin(values.view())
        .fetch::<m![Key / 4, Dim / 8, Key % 4], m![Dim % 8]>()
        .collect::<m![Key / 4, Dim / 8, Key % 4], m![Dim%8 #16]>()
        .transpose::<m![Key / 4, Dim / 8, Dim % 8], m![Key%4 #16]>()
        .commit_trim::<m![Key % 4]>()
        .commit();
    let vt: TrfTensor<bf16, Chip, Cl<Window>, Sl<Window>, m![Dim % 8], m![Dim / 8, Key]> = device
        .sub
        .begin(vt_dm.view())
        .fetch::<m![Dim % 8, Dim / 8, Key / 16], m![Key % 16]>()
        .collect::<m![Dim % 8, Dim / 8, Key / 16], m![Key % 16]>()
        .to_trf();
    device
        .main
        .begin(probs.view())
        .fetch::<m![Query / 1, Key / 16], m![Key % 16]>()
        .collect::<m![Query / 1, Key / 16], m![Key % 16]>()
        .contract_outer::<m![Query / 1, Key / 32, Dim / 8], m![Key % 32], _, _, _>(&vt)
        .contract_packet::<m![1]>()
        .contract_time::<m![Query / 1, Dim / 8]>()
        .contract_lane::<m![Query / 1, Dim / 8], m![Dim % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Dim % 8]>()
        .commit()
}

pub fn score_sums<Window: WindowPlacement>(device: &mut Device, queries: &ProjectedDm<Window>, keys: &KvOperandDm<Window>) -> BiasDm<Window> {
    let qh = round_queries::<Window>(device, queries);

    ce_qk::<Window>(device, &qh, keys)
}

pub fn context_sums<Window: WindowPlacement>(device: &mut Device, prob: &BiasDm<Window>, values: &KvOperandDm<Window>) -> ProjectedDm<Window> {
    let ph = round_probabilities::<Window>(device, prob);

    ce_av::<Window>(device, &ph, values)
}

fn ce_out<Window: WindowPlacement>(
    device: &mut Device,
    context: &OXB<Window>,
    weights: &OWB<Window>,
) -> DmTensor<f32, Chip, OutCl<Window>, OutSl<Window>, m![Query / 1, Output % 32]> {
    let wt: TrfTensor<bf16, Chip, OutCl<Window>, OutSl<Window>, m![Output % 8], m![Output % 32 / 8, Head, Dim]> =
        device
            .sub
            .begin(weights.view())
            .fetch::<m![Output % 8, Output % 32 / 8, Head, Dim / 16], m![Dim % 16]>()
            .collect::<m![Output % 8, Output % 32 / 8, Head, Dim / 16], m![Dim % 16]>()
            .to_trf();
    device
        .main
        .begin(context.view())
        .fetch::<m![Query / 1, Head, Dim / 16], m![Dim % 16]>()
        .collect::<m![Query / 1, Head, Dim / 16], m![Dim % 16]>()
        .contract_outer::<m![Query / 1, Head, Dim / 32, Output % 32 / 8], m![Dim % 32], _, _, _>(
            &wt,
        )
        .contract_packet::<m![1]>()
        .contract_time::<m![Query / 1, Output % 32 / 8]>()
        .contract_lane::<m![Query / 1, Output % 32 / 8], m![Output % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![Output % 8]>()
        .commit()
}

pub fn output_projection_sums<Window: WindowPlacement>(
    device: &mut Device,
    gated: &ProjectedDm<Window>,
    weights: OutWeights<'_>,
) -> OutputDm<Window> {
    let input: OX<Window> = gated.to_dm(&mut device.tdma);
    let xh = round_context::<Window>(device, &input);
    {
        let wh: OWB<Window> = weights
            .tile::<m![Output % 32 / 32], 1, m![Output/32,1 #1,Output%32,Head,Dim]>(0)
            .to_dm(&mut device.tdma);
        let hh = ce_out::<Window>(device, &xh, &wh);
        hh
    }
}

macro_rules! def_join {
    (
        $(#[$meta:meta])*
        $name:ident($sl:ident, $row:ident, [$($in_dim:tt)+], [$($out_dim:tt)+], [$($fetch_outer:tt)+], [$($tile_axis:tt)+])
    ) => {
        $(#[$meta])*
        fn $name<Window: WindowPlacement>(
            device: &mut Device,
            left: &DmTensor<f32, Chip, Cl<Window>, $sl<Window>, m![$row / 1, $($in_dim)+]>,
            right: &DmTensor<f32, Chip, Cl<Window>, $sl<Window>, m![$row / 1, $($in_dim)+]>,
        ) -> DmTensor<f32, Chip, Cl<Window>, $sl<Window>, m![$row / 1, $($out_dim)+]> {
            let mut output: DmTensor<f32, Chip, Cl<Window>, $sl<Window>, m![$row / 1, $($out_dim)+]> = DmTensor::new();
            device
                .main
                .begin(left.view())
                .fetch::<m![$row / 1, $($fetch_outer)+], m![Dim % 8]>()
                .collect::<m![$row / 1, $($fetch_outer)+], m![Dim % 8]>()
                .commit_trim::<m![Dim % 8]>()
                .commit_view(
                    output
                        .view_mut()
                        .tile::<m![$($tile_axis)+], 1, m![$row / 1, 1 #{!} 2, $($in_dim)+]>(0),
                );
            device
                .main
                .begin(right.view())
                .fetch::<m![$row / 1, $($fetch_outer)+], m![Dim % 8]>()
                .collect::<m![$row / 1, $($fetch_outer)+], m![Dim % 8]>()
                .commit_trim::<m![Dim % 8]>()
                .commit_view(
                    output
                        .view_mut()
                        .tile::<m![$($tile_axis)+], 1, m![$row / 1, 1 #{!} 2, $($in_dim)+]>(1),
                );
            output
        }
    };
}

def_join!(
    join_q_8(Sl, Query, [Dim % 8], [Dim % 16], [Dim % 8 / 8], [Dim % 16 / 8])
);
def_join!(
    join_q_16(Sl, Query, [Dim % 16], [Dim], [Dim % 16 / 8], [Dim / 16])
);
def_join!(
    join_k_8(KSl, Key, [Dim % 8], [Dim % 16], [Dim % 8 / 8], [Dim % 16 / 8])
);
def_join!(
    join_k_16(KSl, Key, [Dim % 16], [Dim], [Dim % 16 / 8], [Dim / 16])
);

pub fn key_operand<Window: WindowPlacement>(device: &mut Device, projected: &KeyProjectedDm<Window>) -> KvOperandDm<Window> {
    let operand: DmTensor<bf16, Chip, Cl<Window>, KSl<Window>, m![Key / 1, Dim]> = device
        .main
        .begin(projected.view())
        .fetch::<m![Key / 1, Dim / 8], m![Dim % 8]>()
        .collect::<m![Key / 1, Dim / 8], m![Dim % 8]>()
        .cast::<bf16, m![Dim%8 #16]>()
        .commit_trim::<m![Dim % 8]>()
        .commit();
    operand.to_dm(&mut device.tdma)
}

macro_rules! def_round_f32 {
    (
        $(#[$meta:meta])*
        $name:ident($cl:ident, $sl:ident, [$($shape:tt)+], [$($outer:tt)+], [$($inner:tt)+])
    ) => {
        $(#[$meta])*
        fn $name<Window: WindowPlacement>(
            device: &mut Device,
            input: &DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($shape)+]>,
        ) -> DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($shape)+]> {
            let rounded: DmTensor<bf16, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $($inner)+]> = device
                .main
                .begin(input.view())
                .fetch::<m![$($outer)+, $($inner)+ / 8], m![$($inner)+ % 8]>()
                .collect::<m![$($outer)+, $($inner)+ / 8], m![$($inner)+ % 8]>()
                .cast::<bf16, m![$($inner)+ % 8 # 16]>()
                .commit_trim::<m![$($inner)+ % 8]>()
                .commit();
            device
                .sub
                .begin(rounded.view())
                .fetch::<m![$($outer)+, $($inner)+ / 8], m![$($inner)+ % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![$($outer)+, $($inner)+ / 8], m![$($inner)+ % 8]>()
                .commit_trim::<m![$($inner)+ % 8]>()
                .commit()
        }
    };
    (
        $(#[$meta:meta])*
        $name:ident($cl:ident, $sl:ident, [$($outer:tt)+], [$($inner:tt)+])
    ) => {
        def_round_f32! {
            $(#[$meta])*
            $name($cl, $sl, [$($outer)+, $($inner)+], [$($outer)+], [$($inner)+])
        }
    };
}

def_round_f32!(
    round_projected(Cl, Sl, [Query / 1], [Dim])
);
def_round_f32!(
    round_key_projected(Cl, KSl, [Key / 1], [Dim])
);
def_round_f32!(
    round_scores(Cl, Sl, [Query / 1], [Key])
);
def_round_f32!(
    round_output(OutCl, OutSl, [Query / 1], [Output % 32])
);
def_round_f32!(
    round_qbias(Cl, Sl, [Dim % 8], [1], [Dim % 8])
);

/// `bf16(W_q · bf16(x) + bf16(b_q))`: the bias joins the FP32 sums before the one rounding.
pub fn project_queries<Window: WindowPlacement>(
    device: &mut Device,
    input: &InputDm<Window>,
    weights: &Weights<'_>,
    qb: &QBias<'_>,
) -> ProjectedDm<Window> {
    let xh = round_queries_in::<Window>(device, input);
    let value: ProjectedDm<Window> =
        project_four_blocks!(Window, device, xh, weights, qb, 0, QWB, ce_q, join_q_8, join_q_16);
    round_projected::<Window>(device, &value)
}

pub fn project_keys<Window: WindowPlacement>(
    device: &mut Device,
    input: &KeyInputDm<Window>,
    weights: &Weights<'_>,
    qb: &QBias<'_>,
) -> KeyProjectedDm<Window> {
    let sums = key_projection_sums::<Window>(device, input, weights, qb);
    round_key_projected::<Window>(device, &sums)
}

pub fn project_values<Window: WindowPlacement>(
    device: &mut Device,
    input: &KeyInputDm<Window>,
    weights: &Weights<'_>,
    qb: &QBias<'_>,
) -> KeyProjectedDm<Window> {
    let sums = value_projection_sums::<Window>(device, input, weights, qb);
    round_key_projected::<Window>(device, &sums)
}

pub fn project_gates<Window: WindowPlacement>(
    device: &mut Device,
    input: &InputDm<Window>,
    weights: &Weights<'_>,
    qb: &QBias<'_>,
) -> ProjectedDm<Window> {
    let sums = gate_projection_sums::<Window>(device, input, weights, qb);
    round_projected::<Window>(device, &sums)
}

pub fn scores<Window: WindowPlacement>(device: &mut Device, queries: &ProjectedDm<Window>, keys: &KvOperandDm<Window>) -> BiasDm<Window> {
    let sums = score_sums::<Window>(device, queries, keys);
    round_scores::<Window>(device, &sums)
}

fn mask_logits<Window: WindowPlacement>(device: &mut Device, mask: &MaskDm<Window>) -> VrfTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Key]> {
    device
        .sub
        .begin(mask.view())
        .fetch::<m![Key / 8], m![Key % 8]>()
        .collect::<m![Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, 1f32)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1e6f32)
        .vector_widen_concat::<m![Key / 8], m![Key % 8]>()
        .vector_final()
        .to_vrf()
}

fn scale_scores<Window: WindowPlacement>(device: &mut Device, score: &BiasDm<Window>) -> BiasDm<Window> {
    device
        .main
        .begin(score.view())
        .fetch::<m![Query / 1, Key / 8], m![Key % 8]>()
        .collect::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query / 1, Key / 4], m![Key % 4]>()
        .vector_fp_div(5.656_854_f32)
        .vector_widen_concat::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit()
}

fn softmax_of_scaled<Window: WindowPlacement>(
    device: &mut Device,
    scaled: &BiasDm<Window>,
    bias: &BiasDm<Window>,
    mask_terms: &VrfTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Key]>,
) -> BiasDm<Window> {
    let logits: BiasDm<Window> = device
        .main
        .begin_interleaved::<Residual2, _, _, _, _, _>(scaled.view(), bias.view())
        .fetch::<m![Query / 1, Key / 8, Residual2], m![Key % 8]>()
        .collect::<m![Query / 1, Key / 8, Residual2], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Residual2, m![Query / 1, Key / 8]>()
        .vector_narrow_split::<m![Query / 1, Key / 4], m![Key % 4]>()
        .vector_fp_zip(FpBinaryOp::AddF)
        .vector_widen_concat::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, mask_terms)
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let max: VrfTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Query/1,1 #8]> = device
        .main
        .begin(logits.view())
        .fetch::<m![Query / 1, Key / 8], m![Key % 8]>()
        .collect::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query / 1, Key / 4], m![Key % 4]>()
        .vector_intra_slice_reduce::<Key, m![Query / 1], m![1 #4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 #8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let exp: BiasDm<Window> = device
        .main
        .begin(logits.view())
        .fetch::<m![Query / 1, Key / 8], m![Key % 8]>()
        .collect::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query / 1, Key / 4], m![Key % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &max)
        .vector_fp_unary(FpUnaryOp::Exp)
        .vector_widen_concat::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    let sum: VrfTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Query/1,1 #8]> = device
        .main
        .begin(exp.view())
        .fetch::<m![Query / 1, Key / 8], m![Key % 8]>()
        .collect::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query / 1, Key / 4], m![Key % 4]>()
        .vector_intra_slice_reduce::<Key, m![Query / 1], m![1 #4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 #8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let prob: BiasDm<Window> = device
        .main
        .begin(exp.view())
        .fetch::<m![Query / 1, Key / 8], m![Key % 8]>()
        .collect::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query / 1, Key / 4], m![Key % 4]>()
        .vector_fp_div(&sum)
        .vector_widen_concat::<m![Query / 1, Key / 8], m![Key % 8]>()
        .vector_final()
        .commit_trim::<m![Key % 8]>()
        .commit();
    prob
}

pub fn softmax<Window: WindowPlacement>(device: &mut Device, score: &BiasDm<Window>, bias: &BiasDm<Window>, mask: &MaskDm<Window>) -> BiasDm<Window> {
    let mask_terms = mask_logits::<Window>(device, mask);
    let scaled = scale_scores::<Window>(device, score);
    let scaled = round_scores::<Window>(device, &scaled);
    softmax_of_scaled::<Window>(device, &scaled, bias, &mask_terms)
}

pub fn context<Window: WindowPlacement>(device: &mut Device, probs: &BiasDm<Window>, values: &KvOperandDm<Window>) -> ProjectedDm<Window> {
    let sums = context_sums::<Window>(device, probs, values);
    round_projected::<Window>(device, &sums)
}

fn sigmoid_rows<Window: WindowPlacement>(device: &mut Device, logit: &ProjectedDm<Window>) -> ProjectedDm<Window> {
    device
        .main
        .begin(logit.view())
        .fetch::<m![Query / 1, Dim / 8], m![Dim % 8]>()
        .collect::<m![Query / 1, Dim / 8], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Query / 1, Dim / 4], m![Dim % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![Query / 1, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit()
}

fn product_rows<Window: WindowPlacement>(device: &mut Device, context: &ProjectedDm<Window>, gate: &ProjectedDm<Window>) -> ProjectedDm<Window> {
    device
        .main
        .begin_interleaved::<Residual2, _, _, _, _, _>(context.view(), gate.view())
        .fetch::<m![Query / 1, Dim / 8, Residual2], m![Dim % 8]>()
        .collect::<m![Query / 1, Dim / 8, Residual2], m![Dim % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Residual2, m![Query / 1, Dim / 8]>()
        .vector_narrow_split::<m![Query / 1, Dim / 4], m![Dim % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_widen_concat::<m![Query / 1, Dim / 8], m![Dim % 8]>()
        .vector_final()
        .commit_trim::<m![Dim % 8]>()
        .commit()
}

pub fn gate<Window: WindowPlacement>(device: &mut Device, context: &ProjectedDm<Window>, logit: &ProjectedDm<Window>) -> ProjectedDm<Window> {
    let gate = sigmoid_rows::<Window>(device, logit);
    let gate = round_projected::<Window>(device, &gate);
    let product = product_rows::<Window>(device, context, &gate);
    round_projected::<Window>(device, &product)
}

pub fn output_projection<Window: WindowPlacement>(device: &mut Device, gated: &ProjectedDm<Window>, weights: OutWeights<'_>) -> OutputDm<Window> {
    let sums = output_projection_sums::<Window>(device, gated, weights);
    round_output::<Window>(device, &sums)
}

macro_rules! def_halves {
    (
        $(#[$meta:meta])*
        $name:ident($cl:ident, $sl:ident, [$($outer:tt)+], $inner:ident)
    ) => {
        $(#[$meta])*
        fn $name<Window: WindowPlacement>(
            device: &mut Device,
            rows: &DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]>,
        ) -> (
            DmTensor<bf16, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]>,
            DmTensor<bf16, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]>,
        ) {
            let high: DmTensor<bf16, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]> =
                ve_cast_bf16!(device.main, rows.view(), [$($outer)+], $inner);
            let wide: DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $inner]> =
                ve_widen_f32!(device.sub, high.view(), [$($outer)+], [$inner], $inner);
            let low = ve_zip_to_bf16!(
                device.main, rows.view(), wide.view(), FpBinaryOp::SubF, Residual2, [$($outer)+], [$inner], $inner
            );
            (high, low)
        }
    };
}

def_halves!(
    query_halves(Cl, Sl, [Query / 1], Dim)
);
def_halves!(
    key_halves(Cl, KSl, [Key / 1], Dim)
);
def_halves!(
    probability_halves(Cl, Sl, [Query / 1], Key)
);
def_halves!(
    context_halves(OutCl, OutSl, [Head, Query / 1], Dim)
);

macro_rules! def_add {
    (
        $(#[$meta:meta])*
        $name:ident($cl:ident, $sl:ident, [$($outer:tt)+], [$($inner:tt)+], $lane:ident)
    ) => {
        $(#[$meta])*
        fn $name<Window: WindowPlacement>(
            device: &mut Device,
            lhs: &DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $($inner)+]>,
            rhs: &DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $($inner)+]>,
        ) -> DmTensor<f32, Chip, $cl<Window>, $sl<Window>, m![$($outer)+, $($inner)+]> {
            zip_rows::<
                $cl<Window>,
                $sl<Window>,
                m![$($outer)+, $($inner)+],
                m![$($outer)+, $($inner)+ / 8],
                m![$($outer)+, $($inner)+ / 4],
                $lane,
            >(device, lhs, rhs, FpBinaryOp::AddF)
        }
    };
}

def_add!(
    add_projected(Cl, Sl, [Query / 1], [Dim], Dim)
);
def_add!(
    add_key_projected(Cl, KSl, [Key / 1], [Dim], Dim)
);
def_add!(
    add_scores(Cl, Sl, [Query / 1], [Key], Key)
);
def_add!(
    add_output(OutCl, OutSl, [Query / 1], [Output % 32], Output)
);

macro_rules! faithful_four_blocks {
    (
        $window:ty, $device:expr, $input:expr, $weights:expr, $sect:literal,
        $weight_block:ident, $contract:ident, $join8:ident, $join16:ident, $add:ident
    ) => {{
        halves_product(
            $device,
            $input,
            $weights,
            |device, rows, weights| {
                project_four_blocks!($window, device, *rows, weights, $sect, $weight_block, $contract, $join8, $join16)
            },
            |device, lhs, rhs| $add::<$window>(device, lhs, rhs),
        )
    }};
}

/// `W_q x + b_q` in FP32 from the halves of `x` and `W`, the bias FP32 as upstream's FP32 Linear adds it.
pub fn faithful_project_queries<Window: WindowPlacement>(
    device: &mut Device,
    input: (&InputHalfDm<Window>, &InputHalfDm<Window>),
    weights: (&Weights<'_>, &Weights<'_>),
    query_bias: QBias<'_>,
) -> ProjectedDm<Window> {
    let sums: ProjectedDm<Window> =
        faithful_four_blocks!(Window, device, input, weights, 0, QWB, ce_q, join_q_8, join_q_16, add_projected);
    let bias: DmTensor<f32, Chip, Cl<Window>, Sl<Window>, m![Dim]> = query_bias.to_dm(&mut device.tdma);
    add_query_bias::<Window, m![Query / 1, Dim], m![Dim], m![Query / 1, Dim / 8], m![Dim / 8]>(device, &sums, &bias)
}

pub fn faithful_project_gates<Window: WindowPlacement>(
    device: &mut Device,
    input: (&InputHalfDm<Window>, &InputHalfDm<Window>),
    weights: (&Weights<'_>, &Weights<'_>),
) -> ProjectedDm<Window> {
    faithful_four_blocks!(Window, device, input, weights, 3, QWB, ce_q, join_q_8, join_q_16, add_projected)
}

pub fn faithful_project_keys<Window: WindowPlacement>(
    device: &mut Device,
    input: (&KeyInputHalfDm<Window>, &KeyInputHalfDm<Window>),
    weights: (&Weights<'_>, &Weights<'_>),
) -> KeyProjectedDm<Window> {
    faithful_four_blocks!(Window, device, input, weights, 1, KWB, ce_k, join_k_8, join_k_16, add_key_projected)
}

pub fn faithful_project_values<Window: WindowPlacement>(
    device: &mut Device,
    input: (&KeyInputHalfDm<Window>, &KeyInputHalfDm<Window>),
    weights: (&Weights<'_>, &Weights<'_>),
) -> KeyProjectedDm<Window> {
    faithful_four_blocks!(Window, device, input, weights, 2, KWB, ce_k, join_k_8, join_k_16, add_key_projected)
}

pub fn faithful_key_operands<Window: WindowPlacement>(
    device: &mut Device,
    projected: &KeyProjectedDm<Window>,
) -> (KvOperandDm<Window>, KvOperandDm<Window>) {
    let (high, low) = key_halves::<Window>(device, projected);
    (high.to_dm(&mut device.tdma), low.to_dm(&mut device.tdma))
}

pub fn faithful_scores<Window: WindowPlacement>(
    device: &mut Device,
    queries: &ProjectedDm<Window>,
    keys: &(KvOperandDm<Window>, KvOperandDm<Window>),
) -> BiasDm<Window> {
    let (high, low) = query_halves::<Window>(device, queries);
    halves_product(
        device,
        (&high, &low),
        (&keys.0, &keys.1),
        |device, queries, keys| ce_qk::<Window>(device, queries, keys),
        |device, lhs, rhs| add_scores::<Window>(device, lhs, rhs),
    )
}

pub fn faithful_softmax<Window: WindowPlacement>(
    device: &mut Device,
    score: &BiasDm<Window>,
    bias: &BiasDm<Window>,
    mask: &MaskDm<Window>,
) -> BiasDm<Window> {
    let mask_terms = mask_logits::<Window>(device, mask);
    let scaled = scale_scores::<Window>(device, score);
    softmax_of_scaled::<Window>(device, &scaled, bias, &mask_terms)
}

pub fn faithful_context<Window: WindowPlacement>(
    device: &mut Device,
    probabilities: &BiasDm<Window>,
    values: &(KvOperandDm<Window>, KvOperandDm<Window>),
) -> ProjectedDm<Window> {
    let (high, low) = probability_halves::<Window>(device, probabilities);
    halves_product(
        device,
        (&high, &low),
        (&values.0, &values.1),
        |device, probabilities, values| ce_av::<Window>(device, probabilities, values),
        |device, lhs, rhs| add_projected::<Window>(device, lhs, rhs),
    )
}

pub fn faithful_gate<Window: WindowPlacement>(device: &mut Device, context: &ProjectedDm<Window>, logit: &ProjectedDm<Window>) -> ProjectedDm<Window> {
    let gate = sigmoid_rows::<Window>(device, logit);
    product_rows::<Window>(device, context, &gate)
}

pub fn faithful_output_projection<Window: WindowPlacement>(
    device: &mut Device,
    gated: &ProjectedDm<Window>,
    (weights, low_weights): (&OutWeights<'_>, &OutWeights<'_>),
) -> OutputDm<Window> {
    let input: OX<Window> = gated.to_dm(&mut device.tdma);
    let (high, low) = context_halves::<Window>(device, &input);
    let weight: OWB<Window> = weights
        .tile::<m![Output % 32 / 32], 1, m![Output/32,1 #1,Output%32,Head,Dim]>(0)
        .to_dm(&mut device.tdma);
    let low_weight: OWB<Window> = low_weights
        .tile::<m![Output % 32 / 32], 1, m![Output/32,1 #1,Output%32,Head,Dim]>(0)
        .to_dm(&mut device.tdma);
    halves_product(
        device,
        (&high, &low),
        (&weight, &low_weight),
        |device, rows, weights| ce_out::<Window>(device, rows, weights),
        |device, lhs, rhs| add_output::<Window>(device, lhs, rhs),
    )
}

pub fn faithful_forward_dm<Window: WindowPlacement>(
    device: &mut Device,
    input: (&InputHalfDm<Window>, &InputHalfDm<Window>),
    key_input: (&KeyInputHalfDm<Window>, &KeyInputHalfDm<Window>),
    bias: &BiasDm<Window>,
    mask: &MaskDm<Window>,
    weights: (&Weights<'_>, &Weights<'_>),
    query_bias: QBias<'_>,
    output_weights: (&OutWeights<'_>, &OutWeights<'_>),
) -> OutputDm<Window> {
    let queries = faithful_project_queries::<Window>(device, input, weights, query_bias);
    let keys = faithful_project_keys::<Window>(device, key_input, weights);
    let keys = faithful_key_operands::<Window>(device, &keys);
    let values = faithful_project_values::<Window>(device, key_input, weights);
    let values = faithful_key_operands::<Window>(device, &values);
    let gates = faithful_project_gates::<Window>(device, input, weights);
    let scores = faithful_scores::<Window>(device, &queries, &keys);
    let probabilities = faithful_softmax::<Window>(device, &scores, bias, mask);
    let context = faithful_context::<Window>(device, &probabilities, &values);
    let gated = faithful_gate::<Window>(device, &context, &gates);
    faithful_output_projection::<Window>(device, &gated, output_weights)
}

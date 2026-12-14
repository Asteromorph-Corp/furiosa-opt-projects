//! Boltz-2's `ConditionedTransitionBlock` in the token transformer, on the layer's precomputed `s`-only terms:
//! `bf16(gate ⊙ W_ba · bf16(bf16(bf16(silu(g)) ⊙ x) ⊙ W_ab · a1))`, `[x, g] = W_sw · a1`, `a1 = bf16(AdaLN(a, s))`,
//! every projection and product rounded to BF16 as CPU autocast does. [`Replicated`] (128 tokens) holds every hidden
//! unit of a slice's rows in the tensor registers; [`Bucketed`] (256 and 512 tokens) runs the down projection one group
//! of eight rows at a time so a group's 1536 hidden units fit.
use super::faithful::{self, FaithfulLayer};
use super::projection::{self, Outputs, RingCluster, RingRows, RingSlice, RowElement, Up};
use super::{Hidden, Lanes, OneSample, Rows, Shard, Stored, Streamed, TokenBucket, TokenPrecision, TransitionWeights};
use crate::kernel::ops_diffusion_step::{W768, adaln_apply, widen};
use crate::kernel::ops_diffusion_step_layout::{Ch, Chip, Grp, Hid, HidRep, TokRep, TokShard};
use core::marker::PhantomData;
use fb_prim::nn::Module;
use fb_prim::nn::ops::Multiply;
use fb_prim::nn::ops::gate::{Block, Interleaved};
use fb_prim::nn::precision::Fast;
use furiosa_opt_std::prelude::*;

pub type UpShape = m![Grp, Up % 2, Ch / 96, Ch / 16 % 2, Up / 2, Ch / 32 % 3, Ch % 16];
pub type DownShape = m![Grp, Hid / 96, Hid / 16 % 2, Outputs, Hid / 32 % 3, Hid % 16];

pub type DownWeight = DmTensor<bf16, Chip, RingCluster, m![Grp % 8, Hid / 96, Hid / 16 % 2], m![Outputs, Hid / 32 % 3, Hid % 16]>;

pub fn pack_up<T: Clone>(values: &[T]) -> eyre::Result<Vec<T>> {
    eyre::ensure!(values.len() == 1536 * 768, "expected a 1536 × 768 weight");
    let mut packed = Vec::with_capacity(values.len());
    for group in 0..16 {
        for output_parity in 0..2 {
            for input_block in 0..8 {
                for input_half in 0..2 {
                    for output_pair in 0..48 {
                        for input_third in 0..3 {
                            for input in 0..16 {
                                let output = group * 96 + output_pair * 2 + output_parity;
                                let column = input_block * 96 + input_third * 32 + input_half * 16 + input;
                                packed.push(values[output * 768 + column].clone());
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(packed)
}

pub fn pack_down<T: Clone>(values: &[T]) -> eyre::Result<Vec<T>> {
    eyre::ensure!(values.len() == 768 * 1536, "expected a 768 × 1536 weight");
    let mut packed = Vec::with_capacity(values.len());
    for group in 0..16 {
        for input_block in 0..16 {
            for input_half in 0..2 {
                for output in 0..48 {
                    for input_third in 0..3 {
                        for input in 0..16 {
                            let column = input_block * 96 + input_third * 32 + input_half * 16 + input;
                            packed.push(values[(group * 48 + output) * 1536 + column].clone());
                        }
                    }
                }
            }
        }
    }
    Ok(packed)
}

pub trait TransitionPlan {
    type Weight;

    fn faithful_update<Tok: TokenBucket>(device: &mut Device, a1: &TokShard<Tok, f32>, weights: &FaithfulLayer) -> TokShard<Tok, f32>;

    fn update<Tok: TokenBucket>(
        device: &mut Device,
        rows: &TokRep<Tok, f32>,
        a: &TokShard<Tok, f32>,
        scale: &TokShard<Tok, f32>,
        shift: &TokShard<Tok, f32>,
        gate: &TokShard<Tok, bf16>,
        weights: &TransitionWeights<Self::Weight>,
    ) -> TokShard<Tok, f32>;
}

pub struct Replicated;

pub struct Bucketed<Groups>(PhantomData<Groups>);

/// The row groups of the bucketed down projection: one call per group with a literal index, since a loop would make
/// the kernel a different program.
pub trait RowGroups {
    fn down<P: TokenPrecision, Tok: TokenBucket>(
        device: &mut Device,
        hidden: P::HiddenRows<'_, Tok>,
        weight: P::DownWeight<'_>,
        update: &mut DmTensor<P::Stored, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
    );
}

pub struct OneGroup;

pub struct TwoGroups;

impl RowGroups for OneGroup {
    fn down<P: TokenPrecision, Tok: TokenBucket>(
        device: &mut Device,
        hidden: P::HiddenRows<'_, Tok>,
        weight: P::DownWeight<'_>,
        update: &mut DmTensor<P::Stored, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
    ) {
        P::down_group::<Tok>(device, hidden, weight, update, 0);
    }
}

impl RowGroups for TwoGroups {
    fn down<P: TokenPrecision, Tok: TokenBucket>(
        device: &mut Device,
        hidden: P::HiddenRows<'_, Tok>,
        weight: P::DownWeight<'_>,
        update: &mut DmTensor<P::Stored, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
    ) {
        P::down_group::<Tok>(device, hidden, weight, update, 0);
        P::down_group::<Tok>(device, hidden, weight, update, 1);
    }
}

impl TransitionPlan for Replicated {
    type Weight = W768;

    fn faithful_update<Tok: TokenBucket>(device: &mut Device, a1: &TokShard<Tok, f32>, weights: &FaithfulLayer) -> TokShard<Tok, f32> {
        faithful::replicated_transition(device, a1, weights)
    }

    fn update<Tok: TokenBucket>(
        device: &mut Device,
        rows: &TokRep<Tok, f32>,
        a: &TokShard<Tok, f32>,
        scale: &TokShard<Tok, f32>,
        shift: &TokShard<Tok, f32>,
        gate: &TokShard<Tok, bf16>,
        weights: &TransitionWeights<W768>,
    ) -> TokShard<Tok, f32> {
        let values = weights.swish_gate_values.view();
        let gates = weights.swish_gate_gates.view();
        let a_to_b = weights.a_to_b.view();
        let b_to_a = weights.b_to_a.view();
        let normalized = adaln_apply(device, rows, a, scale, shift);
        let normalized = round::<OneSample<Tok>>(device, &normalized);
        let normalized: TokRep<Tok, bf16> = normalized.to_dm(&mut device.tdma);
        let cache = projection::cache_rows::<OneSample<Tok>, _>(device, normalized);
        let hidden = swish_gate::<OneSample<Tok>>(device, &cache, values, gates, a_to_b);
        let hidden: HidRep<Tok, bf16> = hidden.to_dm(&mut device.tdma);
        let hidden: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Hid]> = unsafe { hidden.reshape() };
        let cache = cache_hidden::<OneSample<Tok>, _>(device, &hidden);
        let update = down::<OneSample<Tok>>(device, &cache, b_to_a);
        let update = projection::to_shard::<OneSample<Tok>>(device, &update);
        apply_gate(device, &update, gate)
    }
}

impl<Groups: RowGroups> TransitionPlan for Bucketed<Groups> {
    type Weight = projection::Weight;

    fn faithful_update<Tok: TokenBucket>(device: &mut Device, a1: &TokShard<Tok, f32>, weights: &FaithfulLayer) -> TokShard<Tok, f32> {
        faithful::bucketed_transition::<Tok, Groups>(device, a1, weights)
    }

    fn update<Tok: TokenBucket>(
        device: &mut Device,
        rows: &TokRep<Tok, f32>,
        a: &TokShard<Tok, f32>,
        scale: &TokShard<Tok, f32>,
        shift: &TokShard<Tok, f32>,
        gate: &TokShard<Tok, bf16>,
        weights: &TransitionWeights<projection::Weight>,
    ) -> TokShard<Tok, f32> {
        let values = weights.swish_gate_values.view();
        let gates = weights.swish_gate_gates.view();
        let a_to_b = weights.a_to_b.view();
        let b_to_a = weights.b_to_a.view();
        let normalized = adaln_apply(device, rows, a, scale, shift);
        let normalized = round::<OneSample<Tok>>(device, &normalized);
        let update = transition_bucketed::<Tok, Groups>(device, &normalized, values, gates, a_to_b, b_to_a);
        apply_gate(device, &update, gate)
    }
}

pub fn round<R: Rows>(device: &mut Device, x: &Shard<R, f32>) -> Shard<R, bf16> {
    device
        .main
        .begin(x.view())
        .fetch::<m![{ Stored<R> }, Ch % 48 / 8], m![Ch % 8]>()
        .collect::<m![{ Stored<R> }, Ch % 48 / 8], m![Ch % 8]>()
        .cast::<bf16, m![Ch % 8 # 16]>()
        .commit_trim::<m![Ch % 8]>()
        .commit()
}

pub fn swish_gate<R: Rows>(
    device: &mut Device,
    cache: &projection::RowCache<R, Ch>,
    values: HbmTensorView<'_, bf16, Chip, UpShape>,
    gates: HbmTensorView<'_, bf16, Chip, UpShape>,
    a_to_b: HbmTensorView<'_, bf16, Chip, UpShape>,
) -> Hidden<R, bf16> {
    let values = up::<R>(device, cache, values);
    let gates = up::<R>(device, cache, gates);
    let a_to_b = up::<R>(device, cache, a_to_b);
    hidden_product::<R>(device, &values, &gates, &a_to_b)
}

fn up<R: Rows>(
    device: &mut Device,
    cache: &projection::RowCache<R, Ch>,
    weight: HbmTensorView<'_, bf16, Chip, UpShape>,
) -> Hidden<R, bf16> {
    let rows = projection::contract_rounded::<R, Up, Ch>(device, cache, weight);
    projection::to_hidden::<R>(device, &rows)
}

/// `silu(g) = g · sigmoid(g)` in FP32 and rounded, then the two BF16 products, each in FP32 and rounded once.
pub fn hidden_product<R: Rows>(
    device: &mut Device,
    x: &Hidden<R, bf16>,
    g: &Hidden<R, bf16>,
    ab: &Hidden<R, bf16>,
) -> Hidden<R, bf16> {
    let sigmoid: Hidden<R, f32> = device
        .main
        .begin(g.view())
        .fetch::<m![{ Stored<R> }, Hid % 96 / 16], m![Hid % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Stored<R> }, Hid % 96 / 8], m![Hid % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Stored<R> }, Hid % 96 / 4], m![Hid % 4]>()
        .vector_fp_unary(FpUnaryOp::Sigmoid)
        .vector_widen_concat::<m![{ Stored<R> }, Hid % 96 / 8], m![Hid % 8]>()
        .vector_final()
        .commit_trim::<m![Hid % 8]>()
        .commit();
    let g: Hidden<R, f32> = device
        .sub
        .begin(g.view())
        .fetch::<m![{ Stored<R> }, Hid % 96 / 16], m![Hid % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Stored<R> }, Hid % 96 / 8], m![Hid % 8]>()
        .commit_trim::<m![Hid % 8]>()
        .commit();
    let silu = Multiply::<Stored<R>, Block<m![Hid % 96], Interleaved>>::new().forward(device, (&g, &sigmoid));
    let product = multiply_hidden::<R>(device, &silu, x);
    multiply_hidden::<R>(device, &product, ab)
}

fn multiply_hidden<R: Rows>(device: &mut Device, x: &Hidden<R, bf16>, y: &Hidden<R, bf16>) -> Hidden<R, bf16> {
    Multiply::<Stored<R>, Block<m![Hid % 96], Interleaved>>::new().forward(device, (x, y))
}

pub fn apply_gate<Tok: TokenBucket>(device: &mut Device, y: &TokShard<Tok, bf16>, gate: &TokShard<Tok, bf16>) -> TokShard<Tok, f32> {
    let product = Multiply::<m![Tok / 32], Block<m![Ch % 48], Interleaved>>::new().forward(device, (gate, y));
    widen(device, &product)
}

pub fn cache_hidden<R: Rows, Element: M>(
    device: &mut Device,
    rows: &DmTensor<bf16, Chip, RingCluster, RingSlice, Element>,
) -> projection::RowCache<R, Hid> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![{ Lanes<R> } # 8, { Streamed<R> }, Hid / 16], m![Hid % 16]>()
        .collect::<m![{ Lanes<R> } # 8, { Streamed<R> }, Hid / 16], m![Hid % 16]>()
        .to_trf()
}

pub fn down<R: Rows>(
    device: &mut Device,
    cache: &projection::RowCache<R, Hid>,
    weight: HbmTensorView<'_, bf16, Chip, DownShape>,
) -> RingRows<R, Outputs, bf16> {
    let weight: DownWeight = weight.to_dm(&mut device.tdma);
    contract_down::<R>(device, cache, &weight)
}

macro_rules! down_sums {
    ($device:expr, $cache:expr, $weight:expr, $rows:ty) => {
        $device
            .main
            .begin($weight.view())
            .fetch::<m![Outputs, Hid / 32 % 3], m![Hid % 16]>()
            .switch::<RingSlice, m![Outputs, Hid / 96, Hid / 32 % 3, Hid / 16 % 2]>(SwitchConfig::Broadcast01 {
                slice1: 16,
                slice0: 2,
                time0: 3,
            })
            .collect::<m![Outputs, Hid / 16], m![Hid % 16]>()
            .contract_outer::<m![Outputs, Hid / 32, { Streamed<$rows> }], m![Hid % 32], _, _, _>($cache)
            .contract_packet::<m![1]>()
            .contract_time::<m![Outputs, { Streamed<$rows> }]>()
            .contract_lane::<m![Outputs, { Streamed<$rows> }], m![{ Lanes<$rows> } # 8]>(LaneMode::Interleaved)
    };
}

pub fn contract_down<R: Rows>(
    device: &mut Device,
    cache: &projection::RowCache<R, Hid>,
    weight: &DownWeight,
) -> RingRows<R, Outputs, bf16> {
    down_sums!(device, cache, weight, R)
        .cast::<bf16, m![{ Lanes<R> } # 16]>()
        .commit_trim::<m![{ Lanes<R> }]>()
        .commit()
}

pub fn contract_down_sums<R: Rows>(
    device: &mut Device,
    cache: &projection::RowCache<R, Hid>,
    weight: &DownWeight,
) -> RingRows<R, Outputs, f32> {
    down_sums!(device, cache, weight, R).commit_trim::<m![{ Lanes<R> }]>().commit()
}

pub type GatheredHidden<Tok> =
    DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16]>;

fn transition_bucketed<Tok: TokenBucket, Groups: RowGroups>(
    device: &mut Device,
    a1: &TokShard<Tok, bf16>,
    values: HbmTensorView<'_, bf16, Chip, UpShape>,
    gates: HbmTensorView<'_, bf16, Chip, UpShape>,
    a_to_b: HbmTensorView<'_, bf16, Chip, UpShape>,
    b_to_a: HbmTensorView<'_, bf16, Chip, DownShape>,
) -> TokShard<Tok, bf16> {
    let rows = projection::gather::<OneSample<Tok>>(device, a1);
    let cache = projection::cache_rows::<OneSample<Tok>, _>(device, rows);
    let hidden = swish_gate::<OneSample<Tok>>(device, &cache, values, gates, a_to_b);
    let hidden: GatheredHidden<Tok> = projection::gather_hidden::<OneSample<Tok>>(device, &hidden);
    let weight: DownWeight = b_to_a.to_dm(&mut device.tdma);
    let mut update: DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]> = DmTensor::new();
    Groups::down::<Fast, Tok>(device, &hidden, &weight, &mut update);
    unsafe { update.reshape() }
}

pub struct GroupRows<Tok>(PhantomData<Tok>);

impl<Tok: TokenBucket> Rows for GroupRows<Tok> {
    type Tokens = Tok;
    type Stored = Tok::Lanes;
    type Streamed = m![1];
    type Ring = m![Tok % 32];
}

pub(super) fn group_rows<Tok: TokenBucket>(
    device: &mut Device,
    hidden: &GatheredHidden<Tok>,
    group: usize,
) -> DmTensor<bf16, Chip, RingCluster, RingSlice, m![{ Tok::Lanes }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16]> {
    device
        .main
        .begin(hidden.view().tile::<Tok::Groups, 1, m![1 # ({ Tok::Groups }), { Tok::Lanes }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8, Hid % 16]>(group))
        .fetch::<m![{ Tok::Lanes }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8], m![Hid % 16]>()
        .collect::<m![{ Tok::Lanes }, Hid / 768, Hid % 96 / 16, Hid / 96 % 8], m![Hid % 16]>()
        .commit_trim::<m![Hid % 16]>()
        .commit()
}

pub(super) fn store_group<Tok: TokenBucket, Element: RowElement>(
    device: &mut Device,
    rows: &DmTensor<Element, Chip, RingCluster, RingSlice, m![{ Tok::Lanes }, Outputs]>,
    update: &mut DmTensor<Element, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
    group: usize,
) {
    device
        .main
        .begin(rows.view())
        .fetch::<m![{ Tok::Lanes }, { <Element as RowElement>::Packets }], <Element as RowElement>::Packet>()
        .collect::<m![{ Tok::Lanes }, { <Element as RowElement>::Packets }], <Element as RowElement>::Packet>()
        .commit_trim::<<Element as RowElement>::Packet>()
        .commit_view(update.view_mut().tile::<Tok::Groups, 1, m![1 #{!} ({ Tok::Groups }), { Tok::Lanes }, Outputs]>(group));
}

pub(super) fn down_group<Tok: TokenBucket>(
    device: &mut Device,
    hidden: &GatheredHidden<Tok>,
    weight: &DownWeight,
    update: &mut DmTensor<bf16, Chip, RingCluster, RingSlice, m![Tok / 32, Outputs]>,
    group: usize,
) {
    let rows = group_rows::<Tok>(device, hidden, group);
    let cache = cache_hidden::<GroupRows<Tok>, _>(device, &rows);
    let sums = contract_down::<GroupRows<Tok>>(device, &cache, weight);
    let rows = projection::transpose::<GroupRows<Tok>, Outputs>(device, &sums);
    store_group::<Tok, bf16>(device, &rows, update, group);
}

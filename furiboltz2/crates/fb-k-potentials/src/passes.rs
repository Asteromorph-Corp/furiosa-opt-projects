//! The shapes the potentials compute on, as [`Flits`] tables for `fb_prim`'s one-pass FP32 operations.
use super::{Cluster, Endpoints, Groups, Lanes, Moving};
use core::marker::PhantomData;
use fb_k_atom::rigid_align::AlignPlacement;
pub(super) use fb_prim::nn::ops::pointwise::fp32::{
    Flits as Shape, Interleaved, Registers, Values, affine, binary, clamped, clipped, divided, fused_multiply_add, horner,
    positive, registers, root, root_plus, scaled, sign, with, zip,
};
use furiosa_opt_std::prelude::*;

pub(super) struct Plane<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> Shape for Plane<Slots> {
    type Cluster = Cluster;
    type Slice = m![Groups];
    type Element = m![Slots / 8, Slots % 8];
    type Time = m![Slots / 8];
    type Packet = m![Slots % 8];
    type Narrow = m![Slots / 8, Slots % 8 / 4];
    type Half = m![Slots % 4];
}

/// The x, y and z blocks of eight slots each: component `k` of slot `s` at `[s / 8, k, s % 8]`.
pub(super) struct Components<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> Shape for Components<Slots> {
    type Cluster = Cluster;
    type Slice = m![Groups];
    type Element = m![Slots / 8, Lanes, Slots % 8];
    type Time = m![Slots / 8, Lanes];
    type Packet = m![Slots % 8];
    type Narrow = m![Slots / 8, Lanes, Slots % 8 / 4];
    type Half = m![Slots % 4];
}

pub(super) struct MovingRow;

impl Shape for MovingRow {
    type Cluster = Cluster;
    type Slice = m![Moving];
    type Element = m![Lanes];
    type Time = m![1];
    type Packet = m![Lanes];
    type Narrow = m![Lanes / 4];
    type Half = m![Lanes % 4];
}

pub(super) struct AtomRows<A>(PhantomData<A>);

impl<A: AlignPlacement> Shape for AtomRows<A> {
    type Cluster = Cluster;
    type Slice = A::Slice;
    type Element = m![{ A::Rows }, Lanes];
    type Time = A::Rows;
    type Packet = m![Lanes];
    type Narrow = m![{ A::Rows }, Lanes / 4];
    type Half = m![Lanes % 4];
}

pub(super) struct AtomColumns<A>(PhantomData<A>);

impl<A: AlignPlacement> Shape for AtomColumns<A> {
    type Cluster = Cluster;
    type Slice = A::Slice;
    type Element = m![{ A::Rows }, 1 # 8];
    type Time = A::Rows;
    type Packet = m![1 # 8];
    type Narrow = A::Rows;
    type Half = m![1 # 4];
}

pub(super) struct AtomLanes<A>(PhantomData<A>);

impl<A: AlignPlacement> Shape for AtomLanes<A> {
    type Cluster = Cluster;
    type Slice = A::Slice;
    type Element = m![Lanes];
    type Time = m![1];
    type Packet = m![Lanes];
    type Narrow = m![Lanes / 4];
    type Half = m![Lanes % 4];
}

impl<Slots: AxisName> Interleaved for Components<Slots> {
    type Operands = Endpoints;
    type Pairs = m![Slots / 8, Lanes, Endpoints];
}

impl<A: AlignPlacement> Interleaved for AtomRows<A> {
    type Operands = Endpoints;
    type Pairs = m![{ A::Rows }, Endpoints];
}


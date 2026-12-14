//! The trunk kernels shared across the 128-, 256- and 512-token buckets, as the `#[device]` function items each
//! bucket's `Kernels` implements [`TrunkKernels`] with.
use super::ops_trunk::{
    self as trunk, PairChannels, Projected, SingleChannels, contact, distogram, n128, n256, n512,
    recycle_z, relative,
};
use fb_prim::nn::Chip;
use furiosa_opt_std::prelude::*;

pub type Rows<R, C, D = f32> = HbmTensor<D, Chip, m![R, C]>;

pub type Grid<T, P, D = f32> = HbmTensor<D, Chip, m![T, P, PairChannels]>;

pub type Weight<Outputs, Inputs> = HbmTensor<bf16, Chip, m![Outputs, Inputs]>;

pub type Vector<Features> = HbmTensor<f32, Chip, m![Features]>;

pub type Indices<R> = HbmTensor<i32, Chip, m![R]>;

pub type ProjectionArgs<'a, R, Inputs, Outputs> = (
    &'a mut Device,
    &'a Rows<R, Inputs>,
    &'a Weight<Outputs, Inputs>,
);

pub type BiasedProjectionArgs<'a, R, Inputs, Outputs> = (
    &'a mut Device,
    &'a Rows<R, Inputs>,
    &'a Weight<Outputs, Inputs>,
    &'a Vector<Outputs>,
);

pub type NormArgs<'a, R, C> = (&'a mut Device, &'a Rows<R, C>, &'a Vector<C>, &'a Vector<C>);

pub trait TrunkKernels {
    type Tokens: AxisName;
    type Partners: AxisName;
    type Pairs: AxisName;

    fn single_projection() -> impl for<'a> DeviceFn<
        ProjectionArgs<'a, Self::Tokens, SingleChannels, Projected>,
        Output = Rows<Self::Tokens, Projected, bf16>,
    >;

    fn pair_projection() -> impl for<'a> DeviceFn<
        ProjectionArgs<'a, Self::Tokens, SingleChannels, PairChannels>,
        Output = Rows<Self::Tokens, PairChannels, bf16>,
    >;

    fn relative() -> impl for<'a> DeviceFn<
        ProjectionArgs<'a, Self::Pairs, relative::Inputs, PairChannels>,
        Output = Rows<Self::Pairs, PairChannels, bf16>,
    >;

    fn gather_contacts() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a contact::table::Table, &'a Indices<Self::Pairs>),
        Output = Rows<Self::Pairs, PairChannels>,
    >;

    fn add_pairs() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a Grid<Self::Tokens, Self::Partners>,
            &'a Grid<Self::Tokens, Self::Partners>,
        ),
        Output = Grid<Self::Tokens, Self::Partners>,
    >;

    fn norm_single() -> impl for<'a> DeviceFn<
        NormArgs<'a, Self::Tokens, SingleChannels>,
        Output = Rows<Self::Tokens, SingleChannels>,
    >;

    fn norm_pair() -> impl for<'a> DeviceFn<
        NormArgs<'a, Self::Pairs, PairChannels>,
        Output = Rows<Self::Pairs, PairChannels>,
    >;

    fn pair_recycling() -> impl for<'a> DeviceFn<
        ProjectionArgs<'a, Self::Pairs, PairChannels, recycle_z::Outputs>,
        Output = Rows<Self::Pairs, recycle_z::Outputs, bf16>,
    >;

    fn add_single() -> impl for<'a> DeviceFn<
        (
            &'a mut Device,
            &'a Rows<Self::Tokens, Projected, bf16>,
            &'a Rows<Self::Tokens, Projected, bf16>,
        ),
        Output = Rows<Self::Tokens, Projected>,
    >;

    fn symmetrize() -> impl for<'a> DeviceFn<
        (&'a mut Device, &'a Grid<Self::Tokens, Self::Partners>),
        Output = Grid<Self::Tokens, Self::Partners>,
    >;

    fn distogram() -> impl for<'a> DeviceFn<
        BiasedProjectionArgs<'a, Self::Pairs, PairChannels, distogram::Outputs>,
        Output = Rows<Self::Pairs, distogram::Outputs, bf16>,
    >;
}

macro_rules! impl_trunk_kernels {
    ($kernels:ty, $mod:ident, $gather:ident) => {
        impl TrunkKernels for $kernels {
            type Tokens = $mod::Tokens;
            type Partners = $mod::Partners;
            type Pairs = $mod::Pairs;

            fn single_projection() -> impl for<'a> DeviceFn<
                ProjectionArgs<'a, Self::Tokens, SingleChannels, Projected>,
                Output = Rows<Self::Tokens, Projected, bf16>,
            > {
                $mod::init_s::forward
            }

            fn pair_projection() -> impl for<'a> DeviceFn<
                ProjectionArgs<'a, Self::Tokens, SingleChannels, PairChannels>,
                Output = Rows<Self::Tokens, PairChannels, bf16>,
            > {
                $mod::init_z::forward
            }

            fn relative() -> impl for<'a> DeviceFn<
                ProjectionArgs<'a, Self::Pairs, relative::Inputs, PairChannels>,
                Output = Rows<Self::Pairs, PairChannels, bf16>,
            > {
                $mod::relative::forward
            }

            fn gather_contacts() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a contact::table::Table, &'a Indices<Self::Pairs>),
                Output = Rows<Self::Pairs, PairChannels>,
            > {
                contact::$gather::forward
            }

            fn add_pairs() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a Grid<Self::Tokens, Self::Partners>,
                    &'a Grid<Self::Tokens, Self::Partners>,
                ),
                Output = Grid<Self::Tokens, Self::Partners>,
            > {
                $mod::pair_add::forward
            }

            fn norm_single() -> impl for<'a> DeviceFn<
                NormArgs<'a, Self::Tokens, SingleChannels>,
                Output = Rows<Self::Tokens, SingleChannels>,
            > {
                $mod::norm_s::norm_amp
            }

            fn norm_pair() -> impl for<'a> DeviceFn<
                NormArgs<'a, Self::Pairs, PairChannels>,
                Output = Rows<Self::Pairs, PairChannels>,
            > {
                $mod::norm_z::norm_amp
            }

            fn pair_recycling() -> impl for<'a> DeviceFn<
                ProjectionArgs<'a, Self::Pairs, PairChannels, recycle_z::Outputs>,
                Output = Rows<Self::Pairs, recycle_z::Outputs, bf16>,
            > {
                $mod::recycle_z::forward
            }

            fn add_single() -> impl for<'a> DeviceFn<
                (
                    &'a mut Device,
                    &'a Rows<Self::Tokens, Projected, bf16>,
                    &'a Rows<Self::Tokens, Projected, bf16>,
                ),
                Output = Rows<Self::Tokens, Projected>,
            > {
                $mod::single_recycle_add::forward
            }

            fn symmetrize() -> impl for<'a> DeviceFn<
                (&'a mut Device, &'a Grid<Self::Tokens, Self::Partners>),
                Output = Grid<Self::Tokens, Self::Partners>,
            > {
                $mod::symmetric_pair::forward
            }

            fn distogram() -> impl for<'a> DeviceFn<
                BiasedProjectionArgs<'a, Self::Pairs, PairChannels, distogram::Outputs>,
                Output = Rows<Self::Pairs, distogram::Outputs, bf16>,
            > {
                $mod::distogram::forward
            }
        }
    };
}

impl_trunk_kernels!(n128::Kernels, trunk, gather128);
impl_trunk_kernels!(n256::Kernels, n256, gather256);
impl_trunk_kernels!(n512::Kernels, n512, gather512);

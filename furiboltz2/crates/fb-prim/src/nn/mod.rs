//! Kernel code as a tree of modules, after furiosa-opt-models (`module.rs`, `ops/`, `modules/`), on furiosa-opt 0.10.0.
//!
//! Leaf ops ([`ops`]) issue the engine commands; compositions only move tensors between placements; an entry is a
//! `#[device]` function that fixes the sizes. The layout traits key by every axis of the shape.
//!
//! furiosa-opt 0.10.0 limits: an SDK stream (`TuTensor`, `VectorTensor`) cannot cross a function call; every type
//! parameter of a `#[device]` function must be an axis; `DmTensor::to_hbm` and `HbmTensor::new()` plus `to_hbm_view`
//! give different kernel images; a relabel and a DMA into the same placement are both ops of the image.
use furiosa_opt_std::prelude::*;

pub mod attention_pair_bias;
pub mod contact_conditioning;
pub mod layout;
pub mod ops;
pub mod pair_init;
pub mod precision;
pub mod residual_stream;
pub mod rows;
pub mod track_sum;
pub mod transition;
pub mod triangle_attention;
pub mod triangle_multiplication;
pub mod ve;

pub type Chip = m![1];

pub type AllClusters = m![2];

pub type AllSlices = m![256];

/// A computation on the device: weights in `self`, operands in `input`.
///
/// furiosa-opt-models' `Module<I, E, S>` also threads a call env and lent state such as KV caches. Boltz-2
/// kernels read neither, so a leaf op and a composition share this one trait; a leaf is an op by living in
/// [`ops`].
pub trait Module<I> {
    type Output;

    /// Computes the output of `input` on `device`.
    fn forward(&self, device: &mut Device, input: I) -> Self::Output;
}

/// `second(first(x))`.
pub struct Sequential<First, Second>(pub First, pub Second);

impl<X, First, Second> Module<X> for Sequential<First, Second>
where
    First: Module<X>,
    Second: Module<First::Output>,
{
    type Output = Second::Output;

    fn forward(&self, device: &mut Device, x: X) -> Self::Output {
        let y = self.0.forward(device, x);
        self.1.forward(device, y)
    }
}

/// `add(x, branch(x))`.
pub struct Residual<Branch, Add>(pub Branch, pub Add);

impl<'x, X, Branch, Add> Module<&'x X> for Residual<Branch, Add>
where
    Branch: Module<&'x X>,
    Add: Module<(&'x X, Branch::Output)>,
{
    type Output = Add::Output;

    fn forward(&self, device: &mut Device, x: &'x X) -> Self::Output {
        let y = self.0.forward(device, x);
        self.1.forward(device, (x, y))
    }
}

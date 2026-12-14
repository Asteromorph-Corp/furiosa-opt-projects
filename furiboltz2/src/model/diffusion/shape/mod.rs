//! What differs between the diffusion module's sizes: the kernels of a token bucket ([`TokenBucket`]), of a window
//! count ([`AtomWindows`]), between the two ([`WindowTokens`]) and of the sampler at an atom count ([`SamplerAtoms`]).
//! A method that takes a tensor by value and gives it back relabels it: kernels of two crates name the same bytes
//! with different axes.
#![allow(clippy::too_many_arguments)]

mod sampler;
mod tokens;
mod window_tokens;
mod windows;

pub use sampler::{AlignTables, SamplerAtoms, SamplerRows};
pub use tokens::{
    ConditionedPair, KeyMask, KeyMaskOf, LayerBias, PairBias, PairBiasOf, PairF32, PairInput, PairOf, PairViewOf,
    Single, SingleBase, TimeRows, TokenBucket, TokenKernels, Track, TransitionRows,
};
pub use window_tokens::{
    AtomInputs, AtomPair, AtomPairOf, AtomSingle, AtomTokens, SingleTable, SingleTableOf, TokenAtoms, TokenAtomsOf,
    TokenRows, TokenToAtomRows, WindowTokens,
};
pub use windows::{
    AtomFeatures, AtomLanes, AtomPairBias, AtomRows, AtomRowsBf16, AtomToTokenRows, AtomUpdate, AtomWindows,
    EncoderRows, KeyBlocks, KeyGeometry, KeyTable, LayerInputs, PairIndex, PairInputs, PairOutputs, PairTable,
    PairTableWritten, PairTermRows, PairTerms, PerAtom, TokenPairs, WindowIndex, Windows8, Windows128,
};

use eyre::Result;
use furiosa_opt_std::prelude::*;

pub use fb_prim::nn::Chip;

#[allow(async_fn_in_trait)]
pub trait Hbm: Sized {
    type Scalar;
    async fn zeros(device: &mut Device) -> Result<Self>;
    async fn upload(device: &mut Device, values: Vec<Self::Scalar>) -> Result<Self>;
    fn bytes() -> usize;
}

pub trait Element: MaterializableScalar + Clone {
    fn nothing() -> Self;
}

impl Element for f32 {
    fn nothing() -> Self {
        0.0
    }
}

impl Element for i32 {
    fn nothing() -> Self {
        0
    }
}

impl Element for bf16 {
    fn nothing() -> Self {
        bf16::from_f32(0.0)
    }
}

impl<D: Element, E: M> Hbm for HbmTensor<D, Chip, E> {
    type Scalar = D;
    async fn zeros(device: &mut Device) -> Result<Self> {
        <Self as Hbm>::upload(device, vec![D::nothing(); E::SIZE]).await
    }
    async fn upload(device: &mut Device, values: Vec<D>) -> Result<Self> {
        Ok(HostTensor::<D, E>::from_vec(values).to_hbm(&mut device.pdma).await?)
    }
    fn bytes() -> usize {
        Self::size()
    }
}

pub async fn zeros<T: Hbm>(device: &mut Device) -> Result<T> {
    T::zeros(device).await
}

pub async fn upload<T: Hbm>(device: &mut Device, values: Vec<T::Scalar>) -> Result<T> {
    T::upload(device, values).await
}

/// The same bytes under another mapping. The relabel moves no data.
///
/// # Safety
/// `E` and `E2` must lay the elements out in the same order.
pub(super) unsafe fn relabel<D: Scalar, E: M, E2: M>(tensor: HbmTensor<D, Chip, E>) -> HbmTensor<D, Chip, E2> {
    unsafe { tensor.reshape::<Chip, E2>() }
}

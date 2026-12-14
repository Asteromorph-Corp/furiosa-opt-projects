use super::{Chip, Element, SamplerAtoms, SamplerRows, relabel, zeros};
use crate::kernel::ops_atom::{
    AtomWindows as AtomPlacement, BridgeChannels, Features, Lanes, PairChannels, Position, Two, Update as UpdateLanes, w8,
    w128,
};
use crate::kernel::ops_atom::{DiffusionWindows, TermsAt};
use fb_k_atom::kernel::precision::AtomPrecision;
use eyre::Result;
use fb_k_diffusion::kernel::ops_diffusion_attention::window::{Channels, Head as AtomHead, Key, Query};
use fb_prim::nn::precision::{Faithful, Fast, Precision};
use fb_k_diffusion::sampler;
use furiosa_opt_std::prelude::*;

pub type AtomRows<W> = HbmTensor<f32, Chip, m![W, Query, Channels]>;
pub type AtomRowsBf16<W> = HbmTensor<bf16, Chip, m![W, Query, Channels]>;
/// The encoder's input `c_in · noisy`, `[Window, Query, 32]` (lanes past 3 zero).
pub type EncoderRows<W> = HbmTensor<f32, Chip, m![W, Query, Position]>;
pub type AtomUpdate<W, D> = HbmTensor<<D as Precision>::Stored, Chip, m![W, Query, UpdateLanes]>;
pub type AtomPairBias<W> = HbmTensor<f32, Chip, m![W, Query, PairChannels, Key]>;
/// `[2, Window, Key]`: a key in range, then the key's atom mask.
pub type KeyTable<W> = HbmTensor<f32, Chip, m![Two, W, Key]>;
pub type KeyBlocks<W> = HbmTensor<i32, Chip, m![W, AtomHead, Key / 16]>;
pub type PerAtom<D, W> = HbmTensor<D, Chip, m![W, Query]>;
/// The 388 atom features, padded to 416, BF16.
pub type AtomFeatures<W> = HbmTensor<bf16, Chip, m![W, Query, Features]>;
pub type AtomLanes<W, X> = HbmTensor<f32, Chip, m![W, Query, X]>;
/// The key atoms' geometry rows `[atoms + 1, 8]`, the last row for padding keys.
pub type KeyGeometry<W> = HbmTensor<f32, Chip, m![{ <W as AtomPlacement>::GeometryRows }, Lanes]>;
pub type WindowIndex<W> = HbmTensor<i32, Chip, m![W, Query / 8, Key]>;
pub type PairIndex<W> = HbmTensor<i32, Chip, m![W, Query, Key]>;
pub type TokenPairs<W> = HbmTensor<i32, Chip, m![W, Query, { <W as AtomPlacement>::PairChunks }]>;
/// One pair term of every atom `[Window, Query, 16]`: a key side the pair conditioning gathers, or a query side.
pub type PairTermRows<W, D> = HbmTensor<D, Chip, m![W, Query, PairChannels]>;

/// The atom pair terms of one window set at precision `D`, written by one launch for the pair conditioning to read.
pub struct PairTerms<W: AtomWindows, D: Precision> {
    pub key_conditioning: PairTermRows<W, D::Stored>,
    pub key_position: PairTermRows<W, f32>,
    pub query_conditioning: PairTermRows<W, D::Stored>,
    pub query_position: PairTermRows<W, f32>,
}

impl<W: AtomWindows, D: Precision<Stored: Element>> PairTerms<W, D> {
    pub async fn zeros(device: &mut Device) -> Result<Self> {
        Ok(Self {
            key_conditioning: zeros(device).await?,
            key_position: zeros(device).await?,
            query_conditioning: zeros(device).await?,
            query_position: zeros(device).await?,
        })
    }
}

pub type PairTable<W, D> =
    HbmTensor<<D as Precision>::Stored, Chip, m![{ <W as AtomPlacement>::PairRows }, PairChannels]>;
pub type PairTableWritten<W, D> =
    HbmTensor<<D as Precision>::Stored, Chip, m![W, Query, { <W as AtomPlacement>::PairChunks }, PairChannels]>;

/// What an atom transformer's layers read at precision `D` besides the rows.
pub struct LayerInputs<'a, W: AtomWindows, D: AtomPrecision> {
    pub terms: &'a TermsAt<W, D>,
    pub bias: &'a AtomPairBias<W>,
    pub keys: &'a KeyTable<W>,
    pub key_blocks: &'a KeyBlocks<W>,
}

pub struct PairInputs<'a, W: AtomWindows, D: Precision> {
    pub terms: &'a PairTerms<W, D>,
    pub query_geometry: &'a AtomLanes<W, Lanes>,
    pub key_geometry: &'a KeyGeometry<W>,
    pub keys: &'a KeyTable<W>,
    pub geometry_index: &'a WindowIndex<W>,
    pub c_index: &'a WindowIndex<W>,
    pub weight_index: &'a WindowIndex<W>,
    pub pair_table: &'a PairTable<W, D>,
    pub pair_index: &'a PairIndex<W>,
    pub atom_mask: &'a PerAtom<f32, W>,
}

pub struct PairOutputs<'a, W: AtomWindows> {
    pub p: &'a mut AtomPairBias<W>,
    pub encoder_bias: &'a mut AtomPairBias<W>,
    pub decoder_bias: &'a mut AtomPairBias<W>,
}

pub type AtomToTokenRows<W, D> = HbmTensor<<D as Precision>::Stored, Chip, m![W, Query, BridgeChannels]>;

/// A window count: the atom transformers', the atom conditioning's and the encoder's atom-side bridge kernels for
/// `Window` windows of 32 query atoms. Launches whose arithmetic the precision decides are each precision's.
#[allow(async_fn_in_trait)]
pub trait AtomWindows: AxisName + DiffusionWindows<Fast> + DiffusionWindows<Faithful> + Sized + 'static {
    type Atom: AxisName;
    type Atoms: SamplerAtoms;

    async fn widen(device: &mut Device, queries: AtomRowsBf16<Self>) -> Result<AtomRows<Self>>;
}

/// 8 windows: 256 atoms, one window and head per slice of cluster 0.
pub type Windows8 = w8::Window;

/// 128 windows: 4096 atoms, 64 windows on each cluster.
pub type Windows128 = w128::Window;

impl AtomWindows for Windows8 {
    type Atom = w8::Atom;
    type Atoms = sampler::atoms256::Atoms;

    async fn widen(device: &mut Device, queries: AtomRowsBf16<Self>) -> Result<AtomRows<Self>> {
        let queries: SamplerRows<bf16, sampler::atoms256::Atoms> = unsafe { relabel(queries) };
        Ok(unsafe { relabel(launch(sampler::atoms256::widen, (device, &queries)).await?) })
    }
}

impl AtomWindows for Windows128 {
    type Atom = w128::Atom;
    type Atoms = sampler::atoms4096::Atoms;

    async fn widen(device: &mut Device, queries: AtomRowsBf16<Self>) -> Result<AtomRows<Self>> {
        let queries: SamplerRows<bf16, sampler::atoms4096::Atoms> = unsafe { relabel(queries) };
        Ok(unsafe { relabel(launch(sampler::atoms4096::widen, (device, &queries)).await?) })
    }
}

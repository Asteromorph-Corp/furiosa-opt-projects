//! Moves between slices through the switch engine: a broadcast of a tensor to every slice of a ring, or a transpose
//! between slice and time. They move values and round nothing.
use crate::nn::Chip;
use furiosa_opt_std::prelude::*;

/// A switch route as a type, so a layout table can name it.
pub trait Route {
    fn config() -> SwitchConfig;
}

/// `SwitchConfig::Broadcast1`: each value to `SLICE1` slices of a ring, `SLICE0` apart.
pub struct Broadcast1<const SLICE1: usize, const SLICE0: usize>;

impl<const SLICE1: usize, const SLICE0: usize> Route for Broadcast1<SLICE1, SLICE0> {
    fn config() -> SwitchConfig {
        SwitchConfig::Broadcast1 {
            slice1: SLICE1,
            slice0: SLICE0,
        }
    }
}

/// `SwitchConfig::CustomBroadcast`: the compiler's own routing within rings of `RING` slices.
pub struct CustomBroadcast<const RING: usize>;

impl<const RING: usize> Route for CustomBroadcast<RING> {
    fn config() -> SwitchConfig {
        SwitchConfig::CustomBroadcast { ring_size: RING }
    }
}

/// `SwitchConfig::InterTranspose`: slice and time factors exchanged.
pub struct InterTranspose<const SLICE1: usize, const SLICE0: usize, const TIME0: usize>;

impl<const SLICE1: usize, const SLICE0: usize, const TIME0: usize> Route
    for InterTranspose<SLICE1, SLICE0, TIME0>
{
    fn config() -> SwitchConfig {
        SwitchConfig::InterTranspose {
            slice1: SLICE1,
            slice0: SLICE0,
            time0: TIME0,
        }
    }
}

/// The tensor unit context a move streams through: the main context, or the sub context that runs beside it.
pub trait Context {
    #[allow(clippy::too_many_arguments)]
    fn switch<
        Way,
        FetchTime,
        FetchPacket,
        Slices,
        SwitchTime,
        CollectTime,
        CollectPacket,
        Trimmed,
        Output,
        D,
        Cluster,
        Source,
        Element,
    >(
        device: &mut Device,
        source: DmTensorView<'_, D, Chip, Cluster, Source, Element>,
    ) -> DmTensor<D, Chip, Cluster, Slices, Output>
    where
        Way: Route,
        FetchTime: M,
        FetchPacket: M,
        Slices: M,
        SwitchTime: M,
        CollectTime: M,
        CollectPacket: M,
        Trimmed: M,
        Output: M,
        D: MaterializableScalar,
        Cluster: M,
        Source: M,
        Element: M;
}

pub struct Main;

pub struct Sub;

macro_rules! impl_context {
    ($ty:ident, $field:ident) => {
        impl Context for $ty {
            fn switch<
                Way,
                FetchTime,
                FetchPacket,
                Slices,
                SwitchTime,
                CollectTime,
                CollectPacket,
                Trimmed,
                Output,
                D,
                Cluster,
                Source,
                Element,
            >(
                device: &mut Device,
                source: DmTensorView<'_, D, Chip, Cluster, Source, Element>,
            ) -> DmTensor<D, Chip, Cluster, Slices, Output>
            where
                Way: Route,
                FetchTime: M,
                FetchPacket: M,
                Slices: M,
                SwitchTime: M,
                CollectTime: M,
                CollectPacket: M,
                Trimmed: M,
                Output: M,
                D: MaterializableScalar,
                Cluster: M,
                Source: M,
                Element: M,
            {
                device
                    .$field
                    .begin(source)
                    .fetch::<FetchTime, FetchPacket>()
                    .switch::<Slices, SwitchTime>(Way::config())
                    .collect::<CollectTime, CollectPacket>()
                    .commit_trim::<Trimmed>()
                    .commit()
            }
        }
    };
}

impl_context!(Main, main);
impl_context!(Sub, sub);

/// A BF16 tensor routed through the sub context straight into the tensor registers of the slices `Slices`: the
/// stationary operand of a contraction that no slice holds whole.
#[allow(clippy::too_many_arguments)]
pub fn switch_registers<
    Way,
    FetchTime,
    FetchPacket,
    Slices,
    SwitchTime,
    CollectTime,
    CollectPacket,
    Lanes,
    Rest,
    Cluster,
    Source,
    Element,
>(
    device: &mut Device,
    source: DmTensorView<'_, bf16, Chip, Cluster, Source, Element>,
) -> TrfTensor<bf16, Chip, Cluster, Slices, Lanes, Rest>
where
    Way: Route,
    FetchTime: M,
    FetchPacket: M,
    Slices: M,
    SwitchTime: M,
    CollectTime: M,
    CollectPacket: M,
    Lanes: M,
    Rest: M,
    Cluster: M,
    Source: M,
    Element: M,
{
    device
        .sub
        .begin(source)
        .fetch::<FetchTime, FetchPacket>()
        .switch::<Slices, SwitchTime>(Way::config())
        .collect::<CollectTime, CollectPacket>()
        .to_trf()
}

/// An FP32 vector `[Features]` from HBM in every slice of the rings `Groups × Lanes`: the slices `Shards` each load one
/// `Piece`, and the switch along `Way` gathers the pieces into every slice.
pub fn replicate<Way, Groups, Lanes, Shards, Piece, Pieces, Features, Cluster, Slice>(
    device: &mut Device,
    vector: &HbmTensor<f32, Chip, m![Features]>,
) -> DmTensor<f32, Chip, Cluster, Slice, m![Features]>
where
    Way: Route,
    Groups: M,
    Lanes: M,
    Shards: M,
    Piece: M,
    Pieces: M,
    Features: AxisName,
    Cluster: M,
    Slice: M,
{
    let shards: DmTensor<f32, Chip, Cluster, Shards, Piece> = vector.to_dm(&mut device.tdma);
    let full: DmTensor<f32, Chip, Cluster, m![{ Groups }, { Lanes }], m![Features]> = device
        .sub
        .begin(shards.view())
        .fetch::<m![1], Piece>()
        .switch::<m![{ Groups }, { Lanes }], Pieces>(Way::config())
        .collect::<m![Features / 8], m![Features % 8]>()
        .commit_trim::<m![Features % 8]>()
        .commit();
    // SAFETY: the caller names the same slices by `Slice`, each holding the whole vector.
    unsafe { full.reshape() }
}

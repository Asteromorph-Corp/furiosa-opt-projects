//! Pairformer pair-track transitions (`transition_z`) at the production token buckets: Boltz-2's `Transition`
//! ([`fb_prim::nn::transition`]) over the token pairs of a bucket, 128 channels and 512 hidden units, in tiles of 8192
//! pairs. `R`, `C`, `H` and `P` are the names the host imports.
use fb_prim::nn::layout::{Place, Relabel, Stay, Transfer};
use fb_prim::nn::ops::{AcrossSlices, ScaledFirst};
use fb_prim::nn::transition::{Layout, TiledResidual, Tiles, Transition};
use fb_prim::nn::{Chip, Module};
use furiosa_opt_std::prelude::*;

axes![Channels = 128, Hidden = 512, Pack = 2, SliceRows = 16];

#[derive(Debug, Clone)]
pub struct Pairs<const SIZE: usize>;

impl<const SIZE: usize> AxisName for Pairs<SIZE> {
    const NAME: Ident = Ident::new("Pairs");
    const SIZE: usize = SIZE;
}

impl<const SIZE: usize> Layout<Channels, Hidden> for Pairs<SIZE> {
    type Norm = Place<m![Self / 4096 % 2], m![Self / 16 % 256], m![SliceRows]>;
    type FeedForward = Place<m![Self / 4096 % 2], m![Self / 64 % 64, Hidden / 128], m![Self % 64]>;
    type HiddenBlock = m![Hidden % 128];
    type ToFeedForward = (
        Relabel<m![Self % 16]>,
        Transfer<Self::FeedForward, m![Channels]>,
    );
    type Down = Self::FeedForward;
    type DownInputs = m![Hidden % 128];
    type DownOutputs = m![Channels];
    type Projection = AcrossSlices<m![Self / 64 % 64, 1 # 4]>;
    type ToDown = Stay;
    type ToOutput = (
        Transfer<Place<m![Self / 4096 % 2], m![Self / 16 % 256], m![Self % 16]>, m![Channels]>,
        Relabel<m![SliceRows]>,
    );
    type Output = Self::Norm;
}

impl<const SIZE: usize> Tiles<Channels, Hidden> for Pairs<SIZE> {
    type Tile = m![8192];
    type Addressed = m![Self % 16];
    type AddChunk = m![8];
}

macro_rules! pair_transition_bucket {
    ($mod_name:ident, $tokens:tt, $pairs:tt) => {
        #[doc = concat!("The pairs of ", stringify!($tokens), " tokens.")]
        pub mod $mod_name {
            use super::*;
            #[doc = concat!(stringify!($tokens), "² token pairs.")]
            pub type Rows = Pairs<$pairs>;
            pub use self::Rows as R;
            pub use super::{Channels as C, Hidden as H, Pack as P};

            #[device(chip = 1)]
            pub fn forward_cached_amp(
                device: &mut Device,
                input: &HbmTensor<f32, Chip, m![Rows, Channels]>,
                norm: &HbmTensor<f32, Chip, m![Pack, Channels]>,
                gate_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
                up_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
                down_projection: &HbmTensor<bf16, Chip, m![Channels, Hidden]>,
            ) -> HbmTensor<f32, Chip, m![Rows, Channels]> {
                let transition = Transition::<Rows, _, _, _, ScaledFirst>::stage(
                    device,
                    norm,
                    gate_projection,
                    up_projection,
                    down_projection,
                );
                TiledResidual(transition).forward(device, input)
            }
        }
    };
}

pair_transition_bucket!(n128, 128, 16384);
pair_transition_bucket!(n256, 256, 65536);
pair_transition_bucket!(n512, 512, 262144);

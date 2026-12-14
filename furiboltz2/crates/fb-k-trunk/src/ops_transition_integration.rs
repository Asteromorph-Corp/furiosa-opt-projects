//! Pairformer single-track transitions (`transition_s`) at the production token counts: Boltz-2's `Transition`
//! ([`fb_prim::nn::transition`]) over 128, 256 or 512 tokens of 384 features. `R`, `C` and `H` are the names the host
//! imports.
use fb_prim::nn::layout::{Place, Stay, Transfer};
use fb_prim::nn::ops::{Add, Chunks, Divided, Store};
use fb_prim::nn::transition::{Layout, Transition};
use fb_prim::nn::{Chip, Module, Residual, Sequential};
use furiosa_opt_std::prelude::*;

axes![Channels = 384, Hidden = 1536];

pub mod single_shard128_f32 {
    use super::*;
    axes![Tokens = 128];
    pub use self::Tokens as R;
    pub use super::{Channels as C, Hidden as H};

    impl Layout<Channels, Hidden> for Tokens {
        type Norm =
            Place<m![Hidden / 768], m![Tokens / 32 % 4, Hidden / 48 % 16, 1 # 4], m![Tokens % 32]>;
        type FeedForward = Self::Norm;
        type HiddenBlock = m![Hidden % 48];
        type ToFeedForward = Stay;
        type Down = Place<
            m![Channels / 192],
            m![Tokens / 32 % 4, Channels / 24 % 8, 1 # 8],
            m![Tokens % 32],
        >;
        type DownInputs = m![Hidden];
        type DownOutputs = m![Channels % 24];
        type Projection = Chunks<m![768]>;
        type ToDown = Transfer<Self::Down, m![Hidden]>;
        type ToOutput = Transfer<Self::Output, m![Channels]>;
        type Output = Place<m![Tokens / 64 % 2], m![Tokens % 64, 1 # 4], m![Tokens / Tokens]>;
    }

    #[device(chip = 1)]
    pub fn forward_residual(
        device: &mut Device,
        input: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        gate_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
        up_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
        down_projection: &HbmTensor<bf16, Chip, m![Channels, Hidden]>,
    ) -> HbmTensor<f32, Chip, m![Tokens, Channels]> {
        let norm = (norm_weight, norm_bias);
        let transition = Transition::<Tokens, _, _, _, Divided>::stage(
            device,
            norm,
            gate_projection,
            up_projection,
            down_projection,
        );
        Sequential(Residual(transition, Add), Store).forward(device, input)
    }
}

pub mod single_shard256_f32 {
    use super::*;
    axes![Tokens = 256];
    pub use self::Tokens as R;
    pub use super::{Channels as C, Hidden as H};

    impl Layout<Channels, Hidden> for Tokens {
        type Norm =
            Place<m![Hidden / 768], m![Tokens / 32 % 8, Hidden / 48 % 16, 1 # 2], m![Tokens % 32]>;
        type FeedForward = Self::Norm;
        type HiddenBlock = m![Hidden % 48];
        type ToFeedForward = Stay;
        type Down = Place<
            m![Channels / 192],
            m![Tokens / 32 % 8, Channels / 24 % 8, 1 # 4],
            m![Tokens % 32],
        >;
        type DownInputs = m![Hidden];
        type DownOutputs = m![Channels % 24];
        type Projection = Chunks<m![768]>;
        type ToDown = Transfer<Self::Down, m![Hidden]>;
        type ToOutput = Transfer<Self::Output, m![Channels]>;
        type Output = Place<m![Tokens / 128 % 2], m![Tokens % 128, 1 # 2], m![Tokens / Tokens]>;
    }

    #[device(chip = 1)]
    pub fn forward_residual(
        device: &mut Device,
        input: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        gate_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
        up_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
        down_projection: &HbmTensor<bf16, Chip, m![Channels, Hidden]>,
    ) -> HbmTensor<f32, Chip, m![Tokens, Channels]> {
        let norm = (norm_weight, norm_bias);
        let transition = Transition::<Tokens, _, _, _, Divided>::stage(
            device,
            norm,
            gate_projection,
            up_projection,
            down_projection,
        );
        Sequential(Residual(transition, Add), Store).forward(device, input)
    }
}

pub mod single_shard512_f32 {
    use super::*;
    axes![Tokens = 512];
    pub use self::Tokens as R;
    pub use super::{Channels as C, Hidden as H};

    impl Layout<Channels, Hidden> for Tokens {
        type Norm =
            Place<m![Hidden / 768], m![Tokens / 32 % 16, Hidden / 48 % 16], m![Tokens % 32]>;
        type FeedForward = Self::Norm;
        type HiddenBlock = m![Hidden % 48];
        type ToFeedForward = Stay;
        type Down = Place<
            m![Channels / 192],
            m![Tokens / 32 % 16, Channels / 24 % 8, 1 # 2],
            m![Tokens % 32],
        >;
        type DownInputs = m![Hidden];
        type DownOutputs = m![Channels % 24];
        type Projection = Chunks<m![768]>;
        type ToDown = Transfer<Self::Down, m![Hidden]>;
        type ToOutput = Transfer<Self::Output, m![Channels]>;
        type Output = Place<m![Tokens / 256 % 2], m![Tokens % 256], m![Tokens / Tokens]>;
    }

    #[device(chip = 1)]
    pub fn forward(
        device: &mut Device,
        input: &HbmTensor<f32, Chip, m![Tokens, Channels]>,
        norm_weight: &HbmTensor<f32, Chip, m![Channels]>,
        norm_bias: &HbmTensor<f32, Chip, m![Channels]>,
        gate_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
        up_projection: &HbmTensor<bf16, Chip, m![Hidden, Channels]>,
        down_projection: &HbmTensor<bf16, Chip, m![Channels, Hidden]>,
    ) -> HbmTensor<bf16, Chip, m![Tokens, Channels]> {
        let norm = (norm_weight, norm_bias);
        let transition = Transition::<Tokens, _, _, _, Divided>::stage(
            device,
            norm,
            gate_projection,
            up_projection,
            down_projection,
        );
        Sequential(transition, Store).forward(device, input)
    }
}

//! Boltz-2's `AttentionPairBias`: the token transformer's passes ([`token`]) and the atom transformer's window
//! attention ([`window`]), each with one module per size that fixes the size's axes.
#[path = "ops_diffusion_attention_token.rs"]
pub mod token;

macro_rules! token_module {
    (
        $(#[$meta:meta])*
        $name:ident, $layout:ident
    ) => {
        $(#[$meta])*
        pub mod $name {
            pub use super::super::ops_diffusion_step_layout::$layout::{
                BiasTile, Ch as Channels, Ch as Output, Chip, Grp, Head, Key, KeyMask, Rg, Tok as Query, TokRep, TokShard,
            };
            pub use super::token::{Dim, Residual2, Sect};
            use furiosa_opt_std::prelude::*;
            axes![Window = 1];
            pub type Cl = super::token::Cl;
            pub type Sl = super::token::Sl<Query>;
            pub type KSl = super::token::KSl<Key>;
            pub type ProjectedDm = super::token::ProjectedDm<Query>;
            pub type KeyProjectedDm = super::token::KeyProjectedDm<Key>;
            pub type BiasDm = super::token::BiasDm<Query, Key>;
            pub type MaskDm = super::token::MaskDm<Query, Key>;
            pub type KvOperandDm = super::token::KvOperandDm<Query, Key>;

            pub mod vamp {
                pub use super::super::token::{context, gate, key_operand as prepare_k, key_operand as prepare_v, scores as score, softmax};
            }
        }
    };
}

token_module!(
    token128,
    n128
);
token_module!(
    token256,
    n256
);
token_module!(
    token512,
    n512
);

#[path = "ops_diffusion_attention_window.rs"]
pub mod window;

macro_rules! window_module {
    (
        $(#[$meta:meta])*
        $name:ident,
        windows = $windows:literal,
        cluster = [$($cluster:tt)+],
        slice = [$($slice:tt)+],
        output_slice = [$($output_slice:tt)+],
    ) => {
        $(#[$meta])*
        pub mod $name {
            pub use super::window::{Channels, Chip, Dim, Head, Key, OutWeights, Output, QBias, Query, Sect, WindowPlacement, Weights};
            use furiosa_opt_std::prelude::*;
            axes![Window = $windows];

            impl WindowPlacement for Window {
                type Cluster = m![$($cluster)+];
                type Slice = m![$($slice)+];
                type KeySlice = m![$($slice)+];
                type OutputCluster = m![$($cluster)+];
                type OutputSlice = m![$($output_slice)+];
            }

            pub type Cl = m![$($cluster)+];
            pub type Sl = m![$($slice)+];
            pub type KSl = m![$($slice)+];
            pub type InputDm = super::window::InputDm<Window>;
            pub type KeyInputDm = super::window::KeyInputDm<Window>;
            pub type BiasDm = super::window::BiasDm<Window>;
            pub type MaskDm = super::window::MaskDm<Window>;
            pub type OutputDm = super::window::OutputDm<Window>;

            pub fn forward_dm(
                device: &mut Device,
                s: &InputDm,
                kin: &KeyInputDm,
                bias: &BiasDm,
                mask: &MaskDm,
                w: Weights<'_>,
                qb: QBias<'_>,
                wo: OutWeights<'_>,
            ) -> OutputDm {
                super::window::forward_dm::<Window>(device, s, kin, bias, mask, w, qb, wo)
            }
        }
    };
}

window_module!(
    window8,
    windows = 8,
    cluster = [1 # 2],
    slice = [Window # 64, Head],
    output_slice = [Window # 64, Output / 32],
);

window_module!(
    window128,
    windows = 128,
    cluster = [Window / 64],
    slice = [Window % 64, Head],
    output_slice = [Window % 64, Output / 32],
);

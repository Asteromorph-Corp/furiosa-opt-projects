//! The token placements the diffusion transformer and the single conditioning compute in, shared by every token-side
//! kernel. A bucket holds `Tok` tokens, 768 channels `Ch`, 16 attention heads of 48 channels (`Ch / 48` is the head)
//! and 1536 transition hidden units `Hid`.
//! - The channel shard [`TokShard`] holds every element once; one head never crosses clusters.
//! - The row replica [`TokRep`] holds whole rows of 768 channels, one copy per channel group `Grp`.
use furiosa_opt_std::prelude::*;

pub use fb_prim::nn::Chip;
axes![Ach = 128, Ahid = 256, Ch = 768, Hid = 1536, Head = 16, Grp = 16, Rg = 32];

pub type TokShard<Tok, T> = DmTensor<T, Chip, m![Ch / 384], m![Ch / 48 % 8, Tok % 32], m![Tok / 32, Ch % 48]>;
pub type TokRep<Tok, T> = DmTensor<T, Chip, m![Grp / 8], m![Grp % 8, Tok % 32], m![Tok / 32, Ch]>;
pub type HidShard<Tok, T> = DmTensor<T, Chip, m![Hid / 768], m![Hid / 96 % 8, Tok % 32], m![Tok / 32, Hid % 96]>;
pub type HidRep<Tok, T> = DmTensor<T, Chip, m![Grp / 8], m![Grp % 8, Tok % 32], m![Tok / 32, Hid]>;
pub type BridgeShard<Tok, T> = DmTensor<T, Chip, m![Ach / 64], m![Ach / 8 % 8, Tok % 32], m![Tok / 32, Ach % 8]>;
pub type BiasTile<Tok, Key, T> = DmTensor<T, Chip, m![Head / 8], m![Head % 8, Tok % 32], m![Tok / 32, Key]>;
pub type KeyMask<Key> = DmTensor<f32, Chip, m![Grp / 8], m![Grp % 8, Rg], m![Key]>;

pub mod n128 {
    pub use super::{Ach, BiasTile, BridgeShard, Ch, Chip, Grp, Head, Hid, HidRep, HidShard, KeyMask, Rg, TokRep, TokShard};
    use furiosa_opt_std::prelude::*;
    axes![Tok = 128, Key = 128];
}

pub mod n256 {
    pub use super::{Ach, BiasTile, BridgeShard, Ch, Chip, Grp, Head, Hid, HidRep, HidShard, KeyMask, Rg, TokRep, TokShard};
    use furiosa_opt_std::prelude::*;
    axes![Tok = 256, Key = 256];
}

pub mod n512 {
    pub use super::{Ach, BiasTile, BridgeShard, Ch, Chip, Grp, Head, Hid, HidRep, HidShard, KeyMask, Rg, TokRep, TokShard};
    use furiosa_opt_std::prelude::*;
    axes![Tok = 512, Key = 512];
}

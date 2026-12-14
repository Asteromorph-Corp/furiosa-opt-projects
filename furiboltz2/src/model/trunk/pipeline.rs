//! The trunk's output in whichever token bucket ran, and the diffusion module's conditioning of its pair track.
use super::{TrunkBucket, TrunkState};
use crate::host::pairformer::{Tokens128, Tokens256, Tokens512};
use crate::model::{
    diffusion::{self, PairConditioned, TokenBucket, shape::ConditionedPair},
    runtime::ParameterCache,
};
use eyre::{Result, ensure};
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

pub enum TrunkStorage {
    N128(TrunkState<Tokens128>),
    N256(TrunkState<Tokens256>),
    N512(TrunkState<Tokens512>),
}

impl TrunkStorage {
    pub fn n(&self) -> usize {
        match self {
            Self::N128(x) => x.n,
            Self::N256(x) => x.n,
            Self::N512(x) => x.n,
        }
    }
}

pub enum PairPreparation {
    N128(PairConditioned<tokens128::Tokens>),
    N256(PairConditioned<tokens256::Tokens>),
    N512(PairConditioned<tokens512::Tokens>),
}

pub async fn condition_pair_on(
    d: &mut Device,
    cache: &ParameterCache,
    trunk: &TrunkStorage,
) -> Result<PairPreparation> {
    Ok(match trunk {
        TrunkStorage::N128(x) => PairPreparation::N128(condition::<Tokens128, tokens128::Tokens>(d, cache, x).await?),
        TrunkStorage::N256(x) => PairPreparation::N256(condition::<Tokens256, tokens256::Tokens>(d, cache, x).await?),
        TrunkStorage::N512(x) => PairPreparation::N512(condition::<Tokens512, tokens512::Tokens>(d, cache, x).await?),
    })
}

#[allow(clippy::await_holding_refcell_ref)]
async fn condition<Trunk, Diffusion>(
    device: &mut Device,
    cache: &ParameterCache,
    trunk: &TrunkState<Trunk>,
) -> Result<PairConditioned<Diffusion>>
where
    Trunk: TrunkBucket<Relative = ConditionedPair<Diffusion>>,
    Diffusion: TokenBucket,
{
    let (z, relative) = (trunk.z.borrow(), trunk.relative.borrow());
    ensure!(z.is_some() && relative.is_some(), "trunk pair/relative owner is already checked out");
    // SAFETY: the trunk's pair rows `[tokens², 128]` are the conditioning's `[Tok, Key, 128]` in the same order.
    let z = unsafe { z.as_ref().unwrap().view().reshape() };
    diffusion::condition_pair::<Diffusion>(device, cache, z, relative.as_ref().unwrap().view()).await
}

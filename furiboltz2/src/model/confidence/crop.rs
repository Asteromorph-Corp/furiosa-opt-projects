//! The 128-token module of an input whose trunk ran at 256 tokens: the trunk's states and the input embedding cropped
//! to their first 128 tokens, once per input.
use super::TrunkInputs;
use super::stage::{Distogram, Input};
use crate::host::pairformer::{Tokens128, Tokens256};
use crate::host::values::HbmValues;
use crate::model::input_embedding::EmbeddedState;
use crate::model::pipeline as p;
use crate::model::trunk::TrunkState;
use eyre::{Result, ensure, eyre};
use fb_k_confidence::crop;
use furiosa_opt_std::prelude::*;

#[allow(
    clippy::await_holding_refcell_ref,
    reason = "the crops read the borrowed states; no other stage runs until they return"
)]
pub async fn first_tokens(
    device: &mut Device,
    embedded: &EmbeddedState,
    trunk: &TrunkState<Tokens256>,
) -> Result<TrunkInputs<'static, Tokens128>> {
    ensure!(
        (1..=128).contains(&trunk.n),
        "N256-to-N128 confidence requires logical N<=128"
    );
    let EmbeddedState::N256(embedding) = embedded else {
        return Err(p::NotYetOnDevice::new(
            p::StageId::Confidence,
            "physical256 trunk requires matching physical256 embedding",
        )
        .into());
    };
    ensure!(
        embedding.n == trunk.n,
        "confidence embedding/trunk length mismatch"
    );
    let missing = || eyre!("confidence physical256 input owner missing/checked out");
    let s_inputs = embedding.s_inputs.try_borrow()?;
    let s = trunk.s.try_borrow()?;
    let z = trunk.z.try_borrow()?;
    let s_inputs = s_inputs.as_ref().ok_or_else(missing)?;
    let s_inputs = launch(crop::single, (&mut *device, s_inputs.view_as())).await?;
    let s = launch(crop::single, (&mut *device, s.as_ref().ok_or_else(missing)?.view_as())).await?;
    let z = launch(crop::pair, (&mut *device, z.as_ref().ok_or_else(missing)?.view_as())).await?;
    let distogram = launch(crop::distogram, (&mut *device, trunk.distogram.view_as())).await?;
    Ok(TrunkInputs {
        s_inputs: Input::Owned(s_inputs.relabel()),
        s: Input::Owned(s.relabel()),
        z: Input::Owned(z.relabel()),
        distogram: Distogram::Owned(distogram.relabel()),
    })
}

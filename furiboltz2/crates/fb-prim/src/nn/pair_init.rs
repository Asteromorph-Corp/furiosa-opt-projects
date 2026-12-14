//! Boltz-2's initial pair representation (`boltz/model/models/boltz2.py`, the trunk's `z_init`):
//! `z_ij = z_init_1(s)_i + z_init_2(s)_j + rel_pos_ij + token_bonds(bonds_ij) + token_bonds_type(types_ij) +
//! contact_ij`.
//!
//! The BF16 terms sum in BF16, one rounding each; the bond-type embedding and the contact conditioning are FP32, so the
//! last two adds promote the sum to FP32. Each token's pair row lies on one slice and is built `Chunk` partners at a
//! time.
use crate::nn::layout::{
    ChunkIndex, PairChunk, PairRow, ReadChunk, ReadPairs, TokenRow, TokenSlices, WriteChunk,
    WritePairs,
};
use crate::nn::ops::layer_norm::feature_registers;
use crate::nn::ops::pointwise::{widened_feature_registers, widened_registers};
use crate::nn::ops::{AddWidened, AddWidenedTwice, registers};
use crate::nn::ops::{Lanes, Time};
use crate::nn::layout::Part;
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// No pair is bonded: the bond term and the contact conditioning are one FP32 vector each; the pair rows stay in DM.
pub struct ConstantBonds;

/// The bond and bond-type rows of each pair gathered by the host's byte offsets; each chunk of pair rows stores as
/// built.
pub struct GatheredBonds;

/// `z_init` of the tokens `Tokens`, its bond terms as `Bonds` says.
pub struct PairInit<Tokens, Bonds>(PhantomData<(Tokens, Bonds)>);

impl<Tokens, Bonds> PairInit<Tokens, Bonds> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

pub type ConstantInput<'x, Tokens, Partners, Features> = (
    &'x HbmTensor<bf16, Chip, m![Tokens, Features]>,
    &'x HbmTensor<bf16, Chip, m![Partners, Features]>,
    &'x HbmTensor<bf16, Chip, m![Tokens, Partners, Features]>,
    &'x HbmTensor<f32, Chip, m![Features]>,
    &'x HbmTensor<f32, Chip, m![Features]>,
);

impl<'x, Tokens, Partners, Features> Module<ConstantInput<'x, Tokens, Partners, Features>>
    for PairInit<Tokens, ConstantBonds>
where
    Tokens: TokenSlices,
    Partners: AxisName,
    Features: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Partners, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (single, partners, relative, bond, contact): ConstantInput<'x, Tokens, Partners, Features>,
    ) -> Self::Output {
        let single: TokenRow<bf16, Tokens, Features> = single.to_dm(&mut device.tdma);
        let single = widened_feature_registers(device, &single);
        let mut output: PairRow<f32, Tokens, Partners, Features> = DmTensor::new();
        let relative: PairRow<bf16, Tokens, Partners, Features> = relative.to_dm(&mut device.tdma);
        let rounded = AddWidened::<bf16>::new();
        // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let promoted = AddWidenedTwice;
        for chunk in 0..Partners::SIZE / <Tokens::Chunk as M>::SIZE {
            let outer: PairChunk<bf16, Tokens, Partners, Features> = partners
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadChunk<Tokens, Partners, Features>>(
                    chunk,
                )
                .to_dm(&mut device.tdma);
            let outer = rounded.forward(device, (&outer, &single));
            let relative = widened_registers::<Part<Tokens, Partners>, Features, _, _, _>(
                device,
                relative
                    .view()
                    .tile::<ChunkIndex<Tokens, Partners>, 1, ReadChunk<Tokens, Partners, Features>>(
                        chunk,
                    ),
            );
            let positioned = rounded.forward(device, (&outer, &relative));
            let bond: TokenRow<f32, Tokens, Features> = bond.to_dm(&mut device.tdma);
            let contact: TokenRow<f32, Tokens, Features> = contact.to_dm(&mut device.tdma);
            let bond = feature_registers(device, &bond);
            let contact = feature_registers(device, &contact);
            let pairs = promoted.forward(device, (&positioned, &bond, &contact));
            pairs.view().to_dm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<ChunkIndex<Tokens, Partners>, 1, WriteChunk<Tokens, Partners, Features>>(chunk),
            );
        }
        output.to_hbm(&mut device.tdma)
    }
}

pub type GatheredInput<'x, Tokens, Partners, Features, Bonded, Types> = (
    &'x HbmTensor<bf16, Chip, m![Tokens, Features]>,
    &'x HbmTensor<bf16, Chip, m![Partners, Features]>,
    &'x HbmTensor<bf16, Chip, m![Tokens, Partners, Features]>,
    &'x HbmTensor<bf16, Chip, m![Bonded, Features]>,
    &'x HbmTensor<i32, Chip, m![Tokens, Partners]>,
    &'x HbmTensor<f32, Chip, m![Types, Features]>,
    &'x HbmTensor<i32, Chip, m![Tokens, Partners]>,
    &'x HbmTensor<f32, Chip, m![Features]>,
);

impl<'x, Tokens, Partners, Features, Bonded, Types>
    Module<GatheredInput<'x, Tokens, Partners, Features, Bonded, Types>>
    for PairInit<Tokens, GatheredBonds>
where
    Tokens: TokenSlices,
    Partners: AxisName,
    Features: AxisName,
    Bonded: AxisName,
    Types: AxisName,
{
    type Output = HbmTensor<f32, Chip, m![Tokens, Partners, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (single, partners, relative, bonds, bond_offsets, types, type_offsets, contact): GatheredInput<
            'x,
            Tokens,
            Partners,
            Features,
            Bonded,
            Types,
        >,
    ) -> Self::Output {
        let single: TokenRow<bf16, Tokens, Features> = single.to_dm(&mut device.tdma);
        let single = widened_feature_registers(device, &single);
        let mut output = HbmTensor::new();
        let bonds: PairRow<bf16, Tokens, Partners, Features> = bonds
            .gather::<m![Bonded], m![Features]>()
            .by_byte_offsets::<m![Tokens, Partners]>(bond_offsets)
            .to_dm(&mut device.tdma);
        let types: PairRow<f32, Tokens, Partners, Features> = types
            .gather::<m![Types], m![Features]>()
            .by_byte_offsets::<m![Tokens, Partners]>(type_offsets)
            .to_dm(&mut device.tdma);
        let rounded = AddWidened::<bf16>::new();
        // A local, not a temporary: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let promoted = AddWidenedTwice;
        for chunk in 0..Partners::SIZE / <Tokens::Chunk as M>::SIZE {
            let outer: PairChunk<bf16, Tokens, Partners, Features> = partners
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadChunk<Tokens, Partners, Features>>(
                    chunk,
                )
                .to_dm(&mut device.tdma);
            let outer = rounded.forward(device, (&outer, &single));
            let relative: PairChunk<bf16, Tokens, Partners, Features> = relative
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadPairs<Tokens, Partners, Features>>(
                    chunk,
                )
                .to_dm(&mut device.tdma);
            let relative = widened_registers::<Part<Tokens, Partners>, Features, _, _, _>(
                device,
                relative.view(),
            );
            let positioned = rounded.forward(device, (&outer, &relative));
            let bond = widened_registers::<Part<Tokens, Partners>, Features, _, _, _>(
                device,
                bonds
                    .view()
                    .tile::<ChunkIndex<Tokens, Partners>, 1, ReadChunk<Tokens, Partners, Features>>(
                        chunk,
                    ),
            );
            let bonded = rounded.forward(device, (&positioned, &bond));
            let bond_type = types
                .view()
                .tile::<ChunkIndex<Tokens, Partners>, 1, ReadChunk<Tokens, Partners, Features>>(
                    chunk,
                );
            let contact: TokenRow<f32, Tokens, Features> = contact.to_dm(&mut device.tdma);
            let bond_type: VrfTensor<
                f32,
                Chip,
                Tokens::Cluster,
                Tokens::Slice,
                m![{ Part<Tokens, Partners> }, Features],
            > = registers::<Time<Part<Tokens, Partners>, Features>, Lanes<Features>, _, _, _, _>(
                device, bond_type,
            );
            let contact = feature_registers(device, &contact);
            let pairs = promoted.forward(device, (&bonded, &bond_type, &contact));
            pairs.view().to_hbm_view(
                &mut device.tdma,
                output
                    .view_mut()
                    .tile::<ChunkIndex<Tokens, Partners>, 1, WritePairs<Tokens, Partners, Features>>(chunk),
            );
        }
        output
    }
}

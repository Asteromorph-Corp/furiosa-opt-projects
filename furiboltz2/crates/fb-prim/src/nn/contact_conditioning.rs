//! Boltz-2's contact conditioning (`boltz/model/modules/trunkv2.py`, `ContactConditioning`). The encoding of a pair
//! depends only on its contact type and threshold, so the trunk computes one table row per distinct (type, threshold)
//! ([`Features`], [`Table`]) and gathers a row for each pair ([`Gather`]).
use crate::nn::layout::{Phase, RowsIn};
use crate::nn::ops::{AddWidened, FourierCosine, MaskAndShift, registers};
use crate::nn::ops::{Lanes, Time};
use crate::nn::{Chip, Module};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// The encoder input rows: `bf16(cos(2π · r)) · mask + head`, `head` holding the one-hot type, the threshold and the
/// bias.
pub struct Features<Place>(PhantomData<Place>);

impl<Place> Features<Place> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Rows, Inputs, Place>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Rows, Inputs]>,
        &'x HbmTensor<f32, Chip, m![Rows, Inputs]>,
        &'x HbmTensor<f32, Chip, m![Rows, Inputs]>,
    )> for Features<Place>
where
    Rows: AxisName,
    Inputs: AxisName,
    Place: Phase,
{
    type Output = HbmTensor<f32, Chip, m![Rows, Inputs]>;

    fn forward(
        &self,
        device: &mut Device,
        (projected, mask, head): (
            &'x HbmTensor<bf16, Chip, m![Rows, Inputs]>,
            &'x HbmTensor<f32, Chip, m![Rows, Inputs]>,
            &'x HbmTensor<f32, Chip, m![Rows, Inputs]>,
        ),
    ) -> Self::Output {
        let projected: RowsIn<Place, bf16, m![Inputs]> = projected.to_dm(&mut device.tdma);
        // Locals, not temporaries: a borrowed constant temporary is promoted, and 0.10.0 has no MIR for it.
        let (cosine, shift) = (FourierCosine, MaskAndShift);
        let cosine = cosine.forward(device, &projected);
        let mask: RowsIn<Place, f32, m![Inputs]> = mask.to_dm(&mut device.tdma);
        let head: RowsIn<Place, f32, m![Inputs]> = head.to_dm(&mut device.tdma);
        shift
            .forward(device, (&cosine, &mask, &head))
            .to_hbm(&mut device.tdma)
    }
}

/// The table: `f32(encoded) + rows`, the BF16 encoder output plus the FP32 rows that need no learned term.
pub struct Table<Place>(PhantomData<Place>);

impl<Place> Table<Place> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Rows, Channels, Place>
    Module<(
        &'x HbmTensor<bf16, Chip, m![Rows, Channels]>,
        &'x HbmTensor<f32, Chip, m![Rows, Channels]>,
    )> for Table<Place>
where
    Rows: AxisName,
    Channels: AxisName,
    Place: Phase,
{
    type Output = HbmTensor<f32, Chip, m![Rows, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        (encoded, rows): (
            &'x HbmTensor<bf16, Chip, m![Rows, Channels]>,
            &'x HbmTensor<f32, Chip, m![Rows, Channels]>,
        ),
    ) -> Self::Output {
        let encoded: RowsIn<Place, bf16, m![Channels]> = encoded.to_dm(&mut device.tdma);
        let rows: RowsIn<Place, f32, m![Channels]> = rows.to_dm(&mut device.tdma);
        let rows: VrfTensor<
            f32,
            Chip,
            Place::Cluster,
            Place::Slice,
            m![{ Place::Rows }, Channels],
        > = registers::<Time<Place::Rows, Channels>, Lanes<Channels>, _, _, _, _>(
            device,
            rows.view(),
        );
        let add = AddWidened::<f32>::new();
        add.forward(device, (&encoded, &rows))
            .to_hbm(&mut device.tdma)
    }
}

/// `table[offset_p]` of each pair `p`: the row the host's byte offset names, stored as a fresh tensor.
pub struct Gather<Place>(PhantomData<Place>);

impl<Place> Gather<Place> {
    pub fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, Pairs, Entries, Channels, Place>
    Module<(
        &'x HbmTensor<f32, Chip, m![Entries, Channels]>,
        &'x HbmTensor<i32, Chip, m![Pairs]>,
    )> for Gather<Place>
where
    Pairs: AxisName,
    Entries: AxisName,
    Channels: AxisName,
    Place: Phase,
{
    type Output = HbmTensor<f32, Chip, m![Pairs, Channels]>;

    fn forward(
        &self,
        device: &mut Device,
        (table, offsets): (
            &'x HbmTensor<f32, Chip, m![Entries, Channels]>,
            &'x HbmTensor<i32, Chip, m![Pairs]>,
        ),
    ) -> Self::Output {
        let rows: RowsIn<Place, f32, m![Channels]> = table
            .gather::<m![Entries], m![Channels]>()
            .by_byte_offsets::<m![Pairs]>(offsets)
            .to_dm(&mut device.tdma);
        rows.to_hbm(&mut device.tdma)
    }
}

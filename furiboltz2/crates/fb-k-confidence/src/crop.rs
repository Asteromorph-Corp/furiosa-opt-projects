//! A physical-256 trunk's states cropped to the first 128 tokens, for a run of at most 128 tokens: each copy is a DMA
//! of the leading tile; the pair copies keep the source row stride.
use fb_prim::shape::tokens256;
use furiosa_opt_std::prelude::*;

axes![SingleChannels = 384, PairChannels = 128, Bins = 64];

use fb_prim::nn::Chip;

type Source = tokens256::Tokens;

type SourcePartners = tokens256::Partners;

pub type Single = HbmTensor<f32, Chip, m![Source = 128, SingleChannels]>;

pub type PairState = HbmTensor<f32, Chip, m![Source = 128, SourcePartners = 128, PairChannels]>;

pub type Distogram = HbmTensor<bf16, Chip, m![Source = 128, SourcePartners = 128, Bins]>;

#[device(chip = 1)]
pub fn single(device: &mut Device, x: HbmTensorView<'_, f32, Chip, m![Source, SingleChannels]>) -> Single {
    let first = x.tile::<m![Source], 128, m![Source = 128 # 256, SingleChannels]>(0);
    let rows: DmTensor<f32, Chip, m![Source = 128 / 64], m![Source = 128 % 64, 1 # 4], m![SingleChannels]> =
        first.to_dm(&mut device.tdma);
    rows.to_hbm(&mut device.tdma)
}

#[device(chip = 1)]
pub fn pair(device: &mut Device, x: HbmTensorView<'_, f32, Chip, m![Source, SourcePartners, PairChannels]>) -> PairState {
    let rows = x.tile::<m![Source], 128, m![Source = 128 # 256, SourcePartners, PairChannels]>(0);
    let pairs = rows.tile::<m![SourcePartners], 128, m![Source = 128 # 256, SourcePartners = 128 # 256, PairChannels]>(0);
    let pairs: DmTensor<
        f32,
        Chip,
        m![Source = 128 / 64],
        m![Source = 128 % 64, SourcePartners = 128 / 32],
        m![SourcePartners = 128 % 32, PairChannels],
    > = pairs.to_dm(&mut device.tdma);
    pairs.to_hbm(&mut device.tdma)
}

#[device(chip = 1)]
pub fn distogram(device: &mut Device, x: HbmTensorView<'_, bf16, Chip, m![Source, SourcePartners, Bins]>) -> Distogram {
    let rows = x.tile::<m![Source], 128, m![Source = 128 # 256, SourcePartners, Bins]>(0);
    let pairs = rows.tile::<m![SourcePartners], 128, m![Source = 128 # 256, SourcePartners = 128 # 256, Bins]>(0);
    let pairs: DmTensor<
        bf16,
        Chip,
        m![Source = 128 / 64],
        m![Source = 128 % 64, SourcePartners = 128 / 32],
        m![SourcePartners = 128 % 32, Bins],
    > = pairs.to_dm(&mut device.tdma);
    pairs.to_hbm(&mut device.tdma)
}

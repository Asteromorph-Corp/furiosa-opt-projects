//! The affinity module's preparation of its pair input at 256 tokens: the cross mask between receptor and ligand
//! tokens, the projection of the single input onto the pair, `z' = LN(z · m) · W + s₁[i] + s₂[j]`, and the
//! pairwise conditioner's addition.
use fb_k_diffusion::kernel::ops_diffusion_conditioning::n256 as conditioning;
use furiosa_opt_std::prelude::*;

pub use conditioning::{Ach as Channels, Key as Partners, P as Pack, Tok as Tokens};

axes![SingleChannels = 384, Outputs = 128, Operands = 2, Pairs = 65536];

type Chip = m![1];

pub type Single = HbmTensor<f32, Chip, m![Tokens, SingleChannels]>;

pub type SingleWeight = HbmTensor<bf16, Chip, m![Channels, SingleChannels]>;

pub type Projected = HbmTensor<f32, Chip, m![Tokens, Channels]>;

pub type PairState = conditioning::PairF32;

pub type PairMask = HbmTensor<f32, Chip, m![Tokens, Partners]>;

pub type Norm = HbmTensor<f32, Chip, m![Pack, Channels]>;

pub type Weight = HbmTensor<bf16, Chip, m![Outputs, Channels]>;

pub type PairRows = HbmTensor<f32, Chip, m![Pairs]>;

/// A selector over tokens: `1` for a receptor (or ligand) token.
pub type Selector = HbmTensor<f32, Chip, m![Tokens]>;

type RowCluster = m![Tokens / 128];

type RowSlice = m![Tokens / 2 % 64, 1 # 4];

/// `(lig_i · rec_j + rec_i · lig_j + lig_i · lig_j) · keep_ij`: the pairs between the ligand and the receptor and
/// within the ligand, `keep` excluding the diagonal for pooling or keeping it for the pair stack.
#[device(chip = 1)]
pub fn cross_pair_mask(device: &mut Device, receptor: &Selector, ligand: &Selector, keep: &PairMask) -> PairRows {
    type Rows = DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, Partners]>;
    type RowSelectors = VrfTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, 1 # 8]>;
    let receptor_rows: DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2]> = receptor.to_dm(&mut device.tdma);
    let ligand_rows: DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2]> = ligand.to_dm(&mut device.tdma);
    let receptor_rows: RowSelectors = device
        .sub
        .begin(receptor_rows.view())
        .fetch::<m![Tokens % 2], m![1 # 8]>()
        .collect::<m![Tokens % 2], m![1 # 8]>()
        .to_vrf();
    let ligand_rows: RowSelectors = device
        .sub
        .begin(ligand_rows.view())
        .fetch::<m![Tokens % 2], m![1 # 8]>()
        .collect::<m![Tokens % 2], m![1 # 8]>()
        .to_vrf();
    // SAFETY: the same selectors, indexed by the partner token.
    let receptor_columns: DmTensor<f32, Chip, RowCluster, RowSlice, m![Partners]> =
        unsafe { receptor.view().reshape::<Chip, m![Partners]>() }.to_dm(&mut device.tdma);
    // SAFETY: as above.
    let ligand_columns: DmTensor<f32, Chip, RowCluster, RowSlice, m![Partners]> =
        unsafe { ligand.view().reshape::<Chip, m![Partners]>() }.to_dm(&mut device.tdma);
    let ligand_receptor: Rows = scale_columns(device, &receptor_columns, &ligand_rows);
    let ligand_ligand: Rows = scale_columns(device, &ligand_columns, &ligand_rows);
    let receptor_ligand: Rows = scale_columns(device, &ligand_columns, &receptor_rows);
    let cross: Rows = add_zipped(device, &ligand_receptor, &receptor_ligand);
    let cross: Rows = add_zipped(device, &cross, &ligand_ligand);
    let keep: Rows = keep.to_dm(&mut device.tdma);
    let masked: Rows = device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(cross.view(), keep.view())
        .fetch::<m![Tokens % 2, Partners / 8, Operands], m![Partners % 8]>()
        .collect::<m![Tokens % 2, Partners / 8, Operands], m![Partners % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Tokens % 2, Partners / 8]>()
        .vector_narrow_split::<m![Tokens % 2, Partners / 4], m![Partners % 4]>()
        .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_widen_concat::<m![Tokens % 2, Partners / 8], m![Partners % 8]>()
        .vector_final()
        .commit_trim::<m![Partners % 8]>()
        .commit();
    // SAFETY: the row-major pair mask, one row per pair.
    unsafe { masked.to_hbm::<m![Tokens, Partners]>(&mut device.tdma).reshape() }
}

/// `column_j · row_i` of a slice's two rows, in FP32.
fn scale_columns(
    device: &mut Device,
    columns: &DmTensor<f32, Chip, RowCluster, RowSlice, m![Partners]>,
    rows: &VrfTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, 1 # 8]>,
) -> DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, Partners]> {
    device
        .main
        .begin(columns.view())
        .fetch::<m![Tokens % 2, Partners / 8], m![Partners % 8]>()
        .collect::<m![Tokens % 2, Partners / 8], m![Partners % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Tokens % 2, Partners / 4], m![Partners % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), rows)
        .vector_widen_concat::<m![Tokens % 2, Partners / 8], m![Partners % 8]>()
        .vector_final()
        .commit_trim::<m![Partners % 8]>()
        .commit()
}

/// `a + b` of a slice's two rows, both read as one interleaved stream and added by the clip ALU, in FP32.
fn add_zipped(
    device: &mut Device,
    a: &DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, Partners]>,
    b: &DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, Partners]>,
) -> DmTensor<f32, Chip, RowCluster, RowSlice, m![Tokens % 2, Partners]> {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(a.view(), b.view())
        .fetch::<m![Tokens % 2, Partners / 8, Operands], m![Partners % 8]>()
        .collect::<m![Tokens % 2, Partners / 8, Operands], m![Partners % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Tokens % 2, Partners / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .commit_trim::<m![Partners % 8]>()
        .commit()
}

/// A device copy of a pair mask, so the geometry keeps its own while the pair stack builds its masks from another.
#[device(chip = 1)]
pub fn copy_mask(device: &mut Device, mask: &PairMask) -> PairMask {
    let rows: DmTensor<f32, Chip, m![Tokens / 128], m![Tokens % 128, 1 # 2], m![Partners]> =
        mask.to_dm(&mut device.tdma);
    rows.to_hbm(&mut device.tdma)
}

/// `f32(bf16(bf16(s) · Wᵀ))` of each token, projected eight channels at a time.
#[device(chip = 1)]
pub fn project_single(device: &mut Device, single: &Single, weight: &SingleWeight) -> Projected {
    type Cluster = m![Tokens / 128];
    type Slice = m![Tokens % 128, 1 # 2];
    let single: DmTensor<f32, Chip, Cluster, Slice, m![SingleChannels]> = single.to_dm(&mut device.tdma);
    let single: DmTensor<bf16, Chip, Cluster, Slice, m![SingleChannels]> = device
        .main
        .begin(single.view())
        .fetch::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .collect::<m![SingleChannels / 8], m![SingleChannels % 8]>()
        .cast::<bf16, m![SingleChannels % 8 # 16]>()
        .commit_trim::<m![SingleChannels % 8]>()
        .commit();
    let weight: DmTensor<bf16, Chip, Cluster, Slice, m![Channels, SingleChannels]> = weight.to_dm(&mut device.tdma);
    let mut projected: DmTensor<bf16, Chip, Cluster, Slice, m![Channels]> = DmTensor::new();
    for block in 0..16 {
        let piece: TrfTensor<bf16, Chip, Cluster, Slice, m![Channels % 8], m![SingleChannels]> = device
            .sub
            .begin(weight.view().tile::<m![Channels / 8], 1, m![1 # 16, Channels % 8, SingleChannels]>(block))
            .fetch::<m![Channels % 8, SingleChannels / 16], m![SingleChannels % 16]>()
            .collect::<m![Channels % 8, SingleChannels / 16], m![SingleChannels % 16]>()
            .to_trf();
        device
            .main
            .begin(single.view())
            .fetch::<m![SingleChannels / 16], m![SingleChannels % 16]>()
            .collect::<m![SingleChannels / 16], m![SingleChannels % 16]>()
            .contract_outer::<m![SingleChannels / 32], m![SingleChannels % 32], _, _, _>(&piece)
            .contract_packet::<m![1]>()
            .contract_time::<m![1]>()
            .contract_lane::<m![1], m![Channels % 8]>(LaneMode::Interleaved)
            .commit_trim::<m![Channels % 8]>()
            .commit_cast::<bf16>()
            .commit_view(projected.view_mut().tile::<m![Channels / 8], 1, m![1 #{!} 16, Channels % 8]>(block));
    }
    let widened: DmTensor<f32, Chip, Cluster, Slice, m![Channels]> = device
        .main
        .begin(projected.view())
        .fetch::<m![Channels / 16], m![Channels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Channels / 8], m![Channels % 8]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    widened.to_hbm(&mut device.tdma)
}

type TileCluster = m![Tokens / 128];

type TileSlice = m![Tokens % 32, Partners / 4 % 8];

type TileRows<D> = DmTensor<D, Chip, TileCluster, TileSlice, m![Tokens / 32 % 4, Partners % 4, Channels]>;

/// `f32(x)` of a BF16 pair tile.
fn widen(device: &mut Device, x: &TileRows<bf16>) -> TileRows<f32> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Tokens / 32 % 4, Partners % 4, Channels / 16], m![Channels % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![Tokens / 32 % 4, Partners % 4, Channels / 8], m![Channels % 8]>()
        .commit_trim::<m![Channels % 8]>()
        .commit()
}

/// `f32(bf16(x + y))` of two FP32 pair tiles: the sum in FP32, rounded once, widened.
fn add_rounded(device: &mut Device, x: &TileRows<f32>, y: &TileRows<f32>) -> TileRows<f32> {
    let sum: TileRows<bf16> = device
        .main
        .begin_interleaved::<Pack, _, _, _, _, _>(x.view(), y.view())
        .fetch::<m![Tokens / 32 % 4, Partners % 4, Channels / 8, Pack], m![Channels % 8]>()
        .collect::<m![Tokens / 32 % 4, Partners % 4, Channels / 8, Pack], m![Channels % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Pack, m![Tokens / 32 % 4, Partners % 4, Channels / 8]>()
        .vector_clip_zip(ClipBinaryOpF32::Add)
        .vector_final()
        .cast::<bf16, m![Channels % 8 # 16]>()
        .commit_trim::<m![Channels % 8]>()
        .commit();
    widen(device, &sum)
}

type PartnerTile = m![Partners / 32];

/// `f32(bf16(f32(bf16(LN(z · m) · Wᵀ)) + s₁[i]) + s₂[j])` of every pair, 32 partners at a time.
#[device(chip = 1)]
pub fn initialize_pair(
    device: &mut Device,
    z: &PairState,
    mask: &PairMask,
    first: &Projected,
    second: &Projected,
    norm: &Norm,
    weight: &Weight,
) -> PairState {
    let norm: DmTensor<f32, Chip, TileCluster, TileSlice, m![Pack, Channels]> = norm.to_dm(&mut device.tdma);
    // SAFETY: distinct output and input axis names for the square projection.
    let weight = unsafe { weight.view().reshape::<Chip, m![Outputs, Channels]>() };
    let weight: DmTensor<bf16, Chip, TileCluster, TileSlice, m![Outputs, Channels]> = weight.to_dm(&mut device.tdma);
    let mut output = HbmTensor::new();
    for tile in 0..8 {
        let x: TileRows<f32> = z
            .view()
            .tile::<PartnerTile, 1, m![Tokens, 1 # 8, Partners % 32, Channels]>(tile)
            .to_dm(&mut device.tdma);
        let keep: DmTensor<f32, Chip, TileCluster, TileSlice, m![Tokens / 32 % 4, Partners % 4]> = mask
            .view()
            .tile::<PartnerTile, 1, m![Tokens, 1 # 8, Partners % 32]>(tile)
            .to_dm(&mut device.tdma);
        let keep: VrfTensor<f32, Chip, TileCluster, TileSlice, m![Tokens / 32 % 4, Partners % 4, 1 # 8]> = device
            .sub
            .begin(keep.view())
            .fetch::<m![Tokens / 32 % 4, Partners % 4], m![1 # 8]>()
            .collect::<m![Tokens / 32 % 4, Partners % 4], m![1 # 8]>()
            .to_vrf();
        let x: TileRows<f32> = device
            .main
            .begin(x.view())
            .fetch::<m![Tokens / 32 % 4, Partners % 4, Channels / 8], m![Channels % 8]>()
            .collect::<m![Tokens / 32 % 4, Partners % 4, Channels / 8], m![Channels % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Tokens / 32 % 4, Partners % 4, Channels / 4], m![Channels % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &keep)
            .vector_widen_concat::<m![Tokens / 32 % 4, Partners % 4, Channels / 8], m![Channels % 8]>()
            .vector_final()
            .commit_trim::<m![Channels % 8]>()
            .commit();
        let x = conditioning::norm_pair(device, &x, &norm);
        let mut projected: DmTensor<bf16, Chip, TileCluster, TileSlice, m![Tokens / 32 % 4, Partners % 4, Outputs]> =
            DmTensor::new();
        for block in 0..16 {
            let piece: TrfTensor<bf16, Chip, TileCluster, TileSlice, m![Outputs % 8], m![Channels]> = device
                .sub
                .begin(weight.view().tile::<m![Outputs / 8], 1, m![1 # 16, Outputs % 8, Channels]>(block))
                .fetch::<m![Outputs % 8, Channels / 16], m![Channels % 16]>()
                .collect::<m![Outputs % 8, Channels / 16], m![Channels % 16]>()
                .to_trf();
            device
                .main
                .begin(x.view())
                .fetch::<m![Tokens / 32 % 4, Partners % 4, Channels / 16], m![Channels % 16]>()
                .collect::<m![Tokens / 32 % 4, Partners % 4, Channels / 16], m![Channels % 16]>()
                .contract_outer::<m![Tokens / 32 % 4, Partners % 4, Channels / 32], m![Channels % 32], _, _, _>(&piece)
                .contract_packet::<m![1]>()
                .contract_time::<m![Tokens / 32 % 4, Partners % 4]>()
                .contract_lane::<m![Tokens / 32 % 4, Partners % 4], m![Outputs % 8]>(LaneMode::Interleaved)
                .commit_trim::<m![Outputs % 8]>()
                .commit_cast::<bf16>()
                .commit_view(
                    projected
                        .view_mut()
                        .tile::<m![Outputs / 8], 1, m![Tokens / 32 % 4, Partners % 4, 1 #{!} 16, Outputs % 8]>(block),
                );
        }
        // SAFETY: the projection's outputs are the pair channels.
        let projected: TileRows<bf16> = unsafe { projected.reshape() };
        let projected = widen(device, &projected);
        let rows: TileRows<f32> = first.to_dm(&mut device.tdma);
        let sum = add_rounded(device, &projected, &rows);
        // SAFETY: the same projection, indexed by the partner token.
        let columns = unsafe { second.view().reshape::<Chip, m![Partners, Channels]>() };
        let columns: TileRows<f32> = columns
            .tile::<PartnerTile, 1, m![1 # 8, Partners % 32, Channels]>(tile)
            .to_dm(&mut device.tdma);
        let sum = add_rounded(device, &sum, &columns);
        sum.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<PartnerTile, 1, m![Tokens, 1 #{!} 8, Partners % 32, Channels]>(tile),
        );
    }
    output
}

/// `f32(bf16(x + y))` of every pair: the conditioner's output added to the projected pair input.
#[device(chip = 1)]
pub fn add_conditioner(device: &mut Device, x: &PairState, y: &PairState) -> PairState {
    let mut output = HbmTensor::new();
    for tile in 0..8 {
        let a: TileRows<f32> = x
            .view()
            .tile::<PartnerTile, 1, m![Tokens, 1 # 8, Partners % 32, Channels]>(tile)
            .to_dm(&mut device.tdma);
        let b: TileRows<f32> = y
            .view()
            .tile::<PartnerTile, 1, m![Tokens, 1 # 8, Partners % 32, Channels]>(tile)
            .to_dm(&mut device.tdma);
        let sum = add_rounded(device, &a, &b);
        sum.view().to_hbm_view(
            &mut device.tdma,
            output.view_mut().tile::<PartnerTile, 1, m![Tokens, 1 #{!} 8, Partners % 32, Channels]>(tile),
        );
    }
    output
}

//! Rerank on the device: dot products of queries with the bf16 rows of their candidates. A unit holds 8 queries
//! (one per lane, in TRF); step `j` gathers query `j`'s `Candidates` candidate rows, contracts them with all 8,
//! and masks/accumulates lane `j` into a diagonal `[Candidates, QueryLanes]` accumulator so only the diagonal
//! is written to HBM. Output `[LaunchTiles, TileUnits, Candidates, QueryLanes]` f32; distances follow on the
//! host from per-row norms.

use super::ops::{UnitCluster as Cluster, UnitSlice as Slice};
use furiosa_opt_std::prelude::*;

pub use super::ops::{Chip, TileUnits};

axes![QuerySteps = 8, QueryLanes = 8];
type Lane = m![QueryLanes];
type RerankOutput<LaunchTiles, Candidates> =
    HbmTensor<f32, Chip, m![LaunchTiles, TileUnits, Candidates, QueryLanes]>;

#[allow(clippy::too_many_arguments)]
fn rerank_tile<
    QueryRows: AxisName,
    Dim: AxisName,
    BaseRows: AxisName,
    Candidates: AxisName,
    LaunchTiles: AxisName,
    TileSteps: AxisName,
>(
    device: &mut Device,
    q: &HbmTensor<bf16, Chip, m![QueryRows, Dim]>,
    base: &HbmTensor<bf16, Chip, m![BaseRows, Dim]>,
    qoff: &HbmTensor<i32, Chip, m![LaunchTiles, TileUnits, QueryLanes]>,
    coff: &HbmTensor<i32, Chip, m![TileSteps, TileUnits, Candidates]>,
    mask: &HbmTensor<f32, Chip, m![QuerySteps, QueryLanes]>,
    zeros: &HbmTensor<f32, Chip, m![Candidates, QueryLanes]>,
    valid: i32,
    out: &mut RerankOutput<LaunchTiles, Candidates>,
    t: usize,
) {
    const {
        assert!(TileSteps::SIZE == LaunchTiles::SIZE * QuerySteps::SIZE);
        assert!(TileUnits::SIZE == 512 && QuerySteps::SIZE == 8 && QueryLanes::SIZE == 8);
        assert!(Dim::SIZE % 32 == 0);
    }
    // Units of this tile that hold queries; the gathers skip the rest.
    let n = valid - (t * TileUnits::SIZE) as i32;
    let mut qi = HbmTensor::<i32, Chip, m![TileUnits, QueryLanes]>::new();
    qoff.view()
        .tile::<m![LaunchTiles], 1, m![1 # LaunchTiles, TileUnits, QueryLanes]>(t)
        .to_hbm_view(&mut device.tdma, qi.view_mut());
    let qd: DmTensor<bf16, Chip, Cluster, Slice, m![QueryLanes, Dim]> = q
        .gather::<m![QueryRows], m![Dim]>()
        .by_byte_offsets::<m![TileUnits, QueryLanes]>(&qi)
        .sparse_prefix(n * QueryLanes::SIZE as i32)
        .to_dm(&mut device.tdma);
    let q_trf: TrfTensor<bf16, Chip, Cluster, Slice, Lane, m![Dim]> = device
        .sub
        .begin(qd.view())
        .fetch::<m![QueryLanes], m![Dim]>()
        .collect::<m![QueryLanes, Dim / 16], m![Dim % 16]>()
        .to_trf();
    // Keeping the loop body straight-line (no `if j == 0`) keeps LIR SRAM lifetimes uniform.
    let mask_dm: DmTensor<f32, Chip, Cluster, Slice, m![QuerySteps, QueryLanes]> =
        mask.to_dm(&mut device.tdma);
    let mut diag: DmTensor<f32, Chip, Cluster, Slice, m![Candidates, QueryLanes]> =
        zeros.to_dm(&mut device.tdma);
    for j in 0..QuerySteps::SIZE {
        let mut ci = HbmTensor::<i32, Chip, m![TileUnits, Candidates]>::new();
        coff.view()
            .tile::<m![TileSteps], 1, m![1 # TileSteps, TileUnits, Candidates]>(
                t * QuerySteps::SIZE + j,
            )
            .to_hbm_view(&mut device.tdma, ci.view_mut());
        let x: DmTensor<bf16, Chip, Cluster, Slice, m![Candidates, Dim]> = base
            .gather::<m![BaseRows], m![Dim]>()
            .by_byte_offsets::<m![TileUnits, Candidates]>(&ci)
            .sparse_prefix(n * Candidates::SIZE as i32)
            .to_dm(&mut device.tdma);
        let mask_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![QueryLanes]> = device
            .sub
            .begin(
                mask_dm
                    .view()
                    .tile::<m![QuerySteps], 1, m![1 # QuerySteps, QueryLanes]>(j),
            )
            .fetch::<m![1], m![QueryLanes]>()
            .collect::<m![1], m![QueryLanes]>()
            .to_vrf();
        let acc_vrf: VrfTensor<f32, Chip, Cluster, Slice, m![Candidates, QueryLanes]> = device
            .sub
            .begin(diag.view())
            .fetch::<m![Candidates], m![QueryLanes]>()
            .collect::<m![Candidates], m![QueryLanes]>()
            .to_vrf();
        device
            .main
            .begin(x.view())
            .fetch::<m![Candidates], m![Dim]>()
            .collect::<m![Candidates, Dim / 16], m![Dim % 16]>()
            .contract_outer::<m![Candidates, Dim / 32], m![Dim % 32], _, _, _>(&q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![Candidates]>()
            .contract_lane::<m![Candidates], m![QueryLanes]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Candidates, QueryLanes / 4], m![QueryLanes % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask_vrf)
            .vector_widen_concat::<m![Candidates], m![QueryLanes]>()
            .vector_clip(ClipBinaryOpF32::Add, &acc_vrf)
            .vector_final()
            .commit_trim::<m![QueryLanes]>()
            .commit_view(diag.view_mut());
    }
    let o = out.view_mut().tile::<
        m![LaunchTiles],
        1,
        m![1 #{!} LaunchTiles, TileUnits, Candidates, QueryLanes],
    >(t);
    diag.view().to_hbm_view(&mut device.tdma, o);
}

pub mod rerank_d128 {
    use super::*;
    pub use super::{QueryLanes, QuerySteps, TileUnits};

    axes![
        QueryRows = 4096,
        Dim = 128,
        BaseRows = 1572864,
        Candidates = 20,
        LaunchTiles = 1,
        TileSteps = 8
    ];
    pub type Chip = super::Chip;
    pub type Out = RerankOutput<LaunchTiles, Candidates>;
    pub const QUERIES: usize = LaunchTiles::SIZE * TileUnits::SIZE * QueryLanes::SIZE;
    pub const CANDIDATES: usize = Candidates::SIZE;

    #[device(chip = 1)]
    pub fn rerank(
        device: &mut Device,
        q: &HbmTensor<bf16, Chip, m![QueryRows, Dim]>,
        base: &HbmTensor<bf16, Chip, m![BaseRows, Dim]>,
        qoff: &HbmTensor<i32, Chip, m![LaunchTiles, TileUnits, QueryLanes]>,
        coff: &HbmTensor<i32, Chip, m![TileSteps, TileUnits, Candidates]>,
        mask: &HbmTensor<f32, Chip, m![QuerySteps, QueryLanes]>,
        zeros: &HbmTensor<f32, Chip, m![Candidates, QueryLanes]>,
        units: &HbmScalar<i32>,
    ) -> Out {
        let valid = units.to_spm(&mut device.tdma);
        let mut out = Out::new();
        // The device compiler rejects a one-iteration loop here.
        rerank_tile(device, q, base, qoff, coff, mask, zeros, valid, &mut out, 0);
        out
    }
}

pub mod rerank_d960 {
    use super::*;
    pub use super::{QueryLanes, QuerySteps, TileUnits};

    axes![
        QueryRows = 8192,
        Dim = 960,
        BaseRows = 1572864,
        Candidates = 20,
        LaunchTiles = 2,
        TileSteps = 16
    ];
    pub type Chip = super::Chip;
    pub type Out = RerankOutput<LaunchTiles, Candidates>;
    pub const QUERIES: usize = LaunchTiles::SIZE * TileUnits::SIZE * QueryLanes::SIZE;
    pub const CANDIDATES: usize = Candidates::SIZE;

    #[device(chip = 1)]
    pub fn rerank(
        device: &mut Device,
        q: &HbmTensor<bf16, Chip, m![QueryRows, Dim]>,
        base: &HbmTensor<bf16, Chip, m![BaseRows, Dim]>,
        qoff: &HbmTensor<i32, Chip, m![LaunchTiles, TileUnits, QueryLanes]>,
        coff: &HbmTensor<i32, Chip, m![TileSteps, TileUnits, Candidates]>,
        mask: &HbmTensor<f32, Chip, m![QuerySteps, QueryLanes]>,
        zeros: &HbmTensor<f32, Chip, m![Candidates, QueryLanes]>,
        units: &HbmScalar<i32>,
    ) -> Out {
        let valid = units.to_spm(&mut device.tdma);
        let mut out = Out::new();
        for t in 0..LaunchTiles::SIZE {
            rerank_tile(device, q, base, qoff, coff, mask, zeros, valid, &mut out, t);
        }
        out
    }
}

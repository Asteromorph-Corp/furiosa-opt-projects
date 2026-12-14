//! The assembly of the input embedder's atom rows for a target of more than 4096 atoms: each 128-window chunk runs the
//! atom launches on its own, [`store_chunk`] puts its rows in a slot of one table and [`compact_rows`] gathers every
//! atom's row. Each kernel writes one output; a launch writing one tensor both tiled and whole was not reliable.
use furiosa_opt_std::prelude::*;

axes![StreamSlots = 6, StreamWindows = 128, StreamQuery = 32, StreamWidth = 384, StreamAtoms = 16384];

pub type Chip = m![1];

pub type ChunkMap = m![StreamWindows, StreamQuery, StreamWidth];

/// Every chunk's rows, slot-major. Five slots hold chunks; slot 5 stays zero, the row that padding atoms gather.
pub type ChunkTableMap = m![StreamSlots, StreamWindows, StreamQuery, StreamWidth];

pub type AtomTableMap = m![StreamAtoms, StreamWidth];

pub type AtomOffsetMap = m![StreamAtoms];

pub type ChunkTable = HbmTensor<bf16, Chip, ChunkTableMap>;

pub type AtomTable = HbmTensor<bf16, Chip, AtomTableMap>;

type ChunkRows = DmTensor<bf16, Chip, m![StreamWindows / 64], m![StreamWindows % 64, StreamQuery / 8], m![StreamQuery % 8, StreamWidth]>;

type AtomRows =
    DmTensor<bf16, Chip, m![StreamAtoms / 8192], m![StreamAtoms / 32 % 256], m![StreamAtoms % 32, StreamWidth]>;

/// Writes one chunk's rows to slot `slot` (0 to 4) of the chunk table.
#[device(chip = 1)]
pub fn store_chunk(d: &mut Device, rows: HbmTensorView<'_, bf16, Chip, ChunkMap>, slot: &HbmScalar<usize>, out: &mut ChunkTable) {
    let slot = slot.to_spm(&mut d.tdma);
    let rows: ChunkRows = rows.to_dm(&mut d.tdma);
    rows.view().to_hbm_view(
        &mut d.tdma,
        out.view_mut().tile::<m![StreamSlots], 1, m![1 #{!} { StreamSlots::SIZE }, StreamWindows, StreamQuery, StreamWidth]>(slot),
    );
}

/// Gathers every atom's row from the chunk table by its byte offset.
#[device(chip = 1)]
pub fn compact_rows(d: &mut Device, chunks: &ChunkTable, offsets: &HbmTensor<i32, Chip, AtomOffsetMap>, out: &mut AtomTable) {
    let rows: AtomRows = chunks
        .gather::<m![StreamSlots, StreamWindows, StreamQuery], m![StreamWidth]>()
        .by_byte_offsets::<AtomOffsetMap>(offsets)
        .to_dm(&mut d.tdma);
    rows.view().to_hbm_view(&mut d.tdma, out.view_mut());
}

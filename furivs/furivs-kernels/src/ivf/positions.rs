use std::collections::HashMap;

const PAGE_BITS: u32 = 8;
const PAGE_SIZE: usize = 1 << PAGE_BITS;
const EMPTY: u32 = u32::MAX;

#[derive(Clone)]
struct Page {
    rows: [u32; PAGE_SIZE],
    len: usize,
}

/// Live ID-to-row positions. Missing ID ranges allocate no pages.
#[derive(Clone, Default)]
pub(super) struct Positions {
    pages: HashMap<u32, Box<Page>>,
    len: usize,
}

impl Positions {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn get(&self, id: u32) -> Option<u32> {
        let row = self.pages.get(&(id >> PAGE_BITS))?.rows[id as usize & (PAGE_SIZE - 1)];
        (row != EMPTY).then_some(row)
    }

    pub(super) fn insert(&mut self, id: u32, row: u32) -> Option<u32> {
        assert_ne!(row, EMPTY, "padding has no ID position");
        let page = self.pages.entry(id >> PAGE_BITS).or_insert_with(|| {
            Box::new(Page {
                rows: [EMPTY; PAGE_SIZE],
                len: 0,
            })
        });
        let old = std::mem::replace(&mut page.rows[id as usize & (PAGE_SIZE - 1)], row);
        if old == EMPTY {
            page.len += 1;
            self.len += 1;
            None
        } else {
            Some(old)
        }
    }

    pub(super) fn remove(&mut self, id: u32) -> Option<u32> {
        let key = id >> PAGE_BITS;
        let page = self.pages.get_mut(&key)?;
        let row = std::mem::replace(&mut page.rows[id as usize & (PAGE_SIZE - 1)], EMPTY);
        if row == EMPTY {
            return None;
        }
        page.len -= 1;
        self.len -= 1;
        if page.len == 0 {
            self.pages.remove(&key);
            if self.pages.len() < self.pages.capacity() / 4 {
                self.pages.shrink_to_fit();
            }
        }
        Some(row)
    }
}

#[cfg(test)]
mod tests {
    use super::Positions;

    #[test]
    fn sparse_ids_keep_their_full_identity() {
        let mut positions = Positions::new();
        let ids = [0, 255, 256, 1 << 24, u32::MAX - 256, u32::MAX - 1];
        for (row, id) in ids.into_iter().enumerate() {
            assert_eq!(positions.insert(id, row as u32), None);
        }
        assert_eq!(positions.len(), ids.len());
        for (row, id) in ids.into_iter().enumerate() {
            assert_eq!(positions.get(id), Some(row as u32));
        }
        for id in [1, 254, 257, (1 << 24) + 1, u32::MAX - 257, u32::MAX - 2] {
            assert_eq!(positions.get(id), None);
            assert_eq!(positions.remove(id), None);
        }
        assert_eq!(positions.len(), ids.len());
    }

    #[test]
    fn replacing_and_deleting_preserve_other_positions() {
        let mut positions = Positions::new();
        for id in 0..4096 {
            positions.insert(id, id + 10);
        }
        assert_eq!(positions.insert(255, 99), Some(265));
        assert_eq!(positions.len(), 4096);
        assert_eq!(positions.get(255), Some(99));
        for id in (0..4096).step_by(2) {
            assert_eq!(positions.remove(id), Some(id + 10));
            assert_eq!(positions.remove(id), None);
        }
        assert_eq!(positions.len(), 2048);
        for id in (1..4096).step_by(2) {
            assert_eq!(
                positions.get(id),
                Some(if id == 255 { 99 } else { id + 10 })
            );
        }
        for id in (1..4096).step_by(2) {
            assert!(positions.remove(id).is_some());
        }
        assert_eq!(positions.len(), 0);
        assert_eq!(positions.insert(u32::MAX - 1, 7), None);
        assert_eq!(positions.get(u32::MAX - 1), Some(7));
        assert_eq!(positions.get(4095), None);
        assert_eq!(positions.len(), 1);
    }
}

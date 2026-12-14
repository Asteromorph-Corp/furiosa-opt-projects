use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Debug)]
pub struct Neighbor {
    pub dist: f32,
    pub id: u32,
}

impl PartialEq for Neighbor {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Neighbor {}

impl Ord for Neighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist.total_cmp(&other.dist).then(self.id.cmp(&other.id))
    }
}

impl PartialOrd for Neighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct TopK {
    k: usize,
    heap: BinaryHeap<Neighbor>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self { k, heap: BinaryHeap::with_capacity(k) }
    }

    /// Current admission threshold: candidates must be strictly below it.
    #[inline]
    pub fn threshold(&self) -> f32 {
        if self.k == 0 {
            f32::NEG_INFINITY
        } else if self.heap.len() < self.k {
            f32::INFINITY
        } else {
            self.heap.peek().unwrap().dist
        }
    }

    #[inline]
    pub fn push(&mut self, dist: f32, id: u32) {
        if self.k == 0 {
            return;
        }
        let cand = Neighbor { dist, id };
        if self.heap.len() < self.k {
            self.heap.push(cand);
        } else if let Some(mut top) = self.heap.peek_mut()
            && cand < *top
        {
            *top = cand;
        }
    }

    pub fn into_sorted(self) -> Vec<Neighbor> {
        self.heap.into_sorted_vec()
    }
}

/// k smallest by distance, unordered, amortized O(n): candidates under the running threshold are
/// buffered, and a full buffer is cut back to the k best with `select_nth_unstable`.
pub struct Select {
    k: usize,
    thr: Option<(f32, u32)>,
    buf: Vec<(f32, u32)>,
}

impl Select {
    pub fn new(k: usize) -> Self {
        Self { k, thr: None, buf: Vec::with_capacity(k.saturating_mul(4)) }
    }

    #[inline]
    fn cmp_entry(a: &(f32, u32), b: &(f32, u32)) -> Ordering {
        a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
    }

    #[inline]
    pub fn push(&mut self, dist: f32, id: u32) {
        if self.k == 0 {
            return;
        }
        let entry = (dist, id);
        if let Some(thr) = self.thr
            && Self::cmp_entry(&entry, &thr) != Ordering::Less
        {
            return;
        }
        self.buf.push(entry);
        if self.buf.len() == self.buf.capacity() {
            self.cut();
            self.thr = Some(self.buf[self.k - 1]);
        }
    }

    fn cut(&mut self) {
        if self.k == 0 {
            self.buf.clear();
        } else if self.buf.len() > self.k {
            self.buf.select_nth_unstable_by(self.k - 1, Self::cmp_entry);
            self.buf.truncate(self.k);
        }
    }

    pub fn into_ids(mut self) -> impl Iterator<Item = u32> {
        self.cut();
        self.buf.into_iter().map(|(_, id)| id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topk_zero_k() {
        let mut top = TopK::new(0);
        assert_eq!(top.threshold(), f32::NEG_INFINITY);
        top.push(0.0, 0);
        top.push(f32::NEG_INFINITY, 1);
        assert!(top.into_sorted().is_empty());
    }

    #[test]
    fn topk_preserves_inf_and_breaks_ties_by_id() {
        let mut top = TopK::new(3);
        top.push(f32::INFINITY, 5);
        top.push(f32::INFINITY, 2);
        top.push(f32::INFINITY, 9);
        top.push(f32::INFINITY, 1);
        let res = top.into_sorted();
        assert_eq!(res.iter().map(|n| n.id).collect::<Vec<_>>(), vec![1, 2, 5]);

        let mut top = TopK::new(2);
        for id in (0..10).rev() {
            top.push(1.0, id);
        }
        let res = top.into_sorted();
        assert_eq!(res.iter().map(|n| n.id).collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn topk_handles_nan_consistently_with_ord() {
        let a = Neighbor { dist: f32::NAN, id: 1 };
        let b = Neighbor { dist: f32::NAN, id: 1 };
        assert_eq!(a, b);
        assert_eq!(a.cmp(&b), Ordering::Equal);

        let mut top = TopK::new(2);
        top.push(f32::NAN, 0);
        top.push(f32::NAN, 1);
        top.push(5.0, 2);
        top.push(1.0, 3);
        top.push(f32::NAN, 4);
        let res = top.into_sorted();
        assert_eq!(res.iter().map(|n| n.id).collect::<Vec<_>>(), vec![3, 2]);
    }

    #[test]
    fn select_zero_k_and_tie_breaking() {
        let mut sel = Select::new(0);
        sel.push(0.0, 0);
        assert!(sel.into_ids().next().is_none());

        let mut sel = Select::new(3);
        for id in (0..20).rev() {
            sel.push(1.0, id);
        }
        let mut ids: Vec<u32> = sel.into_ids().collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![0, 1, 2]);

        let mut sel = Select::new(2);
        sel.push(f32::INFINITY, 7);
        sel.push(f32::INFINITY, 3);
        sel.push(f32::INFINITY, 9);
        sel.push(f32::INFINITY, 1);
        sel.push(f32::INFINITY, 2);
        let mut ids: Vec<u32> = sel.into_ids().collect();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2]);
    }
}

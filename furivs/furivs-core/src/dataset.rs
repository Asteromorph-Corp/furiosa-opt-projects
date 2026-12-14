//! TEXMEX `.[fib]vecs` record: little-endian `i32` dim, then `dim` elements.

use eyre::{Result, bail, ensure};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Matrix<T> {
    pub n: usize,
    pub dim: usize,
    pub data: Vec<T>,
}

impl<T> Matrix<T> {
    pub fn row(&self, i: usize) -> &[T] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    pub fn rows(&self) -> std::slice::ChunksExact<'_, T> {
        self.data.chunks_exact(self.dim)
    }
}

fn read_vecs<T: Copy>(path: &Path, elem: usize, conv: impl Fn(&[u8]) -> T, limit: Option<usize>) -> Result<Matrix<T>> {
    let file = File::open(path)?;
    let file_len = usize::try_from(file.metadata()?.len())
        .map_err(|_| eyre::eyre!("{}: file too large", path.display()))?;
    ensure!(file_len >= 4, "{}: empty file", path.display());
    let mut reader = BufReader::new(file);
    let mut header = [0u8; 4];
    reader.read_exact(&mut header)?;
    let dim = i32::from_le_bytes(header);
    ensure!(dim > 0, "{}: dimension must be positive, got {dim}", path.display());
    let dim = dim as usize;
    let payload_len = dim
        .checked_mul(elem)
        .ok_or_else(|| eyre::eyre!("{}: record size overflow", path.display()))?;
    let rec = payload_len
        .checked_add(4)
        .ok_or_else(|| eyre::eyre!("{}: record size overflow", path.display()))?;
    if file_len % rec != 0 {
        bail!("{}: size {file_len} not a multiple of record size {rec}", path.display());
    }
    let n = (file_len / rec).min(limit.unwrap_or(usize::MAX));
    let total = n
        .checked_mul(dim)
        .ok_or_else(|| eyre::eyre!("{}: matrix size overflow", path.display()))?;
    let mut data = Vec::with_capacity(total);
    let mut payload = vec![0u8; payload_len];
    for i in 0..n {
        if i > 0 {
            reader.read_exact(&mut header)?;
            let d = i32::from_le_bytes(header);
            ensure!(d > 0 && d as usize == dim, "{}: inconsistent dim {d} != {dim}", path.display());
        }
        reader.read_exact(&mut payload)?;
        data.extend(payload.chunks_exact(elem).map(&conv));
    }
    Ok(Matrix { n, dim, data })
}

pub fn read_fvecs(path: impl AsRef<Path>, limit: Option<usize>) -> Result<Matrix<f32>> {
    read_vecs(path.as_ref(), 4, |b| f32::from_le_bytes(b.try_into().unwrap()), limit)
}

pub fn read_ivecs(path: impl AsRef<Path>, limit: Option<usize>) -> Result<Matrix<i32>> {
    read_vecs(path.as_ref(), 4, |b| i32::from_le_bytes(b.try_into().unwrap()), limit)
}

pub fn read_bvecs(path: impl AsRef<Path>, limit: Option<usize>) -> Result<Matrix<f32>> {
    read_vecs(path.as_ref(), 1, |b| b[0] as f32, limit)
}

pub struct Dataset {
    pub name: String,
    pub base: Matrix<f32>,
    pub queries: Matrix<f32>,
    pub groundtruth: Matrix<i32>,
}

impl Dataset {
    /// Loads a TEXMEX-layout directory, e.g. `sift/` with
    /// `sift_base.fvecs`, `sift_query.fvecs`, `sift_groundtruth.ivecs`.
    pub fn load_texmex(dir: impl AsRef<Path>, name: &str) -> Result<Self> {
        let dir = dir.as_ref();
        let base = read_fvecs(dir.join(format!("{name}_base.fvecs")), None)?;
        let queries = read_fvecs(dir.join(format!("{name}_query.fvecs")), None)?;
        let groundtruth = read_ivecs(dir.join(format!("{name}_groundtruth.ivecs")), None)?;
        ensure!(base.dim == queries.dim, "base/query dim mismatch");
        ensure!(groundtruth.n == queries.n, "groundtruth/query count mismatch");
        Ok(Self { name: name.to_owned(), base, queries, groundtruth })
    }
}

pub fn recall_at_k(found: &[Vec<u32>], groundtruth: &Matrix<i32>, k: usize) -> f64 {
    if k == 0 || found.is_empty() {
        return 0.0;
    }
    assert!(k <= groundtruth.dim, "k ({k}) exceeds groundtruth dim ({})", groundtruth.dim);
    assert!(found.len() <= groundtruth.n, "found ({}) exceeds groundtruth count ({})", found.len(), groundtruth.n);
    let hits: usize = found
        .iter()
        .enumerate()
        .map(|(q, ids)| {
            let gt = &groundtruth.row(q)[..k];
            let cand = &ids[..ids.len().min(k)];
            cand.iter()
                .enumerate()
                .filter(|&(i, &id)| {
                    !cand[..i].contains(&id)
                        && i32::try_from(id).is_ok_and(|id| gt.contains(&id))
                })
                .count()
        })
        .sum();
    hits as f64 / (found.len() * k) as f64
}

pub fn write_ivecs(path: impl AsRef<Path>, rows: &[Vec<u32>]) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    for r in rows {
        let len = i32::try_from(r.len())?;
        out.write_all(&len.to_le_bytes())?;
        for &id in r {
            let id = i32::try_from(id)?;
            out.write_all(&id.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn file() -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        std::env::temp_dir().join(format!("furivs-vecs-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
    }
    #[test]
    fn malformed_dimensions_return_errors() {
        let path = file();
        for dim in [i32::MIN, -1, 0, 1, i32::MAX] {
            std::fs::write(&path, dim.to_le_bytes()).unwrap();
            assert!(read_fvecs(&path, None).is_err(), "fvecs dim {dim}");
            assert!(read_ivecs(&path, None).is_err(), "ivecs dim {dim}");
            assert!(read_bvecs(&path, None).is_err(), "bvecs dim {dim}");
        }
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn valid_records_and_limits_are_preserved() {
        let path = file();
        let mut bytes = Vec::new();
        for row in [[1f32, 2.], [3., 4.], [5., 6.]] {
            bytes.extend(2i32.to_le_bytes());
            for v in row { bytes.extend(v.to_le_bytes()); }
        }
        std::fs::write(&path, bytes).unwrap();
        let all = read_fvecs(&path, None).unwrap();
        assert_eq!((all.n, all.dim), (3, 2));
        assert_eq!(all.data, vec![1., 2., 3., 4., 5., 6.]);
        let two = read_fvecs(&path, Some(2)).unwrap();
        assert_eq!((two.n, two.dim), (2, 2));
        assert_eq!(two.data, vec![1., 2., 3., 4.]);
        assert_eq!(read_fvecs(&path, Some(1)).unwrap().data, vec![1., 2.]);
        assert!(read_fvecs(&path, Some(0)).unwrap().data.is_empty());
        std::fs::write(&path, [2,0,0,0, 7,8]).unwrap();
        assert_eq!(read_bvecs(&path, None).unwrap().data, vec![7., 8.]);
        write_ivecs(&path, &[vec![7, 8], vec![9, 10]]).unwrap();
        assert_eq!(read_ivecs(&path, None).unwrap().data, vec![7, 8, 9, 10]);
        assert_eq!(read_ivecs(&path, Some(1)).unwrap().data, vec![7, 8]);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn recall_at_k_edge_cases() {
        let gt = Matrix { n: 2, dim: 3, data: vec![1, 2, 3, -1, 5, 6] };
        assert_eq!(recall_at_k(&[], &gt, 2), 0.0);
        assert_eq!(recall_at_k(&[vec![1, 2]], &gt, 0), 0.0);
        // Duplicate IDs in found must not push recall above 1.0.
        assert_eq!(recall_at_k(&[vec![1, 1, 1]], &gt, 3), 1.0 / 3.0);
        // u32::MAX must not match -1 via wrapping cast.
        assert_eq!(recall_at_k(&[vec![1, 2], vec![u32::MAX, 5]], &gt, 2), 0.75);
    }
}

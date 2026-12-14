//! Python bindings: `furivs.Index` over `furivs_kernels::ivf::Index`, with NumPy arrays in and out.
//!
//! ```python
//! import furivs, numpy as np
//! furivs.init()                                   # optional: pin 2 cores for the device thread
//! index = furivs.Index.build(base, metric="l2")   # base: float32 [n, dim]
//! ids, dists = index.search(queries, k=10, nprobe=32)
//! index.save("sift.ivf"); index = furivs.Index.load("sift.ivf")
//! ```

use ::furivs_core::dataset::Matrix;
use ::furivs_core::metric::Metric;
use ::furivs_core::topk::Neighbor;
use furivs_kernels::flat::{FlatIndex as Flat, FlatStats};
use furivs_kernels::ivf::{Clustering, Family, Filter, Index as Ivf, Params, Stats as IvfStats};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

fn err(e: eyre::Report) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

/// Row-major f32 rows of a 2-D float32 array.
fn rows_f32(a: &PyReadonlyArray2<'_, f32>) -> (Vec<f32>, usize, usize) {
    let v = a.as_array();
    let (n, d) = v.dim();
    let data = match v.as_slice() {
        Some(s) => s.to_vec(),
        None => v.iter().copied().collect(),
    };
    (data, n, d)
}

fn check_f16_array(arr: &Bound<'_, PyAny>, expected_dim: Option<usize>) -> PyResult<()> {
    let ndim: usize = arr
        .getattr("ndim")
        .and_then(|v| v.extract())
        .map_err(|_| PyTypeError::new_err("expected a 2-D float32 or float16 NumPy array"))?;
    if ndim != 2 {
        return Err(PyValueError::new_err(format!(
            "expected a 2-D array, got {ndim}-D"
        )));
    }
    let dtype_name: String = arr
        .getattr("dtype")
        .and_then(|dt| dt.getattr("name"))
        .and_then(|name| name.extract())
        .map_err(|_| PyTypeError::new_err("expected a 2-D float32 or float16 NumPy array"))?;
    if dtype_name != "float16" {
        return Err(PyTypeError::new_err(format!(
            "expected float32 or float16 array, got dtype {dtype_name:?}"
        )));
    }
    if let Some(expected) = expected_dim {
        let shape: (usize, usize) = arr
            .getattr("shape")
            .and_then(|s| s.extract())
            .map_err(|_| PyTypeError::new_err("expected a 2-D float32 or float16 NumPy array"))?;
        check_dim(expected, shape.1)?;
    }
    Ok(())
}

/// Validates that `arr` is a 2-D float32 or float16 NumPy array with `expected` columns,
/// before any float16 -> float32 conversion or data copy.
fn validate_rows_dim(arr: &Bound<'_, PyAny>, expected: usize) -> PyResult<()> {
    if let Ok(a) = arr.extract::<PyReadonlyArray2<'_, f32>>() {
        return check_dim(expected, a.as_array().dim().1);
    }
    check_f16_array(arr, Some(expected))
}

/// Row-major f32 rows of a 2-D float32 or float16 NumPy array.
/// When `expected_dim` is `Some(d)`, validates `ndim == 2` and `shape[1] == d`
/// before converting float16 -> float32 or copying data.
fn rows(arr: &Bound<'_, PyAny>, expected_dim: Option<usize>) -> PyResult<(Vec<f32>, usize, usize)> {
    if let Ok(a) = arr.extract::<PyReadonlyArray2<'_, f32>>() {
        if let Some(expected) = expected_dim {
            check_dim(expected, a.as_array().dim().1)?;
        }
        return Ok(rows_f32(&a));
    }
    check_f16_array(arr, expected_dim)?;
    let f32_arr = arr
        .call_method1("astype", ("float32",))?
        .extract::<PyReadonlyArray2<'_, f32>>()?;
    Ok(rows_f32(&f32_arr))
}

/// L2-normalizes each row in place, leaving zero-norm (and non-finite) rows unchanged.
fn normalize_rows_in_place(data: &mut [f32], dim: usize) {
    if dim == 0 {
        return;
    }
    for row in data.chunks_exact_mut(dim) {
        let sq: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if sq > 0.0 && sq.is_finite() {
            let inv = 1.0 / sq.sqrt();
            for x in row {
                *x = (*x as f64 * inv) as f32;
            }
        }
    }
}

fn ids_vec(a: &PyReadonlyArray1<'_, u32>) -> Vec<u32> {
    let v = a.as_array();
    match v.as_slice() {
        Some(s) => s.to_vec(),
        None => v.iter().copied().collect(),
    }
}

fn check_dim(expected: usize, d: usize) -> PyResult<()> {
    if d == expected {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "rows of {d} values for an index of dimension {expected}"
        )))
    }
}

fn parse_metric(metric: &str) -> PyResult<(Metric, bool)> {
    match metric {
        "l2" => Ok((Metric::L2, false)),
        "ip" | "inner_product" | "dot" => Ok((Metric::InnerProduct, false)),
        "cosine" | "cos" => Ok((Metric::InnerProduct, true)),
        m => Err(PyValueError::new_err(format!(
            "unknown metric {m:?} (expected l2, ip, or cosine)"
        ))),
    }
}

fn parse_allow(allow: Option<Bound<'_, PyAny>>) -> PyResult<Option<Filter>> {
    match allow {
        None => Ok(None),
        Some(a) => Ok(Some(match a.extract::<PyRef<'_, PyFilter>>() {
            Ok(f) => f.0.clone(),
            Err(_) => PyFilter::new(a.extract::<PyReadonlyArray1<'_, bool>>()?)?.0,
        })),
    }
}

fn ivf_stats_dict<'py>(py: Python<'py>, s: IvfStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("build_s", s.build.to_vec())?;
    d.set_item("device_s", s.device.to_vec())?;
    d.set_item("host_s", s.host.to_vec())?;
    d.set_item("scan_sub_s", s.scan.to_vec())?;
    d.set_item("call_s", s.call.to_vec())?;
    d.set_item("rerank_core_s", s.rerank_core.to_vec())?;
    d.set_item("batches", s.batches)?;
    d.set_item("units", s.units)?;
    let latency_ms: Vec<f64> = s.latency.into_iter().map(|t| t * 1e3).collect();
    d.set_item("latency_ms", latency_ms)?;
    Ok(d)
}

fn flat_stats_dict<'py>(py: Python<'py>, s: FlatStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("upload_s", s.upload)?;
    d.set_item("scan_s", s.scan)?;
    d.set_item("readback_s", s.readback)?;
    d.set_item("rerank_s", s.rerank)?;
    let latency_ms: Vec<f64> = s.latency.into_iter().map(|t| t * 1e3).collect();
    d.set_item("latency_ms", latency_ms)?;
    Ok(d)
}

fn parse_family(family: Option<&str>, dim: usize, n: usize) -> PyResult<Family> {
    match family {
        Some(name) => Family::from_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown family {name:?}"))),
        None => Family::pick(dim, n).map_err(err),
    }
}

fn build_params(
    nlist: usize,
    reserve: f64,
    clustering: &str,
    epochs: Option<usize>,
    train_batch: usize,
    auto_compact_overflow: usize,
) -> PyResult<Params> {
    if !reserve.is_finite() || reserve < 0.0 {
        return Err(PyValueError::new_err(format!(
            "reserve must be finite and non-negative, got {reserve}"
        )));
    }
    let mut params = Params {
        nlist,
        reserve,
        clustering: clustering.parse::<Clustering>().map_err(PyValueError::new_err)?,
        emeans_batch: train_batch,
        auto_compact_overflow,
        ..Params::default()
    };
    if let Some(epochs) = epochs {
        if epochs == 0 {
            return Err(PyValueError::new_err("epochs must be positive"));
        }
        params.iters = epochs;
        params.emeans_epochs = epochs;
    }
    Ok(params)
}

fn apply_rebuild_params(
    params: &mut Params,
    clustering: Option<&str>,
    epochs: Option<usize>,
    nlist: Option<usize>,
) -> PyResult<()> {
    if let Some(c) = clustering {
        params.clustering = c.parse::<Clustering>().map_err(PyValueError::new_err)?;
    }
    if let Some(n) = nlist {
        params.nlist = n;
    }
    if let Some(epochs) = epochs {
        if epochs == 0 {
            return Err(PyValueError::new_err("epochs must be positive"));
        }
        params.iters = epochs;
        params.emeans_epochs = epochs;
    }
    Ok(())
}

fn pack_hits<'py>(
    py: Python<'py>,
    hits: &[Vec<Neighbor>],
    nq: usize,
    k: usize,
    cosine: bool,
) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
    let total = nq
        .checked_mul(k)
        .ok_or_else(|| PyValueError::new_err(format!("output size overflow: {nq} * {k}")))?;
    let mut ids = Vec::with_capacity(total);
    let mut dists = Vec::with_capacity(total);
    for h in hits {
        let take = h.len().min(k);
        for n in &h[..take] {
            ids.push(n.id);
            let dist = if cosine { (1.0 + n.dist).max(0.0) } else { n.dist };
            dists.push(dist);
        }
        ids.resize(ids.len() + (k - take), u32::MAX);
        dists.resize(dists.len() + (k - take), f32::INFINITY);
    }
    ids.resize(total, u32::MAX);
    dists.resize(total, f32::INFINITY);
    Ok((
        PyArray1::from_vec(py, ids).reshape([nq, k])?,
        PyArray1::from_vec(py, dists).reshape([nq, k])?,
    ))
}

/// The ids a filtered search may return. Reusing one `Filter` across searches keeps its device tables.
#[pyclass(name = "Filter")]
#[derive(Clone)]
struct PyFilter(Filter);

#[pymethods]
impl PyFilter {
    /// From a bool mask over ids.
    #[new]
    fn new(mask: PyReadonlyArray1<'_, bool>) -> PyResult<Self> {
        let v = mask.as_array();
        if v.len() >= u32::MAX as usize {
            return Err(PyValueError::new_err(format!(
                "mask length {} must be less than {}",
                v.len(),
                u32::MAX
            )));
        }
        let filter = match v.as_slice() {
            Some(s) => Filter::from_ids(
                s.iter().enumerate().filter(|&(_, &b)| b).map(|(i, _)| i as u32),
            ),
            None => Filter::from_ids(
                v.iter().enumerate().filter(|&(_, &b)| b).map(|(i, _)| i as u32),
            ),
        };
        Ok(Self(filter))
    }
}

/// An IVF index with its own storage on a shared RNGD context.
/// Methods block until the device is done.
#[pyclass(unsendable)]
struct Index {
    inner: Option<Ivf>,
    rt: tokio::runtime::Runtime,
    cosine: bool,
}

impl Index {
    fn get(&mut self) -> PyResult<&mut Ivf> {
        self.inner.as_mut().ok_or_else(|| PyRuntimeError::new_err("index is closed"))
    }

    fn get_ref(&self) -> PyResult<&Ivf> {
        self.inner.as_ref().ok_or_else(|| PyRuntimeError::new_err("index is closed"))
    }

    fn parts(&mut self) -> PyResult<(&tokio::runtime::Runtime, &mut Ivf)> {
        let index = self.inner.as_mut().ok_or_else(|| PyRuntimeError::new_err("index is closed"))?;
        Ok((&self.rt, index))
    }
}

#[pymethods]
impl Index {
    /// Builds an index of `base` (float32 or float16 [n, dim]); `metric` is "l2", "ip", or "cosine";
    /// `family` names a kernel family (default: picked from the dimension and size).
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (base, metric = "l2", family = None, reserve = 0.0, clustering = "kmeans", epochs = None, train_batch = 0, nlist = 4096, auto_compact_overflow = 0))]
    fn build(
        py: Python<'_>,
        base: &Bound<'_, PyAny>,
        metric: &str,
        family: Option<&str>,
        reserve: f64,
        clustering: &str,
        epochs: Option<usize>,
        train_batch: usize,
        nlist: usize,
        auto_compact_overflow: usize,
    ) -> PyResult<Self> {
        let (metric, cosine) = parse_metric(metric)?;
        let params = build_params(nlist, reserve, clustering, epochs, train_batch, auto_compact_overflow)?;
        let (mut data, n, dim) = rows(base, None)?;
        if cosine {
            normalize_rows_in_place(&mut data, dim);
        }
        let family = parse_family(family, dim, n)?;
        let base = Matrix { n, dim, data };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let inner = py
            .detach(|| rt.block_on(Ivf::build_with(family, &base, metric, &params)))
            .map_err(err)?;
        Ok(Self { inner: Some(inner), rt, cosine })
    }

    #[staticmethod]
    #[pyo3(signature = (path, cosine = false, auto_compact_overflow = 0))]
    fn load(py: Python<'_>, path: &str, cosine: bool, auto_compact_overflow: usize) -> PyResult<Self> {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let params = Params { auto_compact_overflow, ..Params::default() };
        let inner = py
            .detach(|| rt.block_on(Ivf::load(path, &params)))
            .map_err(err)?;
        if cosine && inner.metric() != Metric::InnerProduct {
            return Err(PyValueError::new_err(
                "cosine=True requires an index built with metric='ip' or 'cosine'",
            ));
        }
        Ok(Self { inner: Some(inner), rt, cosine })
    }

    fn save(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        let index = self.get()?;
        py.detach(|| index.save(path)).map_err(err)
    }

    /// The `k` nearest of each query among the lists of its `nprobe` nearest centroids: (ids uint32 [nq, k],
    /// distances float32 [nq, k]), nearest first; squared L2, negated inner product, or cosine distance.
    /// Missing results (fewer than `k` candidates) are id 2^32 - 1 and distance inf. `allow`: a `Filter`
    /// (or a bool mask over ids); only allowed IDs are returned. Probe counts adapt to selectivity; small
    /// allowed sets use exact distances.
    #[pyo3(signature = (queries, k = 10, nprobe = 32, allow = None))]
    fn search<'py>(
        &mut self,
        py: Python<'py>,
        queries: &Bound<'_, PyAny>,
        k: usize,
        nprobe: usize,
        allow: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
        let cosine = self.cosine;
        let (rt, index) = self.parts()?;
        let dim = index.dim();
        validate_rows_dim(queries, dim)?;
        let allow = parse_allow(allow)?;
        let (mut q, nq, _) = rows(queries, Some(dim))?;
        if cosine {
            normalize_rows_in_place(&mut q, dim);
        }
        let q = Arc::new(q);
        let hits = py
            .detach(|| match allow {
                Some(a) => rt.block_on(index.search_filtered(q, k, nprobe, a)),
                None => rt.block_on(index.search_shared(q, k, nprobe)),
            })
            .map_err(err)?;
        pack_hits(py, &hits, nq, k, cosine)
    }

    /// Adds vectors (float32 or float16 [n, dim]); returns their ids.
    fn insert<'py>(
        &mut self,
        py: Python<'py>,
        vectors: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let cosine = self.cosine;
        let (rt, index) = self.parts()?;
        let dim = index.dim();
        let (mut v, _, _) = rows(vectors, Some(dim))?;
        if cosine {
            normalize_rows_in_place(&mut v, dim);
        }
        let ids = py.detach(|| rt.block_on(index.insert(&v))).map_err(err)?;
        Ok(PyArray1::from_vec(py, ids))
    }

    /// Removes vectors by id; returns how many were removed.
    fn delete(&mut self, py: Python<'_>, ids: PyReadonlyArray1<'_, u32>) -> PyResult<usize> {
        let (rt, index) = self.parts()?;
        let ids = ids_vec(&ids);
        py.detach(|| rt.block_on(index.delete(&ids))).map_err(err)
    }

    /// Lays all live vectors out again (no k-means): empties the insert overflow, reclaims deleted rows.
    fn compact(&mut self, py: Python<'_>) -> PyResult<()> {
        let (rt, index) = self.parts()?;
        py.detach(|| rt.block_on(index.compact())).map_err(err)
    }

    /// Retrains on live vectors while preserving IDs and the next issued ID.
    #[pyo3(signature = (clustering = None, epochs = None, nlist = None))]
    fn rebuild(
        &mut self,
        py: Python<'_>,
        clustering: Option<&str>,
        epochs: Option<usize>,
        nlist: Option<usize>,
    ) -> PyResult<()> {
        let (rt, index) = self.parts()?;
        let mut params = index.params().clone();
        apply_rebuild_params(&mut params, clustering, epochs, nlist)?;
        py.detach(|| rt.block_on(index.rebuild(&params))).map_err(err)
    }

    /// Returns and resets accumulated build/search timing statistics.
    fn stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.get()?.take_stats();
        ivf_stats_dict(py, s)
    }

    #[getter]
    fn nlist(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.nlist())
    }

    /// Releases the device.
    fn close(&mut self, py: Python<'_>) {
        let inner = self.inner.take();
        py.detach(|| drop(inner));
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<Bound<'_, PyAny>>,
        _exc_value: Option<Bound<'_, PyAny>>,
        _traceback: Option<Bound<'_, PyAny>>,
    ) {
        self.close(py);
    }

    #[getter]
    fn dim(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.dim())
    }

    #[getter]
    fn family(&self) -> PyResult<&'static str> {
        Ok(self.get_ref()?.family().name())
    }

    #[getter]
    fn overflow(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.overflow_len())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.len())
    }
}

/// A flat index with BF16 candidate selection on RNGD and exact FP32 rerank on the host.
#[pyclass(name = "FlatIndex", unsendable)]
struct PyFlatIndex {
    inner: Option<Flat>,
    rt: tokio::runtime::Runtime,
    cosine: bool,
}

impl PyFlatIndex {
    fn get(&mut self) -> PyResult<&mut Flat> {
        self.inner.as_mut().ok_or_else(|| PyRuntimeError::new_err("flat index is closed"))
    }

    fn get_ref(&self) -> PyResult<&Flat> {
        self.inner.as_ref().ok_or_else(|| PyRuntimeError::new_err("flat index is closed"))
    }

    fn parts(&mut self) -> PyResult<(&tokio::runtime::Runtime, &mut Flat)> {
        let index = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("flat index is closed"))?;
        Ok((&self.rt, index))
    }
}

#[pymethods]
impl PyFlatIndex {
    /// Builds a flat index of `base` (float32 or float16 [n, dim]); `metric` is "l2", "ip", or "cosine".
    #[staticmethod]
    #[pyo3(signature = (base, metric = "l2"))]
    fn build(py: Python<'_>, base: &Bound<'_, PyAny>, metric: &str) -> PyResult<Self> {
        let (metric, cosine) = parse_metric(metric)?;
        let (mut data, n, dim) = rows(base, None)?;
        if cosine {
            normalize_rows_in_place(&mut data, dim);
        }
        let base = Matrix { n, dim, data };
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
        let inner = py
            .detach(|| rt.block_on(Flat::build(base, metric)))
            .map_err(err)?;
        Ok(Self { inner: Some(inner), rt, cosine })
    }

    /// The `k` nearest neighbors of each query: (ids uint32 [nq, k], distances float32 [nq, k]), nearest first.
    #[pyo3(signature = (queries, k = 10))]
    fn search<'py>(
        &mut self,
        py: Python<'py>,
        queries: &Bound<'_, PyAny>,
        k: usize,
    ) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
        let cosine = self.cosine;
        let (rt, index) = self.parts()?;
        let dim = index.dim();
        if k == 0 {
            return Err(PyValueError::new_err("k must be positive"));
        }
        let (mut q, nq, _) = rows(queries, Some(dim))?;
        if cosine {
            normalize_rows_in_place(&mut q, dim);
        }
        let q = Arc::new(q);
        let hits = py
            .detach(|| rt.block_on(index.search_shared(q, k)))
            .map_err(err)?;
        pack_hits(py, &hits, nq, k, cosine)
    }

    /// Returns and resets accumulated search timing statistics.
    fn stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.get()?.take_stats();
        flat_stats_dict(py, s)
    }

    #[getter]
    fn dim(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.dim())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.len())
    }

    /// Releases the device.
    fn close(&mut self, py: Python<'_>) {
        let inner = self.inner.take();
        py.detach(|| drop(inner));
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<Bound<'_, PyAny>>,
        _exc_value: Option<Bound<'_, PyAny>>,
        _traceback: Option<Bound<'_, PyAny>>,
    ) {
        self.close(py);
    }
}

/// A served index: a device thread owns it and batches the searches of every Python thread that calls in
/// (the GIL is released while a call waits), so concurrent callers share device batches.
#[pyclass(name = "Server")]
struct PyServer {
    inner: Mutex<Option<furivs_kernels::ivf::Server>>,
    params: Mutex<Params>,
    rt: tokio::runtime::Runtime,
    cosine: bool,
}

impl PyServer {
    fn get(&self) -> PyResult<furivs_kernels::ivf::Server> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("server lock poisoned"))?
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("server is closed"))
    }

    fn start(
        py: Python<'_>,
        cosine: bool,
        open: impl FnOnce() -> std::pin::Pin<Box<dyn std::future::Future<Output = eyre::Result<Ivf>>>>
            + Send
            + 'static,
    ) -> PyResult<Self> {
        let initial_params = Arc::new(Mutex::new(Params::default()));
        let capture = initial_params.clone();
        let inner = py
            .detach(|| {
                furivs_kernels::ivf::Server::start(
                    move || {
                        Box::pin(async move {
                            let index = open().await?;
                            if let Ok(mut p) = capture.lock() {
                                *p = index.params().clone();
                            }
                            Ok(index)
                        })
                    },
                    0,
                )
            })
            .map_err(err)?;
        let params = initial_params
            .lock()
            .map(|p| p.clone())
            .unwrap_or_default();
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).build()?;
        Ok(Self { inner: Mutex::new(Some(inner)), params: Mutex::new(params), rt, cosine })
    }
}

#[pymethods]
impl PyServer {
    /// Serves an index file. Call `furivs.init()` first: the device thread takes the calling thread's cores.
    #[staticmethod]
    #[pyo3(signature = (path, cosine = false, auto_compact_overflow = 0))]
    fn load(py: Python<'_>, path: String, cosine: bool, auto_compact_overflow: usize) -> PyResult<Self> {
        let mismatch = Arc::new(AtomicBool::new(false));
        let flag = mismatch.clone();
        let params = Params { auto_compact_overflow, ..Params::default() };
        Self::start(py, cosine, move || {
            Box::pin(async move {
                let index = Ivf::load(path, &params).await?;
                if cosine && index.metric() != Metric::InnerProduct {
                    flag.store(true, Ordering::Release);
                    eyre::bail!(
                        "cosine=True requires an index built with metric='ip' or 'cosine'"
                    );
                }
                Ok(index)
            })
        })
        .map_err(|e| {
            if mismatch.load(Ordering::Acquire) {
                PyValueError::new_err(
                    "cosine=True requires an index built with metric='ip' or 'cosine'",
                )
            } else {
                e
            }
        })
    }

    /// Builds and serves an index of `base` (as `Index.build`).
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (base, metric = "l2", family = None, reserve = 0.0, clustering = "kmeans", epochs = None, train_batch = 0, nlist = 4096, auto_compact_overflow = 0))]
    fn build(
        py: Python<'_>,
        base: &Bound<'_, PyAny>,
        metric: &str,
        family: Option<&str>,
        reserve: f64,
        clustering: &str,
        epochs: Option<usize>,
        train_batch: usize,
        nlist: usize,
        auto_compact_overflow: usize,
    ) -> PyResult<Self> {
        let (metric, cosine) = parse_metric(metric)?;
        let params = build_params(nlist, reserve, clustering, epochs, train_batch, auto_compact_overflow)?;
        let (mut data, n, dim) = rows(base, None)?;
        if cosine {
            normalize_rows_in_place(&mut data, dim);
        }
        let family = parse_family(family, dim, n)?;
        Self::start(py, cosine, move || {
            Box::pin(async move {
                Ivf::build_with(family, &Matrix { n, dim, data }, metric, &params).await
            })
        })
    }

    /// Retrains on live vectors while preserving IDs and the next issued ID.
    #[pyo3(signature = (clustering = None, epochs = None, nlist = None))]
    fn rebuild(
        &self,
        py: Python<'_>,
        clustering: Option<&str>,
        epochs: Option<usize>,
        nlist: Option<usize>,
    ) -> PyResult<()> {
        let server = self.get()?;
        let next = if clustering.is_none() && epochs.is_none() && nlist.is_none() {
            None
        } else {
            let mut params = self
                .params
                .lock()
                .map_err(|_| PyRuntimeError::new_err("server params lock poisoned"))?
                .clone();
            apply_rebuild_params(&mut params, clustering, epochs, nlist)?;
            Some(params)
        };
        py.detach(|| self.rt.block_on(server.rebuild(next.clone())))
            .map_err(err)?;
        if let Some(params) = next {
            if let Ok(mut guard) = self.params.lock() {
                *guard = params;
            }
        }
        Ok(())
    }

    /// As `Index.search`; safe to call from many threads at once.
    #[pyo3(signature = (queries, k = 10, nprobe = 32, allow = None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        queries: &Bound<'_, PyAny>,
        k: usize,
        nprobe: usize,
        allow: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray2<f32>>)> {
        let server = self.get()?;
        let dim = server.dim();
        validate_rows_dim(queries, dim)?;
        let allow = parse_allow(allow)?;
        let (mut q, nq, _) = rows(queries, Some(dim))?;
        if self.cosine {
            normalize_rows_in_place(&mut q, dim);
        }
        let hits = py
            .detach(|| match allow {
                Some(f) => self.rt.block_on(server.search_filtered(q, k, nprobe, f)),
                None => self.rt.block_on(server.search(q, k, nprobe)),
            })
            .map_err(err)?;
        pack_hits(py, &hits, nq, k, self.cosine)
    }

    fn insert<'py>(
        &self,
        py: Python<'py>,
        vectors: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let server = self.get()?;
        let dim = server.dim();
        let (mut v, _, _) = rows(vectors, Some(dim))?;
        if self.cosine {
            normalize_rows_in_place(&mut v, dim);
        }
        let ids = py.detach(|| self.rt.block_on(server.insert(v))).map_err(err)?;
        Ok(PyArray1::from_vec(py, ids))
    }

    fn delete(&self, py: Python<'_>, ids: PyReadonlyArray1<'_, u32>) -> PyResult<usize> {
        let server = self.get()?;
        let ids = ids_vec(&ids);
        py.detach(|| self.rt.block_on(server.delete(ids))).map_err(err)
    }

    /// Returns and resets accumulated build/search timing statistics.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let server = self.get()?;
        let s = py.detach(|| self.rt.block_on(server.take_stats())).map_err(err)?;
        ivf_stats_dict(py, s)
    }

    /// Stops serving and releases the device once in-flight requests finish.
    fn close(&self, py: Python<'_>) {
        let inner = self.inner.lock().ok().and_then(|mut guard| guard.take());
        py.detach(|| drop(inner));
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<Bound<'_, PyAny>>,
        _exc_value: Option<Bound<'_, PyAny>>,
        _traceback: Option<Bound<'_, PyAny>>,
    ) {
        self.close(py);
    }

    #[getter]
    fn dim(&self) -> PyResult<usize> {
        Ok(self.get()?.dim())
    }
}

/// Gives the calling thread (which then drives the device) `device_cores` physical cores and the search pool
/// the rest. Call once, before building or loading an index.
#[pyfunction]
#[pyo3(signature = (device_cores = 2))]
fn init(device_cores: usize) -> PyResult<usize> {
    furivs_kernels::host::split_cores(device_cores).map_err(err)
}

#[pymodule]
fn furivs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Index>()?;
    m.add_class::<PyFilter>()?;
    m.add_class::<PyFlatIndex>()?;
    m.add_class::<PyServer>()?;
    m.add_function(wrap_pyfunction!(init, m)?)?;
    Ok(())
}

"""Build RaBitQ reference indexes for arbitrary input matrices."""

from rabitqlib import FinalAssignmentMode, HnswIndex, IvfIndex, RaBitQKMeans, SymqgIndex


def kmeans(base, nlist, metric, threads):
    km = RaBitQKMeans(base.shape[1], nlist, niter=10, num_threads=threads, spherical=metric == "ip",
                      seed=42, min_points_per_centroid=1, final_assignment=FinalAssignmentMode.Exact)
    km.train(base)
    return km


def build_index(base, method, bits, metric, threads, km=None):
    n, dim = base.shape
    if method == "ivf":
        index = IvfIndex(dim, n, len(km.centroids), bits, metric)
        index.build(base, km.centroids, km.assignments, num_threads=threads)
    elif method == "hnsw":
        index = HnswIndex(dim, n, 16, 200, bits, metric, random_seed=42)
        index.build(base, km.centroids, km.assignments, num_threads=threads)
    else:
        index = SymqgIndex(dim, 32, metric, bits)
        index.build(base, ef_construction=200, num_threads=threads, init="pipnn")
    return index

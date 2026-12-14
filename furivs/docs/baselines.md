# CPU baselines

RaBitQ-Library 0.7.1 (PyPI wheel), IVF 4096 clusters, RaBitQKMeans 10 iters seed 42.
Host: AMD EPYC 9354, 16 cores visible, 16 search threads.
Script: `benchmarks/rabitq_baseline.py`; raw records: `results/rabitq_<dataset>.jsonl`.
Operating point = smallest nprobe with Recall@10 >= 0.90. Batch/concurrency latencies are per call.
Concurrency = c client threads, each searching 1 query per call with 1 thread.

## Operating point

| Dataset | Bits | nprobe | R@10 | Full-set QPS | Batch 1 QPS / p95 | Batch 128 QPS / p95 | Best concurrency QPS / p95 | c=128 QPS / p95 | Build s (train + encode) |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| SIFT1M | 1+4 | 64 | 0.938 | 79k | 7.0k / 0.16 ms | 74k / 1.8 ms | 39k / 0.65 ms (c=16) | 28k / 7.2 ms | 8.2 + 0.5 |
| SIFT1M | 1+8 | 32 | 0.913 | 106k | 9.5k / 0.12 ms | 101k / 1.3 ms | 41k / 0.63 ms (c=16) | 29k / 5.6 ms | 8.2 + 2.3 |
| SIFT1M | raw | 32 | 0.915 | 102k | 9.4k / 0.12 ms | 96k / 1.4 ms | 42k / 0.60 ms (c=16) | 29k / 6.8 ms | 8.2 + 0.3 |
| GIST1M | 1+4 | 128 | 0.927 | 13k | 1.3k / 0.91 ms | 12k / 10.7 ms | 10k / 2.4 ms (c=16) | 7.5k / 4.1 ms | 32.8 + 3.7 |
| GIST1M | 1+8 | 128 | 0.948 | 13k | 1.4k / 0.88 ms | 12k / 10.4 ms | 11k / 1.9 ms (c=16) | 8.1k / 3.6 ms | 32.8 + 14.4 |
| GIST1M | raw | 128 | 0.949 | 14k | 1.5k / 0.75 ms | 13k / 10.4 ms | 11k / 2.0 ms (c=16) | 8.0k / 4.3 ms | 32.8 + 1.6 |
| DEEP10M | 1+4 | 32 | 0.917 | 31k | 2.8k / 0.47 ms | 29k / 4.5 ms | 21k / 1.2 ms (c=16) | 18k / 14.1 ms | 75.7 + 4.1 |
| DEEP10M | 1+8 | 16 | 0.907 | 49k | 4.5k / 0.29 ms | 46k / 2.9 ms | 29k / 0.84 ms (c=16) | 23k / 8.9 ms | 75.7 + 19.1 |
| DEEP10M | raw | 16 | 0.909 | 49k | 4.7k / 0.28 ms | 46k / 2.9 ms | 28k / 0.87 ms (c=16) | 23k / 8.8 ms | 75.7 + 2.0 |
| DEEP10M (16384 lists) | raw | 32 | 0.907 | 41k | 3.2k / 0.39 ms | 38k / 3.6 ms | 26k / 0.92 ms (c=16) | 20k / 10.5 ms | 290.6 + 1.8 |
| OpenAI-1536 (IP) | 1+4 | 64 | 0.916 | 12k | 1.3k / 0.80 ms | 11k / 11.6 ms | 9.0k / 2.9 ms (c=16) | 7.1k / 4.0 ms | 50.3 + 6.2 |
| OpenAI-1536 (IP) | 1+8 | 64 | 0.925 | 12k | 1.3k / 0.79 ms | 11k / 11.7 ms | 9.6k / 2.2 ms (c=16) | 7.3k / 4.2 ms | 50.3 + 26.1 |
| OpenAI-1536 (IP) | raw | 64 | 0.926 | 12k | 1.4k / 0.76 ms | 11k / 11.8 ms | 10k / 2.4 ms (c=16) | 7.6k / 4.0 ms | 50.3 + 2.3 |

DEEP10M with 16384 lists is slower than 4096 at 0.90 (41k vs 49k) and trains 4x longer, so 4096 stays the CPU bar.

## Graph indexes (strongest CPU)

Operating point = smallest ef in {16, 32, ..., 1024} with Recall@10 >= 0.90. The grid is coarse: GIST
SymphonyQG reaches 0.894-0.898 at ef=128, so a finer grid would put its 0.90 QPS near ~100k rather than ~65k.

| Dataset | Index | ef | R@10 | Full-set QPS | Batch 1 QPS / p95 | c=16 QPS / p95 | c=128 QPS / p95 | Build s |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| SIFT1M | SymphonyQG raw | 64 | 0.948 | 443k | 34k / 0.035 ms | 53k / 0.67 ms | 35k / 5.1 ms | 19.8 |
| SIFT1M | SymphonyQG 8-bit | 64 | 0.940 | 437k | 32k / 0.037 ms | 50k / 0.68 ms | 35k / 6.1 ms | 20.9 |
| SIFT1M | HNSW-RaBitQ 1+4 | 64 | 0.919 | 155k | 14k / 0.086 ms | 46k / 0.60 ms | 34k / 5.0 ms | 42.6 |
| SIFT1M | HNSW-RaBitQ 1+8 | 64 | 0.957 | 140k | 13k / 0.098 ms | 44k / 0.58 ms | 31k / 7.1 ms | 44.4 |
| GIST1M | SymphonyQG raw | 256 | 0.957 | 52k | 5.8k / 0.20 ms | 30k / 0.72 ms | 20k / 1.5 ms | 68.8 |
| GIST1M | SymphonyQG 8-bit | 256 | 0.951 | 65k | 6.3k / 0.19 ms | 32k / 0.66 ms | 21k / 1.4 ms | 70.0 |
| GIST1M | SymphonyQG 4-bit | 512 | 0.909 | 31k | 2.9k / 0.40 ms | 22k / 0.98 ms | 14k / 1.9 ms | 68.3 |
| GIST1M | HNSW-RaBitQ 1+4 | 512 | 0.927 | 17k | 1.7k / 0.72 ms | 12k / 1.9 ms | 8.6k / 3.7 ms | 181.6 |
| GIST1M | HNSW-RaBitQ 1+8 | 256 | 0.912 | 33k | 3.2k / 0.37 ms | 19k / 1.3 ms | 14k / 2.0 ms | 185.9 |
| DEEP10M | SymphonyQG raw | 128 | 0.940 | 213k | 17k / 0.069 ms | 49k / 0.60 ms | 34k / 4.6 ms | 229.9 |
| DEEP10M | SymphonyQG 8-bit | 128 | 0.931 | 218k | 17k / 0.069 ms | 48k / 0.59 ms | 33k / 5.1 ms | 245.0 |
| DEEP10M | HNSW-RaBitQ 1+4 | 256 | 0.912 | 42k | 3.7k / 0.32 ms | 26k / 0.92 ms | 22k / 10.3 ms | 482.4 |
| DEEP10M | HNSW-RaBitQ 1+8 | 64 | 0.903 | 109k | 10k / 0.12 ms | 43k / 0.56 ms | 29k / 7.4 ms | 497.4 |
| OpenAI-1536 (IP) | SymphonyQG raw | 32 | 0.910 | 208k | 23k / 0.056 ms | 42k / 0.64 ms | 25k / 0.84 ms | 101.1 |
| OpenAI-1536 (IP) | SymphonyQG 8-bit | 32 | 0.911 | 268k | 25k / 0.049 ms | 42k / 0.59 ms | 25k / 0.96 ms | 106.1 |
| OpenAI-1536 (IP) | SymphonyQG 4-bit | 64 | 0.904 | 147k | 14k / 0.094 ms | 43k / 0.55 ms | 25k / 0.80 ms | 106.0 |
| OpenAI-1536 (IP) | HNSW-RaBitQ 1+4 | 64 | 0.937 | 80k | 8.0k / 0.17 ms | 35k / 0.61 ms | 22k / 1.1 ms | 245.2 |
| OpenAI-1536 (IP) | HNSW-RaBitQ 1+8 | 32 | 0.907 | 109k | 11k / 0.12 ms | 37k / 0.66 ms | 24k / 0.77 ms | 253.5 |

DEEP10M SymphonyQG 4-bit never reaches 0.90 (it plateaus at 0.827), so it has no operating point.

## Strongest CPU per dataset (Recall@10 >= 0.90, full query set, 16 threads)

| Dataset | Index | QPS | Batch 1 p95 | Build s |
| --- | --- | ---: | ---: | ---: |
| SIFT1M | SymphonyQG raw, ef 64 | 443k | 0.035 ms | 19.8 |
| GIST1M | SymphonyQG 8-bit, ef 256 | 65k | 0.19 ms | 70.0 |
| DEEP10M | SymphonyQG 8-bit, ef 128 | 218k | 0.069 ms | 245.0 |
| OpenAI-1536 (IP) | SymphonyQG 8-bit, ef 32 | 268k | 0.049 ms | 106.1 |

## Recall vs nprobe

| Dataset | Bits | 16 | 32 | 64 | 128 | 256 | 512 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT1M | 1+4 | 0.813 | 0.894 | 0.938 | 0.955 | 0.959 | 0.960 |
| SIFT1M | 1+8 | 0.824 | 0.913 | 0.966 | 0.988 | 0.994 | 0.995 |
| SIFT1M | raw | 0.825 | 0.915 | 0.967 | 0.990 | 0.996 | 0.998 |
| GIST1M | 1+4 | | | 0.859 | 0.927 | 0.954 | 0.964 |
| GIST1M | 1+8 | | | 0.872 | 0.948 | 0.980 | 0.993 |
| GIST1M | raw | | | 0.873 | 0.949 | 0.982 | 0.995 |
| DEEP10M | 1+4 | 0.877 | 0.917 | 0.935 | 0.942 | 0.944 | 0.945 |
| DEEP10M | 1+8 | 0.907 | 0.956 | 0.980 | 0.990 | 0.993 | 0.994 |
| DEEP10M | raw | 0.909 | 0.958 | 0.983 | 0.993 | 0.997 | 0.998 |
| OpenAI-1536 | 1+4 | 0.828 | 0.877 | 0.916 | 0.945 | 0.964 | 0.975 |
| OpenAI-1536 | 1+8 | 0.833 | 0.885 | 0.925 | 0.956 | 0.977 | 0.990 |
| OpenAI-1536 | raw | 0.833 | 0.885 | 0.926 | 0.957 | 0.977 | 0.991 |

## Notes

- CPU throughput saturates at c=16 (= visible cores); c=64/128 only queue, raising p95.
- Concurrency numbers understate the CPU: SymphonyQG on SIFT does 34k QPS on 1 thread but only 53k with 16
  concurrent Python clients (1.5x for 16x threads), which points at GIL contention in the Python wrapper.
  Re-measure concurrency with a native (C++) client before claiming a win in that scenario.
- GIST recall matches RaBitQ-Library's published numbers (e.g. 1+4 @128: 0.927 vs 0.928); OpenAI-1536 too
  (1+4 @64: 0.916 vs 0.916).
- SymphonyQG is the strongest CPU index on every dataset, 2-5x the best IVF.
- DEEP10M IVF 1+4 @16384, batch 16 measured 2.7k QPS (vs 26k at batch 1024); treat it as an outlier.

# GPU baseline: RTX PRO 6000 Blackwell Server Edition (cuVS 26.10.0, measured 2026-11-20)

Direct measurements on an idle NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, 600 W TDP) using `benchmarks/cuvs_bench.py`:
end-to-end timing (H2D query transfer + cuVS search + D2H readback), `nlist=4096`, and live `nvidia-smi`
board power polling during the E2E search passes.

### GIST1M (`B=8192, R=40`)

| Index | nprobe | R@10 | E2E QPS | Avg Power (W) | QPS/W |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ivf_flat(f32)` | 72 | 0.8705 | 20,772 | 322.9 | 64.3 |
| `ivf_flat(f16)` | 96 | 0.8867 | 33,091 | 338.2 | 97.9 |
| `ivf_flat(int8)` | 72 | 0.8528 | 103,908 | 307.1 | 338.3 |
| `ivf_flat(int8)` | 96 | 0.8888 | 79,397 | 316.9 | 250.6 |
| `ivf_pq(8-bit)` | 72 | 0.8266 | 11,267 | 367.9 | 30.6 |

### DBpedia-1536 (`np=48, B=4096, R=10`)

| Index | nprobe | R@10 | E2E QPS | Avg Power (W) | QPS/W |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ivf_flat(f32)` | 48 | 0.9038 | 21,866 | 251.2 | 87.0 |
| `ivf_flat(f16)` | 48 | 0.8800 | 51,415 | 250.3 | 205.4 |
| `ivf_flat(int8)` | 48 | 0.8955 | 80,909 | 290.2 | 278.8 |
| `ivf_pq(8-bit)` | 48 | 0.8882 | 13,596 | 340.6 | 39.9 |
| `ivf_pq(8-bit)` | 96 | 0.9234 | 6,947 | 388.4 | 17.9 |

### Fairness notes

- **Same-precision comparison**: `furivs` scans 8-bit (`i8`) or 4-bit (`e2m1`) device codes and reranks top
  candidates in FP32 on the host. Comparing against `ivf_flat(int8)` is the closest same-precision GPU baseline;
  `ivf_flat(f32)` moves 4x more base bytes per probed list, while `ivf_pq(8-bit)` pays LUT overhead.
- **System power accounting**: `furivs` performs query routing and exact FP32 reranking on host CPU threads.
  Add a conservative ~45-50 W host CPU allocation to RNGD board power when comparing total-system QPS/W against
  GPU-resident cuVS runs.
- **Workload regime**: on higher-dimensional large-batch workloads (960d GIST1M, 1536d DBpedia), RNGD's systolic/SRAM
  reuse pulls well ahead of `ivf_flat(int8)` in both raw QPS and QPS/W (e.g., GIST1M ~300k QPS on RNGD vs 79k-104k QPS
  on Blackwell `ivf_flat(int8)`).

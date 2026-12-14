# RNGD results

> **Note:** Sections 1–4 below record the historical `2026-10-28` (`furiosa-opt 0.9.0`) baseline. Section 5 (`2026-11-19/20`) contains the current `furiosa-opt 0.10.0` measurement set.

`furivs_kernels::ivf` on one Furiosa RNGD (`furiosa-opt 0.9.0` for the baseline sections below). Host: AMD EPYC 9354 container, 8 physical cores
with SMT (2 cores drive the device, 12 threads search), the same machine as the CPU baselines. Index: IVF with 4096
lists (device k-means on a 256k sample, 10 iterations), 8-bit codes (global scale, clipped at the 99.9th
percentile), on-device top-k per list, exact f32 rerank of 20 candidates on the host. Measurement script:
`scripts/rngd_results.sh`; API in [docs/api.md](api.md).

Protocol: one untimed warmup pass, QPS = median of 3 passes, recall vs the supplied ground truth, operating
point = smallest nprobe with R@10 >= 0.90. "Steady state" repeats the query set 10x (no dedup) so that a run
holds many device batches, as the GPU baselines' batch-10k runs do; "plain" is one pass over the query set.

## Board power (R@10 >= 0.90)

RNGD board power measured from its hwmon sensor during 12 s of sustained search (`ivf_bench` with `POWER=1`;
idle 38 W). RNGD's host side (routing and exact rerank on 8 of the host's cores) isn't in the board figure; at
the measured host load (8-11 busy hardware threads, ~4.4 W each) that is ~+45-50 W, shown as "with host".

| Dataset | RNGD QPS | RNGD board W | RNGD QPS/W | with host (~+45-50 W, measured host load) |
| --- | ---: | ---: | ---: | ---: |
| SIFT1M | 770k | 63 | 12.2k | 6.7k |
| GIST1M (`gist:huge`) | 300k-304k | 98 | 3.1k | 2.1k |
| OpenAI-1536 | 198k (1M base) | 95 | 2.1k | 1.4k |
| DEEP10M | 401k-425k | 80 | 5.3k | 3.5k |

Sustained figures (2026-10-30: launch pipelining, per-family probe lookahead, DEEP's group pre-pass).

## Throughput at R@10 >= 0.90

| Dataset | nprobe | R@10 | Plain QPS | Steady-state QPS | Best CPU (SymphonyQG) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIFT1M | 28 | 0.906 | - | 712k-791k | 443k |
| GIST1M (`gist:big`) | 72 | 0.902 | 80k | 239k-249k | 65k |
| GIST1M (`gist:huge`, 8192) | 72 | 0.902 | 72k | 305k-313k (300k-304k sustained) | 65k |
| DEEP10M | 16 | 0.906 | 253k | 381k-423k | 218k |
| OpenAI-1536 (`dbpedia`) | 48 | 0.908 | 74k | 102k | 268k |
| OpenAI-1536 (`dbpedia:big`) | 48 | 0.908 | 71k | 197k | 268k |

Steady-state ranges span runs on the shared eval host (GIST and OpenAI with `REPEAT=40`, the others `REPEAT=10`). SIFT and DEEP10M use the 8-bit coarse probe (added after
the initial 2026-10-28 full run; plain DEEP10M is from that run).

- Ahead of the strongest CPU index on SIFT, GIST and DEEP10M; behind it on OpenAI.
- Build (k-means on the device, encode, upload): SIFT 2.6 s, GIST 6.2-7.7 s, DEEP10M 9.7 s, OpenAI 9.9 s (CPU IVF
  8.5-77.7 s, SymphonyQG 19.8-245 s). Loading a saved index: 0.5 s, 1.3 s, 1.5 s, 2.1 s.

Recall vs nprobe (plain query set):

| Dataset | | | | |
| --- | --- | --- | --- | --- |
| SIFT1M | 16: 0.832 | 24: 0.889 | 32: 0.920 | 48: 0.955 |
| GIST1M | 64: 0.894 | 96: 0.936 | 128: 0.956 | 192: 0.977 |
| DEEP10M | 8: 0.825 | 16: 0.908 | 24: 0.941 | 32: 0.958 |
| OpenAI-1536 | 32: 0.879 | 48: 0.908 | 64: 0.924 | 96: 0.943 |

## Latency and concurrency

Concurrent clients through `ivf::Server` (closed loop, one query per client in flight, dynamic batching):

| Clients | SIFT1M (nprobe 32) | GIST1M (96) | DEEP10M (16) | OpenAI (48) |
| ---: | --- | --- | --- | --- |
| 1 | 3.3k QPS, p50 0.30 / p95 0.32 ms | 1.4k, 0.68 / 0.71 | 3.2k, 0.31 / 0.33 | 1.5k, 0.66 / 0.69 |
| 4 | 8.8k, 0.45 / 0.48 | 3.7k, 1.07 / 1.12 | 7.6k, 0.51 / 0.54 | 3.3k, 1.23 / 1.26 |
| 16 | 23.5k, 0.67 / 0.80 | 6.7k, 2.38 / 2.47 | 13.8k, 1.13 / 1.26 | 6.6k, 2.47 / 2.63 |
| 64 | 40.3k, 1.57 / 1.71 | 14.2k, 4.22 / 4.53 | 20.1k, 3.17 / 3.33 | 11.6k, 5.18 / 5.86 |
| 128 | 49.7k, 2.49 / 2.74 | 17.5k, 6.61 / 7.18 | 20.5k, 6.05 / 7.35 | 14.3k, 8.20 / 9.34 |

CPU for comparison (SymphonyQG): batch-1 p95 0.035-0.20 ms; 16 clients 30-53k QPS at p95 0.6-0.7 ms.

## Where the time goes

- Large batches: SIFT and GIST are host-bound (routing and rerank on 12 threads); DEEP10M and OpenAI are
  device-bound in the list scan. The scan kernel is neither compute- nor bandwidth-bound: in its static schedule
  90% of the timeline waits on dependencies (SIFT: query gathers 31%, base gathers 30%, the 9 serial rank passes
  of the on-device top-k 22%, contraction 5%); the device trace (`FURIOSA_OPT_PROFILE=trace`) agrees.
- Small batches: one call is ~0.3 ms on SIFT (host coarse probe, one small launch, readback, rerank) and ~0.65 ms
  at 960-1536 dimensions, where the scan of 48-96 lists dominates.

## Variants

- 4-bit codes (`dbpedia:q4`, e2m1 base decoded to f8 by the fetch table lookup): same recall, OpenAI 80-85k vs
  73.5k QPS plain; the scan isn't halved (gather -> decode -> contract serializes). Simulated recall holds on
  SIFT (with 50 rerank candidates) and GIST.
- Filtered search (on-device allow-list): docs/api.md.

## 2026-11-19/20 Optimization & High-Dim Update (1x RNGD)

Verified BEFORE vs AFTER measurements on 1x Furiosa RNGD (`furiosa-opt` 0.10.0):

| Workload / Profile | Setting | Before | After | R@10 | Notes |
| --- | --- | --- | --- | ---: | --- |
| SIFT1M `D128Q4096` | `np=32, R=10` | 745k QPS | **794,945 QPS** | 0.9202 | load 1.0s -> 0.8s |
| SIFT1M `D128Q8192` | `np=28, R=10`, rerank 20 | - | **834,017 QPS** | 0.9064 | new 8192-batch profile |
| SIFT1M `D128Q8192` | `np=28, R=10`, rerank 14 | - | **856,939 QPS** | 0.9058 | pure device capacity 1.15M QPS |
| SIFT1M `DEVICE_RERANK=1` | 8x diagonal output | - | **762,486 QPS** | 0.9202 | `[T, UT, C, L]` diagonal output |
| SIFT1M `TiledCoarse` | `np=512` | 22,680 QPS | **33,131 QPS** | 0.9981 | +46.1%, double-buffered pipeline |
| GIST1M `D960Q4096` | `np=72, R=10` | 218k QPS | **248,360 QPS** | 0.9018 | load 6.5s -> 4.0s |
| GIST1M `D960Q8192` | `np=72, R=40` | 293.7k QPS | **298,537-300,566 QPS** | 0.9018 | p95 124.9 -> 113.7 ms; load 12.2s -> 3.5-3.8s |
| SIFT1M `CLUSTERING=emeans` | search + train | 615k QPS | **669,640 QPS** | 0.9235 | route/upload 0.112s -> **0.066s**, revival 0.012s -> **0.006s** |

### High-dim synthetic (`vdb_bench.py`, `float16`, `cosine`, `nlist=64`, `np=16`)

| Profile | Base size | QPS |
| --- | ---: | ---: |
| `D768Q1024` | 20k | 55.6k |
| `D3072Q1024Q4` | 10k | 10.4k |
| `D4096Q1024Q4` | 10k | 7.8k |

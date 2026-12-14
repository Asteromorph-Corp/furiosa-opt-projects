# furiosa-opt-projects

**Vector search and protein structure prediction on FuriosaAI RNGD, written in `furiosa-opt`.**

> [!NOTE]
> Research code: interfaces and results may change. Figures reflect the kernels in this repository, not FuriosaAI's
> official software stack.

Each project runs on one [**RNGD**](https://furiosa.ai/rngd) NPU and is built with
[`furiosa-opt`](https://github.com/furiosa-ai/furiosa-opt) 0.10.0. Both were developed using our RNGD kernel agent
model, [`Asteromorph/rngd-kernel-agent-qwen3.8-27b`](https://huggingface.co/Asteromorph/rngd-kernel-agent-qwen3.8-27b).

| Project | What it does | Highlights (1× RNGD vs. 1× RTX PRO 6000 Blackwell) |
| --- | --- | --- |
| [`furivs`](furivs/) | IVF vector search (Rust + Python) | **2.5–3.8×** QPS and **7.9–12×** QPS/W vs. [cuVS](https://github.com/rapidsai/cuvs) `ivf_flat(int8)` |
| [`furiboltz2`](furiboltz2/) | [Boltz-2](https://github.com/jwohlwend/boltz) 2.2.1 structure and affinity prediction, whole network on the NPU | **2.0–5.0×** less energy per prediction than upstream Boltz-2 on the GPU |

> **Benchmark conditions:** one RNGD (**180 W TDP**) vs. one RTX PRO 6000 Blackwell (**600 W TDP**). `furivs` uses the
> same datasets (GIST1M, OpenAI-1536) and IVF layout at Recall@10 ≥ 0.90 (board power only). See each project's README
> for full results and build steps.

```python
import furivs
furivs.init()
with furivs.Index.build(base, metric="cosine") as index:
    ids, dists = index.search(queries, k=10, nprobe=32)
```

## Requirements

- A host with an RNGD card ([developer docs](https://developer.furiosa.ai)).
- [`cargo-furiosa-opt`](https://github.com/furiosa-ai/furiosa-opt) 0.10.0 and the toolchain specified in each `rust-toolchain.toml`.
- For `furivs`: Python 3.9 or later with NumPy.
- For `furiboltz2`: Python 3.12 with `boltz` 2.2.1 ([pinned versions](furiboltz2/docs/python-requirements.txt)) and the Boltz-2 checkpoints.

## See also

- [`Asteromorph/rngd-kernel-agent-qwen3.8-27b`](https://huggingface.co/Asteromorph/rngd-kernel-agent-qwen3.8-27b):
  the RNGD kernel agent model that helped develop these libraries.
- [`furiosa-opt-models`](https://github.com/furiosa-ai/furiosa-opt-models): FuriosaAI's RNGD model stack; these
  libraries follow its module patterns.

## License

[MIT](LICENSE) © 2026 Asteromorph Inc. The `furiosa-opt` crates (Apache-2.0), [Boltz](https://github.com/jwohlwend/boltz) (MIT),
and the Boltz-2 checkpoints are not included.

## Acknowledgement

This work was supported by MSIT and NIPA of Korea through the Advanced GPU Utilization Support Program (project no. 02-26-01-0403).
본 결과물은 과학기술정보통신부와 정보통신산업진흥원(NIPA)의 「첨단 GPU 활용 지원 사업」(접수번호 02-26-01-0403)의 지원을 받아 개발되었습니다.

We thank FuriosaAI for providing a dedicated RNGD environment, shared scoring and `furiosa-opt` development
environments, and technical materials.

---

Developed by Asteromorph Inc. Not an official FuriosaAI product.

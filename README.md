# Hi, I'm SummerInMarch 👋

CS Undergraduate @ Shandong University (2028) · Focusing on **LLM Inference Optimization & AI Infra** (CUDA / Triton / C++20 / Distributed Serving).

## Featured Projects

| Repository | Scope | Highlights | Hardware / Verification |
| :--- | :--- | :--- | :--- |
| **[qwen-paged-llm-engine](https://github.com/SummerInMarch/qwen-paged-llm-engine)** | Single-GPU Inference Engine | Continuous Batching, Chunked Prefill, Paged KV (`3.09×` capacity, `1.43×` throughput), Prefix Caching (`7.39×` TTFT), Triton store kernel (`1.74×`), C++20 `BlockAllocator` (`1.5–2.1×` multi-block CPU ablation) | RTX 4090 48GB (14B) · RTX 4060 · CI `ASan+UBSan` |
| **[gqa-decode-attention-cuda](https://github.com/SummerInMarch/gqa-decode-attention-cuda)** | Custom CUDA / Triton Kernels | 8-lane/16B vectorized CUDA C++, Split-KV Online Softmax, Triton SIMT & Tensor Core (`2.316×` Graph vs SDPA, `1.416×` end-to-end incl. fallback) | RTX 4060 (SM89) · Colab Linux **`compute-sanitizer` 0 errors** |
| **[qwen-tensor-parallel-inference](https://github.com/SummerInMarch/qwen-tensor-parallel-inference)** | Multi-GPU Tensor Parallel | Qwen2.5 GQA KV sharding, CPU Gloo barrier, `CommProfiler`; 32B `TP=4` cuts per-GPU VRAM `-45.9%` (`+53.4%` throughput at `B=16`) & quantifies PCIe/NUMA `comm_ratio` | 8×RTX 4090 (dual NUMA) · CI CPU Gloo |
| **[qwen-pd-disaggregation-engine](https://github.com/SummerInMarch/qwen-pd-disaggregation-engine)** | 1P1D PD Disaggregation | Gloo non-blocking `irecv` backpressure + NCCL P2P KV transfer (`18.85 GB/s`); short-request `TPOT p99` `41.4 ms` (`-90.7%` vs co-located no-chunk) | 2×RTX 4090 · CI CPU Gloo |
| **[cost-aware-speculative-decoding](https://github.com/SummerInMarch/cost-aware-speculative-decoding)** | Speculative Decoding (Research) | Fixed-KV CUDA Graph runtime, cost-aware gating policy, batched path & failure-boundary ablations | RTX 4060 8GB |

## Engineering Principles

- **Fair baselines & honest boundaries**: interleaved timing, exact greedy token parity, explicit trade-offs and negative results (e.g., no-NVLink `TP=2` overhead, eager launch bottleneck, Python fallback notes).
- **Reproducible artifacts**: pinned configs, raw JSON/CSV benchmarks, sanitizer logs, and automated CPU/ASan CI workflows.

## Tech Stack

`C++20` · `CUDA C++` · `Triton` · `PyTorch` · `NCCL / Gloo` · `pybind11` · `CMake` · `ASan / UBSan` · `compute-sanitizer` · `TensorRT`

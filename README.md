# Hi, I'm SummerInMarch 👋

CS Undergraduate @ Shandong University (2028) · Focusing on **LLM Inference Optimization & AI Infra** (CUDA / Triton / C++20 / Distributed Serving).

## Featured Projects

| Repository | Scope | Highlights | Hardware / Verification |
| :--- | :--- | :--- | :--- |
| **[qwen-paged-llm-engine](https://github.com/SummerInMarch/qwen-paged-llm-engine)** | Single-GPU Inference Engine | Continuous Batching, Chunked Prefill, Paged KV (`3.09×` capacity, `1.43×` throughput), Prefix Caching (`7.39×` TTFT), Triton store kernel (`1.74×`), C++20 `kv_pool_cpp.so` (`1.81×` p50 / `2.06×` p99 on A100), same-GPU `vLLM v0.36.0` baseline (`243.2` vs `562.6 tok/s` at `B=16`, `39%–43%` of vLLM V1) | A100-SXM4-40GB (14B vs vLLM) · RTX 4090 48GB (14B) · RTX 4060 · CI `ASan+UBSan` |
| **[gqa-decode-attention-cuda](https://github.com/SummerInMarch/gqa-decode-attention-cuda)** | Custom CUDA / Triton Kernels | 8-lane/16B vectorized CUDA C++, Split-KV Online Softmax, Triton SIMT & Tensor Core (`1.776×` geomean vs SDPA on A100, Qwen2.5-7B `T=8191` `87.7%` HBM2 BW, 14B `T=4095/8191` `71.8%/76.4%` BW; `FlashInfer` `single_decode` `g∈{1,4,8}` comparison; `ncu`: `Block Limit Registers=3` → `35.5%` occupancy; `2.316×` Graph vs SDPA on 4060) | A100-SXM4-40GB (SM80) · RTX 4060 (SM89) · `compute-sanitizer` 0 errors · `ncu` |
| **[qwen-tensor-parallel-inference](https://github.com/SummerInMarch/qwen-tensor-parallel-inference)** | Multi-GPU Tensor Parallel | Qwen2.5 GQA KV sharding, CPU Gloo barrier, `CommProfiler`; 32B `TP=4` cuts per-GPU VRAM `-45.9%` (`+53.4%` throughput at `B=16`) & quantifies PCIe/NUMA `comm_ratio` | 8×RTX 4090 (dual NUMA) · CI CPU Gloo |
| **[qwen-pd-disaggregation-engine](https://github.com/SummerInMarch/qwen-pd-disaggregation-engine)** | 1P1D PD Disaggregation | Gloo non-blocking `irecv` backpressure + NCCL P2P KV transfer (`18.85 GB/s`); short-request `TPOT p99` `41.4 ms` (`-90.7%` vs co-located no-chunk) | 2×RTX 4090 · CI CPU Gloo |
| **[cost-aware-speculative-decoding](https://github.com/SummerInMarch/cost-aware-speculative-decoding)** | Speculative Decoding (Research) | Fixed-KV CUDA Graph runtime, cost-aware gating policy, batched path & failure-boundary ablations | RTX 4060 8GB |

## Engineering Principles

- **Fair baselines & honest boundaries**: interleaved timing, exact greedy token parity, explicit trade-offs and negative results (e.g., no-NVLink `TP=2` overhead, eager launch bottleneck, Python fallback notes).
- **Reproducible artifacts**: pinned configs, raw JSON/CSV benchmarks, sanitizer logs, and automated CPU/ASan CI workflows.

## Tech Stack

`C++20` · `CUDA C++` · `Triton` · `PyTorch` · `vLLM` · `FlashInfer` · `NCCL / Gloo` · `pybind11` · `CMake` · `ASan / UBSan` · `compute-sanitizer` · `Nsight Compute (ncu)` · `TensorRT`

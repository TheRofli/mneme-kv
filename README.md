<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv — Zero-Training Sparse KV-Cache Engine for CPU + RAM + NVMe SSD" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/VERSION-v2.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Version v2.0" />
  <img src="https://img.shields.io/badge/RULER%2016K--32K-100%25%20(15%2F15)-18D860?style=for-the-badge&labelColor=111015" alt="100% RULER 16K-32K" />
  <img src="https://img.shields.io/badge/TESTS-12%2F12%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="12/12 Tests Pass" />
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(CPU%20ONLY)-FF5722?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>Long-context LLM &amp; MoE inference (16K–256K tokens) on CPU with 5×–9× less KV RAM — zero training, Q8_0 Sparse-V AVX2 kernels, native QSA hybrid offloading, and 100% RULER retrieval.</b>
</p>

---

### What's New in `v2.0`

- **Calibrated `Quest alpha=0.25` + 1-Hop `(b+1)` Successor Co-Fetch:** Replaces `v1.x`'s aggressive `alpha=1.0` min/max envelope with radius-weighted scoring (`q·center + 0.25·|q|·half_width`) and contiguous `(b+1)` boundary co-fetching — fixing `v1.x`'s **`0%` `16K MK-NIAH`** and **`40%` `32K CWE-top5`** failures to **`100.0%` across all 4 RULER task families** (`S-NIAH`, `MK-NIAH`, `VT-4hop`, `CWE-top5`).
- **`Q8_0` KV Page Storage + `Sparse-V` Skip (`1.88×` smaller RAM & NVMe):** Group-32 `Q8_0` KV pages (`36 KiB` vs `64 KiB`, **`-44%` NVMe writes**) paired with AVX2 `_mm256_maddubs_epi16` K-dot and `Sparse-V` dequant skip (`diff ≤ -13.8f`) — beating even `FP16` by **`+6–26%`** on live CPU decode (up to **`8.22×`** vs Dense FP16 at `64K`, avoiding stock `llama.cpp`'s `q8_0` flash-attention CPU regression!).
- **Live Cross-Step Async NVMe Prefetch + R/W Isolation:** Automatically prefetches evicted active pages and 1-hop `(p+1, p-1)` neighbors of layer `L+1` during layer `L`'s FFN/MoE (`pf_rd = 1,059–2,659` live in `llama.cpp`), draining in-flight reads before any eviction write (`0` read/write contention).
- **Native QSA External-Index NVMe Offloading (`mneme_kv_step_batch_qsa_fp32`):** First-class support for modern hybrid DeltaNet + Query-Aware Sparse Attention architectures (`Qwen4-35B-A3B`, `10` QSA layers, `head_dim=256`, `64 RoPE + 192 NoPE`) using density-ranked page selection — **`92.7–95.0%` RAM hit rate**, **`+8–10%` faster decode** at 16K, and **`100.0%` RULER parity** (`4/4` families) with Stock QSA FP16.

<p align="center">
  <img src="assets/pipeline.svg" alt="Quest alpha=0.25 + (b+1) -> 20% RAM / 80% NVMe Q8_0 -> 8-Core AVX2 Sparse-V GQA" width="100%" />
</p>

---

### Live End-to-End Benchmarks (`llama.cpp` + `TheRofli/mnemonic v6.0`)

Measured live on **AMD Ryzen 7 5800XT** (Dual-Channel DDR4-3200, pure CPU, no GPU) + **Samsung SSD 970 EVO Plus 1TB NVMe** (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`). Full tables, raw JSON logs, and reproduction scripts live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** and **[experiments/v2_live_benchmarks/](experiments/v2_live_benchmarks/)**.

#### 1. Live `llama.cpp` Speed & Memory (`MiniCPM5-15B-A2.5B` & `Qwen4-35B-A3B` Native QSA)

| Model & Context | Engine / KV Mode | Prefill (`t/s`) | Decode (`tok/s`) | Peak RAM WS | NVMe Cache Telemetry | Strict NIAH |
|---|---|---:|---:|---:|---|---:|
| **MiniCPM5 `16K`** | Stock `llama.cpp` `FP16` KV | `66.8` | `5.70` | `8.28 GiB` | — | `PASS` |
| **MiniCPM5 `16K`** | Stock `llama.cpp` `Q8_0` KV (`-fa on`) | `20.6` | `4.40` | `8.08 GiB` | *(130 UI drops, 73 ms spike)* | `PASS` |
| **MiniCPM5 `16K`** | **`mneme-kv v2.0 Q8_0`** (`20/80` NVMe) | **`77.4` (`3.76×` vs Q8)** | **`11.50` (`2.02×` / `2.61×`)** | **`7.90 GiB`** | `hit 87.8%, pf 1,059, io 237 ms` | **`PASS`** |
| **MiniCPM5 `32K`** | Stock `llama.cpp` `FP16` KV | `42.7` | `3.10` | `8.73 GiB` | — | `PASS` |
| **MiniCPM5 `32K`** | **`mneme-kv v2.0 FP16`** (`20/80` NVMe) | **`56.7` (`+32.8%`)** | **`8.60` (`2.77×`)** | `8.04 GiB` | `hit 84.5%, pf 1,132, io 709 ms` | **`PASS`** |
| **MiniCPM5 `32K`** | **`mneme-kv v2.0 Q8_0`** (`20/80` NVMe) | **`56.1` (`+31.4%`)** | **`9.10` (`2.94×`!)** | **`7.98 GiB`** | `hit 84.6%, pf 1,129, io 673 ms` | **`PASS`** |
| **MiniCPM5 `32K` + MoE-SSD** | **`mnemonic 4600M + mneme-kv v2.0 Q8_0`** | **`47.5` (`+11%` vs Full-RAM!)** | **`6.10` (`1.97×` vs Stock!)** | **`5.65 GiB` (`-3.08 GiB`!)** | `hit 84.6%, pf 1,129, io 720 ms` | **`PASS`** |
| **Qwen4-35B `16K` QSA** | Stock `Qwen4 QSA FP16` (`4250M` MoE-SSD) | `44.6` | `5.00` | `7.10 GiB` | — | `PASS` |
| **Qwen4-35B `16K` QSA** | **`mneme-kv v2.0 Native QSA Q8_0`** (`25/75`) | `41.7` | **`5.50` (`+10.0%`)** | **`6.84 GiB`** | `hit 95.0%, pf 540, io 101 ms` | **`PASS`** |
| **Qwen4-35B `32K` QSA** | Stock `Qwen4 QSA FP16` (`4250M` MoE-SSD) | `42.2` | `6.00` | `7.51 GiB` | — | `PASS` |
| **Qwen4-35B `32K` QSA** | **`mneme-kv v2.0 Native QSA Q8_0`** (`20/80`) | `41.3` | `5.50` | **`6.98 GiB` (`-0.53 GiB`)** | `hit 92.7%, pf 1,620, io 320 ms` | *(`100%` 16K RULER)* |

#### 2. Real End-to-End `16K–32K` RULER Evaluation (`S-NIAH`, `MK-NIAH`, `VT-4hop`, `CWE-top5`)

| Model & Context | KV Mode | `S-NIAH` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **RULER Avg** | Decode Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM5 `16K`** | Stock `Dense FP16` | `1.00` | `1.00` | `1.00` | `1.00` | **`100.0%`** | `7.4–7.7 tok/s` |
| **MiniCPM5 `16K`** | `mneme-kv v1.x` (`alpha=1.0, no co-fetch`) | `1.00` | **`0.00`** *(FAIL)* | `1.00` *(3-hop)* | `1.00` | `75.0%` | `14.8–15.3 tok/s` |
| **MiniCPM5 `16K`** | **`mneme-kv v2.0 FP16`** (`alpha=0.25 + b+1`) | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`12.0–13.8 tok/s`** |
| **MiniCPM5 `16K`** | **`mneme-kv v2.0 Q8_0`** (`alpha=0.25 + b+1`) | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`12.4–13.4 tok/s`** |
| **Qwen4-35B `16K`** | Stock `Qwen4 QSA FP16` | `1.00` | `1.00` | `1.00` | `1.00` | **`100.0%`** | `5.9–6.8 tok/s` |
| **Qwen4-35B `16K`** | **`mneme-kv v2.0 Native QSA Q8_0`** (`25/75`) | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`6.4–6.9 tok/s`** |
| **MiniCPM5 `32K`** | Stock `Dense FP16` | `1.00` | `1.00` | `1.00` | `1.00` | **`100.0%`** | `4.7 tok/s` |
| **MiniCPM5 `32K`** | `mneme-kv v1.x` (`alpha=1.0, no co-fetch`) | `1.00` | `1.00` | `1.00` *(3-hop)* | **`0.40`** *(FAIL)* | `85.0%` | `12.1–13.0 tok/s` |
| **MiniCPM5 `32K`** | **`mneme-kv v2.0 Q8_0`** (`alpha=0.25 + b+1`) | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`10.6–10.9 tok/s` (`2.3×`)** |

#### 3. Standalone Kernel Microbenchmark (`bench_mneme_kv.exe`, 28Q / 4KV / d=128, 8T AVX2)

| Context | FP16 Dense (1L) | FP16 Sparse 12.5% (1L) | **`Q8_0 Sparse-V 12.5%` (1L)** | Speedup vs Dense |
|---|---:|---:|---:|---:|
| `8,192` | `1,300.8 µs` | `359.1 µs` (`3.62×`) | **`286.5 µs`** | **`4.54×`** (`1.88×` less RAM) |
| `32,768` | `8,818.5 µs` | `1,285.8 µs` (`6.86×`) | **`1,197.7 µs`** | **`7.36×`** (`1.88×` less RAM) |
| `65,536` | `19,677.8 µs` | `2,742.2 µs` (`7.18×`) | **`2,392.7 µs`** | **`8.22×`** (`1.88×` less RAM) |

---

### Quickstart

#### Build & Verify (`12/12` Unit Tests PASS, `/W4` Zero Warnings)

```powershell
# Windows (MSVC 2022, /O2 /arch:AVX2 /W4)
cmake -S . -B build -A x64
cmake --build build --config Release --parallel 8
ctest --test-dir build -C Release --output-on-failure

# Run live Pure-RAM (8K-64K FP16 vs Q8_0) + Hybrid 20/80 NVMe benchmark
.\build\Release\bench_mneme_kv.exe
```

```bash
# Linux / macOS (GCC / Clang, -O3 -mavx2 -mfma -mf16c)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

#### C99 ABI ([`include/mneme_kv/mneme_kv.h`](include/mneme_kv/mneme_kv.h))

```c
#include "mneme_kv/mneme_kv.h"

mneme_kv_config_t cfg;
mneme_kv_default_config(&cfg);           // v2.0 defaults: alpha=0.25, (b+1) co-fetch, cross-step PF, AUTO LRU/S3-FIFO
cfg.kv_quant_mode  = MNEME_KV_QUANT_Q8_0; // 1.88x smaller RAM & NVMe + Sparse-V AVX2 skip
cfg.nvme_slab_path = "D:\\kv_slab.bin";   // or NULL + cfg.ram_fraction = 1.0f for Pure-RAM
mneme_kv_handle_t* kv = mneme_kv_create(&cfg);

// Standard GQA/MHA (llama.cpp / chat servers) — auto cross-step async NVMe prefetch:
mneme_kv_step_batch_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048);

// Hybrid QSA external-index architectures (e.g. Qwen4-35B-A3B):
mneme_kv_step_batch_qsa_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, sel_cells, n_sel);

mneme_kv_destroy(kv);
```

---

### Repository Map

```text
mneme-kv/
├── CMakeLists.txt                       # Static (.lib/.a), shared (.dll/.so), 12 unit tests, & bench
├── include/mneme_kv/
│   ├── mneme_kv.h                       # Pure C99 ABI (GQA + Native QSA + Q8_0 + SpecQ)
│   ├── types.hpp                        # Config, BlockQ4_0 / BlockQ8_0 / BlockQ8KV, aligned page math
│   ├── quest_index.hpp                  # RAM-resident Quest alpha=0.25 + (b+1) co-fetch selector
│   ├── page_cache.hpp                   # Adaptive LRU <-> S3-FIFO page slot cache
│   ├── nvme_async_store.hpp             # Dedicated OVERLAPPED|NO_BUFFERING (+ POSIX) worker
│   ├── avx2_kernels.hpp                 # MiniThreadPool, Q4/Q8 SpecQ, FP16 & Q8_0 Sparse-V GQA
│   └── kv_engine.hpp                    # Top-level MnemeKVEngine orchestrator
├── src/                                 # Core AVX2 kernels, async NVMe store, engine, & C99 API
├── python/mneme_kv.py                   # Zero-dependency ctypes binding
├── tests/test_mneme_kv.cpp              # 12/12 PASS (FP64 parity, NVMe 0-diff, alpha=0.25, Q8_0, prefetch, QSA)
├── bench/bench_mneme_kv.cpp             # Live compiled FP16 vs Q8_0 Pure-RAM + Hybrid 20/80 benchmark
├── experiments/
│   ├── raw_gate_studies/                # Raw v1.0 gate-study JSONs, CSV grids, & scripts
│   └── v2_live_benchmarks/              # Raw v2.0 live llama.cpp 16K-32K + RULER JSONs & scripts
├── docs/BENCHMARKS.md                   # Complete v1.0 & v2.0 benchmark archive
└── LICENSE                              # MIT License
```

---

### Research Roadmap

- **GPU VRAM Tiered KV Offloading (Exploratory):** Applying the exact `Quest alpha=0.25 + 20% Hot VRAM / 80% Cold Host RAM+NVMe` tiering to unlock `128K–1M` contexts on `8–16 GB` consumer GPUs. *(Not yet implemented on CUDA/Vulkan.)*
- **Multi-Hardware Validation:** Live DDR5-5600/6000 and physical 16 GB PC measurements across community rigs.

### Prior Art & Related Work

`mneme-kv` adapts ideas from sparse attention and NVMe KV-offloading research into a **pure-CPU + Win32 IOCP / POSIX Direct I/O** C99 library:
- `Quest` (ICML'24) — per-page min/max bounding-box query indexing.
- `InfiniGen` (OSDI'24) — cross-layer speculative attention prefetching.
- `BasinKV / OasisKV` (`arXiv:2608.08097`) — bounded-VRAM sparse KV + `alpha=0.25` / `(b+1)` co-fetch / NVMe tier.
- `SolidAttention` (USENIX FAST '26), `KVSwap` (ACM MobiSys '26), `DUAL-BLADE` (ICDCS '26), and `ShadowKV`.

### License

**`mneme-kv`** is open-source software licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 TheRofli`).

<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv — Zero-Training Sparse KV-Cache Engine for CPU + RAM + NVMe SSD" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/VERSION-v2.1-2EE6C5?style=for-the-badge&labelColor=111015" alt="Version v2.1" />
  <img src="https://img.shields.io/badge/RULER%2016K--32K-100%25%20(18%2F18)-18D860?style=for-the-badge&labelColor=111015" alt="100% RULER 16K-32K" />
  <img src="https://img.shields.io/badge/TESTS-15%2F15%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="15/15 Tests Pass" />
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(CPU%20ONLY)-FF5722?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>Long-context LLM &amp; MoE inference (4K–256K tokens) on CPU with 5×–11× less KV RAM — zero training, GQA+token-tiled AVX2 K8V4 Sparse-V kernels, score-adaptive layer pruning, native QSA + MTP support, and 100% RULER retrieval.</b>
</p>

---

### What's New in `v2.1`

- **GQA + Token-Tiled Multi-Query AVX2 Attention & Parallel `QuestIndex` (`2.02×` faster 32K kernel):** Loads `K` once and dequantizes `V` once (gated by `Sparse-V` skip) across all GQA query heads sharing a KV head (`7×–8×` less DDR4 KV reads on decode/MTP, `28×–32×` less on prefill), with 1-to-1 parallel KV-head scheduling across `SpinThreadPool` — slashing standalone `32K` attention from `1,197.7 µs` (`v2.0`) to **`592.5 µs` (`14.88×` vs `v2.0` Dense FP16)** and lifting live **`4K` MiniCPM5 Full-RAM from `11.9 → 16.9 tok/s` (`+42%`, `0` UI drops)**.
- **Asymmetric `K8V4` KV Page Format (`MNEME_KV_QUANT_K8V4 = 2`, `28 KiB` pages):** Keeps exact `Q8_0` keys (`34 B/32`) for lossless attention scores while packing values in `Q4_0` (`18 B/32`) — **`2.29×` smaller RAM & NVMe writes** than `64 KiB` FP16 (`-22%` smaller than `Q8_0`) with `100.0%` `16K–32K` RULER parity (`cos = 0.9957`).
- **Score-Adaptive Per-Layer Budget (`LLAMA_MNEME_KV_ADAPTIVE_TOPP=0.75`, `min_budget_frac=0.04`):** Dynamically short-circuits page selection on local/peaked attention layers while preserving full `12.5%` retrieval budget on global layers — lifting `16K` RULER decode up to **`15.9–16.1 tok/s` (`+55%` vs fixed budget, `2.1×` vs Dense FP16)** at **`100.0%` accuracy**.
- **Native Speculative MTP (`1 <= n_tokens <= 4`) + QSA Integration:** Enables cross-step async NVMe prefetch and exact mid-page rollback under speculative verification (`FR-Spec 65k MTP`), boosting **`Qwen4-35B` Native QSA** to **`7.1–8.0 tok/s` at `16K`** (`+42–44%` vs Stock, `0` UI drops, `100%` RULER) and **`7.7 tok/s` at `32K`** (`+28.3%` vs Stock `6.0`, `+40%` vs `v2.0` `5.5`).
- *(Retained from `v2.0`:)* Calibrated `Quest alpha=0.25` + `(b+1)` successor co-fetch, `Q8_0 Sparse-V`, cross-step 1-hop NVMe prefetch with R/W isolation, and density-ranked Native QSA paging.

<p align="center">
  <img src="assets/pipeline.svg" alt="Quest alpha=0.25 + (b+1) -> 20% RAM / 80% NVMe K8V4/Q8_0 -> GQA-Tiled AVX2 Sparse-V" width="100%" />
</p>

---

### Live End-to-End Benchmarks (`llama.cpp` + `TheRofli/mnemonic v6.1`)

Measured live on **AMD Ryzen 7 5800XT** (Dual-Channel DDR4-3200, pure CPU, no GPU) + **Samsung SSD 970 EVO Plus 1TB NVMe** (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`). Full tables, raw JSON logs, and reproduction scripts live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**, **[experiments/v21_live_benchmarks/](experiments/v21_live_benchmarks/)**, and **[experiments/v2_live_benchmarks/](experiments/v2_live_benchmarks/)**.

#### 1. Live `llama.cpp` Speed & Memory (`4K / 16K / 32K`, `MiniCPM5-15B-A2.5B` & `Qwen4-35B-A3B` QSA + MTP)

| Model & Context | Engine / KV Mode | Prefill (`t/s`) | Decode (`tok/s`) | Peak RAM WS | NVMe Cache Telemetry | UI Drops |
|---|---|---:|---:|---:|---|---:|
| **MiniCPM5 `4K`** | Stock `llama.cpp` `FP16` KV | `62.6` | `11.90` | `8.54 GiB` | — | `0` |
| **MiniCPM5 `4K`** | **`mneme-kv v2.1 K8V4`** (Pure-RAM hit) | **`75.6`** | **`16.90` (`+42.0%`!)** | **`8.02 GiB`** | `hit 100.0%, io 0.0 ms` | **`0`** |
| **MiniCPM5 `4K` + MoE-SSD** | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | **`66.1`** | **`14.10` (`+29.4%` vs Stock SSD)** | **`5.62 GiB`** | `hit 100.0%, io 0.0 ms` | **`0`** |
| **MiniCPM5 `16K`** | Stock `llama.cpp` `FP16` / `Q8_0` (`-fa on`) | `66.8` / `20.6` | `5.70` / `4.40` | `8.28` / `8.08 GiB` | *(Q8: 130 UI drops, 73 ms)* | `0` / `130` |
| **MiniCPM5 `16K`** | **`mneme-kv v2.1 K8V4`** (`20/80` NVMe, `4T`) | **`68.0`** | **`12.20` (`2.14×` / `2.77×`)** | **`7.88 GiB`** | `hit 85.0%, pf 1,115, io 281 ms` | **`0`** |
| **MiniCPM5 `16K` + Adaptive** | **`mneme-kv v2.1 K8V4 + Adapt 0.75`** (`RULER`) | **`68.9–80.6`** | **`11.50–16.10` (`2.1×` vs Dense)** | **`7.88 GiB`** | `100.0% RULER (4/4 families)` | **`0`** |
| **MiniCPM5 `16K` + MoE-SSD** | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | `57.3` | **`8.70` (`1.53×` vs Full-RAM Stock)** | **`5.56 GiB`** | `hit 85.0%, pf 1,117, io 310 ms` | `2` |
| **MiniCPM5 `32K`** | Stock `llama.cpp` `FP16` KV | `42.7` | `3.10` | `8.73 GiB` | — | `9` |
| **MiniCPM5 `32K`** | **`mneme-kv v2.1 K8V4`** (`20/80` NVMe, `4T`) | **`52.2`** | **`9.50` (`3.06×`!)** | **`7.96 GiB`** | `hit 82.1%, 326/356 MiB rd/wr` | `4` *(vs `47` v2.0)* |
| **MiniCPM5 `32K` + MoE-SSD** | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | **`50.6`** | **`7.50` (`2.42×` vs Stock, `+23%` vs v2.0)** | **`5.63 GiB` (`-3.10 GiB`!)** | `hit 81.9%, io 836 ms` | `5` |
| **Qwen4-35B `16K` QSA** | Stock `Qwen4 QSA FP16` (`4250M` MoE-SSD) | `44.6` | `5.00` | `7.10 GiB` | — | `0` |
| **Qwen4-35B `16K` QSA** | **`mneme-kv v2.1 Native QSA K8V4`** (NO-SPEC) | **`45.2`** | **`5.80` (`+16.0%`)** | **`6.83 GiB`** | `hit 91.8%, pf 3,392, wr 98 MiB` | `9` |
| **Qwen4-35B `16K` QSA+MTP** | **`v2.1 QSA K8V4 + FR-Spec 65k MTP (+Turbo)`** | `40.7` | **`7.10–7.20` (`+44.0%`, `8.0` RULER)** | `8.19 GiB` | `hit 94.1–96.1%, io 56–161 ms` | **`0`** |
| **Qwen4-35B `32K` QSA** | Stock `Qwen4 QSA FP16` (`4250M` MoE-SSD) | `42.2` | `6.00` | `7.51 GiB` | `wall 648.6 s` | `0` |
| **Qwen4-35B `32K` QSA+MTP** | **`v2.1 QSA K8V4 + FR-Spec 65k MTP + Turbo`** | `39.1` | **`7.70` (`+28.3%` vs Stock, `+40%` vs v2.0)** | `8.36 GiB` | `hit 91.8%, wall 629.8 s` | `5` |

#### 2. Real End-to-End `16K–32K` RULER Evaluation (`18/18` = `100.0%` PASS in `v2.1`)

| Model & Context | KV Mode | `S-NIAH` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **RULER Avg** | Decode Speed |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM5 `16K`** | Stock `Dense FP16` | `1.00` | `1.00` | `1.00` | `1.00` | `100.0%` | `7.4–7.7 tok/s` |
| **MiniCPM5 `16K`** | `mneme-kv v1.x` (`alpha=1.0`, no co-fetch) | `1.00` | **`0.00`** *(FAIL)* | `1.00` *(3-hop)* | `1.00` | `75.0%` | `14.8–15.3 tok/s` |
| **MiniCPM5 `16K`** | **`mneme-kv v2.1 K8V4`** (`alpha=0.25 + b+1`) | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`10.4–13.0 tok/s`** |
| **MiniCPM5 `16K`** | **`mneme-kv v2.1 K8V4 + Adaptive 0.75`** | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`11.5–16.1 tok/s` (`2.1×`)** |
| **Qwen4-35B `16K`** | **`v2.1 Native QSA K8V4 + 65k MTP + Turbo-A`** | **`1.00`** | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`7.1–8.0 tok/s` (`+18–21%`)** |
| **MiniCPM5 `32K`** | Stock `Dense FP16` | `1.00` | `1.00` | `1.00` | `1.00` | `100.0%` | `4.7 tok/s` |
| **MiniCPM5 `32K`** | `mneme-kv v1.x` (`alpha=1.0`, no co-fetch) | `1.00` | `1.00` | `1.00` *(3-hop)* | **`0.40`** *(FAIL)* | `85.0%` | `12.1–13.0 tok/s` |
| **MiniCPM5 `32K`** | **`mneme-kv v2.1 K8V4`** (`alpha=0.25 + b+1`) | *(PASS)* | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`10.1–11.9 tok/s` (`2.53×`)** |
| **MiniCPM5 `32K`** | **`mneme-kv v2.1 K8V4 + Adaptive 0.75`** | *(PASS)* | **`1.00`** | **`1.00`** | **`1.00`** | **`100.0%`** | **`10.3–11.4 tok/s` (`2.43×`)** |

#### 3. Standalone Kernel Microbenchmark (`bench_mneme_kv.exe` v2.1, `28Q / 4KV / d=128`, 8T AVX2)

| Context | `v2.0` FP16 Dense | `v2.1` FP16 Dense (GQA-Tiled) | `v2.0` Q8_0 Sparse | **`v2.1` Q8_0 Sparse** | **`v2.1` K8V4 Sparse (`28 KiB`)** | Speedup vs `v2.0` Dense / `v2.0` Q8 |
|---|---:|---:|---:|---:|---:|---:|
| `8,192` | `1,300.8 µs` | `1,055.2 µs` | `286.5 µs` | `202.4 µs` | **`196.3 µs`** | **`6.63×`** / **`1.46×`** |
| `32,768` | `8,818.5 µs` | `4,306.1 µs` | `1,197.7 µs` | `652.4 µs` | **`592.5 µs`** | **`14.88×`** / **`2.02×`** |
| `65,536` | `19,677.8 µs` | `10,560.9 µs` | `2,392.7 µs` | `1,522.0 µs` | **`1,300.4 µs`** | **`15.13×`** / **`1.84×`** |

---

### Quickstart

#### Build & Verify (`15/15` Unit Tests PASS, `/W4` Zero Warnings)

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
mneme_kv_default_config(&cfg);           // v2.1 defaults: alpha=0.25, (b+1) co-fetch, GQA-tiling, cross-step PF
cfg.kv_quant_mode  = MNEME_KV_QUANT_K8V4; // 2.29x smaller RAM & NVMe (28 KiB) + Sparse-V AVX2 skip (or Q8_0)
cfg.adaptive_top_p = 0.75f;              // optional score-adaptive per-layer budget (0.0f = fixed 12.5%)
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
├── CMakeLists.txt                       # Static (.lib/.a), shared (.dll/.so), 15 unit tests, & bench
├── include/mneme_kv/
│   ├── mneme_kv.h                       # Pure C99 ABI (GQA + Native QSA + Q8_0/K8V4 + Adaptive + MTP)
│   ├── types.hpp                        # Config, BlockQ4_0 / BlockQ8_0 / BlockQ8KV / BlockQ4KV, aligned page math
│   ├── quest_index.hpp                  # Parallel GQA-tiled Quest alpha=0.25 + (b+1) co-fetch + adaptive pruning
│   ├── page_cache.hpp                   # Adaptive LRU <-> S3-FIFO page slot cache
│   ├── nvme_async_store.hpp             # Dedicated OVERLAPPED|NO_BUFFERING (+ POSIX) worker
│   ├── avx2_kernels.hpp                 # SpinThreadPool, GQA+Token-Tiled FP16/Q8_0/K8V4 Sparse-V AVX2 kernels
│   └── kv_engine.hpp                    # Top-level MnemeKVEngine orchestrator (GQA, QSA, MTP n<=4)
├── src/                                 # Core AVX2 kernels, async NVMe store, engine, & C99 API
├── python/mneme_kv.py                   # Zero-dependency ctypes binding
├── tests/test_mneme_kv.cpp              # 15/15 PASS (FP64 parity, GQA-tiling, K8V4, Adaptive+MTP rollback, QSA)
├── bench/bench_mneme_kv.cpp             # Live compiled FP16 vs Q8_0 vs K8V4 Pure-RAM + Hybrid 20/80 benchmark
├── experiments/
│   ├── raw_gate_studies/                # Raw v1.0 gate-study JSONs, CSV grids, & scripts
│   ├── v2_live_benchmarks/              # Raw v2.0 live llama.cpp 16K-32K + RULER JSONs & scripts
│   └── v21_live_benchmarks/             # Raw v2.1 live 4K/16K/32K + K8V4 + Adaptive + MTP + 18/18 RULER JSON
├── docs/BENCHMARKS.md                   # Complete v1.0, v2.0 & v2.1 benchmark archive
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

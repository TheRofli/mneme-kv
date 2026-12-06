<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv — Zero-Training Sparse KV-Cache Engine for CPU + RAM + NVMe SSD" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-2EE6C5?style=for-the-badge&labelColor=111015" alt="C++20" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2B%20F16C-18D860?style=for-the-badge&labelColor=111015" alt="AVX2 + F16C" />
  <img src="https://img.shields.io/badge/ABI-C99%20%2B%20PYTHON-FFB800?style=for-the-badge&labelColor=111015" alt="C99 + Python" />
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(CPU%20ONLY)-FF5722?style=for-the-badge&labelColor=111015" alt="No GPU Required" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="License: MIT" /></a>
</p>

<p align="center">
  <b>Long-context LLM &amp; MoE inference (32K–256K tokens) on CPU with 5× less KV RAM — zero training, pure C++20/C99 ABI for standard GQA/MHA Transformer &amp; MoE architectures.</b>
</p>

---

### How It Works

At `32K–256K` context lengths, dense KV caches consume tens of gigabytes of RAM and saturate CPU memory bandwidth. **`mneme-kv`** solves both bottlenecks simultaneously with **zero training** and **no GPU**:

<p align="center">
  <img src="assets/pipeline.svg" alt="SpecQ_Q4_Mid -> Quest RAM Index -> 20% RAM / 80% NVMe -> 8-Core AVX2 Sparse GQA" width="100%" />
</p>

1. **Immutable `64 KiB` Coalesced Pages:** Every `32` tokens across `4` KV heads pack into a single `4 KiB`-aligned `64 KiB` block — **`2.5×` faster** on NVMe Direct I/O (`0.876 GB/s`, `p50 = 0.97 ms`) than reading `16 KiB` per head.
2. **Always-Resident Quest Index (`~3.1%` of KV RAM):** Stores per-page `K_min / K_max` bounding vectors (`Quest`, ICML'24) in RAM so the CPU selects the exact top **`B = 12.5%`** pages with zero disk lookups.
3. **Why `20% RAM / 80% NVMe` Is the Pareto Sweet Spot:**
   - First `2` sink pages and last `4` recent pages stay pinned in RAM; the dynamic pool holds `~15–20%` of the context — matching the natural working set shared across adjacent tokens (**`93–95%` RAM hit rate**).
   - The remaining **`5–7%` misses** are predicted mid-layer (`SpecQ_Q4_Mid`, `~0.10 ms`) and fetched asynchronously via `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` while the CPU computes Layer `L`'s FFN/MoE (`3–15 ms`), driving NVMe stall close to **`0 ms`**.
   - Cold pages flush to NVMe **exactly once** on a sparse NTFS slab (immutable pages → zero Write Amplification).
4. **Adaptive Eviction (`MNEME_KV_EVICT_AUTO`):** Uses **`LRU`** inside the healthy working zone (`ram_cap ≥ 1.25 × B`, `+1.5–2.4 pp` higher hit rate, `-30%` SSD reads) and automatically switches to **`S3-FIFO`** under extreme memory starvation (`3.5×–49×` higher hit rate than LRU).
5. **Pure-RAM Mode (`ram_fraction = 1.0`):** Never opens a disk file; 8-core AVX2/F16C sparse GQA attention accelerates long-context CPU attention by **`4.2×–10.7×`**.

---

### Live Integration in `TheRofli/mnemonic v5.7.0`

**`mneme-kv`** ships live inside **[`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) `v5.7.0`** (the companion pure-CPU NVMe MoE engine & Windows desktop tray app):

- **Auto-Enabled at `≥ 16K` Context:** Short `4K` sessions stay on lightweight stock RAM KV with zero NVMe slab overhead; contexts from **`16K` to `256K`** automatically engage **`mneme-kv`** (`20% RAM / 80% NVMe` default, selectable between `20/80`, `35/65`, `100% Pure-RAM Sparse`, or `Off` in `CFG`).
- **Verified Live End-to-End Result (`MiniCPM5-15B-A2.5B`, `4T` CPU, `256K` Context — sync Quest `20/80` NVMe):**
  - **RAM Footprint:** **`7.07 GiB`** peak working set vs. **`12.45 GiB`** stock `llama.cpp` FP16 KV (**`-5.4 GiB` RAM saved**; vs. `9.17 GiB` stock Q8_0 KV).
  - **Decode Speed:** **`11.9 tok/s`** vs. `7.0 tok/s` (FP16) / `6.3 tok/s` (Q8_0) — **`+70–89%` faster** on pure CPU.
  - **Retrieval Fidelity:** **`100%` Needle-in-a-Haystack (NIAH)** accuracy preserved even after cold KV pages are evicted to NVMe SSD.
  - *Transparency Note:* In `v1.x`, `llama-mneme-kv.cpp` invokes synchronous Quest (`mneme_kv_step_batch_fp32`); async mid-layer / cross-step prefetch inside `llama.cpp` and full `32K–128K` RULER (`S-NIAH`, `MK`, `VT`, `CWE`) benchmarks are being added in `v2.0`.

---

### Verified Benchmarks

Measured on **AMD Ryzen 7 5800XT** (8C/16T AVX2) + **Samsung SSD 970 EVO Plus 1TB NVMe** across `8` held-out `8,192`-token multi-domain documents and `24` Needle-in-a-Haystack (`NIAH`) probes. Full tables, raw JSONs, and reproduction scripts live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** and **[experiments/raw_gate_studies/](experiments/raw_gate_studies/)**.

#### 1. Cross-Architecture Quality (`B = 12.5%`, Zero Training)

| Model | Architecture | Mode | Cosine `q̂_{L+1}` | `ΔPPL` vs Dense | NIAH (`24` tests) | RAM Hit (`20/80`) |
|---|---|---|---:|---:|---:|---:|
| **Qwen2.5-7B-Instruct** | Dense GQA (`28L, 4 KV`) | `SpecQ_Q4_Mid` (`16 / 64 KiB`) | `0.9784` | **`+0.014` / `+0.050`** | **`100.0%` (`24/24`)** | **`93.9%`** |
| **IBM Granite-3.1-3B-A800M** | 40-Expert MoE (`32L, top-8`) | `SpecQ_Q4_Mid` (`16 / 64 KiB`) | **`0.9873`** | **`+0.093`** *(beats Quest)* | **`100.0%` / `95.8%`** | **`93.0%`** |

#### 2. Live Compiled Speed & Accuracy (`bench_mneme_kv`, `llama.cpp`, & `test_mneme_kv`)

| Benchmark | Context | Baseline | `mneme-kv` | Gain / Parity |
|---|---:|---:|---:|---|
| **Pure-RAM Sparse GQA** *(28L Qwen2.5-7B)* | `8K` | `31.5 ms/tok` | **`7.5 ms/tok`** | **`4.18×` faster** |
| **Pure-RAM Sparse GQA** *(28L Qwen2.5-7B)* | `32K` | `325.3 ms/tok` | **`30.4 ms/tok`** | **`10.71×` faster** |
| **Pure-RAM Sparse GQA** *(28L Qwen2.5-7B)* | `64K` | `572.0 ms/tok` | **`68.7 ms/tok`** | **`8.32×` faster** (`14.5 tok/s` attn ceiling) |
| **Hybrid `20% RAM / 80% NVMe`** *(7B, `3 ms/L`)* | `128K` | `11.90 tok/s` *(Pure RAM)* | **`11.21 tok/s`** | **`94.2%` of RAM speed** (`+47.6%` vs sync Quest) |
| **Hybrid `20% RAM / 80% NVMe`** *(MoE, `8 ms/L`)* | `128K` | `4.46 tok/s` *(Pure RAM)* | **`4.35 tok/s`** | **`97.4%` of RAM speed** (`~30–35 GB` RAM saved) |
| **Live `mnemonic v5.6.0` + `MiniCPM5-15B` (`4T` CPU)** | `256K` | `7.0 / 6.3 tok/s` (`12.45 / 9.17 GiB`) | **`11.9 tok/s` (`7.07 GiB`)** | **`+70–89%` faster, `-5.4 GiB` RAM, `100%` NIAH** |
| **Precision & Integrity** *(`8/8` tests PASS)* | — | FP64 / Pure-RAM | **`5.84e-8` / `0.0`** | Bit-exact Direct I/O `25/75` roundtrip, batch causal, & truncate |

---

### Research Roadmap — Potential GPU VRAM KV-Cache Offloading

> **Status: Active Research / Potential Future Direction — Not Yet Released.**
> *Current releases of `mneme-kv` target CPU + RAM + NVMe SSD exclusively; GPU/CUDA kernels are not yet implemented or benchmarked.*

The same zero-training **`Quest + 20% Hot / 80% Cold`** tiered KV-cache architecture that eliminates CPU RAM bottlenecks is under investigation as a general mechanism for **GPU KV-cache VRAM reduction**:

- **Hot Tier in GPU VRAM (`~20%`):** Keep the lightweight `Quest` `K_min / K_max` bounding-box index (`~3.1%` of KV size), pinned sink/recent pages, and the active top-`B` working-set pages directly in GPU VRAM — where attention sparsity naturally concentrates **`93–95%`** of token-to-token page hits.
- **Cold Tier across PCIe / Host RAM / NVMe (`~80%`):** Stream the remaining cold immutable `64 KiB` KV pages asynchronously over PCIe (from pinned Host RAM or NVMe) into a fixed VRAM page pool, overlapped with the current layer's FFN / MoE GEMMs via mid-layer `SpecQ` query prediction (`cos_sim 0.978–0.987`).
- **Target Use Case (`128K–1M` Contexts on Consumer GPUs):** Decouple maximum context length from VRAM capacity on `8–16 GB` consumer GPUs without adapter training, model fine-tuning, or aggressive sub-4-bit KV quantization loss.

Community feedback, CUDA/Vulkan kernel design ideas, and workload traces for this research direction are welcome via GitHub Issues.

---

### Quickstart

#### Build & Test (Windows MSVC / Linux & macOS GCC/Clang)

```powershell
# Windows (MSVC 2022, /O2 /arch:AVX2 /W4)
cmake -S . -B build -A x64
cmake --build build --config Release --parallel 8
ctest --test-dir build -C Release --output-on-failure

# Run live Pure-RAM (8K–64K) + Hybrid 20/80 NVMe benchmark
.\build\Release\bench_mneme_kv.exe
```

```bash
# Linux / macOS (GCC / Clang, -O3 -mavx2 -mfma -mf16c)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

#### C99 ABI Integration ([`include/mneme_kv/mneme_kv.h`](include/mneme_kv/mneme_kv.h))

```c
#include "mneme_kv/mneme_kv.h"

mneme_kv_config_t cfg;
mneme_kv_default_config(&cfg);           // B=12.5%, R=20% RAM / 80% NVMe, 64 KiB pages, AUTO LRU/S3-FIFO
cfg.nvme_slab_path = "D:\\kv_slab.bin";  // or NULL + cfg.ram_fraction = 1.0f for Pure-RAM mode
mneme_kv_handle_t* kv = mneme_kv_create(&cfg);

// 1. Append token K/V (updates Quest min/max index; cold pages flush to NVMe once)
mneme_kv_append_token_fp16(kv, layer, k_fp16, v_fp16);

// 2. Mid-layer L (after attention, BEFORE FFN/MoE): SpecQ_Q4_Mid + async NVMe prefetch for layer L+1
mneme_kv_prefetch_next_mid(kv, layer, h_mid_fp32, pos, rms_w_next, 1e-6f,
                           wq_next_q4, MNEME_KV_WQ_Q4_0, wq_bias_next);

// ... CPU computes Layer L FFN / MoE in parallel with NVMe DMA ...

// 3. Layer L+1: 8-core AVX2 sparse GQA attention (NVMe wait ≈ 0 ms)
mneme_kv_attend_layer(kv, layer + 1, q_rot_fp32, out_fp32, 0);

// Or for llama.cpp / chat servers: combined causal prefill/decode + prefix rollback
mneme_kv_step_batch_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048);
mneme_kv_truncate(kv, prefix_len);

mneme_kv_destroy(kv);
```

#### Zero-Dependency Python Wrapper ([`python/mneme_kv.py`](python/mneme_kv.py))

```powershell
python examples/quickstart.py
```

---

### Repository Map

```text
mneme-kv/
├── CMakeLists.txt                   # Builds static (.lib/.a), shared (.dll/.so), tests, and bench
├── include/mneme_kv/
│   ├── mneme_kv.h                   # Pure C99 ABI (llama.cpp / Rust / Python / C++)
│   ├── types.hpp                    # Config, BlockQ4_0 / BlockQ8_0, 64 KiB page math
│   ├── quest_index.hpp              # RAM-resident Quest min/max index + GQA page selector
│   ├── page_cache.hpp               # Adaptive LRU <-> S3-FIFO page slot cache
│   ├── nvme_async_store.hpp         # Dedicated OVERLAPPED|NO_BUFFERING (+ POSIX) I/O worker
│   ├── avx2_kernels.hpp             # SpinThreadPool, Q4/Q8 SpecQ, RoPE, F16C Sparse GQA
│   └── kv_engine.hpp                # Top-level MnemeKVEngine orchestrator
├── src/                             # Core kernels, async NVMe store, engine, and C API
├── python/mneme_kv.py               # Zero-dependency ctypes binding
├── examples/quickstart.py           # Ready-to-run Pure-RAM + Hybrid 20/80 demo
├── tests/test_mneme_kv.cpp          # 8 tests: Q4/Q8, Quest, FP64 parity, LRU/S3-FIFO, NVMe 0-diff, C ABI, batch causal, truncate
├── bench/bench_mneme_kv.cpp         # Live compiled benchmark suite
├── experiments/raw_gate_studies/    # Raw JSON logs, CSV traces, & Python/C++ scripts backing docs/BENCHMARKS.md
├── docs/BENCHMARKS.md               # Complete cross-architecture & live 256K benchmark tables
├── CONTRIBUTING.md                  # Build/test workflow & benchmark submissions
└── LICENSE                          # MIT License
```

---

### Prior Art & Related Work

`mneme-kv` builds on and adapts key ideas from sparse attention and NVMe KV-offloading research to a **pure-CPU + Windows IOCP / Linux Direct I/O** C99 library:
- `Quest` (ICML'24) — per-page min/max bounding-box query indexing.
- `InfiniGen` (OSDI'24) — cross-layer speculative attention prefetching.
- `BasinKV / OasisKV` (`arXiv:2608.08097`) — GPU-CUDA bounded-VRAM sparse KV + `alpha=0.25` / `(b+1)` co-fetch / NVMe tier.
- `SolidAttention` (USENIX FAST '26), `KVSwap` (ACM MobiSys '26), `DUAL-BLADE` (ICDCS '26), and `ShadowKV` — GPU/edge NVMe KV offloading and cross-step block reuse.

---

### License & Contributing

**`mneme-kv`** is open-source software licensed under the **[MIT License](LICENSE)** (`Copyright (c) 2026 TheRofli`). Pull requests, bug reports, and verified hardware benchmarks are welcome — see **[CONTRIBUTING.md](CONTRIBUTING.md)** for build/test instructions and PR guidelines.

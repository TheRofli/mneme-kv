<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv v4.1 — Sub-Linear 4K–256K Sparse KV-Cache Engine for Pure CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Long-context 4K–256K LLM inference on pure CPU — without a GPU.</h3>
<p align="center">Zero training · Constant O(1) KV budget · Per-head anchor &amp; cosine guard · NVMe Direct I/O.</p>

<p align="center">
  <a href="#profiles">Profiles</a> · <a href="#models">Models</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">API</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mneme-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v4.1.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v4.1.0" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-18D860?style=for-the-badge&labelColor=111015" alt="Pure CPU" />
  <img src="https://img.shields.io/badge/TESTS-28%2F28%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="28/28 Tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, pure CPU (no GPU needed).** Caps active KV RAM to `≤256` hot pages and streams cold pages from NVMe via Direct I/O — powering [`TheRofli/mnemonic v6.4`](https://github.com/TheRofli/mnemonic) and standalone C99 / `llama.cpp` apps.

## New on `main` (v4.3 and v4.2, not yet a binary release)

- **v4.3 prompt tiles:** prompt processing (more than 4 tokens per call) now attends in blocks of 32 keys. K is scored
  from a transposed block (2 queries × 32 keys per step), every V row is dequantized once per block instead of once per
  query, and P·V accumulates in registers. Attention stays exact: test 28 runs FP16 pages, 4 threads and prompt chunks
  of 256/200/77/67 tokens (partial blocks and pages) against an FP64 causal reference, max error < 1e-5. `bench/bench_prefill.cpp` times the kernel alone
  (2K prompt, MiniCPM5 shape, 8 threads, `K8V4`: 101–154 ms per layer at `ub` 256–2048).
  In `mnemonic` (MiniCPM5-15B-A2.5B, Balanced, 2K prompt, Ryzen 7 5800XT): prompt **95 → 109 tok/s** on the CPU, and
  **197 → 366 tok/s** with GPU weight streaming (RTX 4070 SUPER, best `ub` 512 before, 1024 now; at `ub` 2048: 147 → 360).
- **Persistent KV state:** `mneme_kv_save_state` / `mneme_kv_load_state` serialize every layer (RAM pages, pages already
  evicted to the NVMe slab, the partial tail page and the Quest index) and restore it bit-exactly into a fresh engine,
  also with another slab file. Incompatible snapshots are rejected, never half-loaded. In `mnemonic` this backs
  llama-server slot save/restore and its NVMe prompt-cache tier: a 15.9K-token agent prefix is restored in ~0.2 s, and an
  agent session after an engine restart starts in 2.9 s instead of 105 s.
- **Walsh-Hadamard K/V rotation** (`enable_hadamard`, power-of-two `head_dim`): orthogonal, self-inverse FWHT on
  Q/K/V and the output, smooths channel outliers before `K8V4` quantization without changing exact attention.
- Tests 26-27 cover both (`FP16`, `Q8_0` and `K8V4+Hadamard`, RAM-only and RAM+NVMe).

## Profiles

All profiles share the same `K8V4` page store (`2.29×` smaller than FP16). Speeds below are shown as **`Lossless / Balanced / Turbo`**.

| Profile | Mechanism | 32K Deep KLD vs Stock | Best for |
| --- | --- | ---: | --- |
| **Lossless** | Zero-Sparsity Dense `K8V4` (RAM `≤32K`) or `v4.1` Agent-Safe (NVMe) | `0.055` *(RAM)* · `0.119` *(NVMe)* | Exact coding & multi-hop |
| **Balanced** | Per-head anchor guard + `cov=0.90` auto-expand (`maxP=96→144`) | `0.167` | Long documents & chat |
| **Turbo** | Per-head guard + `cov=0.86` auto-expand (`maxP=64→112`) | `0.164` | Fastest 32K–256K decode |

## Models

<details open>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B (28L GQA)</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 3`, `0` UI drops · `Lossless / Balanced / Turbo`)**

| Engine & RAM | 4K | 32K | 128K |
| --- | ---: | ---: | ---: |
| Stock `llama.cpp` *(Dense FP16)* | 11.9 tok/s | 2.7 tok/s | <0.8 tok/s |
| **`mneme-kv v4.1` · 6.0–6.2 GiB** *(NVMe)* | **14.7 tok/s** | 7.8 / 10.8 / **11.8 tok/s** | — / 10.1 / **11.8 tok/s** |
| **`mneme-kv v4.1` · 8.0 GiB** *(Full-RAM)* | 15.3 / — / **19.4 tok/s** | 14.3 / — / **17.8 tok/s** | — |

<sub>`128K` stays nearly flat vs `32K` (`11.75` vs `11.78 tok/s`) thanks to the constant O(1) active-page cap. Paired 32K RULER (49 Q / 69 items): `v4.1` beats `v4.0` across all modes (`McNemar p = 0.0005–0.0034`, `-52%` deep KLD, `3×` more 128K multi-key pairs).</sub>

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (10L Native QSA)</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 4`, `0` UI drops)**

| Engine | 16K | 32K | 32K Multi-Sample RULER |
| --- | ---: | ---: | --- |
| Stock `llama.cpp` QSA | 5.0 tok/s | 6.0 tok/s | — |
| **`mneme-kv v4.1` QSA** *(SSD)* | **9.1 tok/s** | **8.0–11.0 tok/s** | **`29/29` (`100.0%`)** · `97.4%` RAM hit |

</details>

<details>
<summary><img src="assets/models/recursivesi.png" width="22" alt="" align="middle"> &nbsp;<b>Flint v1.1 (14L NoPE + <code>attn_sinks</code>)</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 4`, `0` UI drops)**

| Engine | 32K Live | 256K KV RAM |
| --- | ---: | ---: |
| Stock `llama.cpp` | ~5 tok/s | 7.17 GiB *(FP16)* |
| **`mneme-kv v4.1` Sinks** *(SSD)* | **8.8 tok/s** | **0.32 GiB** *(22.3× smaller)* |

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="assets/models/liquid-light.svg"><img src="assets/models/liquid-dark.svg" width="22" alt="" align="middle"></picture> &nbsp;<b>LFM2.5-24B-A2B (10L GQA)</b></summary>

<br>

**DDR4-3200 (Measured · Pure CPU `-t 4`, `0` UI drops)**

| Engine | 32K Live | 128K / 256K *(C++ bench)* |
| --- | ---: | ---: |
| With `DSpark` *(dense KV)* | 5.2–6.4 tok/s | — |
| **`mneme-kv v4.1`** *(SSD)* | **9.2 tok/s** *(6.9 GiB RAM)* | **4.6 / 4.2 ms/t** *(6.5×–14.9× vs v3.0)* |

</details>

## Benchmarks

<p align="center">
  <img src="assets/kv-scaling-chart.svg" alt="mneme-kv Live Speed and 32K-256K Scaling Benchmarks" width="100%" />
</p>

[Full benchmarks, deep-position KLD tables, McNemar stats & raw JSONs →](docs/BENCHMARKS.md)

## Quickstart

**[Download `mneme-kv v4.1.0` for Windows x64 →](https://github.com/TheRofli/mneme-kv/releases/latest)**  
<sub>Includes `mneme_kv.dll`, `mneme_kv_static.lib`, `mneme_kv.h`, `python/mneme_kv.py`, and `bench_mneme_kv.exe`.</sub>

```powershell
# Build from source (Windows MSVC / Linux GCC / macOS Clang)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 8
ctest --test-dir build -C Release --output-on-failure
```

## API

```c
#include "mneme_kv/mneme_kv.h"

mneme_kv_config_t cfg;
mneme_kv_default_config(&cfg);
cfg.kv_quant_mode             = MNEME_KV_QUANT_K8V4;
cfg.enable_hierarchical_quest = 1;      // 2-level Quest (>=32K) + per-head anchors
cfg.max_budget_pages          = 96;     // Balanced cap (64 Turbo, 128 Agent-Safe)
cfg.min_budget_pages          = 16;
cfg.max_ram_pages             = 256;    // Constant RAM ceiling at 128K–256K
cfg.step_reuse_interval       = 4;
cfg.reuse_cosine_thresh       = 0.85f;
cfg.reuse_min_head_cosine     = 0.70f;  // Per-head min cosine guard
cfg.coverage_target           = 0.90f;  // Focused-head coverage auto-expansion
cfg.expand_max_pages          = 144;
cfg.adaptive_top_p            = 0.85f;
cfg.num_threads               = 1;      // 0 extra OS threads with cooperative _mt_ calls
cfg.nvme_slab_path            = "D:\\kv_slab.bin";
mneme_kv_handle_t* kv         = mneme_kv_create(&cfg);

mneme_kv_step_batch_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, ith, nth);

void* snap; size_t snap_size;                       // v4.2: persist and restore the whole cache
mneme_kv_save_state(kv, &snap, &snap_size);         // write snap to disk, restart, then:
mneme_kv_load_state(kv, snap, snap_size);           // bit-exact; 0 on success
mneme_kv_free_buffer(snap);
mneme_kv_destroy(kv);
```

[Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE)

<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv v4.1 — Sub-Linear 4K–256K Sparse KV-Cache Engine for Pure CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Long-context 4K–256K LLM inference on pure CPU — without a GPU.</h3>
<p align="center">Zero training · Constant O(1) KV budget · Per-head anchor &amp; cosine guard · NVMe Direct I/O.</p>

<p align="center">
  <a href="#how-it-works">How it works</a> · <a href="#profiles">Profiles</a> · <a href="#models">Models</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">API</a> · <a href="UPDATES.md">Updates</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mneme-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v4.1.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v4.1.0" /></a>
  <img src="https://img.shields.io/badge/GPU%20REQUIRED-NONE%20(PURE%20CPU)-18D860?style=for-the-badge&labelColor=111015" alt="Pure CPU" />
  <img src="https://img.shields.io/badge/TESTS-28%2F28%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="28/28 Tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, pure CPU (no GPU needed).** Caps active KV RAM to `≤256` hot pages and streams cold pages from NVMe via Direct I/O — powering [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) and standalone C99 / `llama.cpp` apps.

## How it works

Long contexts need a lot of KV cache, but each new token attends strongly to only a small part of it. `mneme-kv` keeps a
small index and a fixed set of 32-token pages per layer in RAM, finds the pages that matter for each query, and leaves
the rest on NVMe. The page pool is capped, so going from 64K to 256K context adds only the small index.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mneme-kv-where-it-lives-dark.svg">
  <img src="assets/diagrams/mneme-kv-where-it-lives-light.svg" alt="Where mneme-kv keeps the KV cache: page index, pinned pages, hot page pool and the attention kernel in RAM; cold pages and saved state on NVMe" width="100%">
</picture>

Each decode step reuses the last selection while the query barely changes, otherwise scores every page against its
index, picks pages until each head is covered, fetches the missing ones and attends exactly over them. Numbers shown are
the Balanced profile.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/mneme-kv-decode-step-dark.svg">
  <img src="assets/diagrams/mneme-kv-decode-step-light.svg" alt="One decode step: q, reuse check, page scoring, selection; then fetch, exact attention, prefetch for the next layer and output" width="100%">
</picture>

What changed in each version: [Updates](UPDATES.md).

## Profiles

All profiles share the same `K8V4` page store (`2.29×` smaller than FP16). Speeds below are shown as **`Lossless / Balanced / Turbo`**.

| Profile | Mechanism | 32K Deep KLD vs Stock | Best for |
| --- | --- | ---: | --- |
| **Lossless** | Zero-Sparsity Dense `K8V4` (RAM `≤32K`) or `v4.1` Agent-Safe (NVMe) | `0.055` *(RAM)* · `0.119` *(NVMe)* | Exact coding & multi-hop |
| **Balanced** | Per-head anchor guard + `cov=0.90` auto-expand (`maxP=96→144`) | `0.167` | Long documents & chat |
| **Turbo** | Per-head guard + `cov=0.86` auto-expand (`maxP=64→112`) | `0.164` | Fastest 32K–256K decode |

## With a GPU

`mneme-kv` runs on the CPU, also next to a GPU. In the optional GPU Assist of
[`mnemonic`](https://github.com/TheRofli/mnemonic) (2 GB of VRAM at most, 2.5 GB for Qwen4's `MAX`), the model's
dense weights go to the GPU, and the KV cache is split into three tiers. The last layers keep theirs in VRAM
(`llama.cpp` cache, `q8_0`, attention on the GPU) as far as the preset allows. `mneme-kv` serves the other layers from
RAM and NVMe (`-nkvo`, `LLAMA_KV_GPU_LAYERS=N`, `LLAMA_MNEME_KV_SPLIT=1`); its state save / load covers both. VRAM
grows with the context only for those last layers. MiniCPM5 at 32K: 34.1 tok/s with the KV cache of 14 of 28 layers
in VRAM, against 29.5 with all of it in RAM. Generation at a 128K context (`Balanced`, 20% RAM / 80% NVMe, 2.4K-token
prompts, RTX 4070 SUPER + Ryzen 7 5800XT):

| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |
| --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 23.3 tok/s | **29.8 tok/s** *(1.0 GB VRAM)* | **32.1 tok/s** *(1.6 GB VRAM, KV of 7 of 28 layers in VRAM)* |
| Qwen4-35B-A3B *(own MTP)* | 14.7 tok/s | **16.4 tok/s** *(1.3 GB VRAM)* | **24.9 tok/s** *(2.2 GB VRAM)* |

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

[Updates](UPDATES.md) · [Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE)

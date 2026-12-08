<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv v4.1 — Sub-Linear 4K–256K Sparse KV-Cache Engine for CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Sub-linear 4K–256K long-context LLM inference on CPU — 3.5×–4.3× faster than Stock Dense FP16 in 6 GiB RAM.</h3>
<p align="center">Zero training · Per-head anchor protection &amp; min-cosine guard · Twilight coverage auto-expansion · Zero-sparsity Dense <code>K8V4</code> · Native <code>attn_sinks</code>.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">API</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mneme-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v4.1.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v4.1.0" /></a>
  <img src="https://img.shields.io/badge/32K%20DEEP%20KLD--52%25%20vs%20v4.0-18D860?style=for-the-badge&labelColor=111015" alt="-52% Deep KLD" />
  <img src="https://img.shields.io/badge/TESTS-25%2F25%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="25/25 Tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, pure CPU.** Caps active KV RAM to `≤256` hot pages (`HiSparse`) and streams cold pages from NVMe via Direct I/O — powering [`TheRofli/mnemonic v6.4`](https://github.com/TheRofli/mnemonic) and standalone C99 / `llama.cpp` apps (`12.8×–14.9×` faster than `v3.0` at `256K`).

**What's new in `v4.1`:** per-head `min`-cosine guard (`reuse_min_head_cosine`), per-head Top-1/Top-2 anchor protection at both hierarchical levels, focused-head Twilight coverage telemetry & auto-expansion (`coverage_target` / `expand_max_pages`) with cache-aware LRU headroom, `spill_temp` recent-page safety fix (`Test 25`), and multi-sample paired RULER + deep-position KLD verification.

## Models

<details open>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B (28L GQA · Paired 32K &amp; 128K Audit)</b></summary>

<br>

**DDR4-3200 · Paired 32K (`23.8K`–`26K` tok, 49 RULER queries / 69 items + 128-step Deep KLD, `-t 3`, `0` UI drops)**

| Engine & Profile (`6.05 GiB` SSD / `9.5 GiB` Stock) | Decode (`tok/s`) | Speedup | Deep KLD (`32K`) | Retrieval Top-1 | Paired 32K RULER (49 Q / 69 items) | McNemar vs `v4.0` |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Stock `llama.cpp` Dense FP16 *(9.52 GiB)* | `2.32–2.74` | `1.0×` | `0.000` | `100.0%` | **`69/69` (`100.0%`)** | — |
| **`mneme-kv` Dense `K8V4`** *(0 sparsity, Pure-RAM)* | **`5.84`** | **`2.52×`** | **`0.055`** | **`98.4%`** | Zero-sparsity `LOSSLESS` mode | — |
| `mneme-kv v4.0` Turbo *(old)* | `14.29–14.41` | `5.2×` | `0.247` | `93.8%` | `38/69` (`55.1%`, exact `49.0%`) | baseline |
| **`mneme-kv v4.1` Turbo** (`cov=0.86, exp=112`) | **`11.78`** | **`4.30×`** | **`0.164`** *(-34%)* | `95.3%` | **`51/69` (`73.9%`)** · `S 18/20, MK 30/32` | **`p = 0.0034`** |
| **`mneme-kv v4.1` Balanced** (`cov=0.90, exp=144`) | **`10.75`** | **`3.92×`** | `0.167` | **`98.4%`** | **`52/69` (`75.4%`)** · `S 19/20, MK 30/32` | **`p = 0.0018`** |
| **`mneme-kv v4.1` Agent-Safe** (`cov=0.92, exp=192`) | **`7.80–8.18`** | **`2.85×–3.53×`** | **`0.119`** ***(-52%)*** | `95.3%` *(all 93.0%)* | **`58/69` (`84.1%`)** · `S 19/20, MK 30/32, CWE 5/5` | **`p = 0.0005`** |

**128K (`81,836` tok, 25 queries / 37 items, `6.22 GiB` WS)**

| Profile | Decode (`tok/s`) | Overall Items | `S-NIAH` | `MK-NIAH` *(exact pairs)* | `VT-4hop` | `CWE-top5` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mneme-kv v4.0` Turbo | `13.32` | `19/37` (`51.4%`) | `8/10` | `10/16` *(`2/8` pairs)* | `1/6` | `0/5` |
| **`mneme-kv v4.1` Turbo** | **`11.75`** | **`25/37` (`67.6%`, +16.2pp)** | `7/10` | **`13/16`** *(`5/8` pairs)* | `1/6` | **`4/5`** |
| **`mneme-kv v4.1` Balanced** | **`10.13`** | **`25/37` (`67.6%`, +16.2pp)** | **`9/10`** | **`14/16`** ***(6/8 = 3× pairs)*** | **`2/6`** | `0/5` |

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (10L Native QSA + MTP)</b></summary>

<br>

**DDR4-3200 (Measured · `4250M` SSD, Zero-Lag `-t 4` CPU, `0` UI drops)**

| Context | Stock QSA | `mneme-kv v4.1 QSA K8V4 + MTP` | RAM Hit | Multi-Sample Chat-Templated RULER |
| --- | ---: | ---: | ---: | --- |
| **32K** *(19 Q / 29 items)* | `6.0 tok/s` | **`8.03–11.0 tok/s`** *(+34%–83%)* | **`97.4%`** | **`29/29 (100.0%)`**: `S 8/8, MK 12/12, VT 4/4, CWE 5/5` |
| **128K–256K** *(C++ bench)* | — | **`4.46 / 5.20 ms/t`** *(7.3×–12.8× vs v3.0)* | — | — |

</details>

<details>
<summary><img src="assets/models/recursivesi.png" width="22" alt="" align="middle"> &nbsp;<b>Flint v1.1 (40B-A2.5B · 14L NoPE + <code>attn_sinks</code>)</b></summary>

<br>

**DDR4-3200 (Measured · `6500M` SSD, Zero-Lag `-t 4` CPU, `0` UI drops)**

| Context | Stock FP16 KV RAM | **`mneme-kv v4.1 ISWA + Sinks`** | Peak WS | Multi-Sample RULER |
| --- | ---: | ---: | ---: | --- |
| **32K** *(19 Q / 29 items)* | `896 MiB` | **`6.4–8.8 tok/s`** *(106.5 MiB KV)* | `9.02 GiB` | **`25/29 (86.2%)`**: **`MK 12/12, VT 4/4` (100%)**, `S 6/8`, `CWE 3/5` |
| **256K** *(ctx smoke)* | `7,168 MiB` | **`9.63 tok/s`** *(322 MiB KV = **22.3×** smaller)* | `9.32 GiB` | `100.0%` RAM hit |

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="assets/models/liquid-light.svg"><img src="assets/models/liquid-dark.svg" width="22" alt="" align="middle"></picture> &nbsp;<b>LFM2.5-24B-A2B (10L GQA)</b></summary>

<br>

**DDR4-3200 (Measured · `6000M` SSD, Zero-Lag `-t 4` CPU, `0` UI drops)**

| Context | With `DSpark` (dense KV) | **`mneme-kv v4.1` (no draft at `>=32K`)** | Peak WS | Notes |
| --- | ---: | ---: | ---: | --- |
| **32K** *(Live)* | `5.2–6.4 tok/s` | **`9.22 tok/s` (+77%)** · `87.1 t/s` prefill | **`6.91 GiB`** | `CWE-top5 5/5 (100%)` · `90.8%` RAM hit |
| **128K–256K** *(C++ bench)* | — | **`4.61 / 4.19 ms/t`** *(6.5×–14.9× vs v3.0)* | — | — |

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
cfg.kv_quant_mode             = MNEME_KV_QUANT_K8V4; // 16–28 KiB pages (2.29x smaller than FP16)
cfg.enable_hierarchical_quest = 1;                   // 2-level SUPER_PAGES=8 (>=32K) + per-head anchors
cfg.max_budget_pages          = 96;                  // Balanced cap (64 Turbo, 128 Agent-Safe)
cfg.min_budget_pages          = 16;                  // Streaming/Retrieval floor
cfg.max_ram_pages             = 256;                 // HiSparse constant RAM ceiling at 128K–256K
cfg.step_reuse_interval       = 4;                   // FreeKV cosine-guarded reuse
cfg.reuse_cosine_thresh       = 0.85f;               // Mean-head query cosine threshold
cfg.reuse_min_head_cosine     = 0.70f;               // v4.1: Per-head min cosine guard (catches 1/32 pivots)
cfg.coverage_target           = 0.90f;               // v4.1: Focused-head Twilight UB coverage target
cfg.expand_max_pages          = 144;                 // v4.1: Auto-expand ceiling w/ cache-aware LRU headroom
cfg.adaptive_top_p            = 0.85f;               // Per-head safe score-adaptive stop
cfg.num_threads               = 1;                   // 0 extra OS threads with cooperative _mt_ calls
cfg.nvme_slab_path            = "D:\\kv_slab.bin";
mneme_kv_handle_t* kv         = mneme_kv_create(&cfg);

// Cooperative external-threadpool entrypoints (standard OR learned attn_sinks for Flint/GPT-OSS)
mneme_kv_step_batch_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, ith, nth);
mneme_kv_step_batch_sinks_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, sinks, ith, nth);
mneme_kv_destroy(kv);
```

[Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE)

<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv v4.0 — Sub-Linear 4K–256K Sparse KV-Cache Engine for CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Sub-linear 4K–256K long-context LLM inference on CPU — 2.78 ms/tok KV at 128K in 6.2 GiB RAM.</h3>
<p align="center">Zero training · 2-level Hierarchical Quest · <code>HiSparse</code> 256-page RAM cap · <code>FreeKV</code> cosine <code>StepReuse=6</code> · Native <code>attn_sinks</code> (Flint v1.1).</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">API</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mneme-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v4.0.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v4.0.0" /></a>
  <img src="https://img.shields.io/badge/128K%20LIVE-16.0%20tok%2Fs%20(2.78ms)-18D860?style=for-the-badge&labelColor=111015" alt="128K Live" />
  <img src="https://img.shields.io/badge/TESTS-20%2F20%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="20/20 Tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, pure CPU.** Caps active KV RAM to `≤256` hot pages (`HiSparse`) and streams cold pages from NVMe via Direct I/O — powering [`TheRofli/mnemonic v6.3`](https://github.com/TheRofli/mnemonic) and standalone C99 / `llama.cpp` apps (`13.1×–14.9×` faster than `v3.0` at `256K`).

## Models

<details>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B (28L GQA)</b></summary>

<br>

**DDR4-3200 (Measured · Zero-Lag `-t 3` CPU, 5 of 8 physical cores free, `0` UI drops)**

| Context | Stock `llama.cpp` | `mneme-kv v3.0` | **`mneme-kv v4.0 K8V4` (`4600M` SSD)** | Peak RAM | KV Latency | Live RULER |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **32K** | 3.1 tok/s | 13.8 tok/s *(4.53ms)* | **14.7 tok/s** *(4.7× Stock)* | 6.04 GiB | **2.89 ms/t** | `S 1/1, MK 2/2, VT 1/1` *(100%)* |
| **64K** | ~1.5 tok/s* | — | **15.1 tok/s** | 6.12 GiB | **3.40 ms/t** | `S 1/1, MK 2/2, VT 1/1` *(100%)* |
| **128K** | OOM / <0.8* | — | **16.0 tok/s** *(224 MiB KV vs 3.5 GiB!)* | **6.23 GiB** | **2.78 ms/t** | `S 1/1, CWE 5/5` *(Balanced `maxP=96` for MK/VT)* |

**DDR5-5600+ *(Estimated — not yet tested)***

| Context | Stock `llama.cpp` | **`mneme-kv v4.0 K8V4`** |
| --- | ---: | ---: |
| **32K–64K** | ~2.7–5.5 tok/s | **~24–28 tok/s** *(SSD)* · ~30–36 *(Full-RAM)* |
| **128K** | ~1.4 tok/s | **~26–29 tok/s** *(SSD)* · ~30–35 *(Full-RAM)* |

</details>

<details>
<summary><img src="assets/models/recursivesi.png" width="22" alt="" align="middle"> &nbsp;<b>Flint v1.1 (40B-A2.5B · 14L NoPE + <code>attn_sinks</code>)</b></summary>

<br>

**DDR4-3200 (Measured · `6500M` SSD, Zero-Lag `-t 4` CPU, `0` UI drops)**

| Context | Stock FP16 KV RAM | **`mneme-kv v4.0 ISWA + Sinks`** | KV Latency (`attn` / `io`) | Peak WS | Live RULER |
| --- | ---: | ---: | ---: | ---: | --- |
| **32K** | `896 MiB` | **8.79 tok/s** *(106.5 MiB KV)* | **1.32** / `0.86 ms/t` | 8.99 GiB | **`S 1/1, MK 2/2, VT 1/1` (100%)** |
| **256K** *(ctx smoke)* | `7,168 MiB` | **9.63 tok/s** *(322 MiB KV = **22.3×** smaller!)* | **0.65** / `0.00 ms/t` | **9.32 GiB** | `100.0%` RAM hit |

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (10L Native QSA + MTP)</b></summary>

<br>

**DDR4-3200 (Measured · `4250M` SSD, Zero-Lag `-t 4` CPU, `0` UI drops)**

| Context | Stock QSA | `mneme-kv v3.0` | **`mneme-kv v4.0 QSA K8V4 + MTP`** | KV Latency | Live RULER |
| --- | ---: | ---: | ---: | ---: | --- |
| **16K** | 5.0 tok/s | 9.1 tok/s | **9.1 tok/s** *(+82% vs Stock)* | 4.68 ms/t | **100%** (4/4) |
| **32K** | 6.0 tok/s | 7.5 tok/s | **8.92 tok/s** *(+48.7% vs Stock!)* | **1.71 ms/t** | **`S 1/1, MK 2/2` (100%)** |
| **128K–256K** *(C++ bench)* | — | 32.6 / 66.6 ms | **4.46 / 5.20 ms/t** *(7.3×–12.8×)* | **`< 5 ms/t`** | — |

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="assets/models/liquid-light.svg"><img src="assets/models/liquid-dark.svg" width="22" alt="" align="middle"></picture> &nbsp;<b>LFM2.5-24B-A2B (10L GQA)</b></summary>

<br>

**DDR4-3200 (Measured · Zero-Lag `-t 4` CPU)**

| Context | `mneme-kv v3.0` (C++) | **`mneme-kv v4.0` (`K8V4`)** | Speedup |
| --- | ---: | ---: | ---: |
| **32K** *(Live `6000M` SSD)* | — | **0.22 ms/t KV** *(95.0% hit, `104.2 t/s` prefill)* | `7.79 GiB` WS |
| **128K** *(C++ 10L bench)* | `30.09 ms/t` | **4.61 ms/t** *(RAM)* · **5.7 ms/t** *(NVMe)* | **6.53×** |
| **256K** *(C++ 10L bench)* | `62.52 ms/t` | **4.19 ms/t** *(RAM)* · **6.24 ms/t** *(NVMe)* | **14.92×** |

</details>

## Benchmarks

<p align="center">
  <img src="assets/kv-scaling-chart.svg" alt="mneme-kv v4.0 Live Speed and 32K-256K Scaling Benchmarks" width="100%" />
</p>

[Full benchmarks, 32K–256K scaling tables & raw JSONs →](docs/BENCHMARKS.md)

## Quickstart

**[Download `mneme-kv v4.0.0` for Windows x64 →](https://github.com/TheRofli/mneme-kv/releases/latest)**  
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
cfg.enable_hierarchical_quest = 1;                   // 2-level SUPER_PAGES=8 bounding boxes
cfg.max_budget_pages          = 64;                  // O(1) constant compute cap at 64K–256K (96 in Balanced)
cfg.min_budget_pages          = 12;                  // Streaming/Retrieval floor
cfg.max_ram_pages             = 256;                 // HiSparse constant RAM ceiling at 128K–256K
cfg.step_reuse_interval       = 6;                   // FreeKV cosine-guarded reuse
cfg.reuse_cosine_thresh       = 0.85f;               // Auto-refresh Quest on topic shift
cfg.adaptive_top_p            = 0.75f;               // Score-adaptive pruning
cfg.num_threads               = 1;                   // 0 extra OS threads with cooperative _mt_ calls
cfg.nvme_slab_path            = "D:\\kv_slab.bin";
mneme_kv_handle_t* kv         = mneme_kv_create(&cfg);

// Cooperative external-threadpool entrypoints (standard OR learned attn_sinks for Flint/GPT-OSS)
mneme_kv_step_batch_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, ith, nth);
mneme_kv_step_batch_sinks_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, sinks, ith, nth);
mneme_kv_destroy(kv);
```

[Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE)

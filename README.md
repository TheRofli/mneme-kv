<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv v3.0 — Sparse KV-Cache Engine for CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Long-context LLM inference (4K–256K) on CPU with 5×–11× less KV RAM and 4× lower KV latency.</h3>
<p align="center">Zero training · Zero-<code>vpsignb</code> AVX2 <code>K8V4</code> · Cooperative <code>ggml-MT</code> · <code>LServe StepReuse</code> · 100% 16K–32K RULER.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">API</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mneme-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v3.0.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v3.0.0" /></a>
  <img src="https://img.shields.io/badge/16K--32K%20RULER-100%25%20(12%2F12)-18D860?style=for-the-badge&labelColor=111015" alt="100% RULER" />
  <img src="https://img.shields.io/badge/TESTS-16%2F16%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="16/16 Tests" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

**Free, open source, pure CPU.** Keeps the hottest `20%` of KV pages in RAM and streams the rest from NVMe via Direct I/O — powering [`TheRofli/mnemonic v6.2`](https://github.com/TheRofli/mnemonic) and standalone C99 / `llama.cpp` apps.

## Models

<details>
<summary><img src="assets/models/openbmb.png" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b></summary>

<br>

**DDR4-3200 (Measured · Zero-Lag `-t 3` CPU, 5 of 8 physical cores free)**

| Context | Stock `llama.cpp` | `mneme-kv v2.1` | **`mneme-kv v3.0 K8V4`** | Peak RAM | RULER |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4K** | 8.4 *(Q8)* · 11.9 *(F16)* | 16.9 *(14.1 SSD)* | **15.3–19.4 tok/s** *(**14.7** in 5.6 GiB)* | 7.8 / 5.6 GiB | 100% Pure-RAM |
| **16K** | 5.7 tok/s | 12.2–16.1 *(8.7 SSD)* | **17.0 tok/s** *(**14.5** in 5.6 GiB · `2.98×`)* | 8.0 / 5.6 GiB | **100%** (4/4) |
| **32K** | 3.1 tok/s | 9.5–11.9 *(7.5 SSD)* | **14.3–17.8 tok/s** *(**14.1** in 5.6 GiB · `5.74×`)* | 8.0 / 5.6 GiB | **100%** (4/4) |

**DDR5-5600+ *(Estimated — not yet tested)***

| Context | Stock `llama.cpp` | **`mneme-kv v3.0 K8V4`** |
| --- | ---: | ---: |
| **4K** | ~15–21 tok/s | ~29–34 tok/s |
| **16K** | ~10 tok/s | ~29–31 tok/s |
| **32K** | ~5.5 tok/s | ~25–31 tok/s |

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (Native QSA + MTP)</b></summary>

<br>

**DDR4-3200 (Measured · `~8.2 GiB` RAM, Zero-Lag `-t 4` CPU)**

| Context | Stock QSA | `mneme-kv v2.1` | **`mneme-kv v3.0 QSA K8V4 + MTP`** | RULER |
| --- | ---: | ---: | ---: | ---: |
| **16K** | 5.0 tok/s | 7.1–8.0 tok/s | **9.1 tok/s** *(+82% vs Stock)* | **100%** (4/4) |
| **32K** | 6.0 tok/s | 7.7 tok/s (`-t 5`) | **7.5 tok/s** *(+25%, Zero-Lag `-t 4`)* | 91.0% RAM hit |

**DDR5-5600+ *(Estimated — not yet tested)***

| Context | Stock QSA | **`mneme-kv v3.0 QSA K8V4 + MTP`** |
| --- | ---: | ---: |
| **16K** | ~8–9 tok/s | ~15–16 tok/s |
| **32K** | ~9–10 tok/s | ~13–14 tok/s |

</details>

## Benchmarks

<p align="center">
  <img src="assets/kv-scaling-chart.svg" alt="mneme-kv v3.0 Live Speed and 16K-32K RULER Benchmarks" width="100%" />
</p>

[Full benchmarks, 8K–64K microbenchmarks & raw JSONs →](docs/BENCHMARKS.md)

## Quickstart

**[Download `mneme-kv v3.0.0` for Windows x64 →](https://github.com/TheRofli/mneme-kv/releases/latest)**  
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
cfg.kv_quant_mode       = MNEME_KV_QUANT_K8V4; // 28 KiB pages (2.29x smaller than FP16)
cfg.adaptive_top_p      = 0.75f;               // optional score-adaptive pruning
cfg.step_reuse_interval = 4;                   // LServe-style temporal Quest reuse (always fresh after prefill)
cfg.num_threads         = 1;                   // 0 extra OS threads when using cooperative _mt_ entrypoints!
cfg.nvme_slab_path      = "D:\\kv_slab.bin";
mneme_kv_handle_t* kv   = mneme_kv_create(&cfg);

// Cooperative external-threadpool entrypoint (called by all nth worker threads ith=0..nth-1)
mneme_kv_step_batch_mt_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, ith, nth);
mneme_kv_destroy(kv);
```

[Benchmarks](docs/BENCHMARKS.md) · [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic) · [Contribute](CONTRIBUTING.md) · [MIT License](LICENSE)

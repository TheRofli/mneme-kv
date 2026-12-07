<p align="center">
  <img src="assets/hero-banner.svg" alt="mneme-kv v2.1 — Zero-Training Sparse KV-Cache Engine for CPU + NVMe SSD" width="100%" />
</p>

<h3 align="center">Long-context LLM &amp; MoE inference (4K–256K) on CPU with 5×–11× less KV RAM.</h3>
<p align="center">Zero training · GQA-tiled AVX2 <code>K8V4</code> kernels · Native QSA + MTP · 100% 16K–32K RULER.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#api">C99 API</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

<p align="center">
  <a href="https://github.com/TheRofli/mneme-kv/releases/latest"><img src="https://img.shields.io/badge/RELEASE-v2.1.0-2EE6C5?style=for-the-badge&labelColor=111015" alt="Release v2.1.0" /></a>
  <img src="https://img.shields.io/badge/16K--32K%20RULER-100%25%20(18%2F18)-18D860?style=for-the-badge&labelColor=111015" alt="100% RULER 18/18" />
  <img src="https://img.shields.io/badge/C%2B%2B%20TESTS-15%2F15%20PASS-FFB800?style=for-the-badge&labelColor=111015" alt="15/15 Tests Pass" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-18D860?style=for-the-badge&labelColor=111015" alt="MIT License" /></a>
</p>

---

**Free, open source, and pure CPU.** `mneme-kv` is a zero-training C++20 / C99 sparse KV-cache engine that keeps the hottest `20%` of KV pages in RAM and streams the cold `80%` from NVMe SSD via Direct I/O (`OVERLAPPED | NO_BUFFERING` / POSIX) — powering long-context inference inside **[`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic)** and standalone `llama.cpp` / C99 apps.

<p align="center">
  <img src="assets/pipeline.svg" alt="Parallel Quest alpha=0.25 + (b+1) -> K8V4 20% RAM / 80% NVMe -> Async Direct I/O + MTP -> GQA-Tiled AVX2 Sparse-V" width="100%" />
</p>

- **GQA + Token-Tiled AVX2 & Parallel Quest (`2.02×` faster than `v2.0`):** Reads `K` once and dequantizes `V` once across all GQA query heads sharing a KV head (`592.5 µs` at `32K` — **`14.88×`** faster than `v2.0` Dense FP16, lifting live `4K` CPU decode by **`+42%`**).
- **Asymmetric `K8V4` (`28 KiB` pages, `2.29×` smaller RAM & SSD):** Exact `Q8_0` keys for lossless scores + `Q4_0` values with `Sparse-V` skip — avoiding stock `llama.cpp`'s `q8_0` CPU flash-attention slowdown while passing **`18/18` (`100.0%`)** real `16K–32K` RULER tasks.
- **Score-Adaptive Pruning + Native QSA & MTP (`n ≤ 4`):** Short-circuits local layers (`top_p=0.75`) for up to **`16.1 tok/s`** at `16K`, and supports density-ranked Native QSA + speculative MTP verification (`Qwen4-35B` up to **`8.0 tok/s`** at `16K`, **`7.7 tok/s`** at `32K`).

---

## Models

Click a model below to view live measured **DDR4-3200** results alongside separate **DDR5-5600+** projections.

<details>
<summary><img src="assets/models/minicpm.svg" width="22" alt="" align="middle"> &nbsp;<b>MiniCPM5-15B-A2.5B</b> · <i>28L GQA (28Q / 4KV / d=128) · up to 3.06× faster at 32K · 100% RULER</i></summary>

<br>

**Measured — DDR4-3200 (Pure CPU, Ryzen 7 5800XT + Samsung 970 EVO Plus NVMe)**

| Context | Mode | Stock `llama.cpp` | **`mneme-kv v2.1 K8V4`** | Peak RAM WS | RULER (`S / MK / VT / CWE`) |
|---|---|---:|---:|---:|---:|
| **`4K`** | Full-RAM / `4600M` MoE-SSD | `11.9` / `10.9 tok/s` | **`16.9`** / **`14.1 tok/s`** (`0` drops) | `8.02` / `5.62 GiB` | `100% RAM hit` |
| **`16K`** | Full-RAM (`20/80` NVMe) | `5.7` FP16 / `4.4` Q8 | **`12.2`** *(Fixed)* · **`11.5–16.1`** *(Adapt 0.75)* | `7.88 GiB` | **`100.0%` (`8/8` runs)** |
| **`16K`** | `4600M` MoE-SSD + Turbo | `5.7 tok/s` *(Full-RAM)* | **`8.7 tok/s`** (`1.53×` vs Stock FR) | **`5.56 GiB`** | `hit 85.0%` |
| **`32K`** | Full-RAM (`20/80` NVMe) | `3.1 tok/s` (`8.73 GiB`) | **`9.5–11.9 tok/s`** (`3.06×`!) | `7.96 GiB` | **`100.0%` (`6/6` runs)** |
| **`32K`** | `4600M` MoE-SSD + Turbo | `3.1 tok/s` *(Full-RAM)* | **`7.5 tok/s`** (`2.42×` vs Stock FR) | **`5.63 GiB`** (`-3.1G`) | `hit 81.9%` |

**Estimated — DDR5-5600+ *(Projected — live DDR5 hardware tests pending)***

| Context | Mode | Est. Stock `llama.cpp` | **Est. `mneme-kv v2.1 K8V4`** | Notes |
|---|---|---:|---:|---|
| **`4K`** | Full-RAM / `4600M` MoE-SSD | `~21` / `~19 tok/s` | **`~29–31`** / **`~24–26 tok/s`** | Bandwidth-scaled estimate |
| **`16K`** | Full-RAM (`20/80` NVMe) | `~10 tok/s` | **`~21–28 tok/s`** | Pending DDR5-5600/6000 run |
| **`32K`** | Full-RAM / `4600M` MoE-SSD | `~5.5 tok/s` | **`~16–20`** / **`~12–14 tok/s`** | Pending DDR5-5600/6000 run |

</details>

<details>
<summary><img src="assets/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B (57B)</b> · <i>10L Native QSA (16Q / 2KV / d=256) + FR-Spec 65k MTP · 100% 16K RULER</i></summary>

<br>

**Measured — DDR4-3200 (Pure CPU, `4250M` MoE-SSD Tier, `~8 GiB` RAM)**

| Context | Mode | Stock QSA `FP16` | **`mneme-kv v2.1 Native QSA K8V4`** | Peak RAM WS | RULER (`S / MK / VT / CWE`) |
|---|---|---:|---:|---:|---:|
| **`16K`** | NO-SPEC (`25/75` NVMe) | `5.0 tok/s` (`7.10 GiB`) | **`5.8 tok/s`** (`+16.0%`) | **`6.83 GiB`** | `hit 91.8%` |
| **`16K`** | **`+ FR-Spec 65k MTP (+Turbo-A)`** | `5.0 tok/s` | **`7.1–8.0 tok/s`** (`+44%`, `0` drops) | `8.19 GiB` | **`100.0%` (`4/4` families)** |
| **`32K`** | **`+ FR-Spec 65k MTP + Turbo-A`** | `6.0 tok/s` (`648.6 s` wall) | **`7.7 tok/s`** (`+28.3%`, `629.8 s` wall) | `8.36 GiB` | `hit 91.8–95.6%` |

**Estimated — DDR5-5600+ *(Projected — live DDR5 hardware tests pending)***

| Context | Mode | Est. Stock QSA `FP16` | **Est. `mneme-kv v2.1 QSA + MTP`** | Notes |
|---|---|---:|---:|---|
| **`16K`** | `4250M` MoE-SSD + `65k` MTP | `~8–9 tok/s` | **`~12–14 tok/s`** | Bandwidth-scaled estimate |
| **`32K`** | `4250M` MoE-SSD + `65k` MTP | `~9–10 tok/s` | **`~13–14 tok/s`** | Pending DDR5-5600/6000 run |

</details>

---

## Benchmarks

<p align="center">
  <img src="assets/kv-scaling-chart.svg" alt="mneme-kv v2.1 Live 4K-32K Speed and 16K-32K RULER Accuracy Chart" width="100%" />
</p>

Full tables, standalone `8K–64K` microbenchmarks (`592.5 µs` at `32K`), `15/15` C++ unit-test metrics, and raw JSON provenance logs live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

---

## Quickstart

### Prebuilt Windows x64 Library

**[Download `mneme-kv v2.1.0` for Windows x64 →](https://github.com/TheRofli/mneme-kv/releases/latest)**  
<sub>Includes `mneme_kv.dll`, `mneme_kv_static.lib`, `include/mneme_kv/mneme_kv.h`, `python/mneme_kv.py`, `bench_mneme_kv.exe`, and `SHA256SUMS.txt`.</sub>

### Build from Source (`15/15` Unit Tests PASS, `/W4` Zero Warnings)

```powershell
# Windows (MSVC 2022, /O2 /arch:AVX2 /W4)
cmake -S . -B build -A x64
cmake --build build --config Release --parallel 8
ctest --test-dir build -C Release --output-on-failure
.\build\Release\bench_mneme_kv.exe
```

```bash
# Linux / macOS (GCC / Clang, -O3 -mavx2 -mfma -mf16c)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

---

## C99 API

Zero-dependency C99 ABI ([`include/mneme_kv/mneme_kv.h`](include/mneme_kv/mneme_kv.h)) and Python `ctypes` wrapper ([`python/mneme_kv.py`](python/mneme_kv.py)):

```c
#include "mneme_kv/mneme_kv.h"

mneme_kv_config_t cfg;
mneme_kv_default_config(&cfg);           // v2.1: alpha=0.25, (b+1) co-fetch, GQA-tiling, cross-step PF
cfg.kv_quant_mode  = MNEME_KV_QUANT_K8V4; // 2.29x smaller RAM & NVMe (28 KiB pages)
cfg.adaptive_top_p = 0.75f;              // optional score-adaptive per-layer budget (0.0f = fixed 12.5%)
cfg.nvme_slab_path = "D:\\kv_slab.bin";   // or NULL + cfg.ram_fraction = 1.0f for Pure-RAM
mneme_kv_handle_t* kv = mneme_kv_create(&cfg);

// Standard GQA/MHA (supports speculative MTP 1 <= n_tokens <= 4 + auto async NVMe prefetch):
mneme_kv_step_batch_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048);

// Hybrid QSA external-index models (e.g. Qwen4-35B-A3B):
mneme_kv_step_batch_qsa_fp32(kv, layer, pos0, n_tokens, q, k, v, out, kq_scale, 2048, sel_cells, n_sel);

mneme_kv_destroy(kv);
```

---

## Docs & Ecosystem

[Full Benchmarks & Raw JSONs](docs/BENCHMARKS.md) · [`TheRofli/mnemonic` (Pure-CPU MoE + NVMe Engine)](https://github.com/TheRofli/mnemonic) · [Contributing](CONTRIBUTING.md) · [MIT License](LICENSE)

<sub>Builds on ideas from Quest (ICML'24), InfiniGen (OSDI'24), BasinKV/OasisKV, SolidAttention (FAST'26), KVSwap (MobiSys'26), and ShadowKV — engineered for pure-CPU AVX2 + Win32/POSIX Direct I/O.</sub>

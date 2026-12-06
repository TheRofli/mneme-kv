# `mneme-kv` Benchmarks & Cross-Architecture Validation

All measurements below were collected on real models (`Qwen/Qwen2.5-7B-Instruct`, `ibm-granite/granite-3.1-3b-a800m-instruct` MoE, and live `llama.cpp` + `MiniCPM5-15B-A2.5B` inside `TheRofli/mnemonic`), unseen long documents (`8` held-out `8,192`-token documents across `4` domains: `wikitext-103`, `torch/transformers` source code, `fineweb-edu`, `hotpot_qa`; stratified split `PCG64(20261206)`), and real hardware (`AMD Ryzen 7 5800XT` 8C/16T AVX2 + `Samsung SSD 970 EVO Plus 1TB NVMe`, Windows 11, `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`).

> **Raw Provenance:** All raw JSON outputs, CSV grids, and reproduction scripts for Sections 1–4.1 live in **[`../experiments/raw_gate_studies/`](../experiments/raw_gate_studies/)** (`kv_gate1_results.json`, `kv_moe_results.json`, `kv_pareto_svd_results.json`, `win_pareto_nvme_results.json`, `win_nvme_true_overlap.json`). Note that `v1.x` live integration in `mnemonic` (`Section 4.3`) runs synchronous Quest (`mneme_kv_step_batch_fp32`); async mid-layer/cross-step prefetch inside `llama.cpp` and `32K–128K` RULER raw logs are tracked for `v2.0`.

---

## 1. Why Zero-Training `SpecQ_Q4_Mid` Beats Learned Adapters & SVD

Evaluated on `Qwen2.5-7B-Instruct`, comparing a trained rank-64 residual adapter (`MicroModel_ResidualQ`), offline `SVD(W_Q)` (`0` data), and native `Q4_0` / `Q8_0` quantization of `W_Q` (`0` training data, `0` extra RAM):

| `q̂_{L+1}` Predictor | Budget `B` | SSD Page | Cosine `q̂_{L+1}` | Held-out PPL | `ΔPPL` vs Dense | NIAH (`24` tests) | CPU (`8T AVX2`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `Dense_Exact` | `100%` | — | `1.0000` | `6.0405` | `0.000` | `100.0%` | — |
| `Quest_0NN_Sync` (ICML'24) | `12.5%` | `16 KiB` | `1.0000` | `6.0376` | `−0.003` | `100.0%` | No overlap |
| `CrossLayer_Copy_0NN` | `12.5%` | `16 KiB` | — | `6.4527` | `+0.412` | `0.0%` *(collapse)* | `0 µs` |
| `MicroModel_ResidualQ` *(trained r=64)* | `12.5%` | `16 KiB` | `0.9803` | `6.0512` | `+0.011` | `100.0%` | `+47 µs` + `W_Q` |
| `SpecQ_SVD64_Mid` *(0 data)* | `12.5%` | `16 KiB` | `0.9120` | `6.1649` | `+0.124` | `87.5%` *(FAIL)* | `8.3 µs` |
| `SpecQ_Full_Start` *(bf16, layer start)* | `12.5%` | `16 KiB` | `0.9661` | `6.0795` | `+0.039` | `100.0%` | `~600 µs` |
| **`SpecQ_Q4_Mid` (`Q4_0`, pre-FFN)** | **`12.5%`** | `16 KiB` | **`0.9784`** | **`6.0547`** | **`+0.014`** | **`100.0%`** | **`107.3 µs`** |
| **`SpecQ_INT8_Mid` (`Q8_0`, pre-FFN)** | `12.5%` | `16 KiB` | **`0.9795`** | **`6.0612`** | **`+0.021`** | **`100.0%`** | **`87.8 µs`** |
| **`SpecQ_Q4_Mid_64KiB`** | **`12.5%`** | **`64 KiB`** | **`0.9784`** | **`6.0903`** | **`+0.050`** | **`100.0%`** | **`107.3 µs`** |
| `SpecQ_Q4_Mid_64KiB` | `25.0%` | `64 KiB` | `0.9784` | **`5.9923`** | **`−0.048`** | **`100.0%`** | `107.3 µs` |

---

## 2. Cross-Architecture Validation on 40-Expert MoE (`IBM Granite-3.1-3B-A800M-Instruct`)

Native `bf16` (`32` layers, `40` routed experts, `top-8`, `8` KV heads, `128K` context; verified against Hugging Face reference: `cos_sim = 0.99979`, `top1_match = True`):

| Configuration | Budget `B` | Cosine `q̂_{L+1}` | Held-out PPL | NIAH (`24` tests) |
|---|---:|---:|---:|---:|
| `Dense_Exact` | `100%` | `1.0000` | `6.1124` | `100.0%` (`24/24`) |
| `Quest_Sync` | `12.5%` | `1.0000` | `6.2363` | `100.0%` (`24/24`) |
| `SpecQ_Q4_Start` *(layer start)* | `12.5%` | `0.9579` | `6.2851` | `91.67%` (`22/24`) |
| **`SpecQ_Q4_Mid` *(before 40-expert MoE)*** | **`12.5%`** | **`0.9873`** | **`6.2500`** | **`100.0%` (`24/24`)** |
| **`SpecQ_Q4_Mid_64KiB` (`Grp4/Shared`)** | **`12.5%`** | **`0.9873`** | **`6.2054`** | **`95.83%` (`23/24`)** |
| `SpecQ_Q4_Mid` | `10.0%` | `0.9873` | `6.2275` | `83.33%` (`20/24`) |

---

## 3. `RAM / SSD` Pareto Curve & `LRU <-> S3-FIFO` Phase Transition (`B = 12.5%`, `64 KiB` Pages)

| `RAM / SSD` Split | `S3-FIFO` Hit (`Qwen` / `Granite MoE`) | `LRU` Hit (`Qwen` / `Granite MoE`) | `128K` 7B (`tok/s`, `%` of RAM) | `128K` MoE `8 ms/L` (`tok/s`, `%` of RAM) |
|---|---:|---:|---:|---:|
| `5% / 95%` | `13.3%` / `13.7%` | `0.24%` / `0.28%` *(LRU collapse)* | — | `1.35` (`30.4%`) |
| `10% / 90%` | `37.9%` / `38.7%` | `11.2%` / `11.0%` *(S3-FIFO `3.5×` better)* | `2.12` (`17.8%`) | `1.89` (`42.3%`) |
| **`15% / 85%`** *(knee)* | `86.1%` / `84.1%` | `85.8%` / `84.8%` | `8.20` (`68.9%`, `+74.1%` vs Quest) | **`4.10` (`91.8%`, `+32.1%` vs Quest)** |
| **`20% / 80%`** *(optimum)* | `92.8%` / `91.5%` | **`93.9%` / `93.0%`** *(LRU wins)* | **`11.12` (`93.5%`, `+47.6%` vs Quest)** | **`4.35` (`97.4%`, `+18.2%` vs Quest)** |
| `25% / 75%` | `94.7%` / `93.8%` | `96.1%` / `95.4%` | `10.85` (`91.2%`, `+54.2%` vs Quest) | `4.34` (`97.2%`) |
| `30% / 70%` | `95.3%` / `94.6%` | `97.0%` / `96.4%` | `10.93` (`91.8%`, `+47.0%` vs Quest) | `4.34` (`97.3%`) |

*Pure-RAM ceiling without SSD: `11.90 tok/s` for 7B (`3 ms/layer`) and `4.46 tok/s` for MoE (`8 ms/layer`).*

---

## 4. Live Compiled Library & End-to-End Benchmarks (`Ryzen 7 5800XT` + `Samsung 970 EVO Plus`)

### 4.1. Raw NVMe Profile (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`)
- `16 KiB QD32`: `0.352 GB/s` (`p50 = 1.50 ms`)
- **`64 KiB QD16`: `0.876 GB/s` (`p50 = 0.97 ms`, `2.5×` faster than `16 KiB`)**
- `512 KiB QD8`: `2.121 GB/s` (`p50 = 1.84 ms`)

### 4.2. `bench_mneme_kv.exe` — 8-Core AVX2/F16C Sparse GQA (Pure RAM, 28Q / 4KV / d=128)

| Context Length | `Dense 100%` (1 layer / 28 layers) | `Sparse 12.5%` (1 layer / 28 layers) | Speedup |
|---|---:|---:|---:|
| `8,192` | `1.13 ms` / `31.5 ms/tok` | **`0.27 ms` / `7.5 ms/tok`** | **`4.18×`** |
| `32,768` | `11.62 ms` / `325.3 ms/tok` | **`1.09 ms` / `30.4 ms/tok`** | **`10.71×`** |
| `65,536` | `20.43 ms` / `572.0 ms/tok` | **`2.45 ms` / `68.7 ms/tok`** | **`8.32×`** |

### 4.3. Live End-to-End Integration (`TheRofli/mnemonic v5.6.0` + `llama.cpp`, `MiniCPM5-15B-A2.5B`, `256K` Context)

In **`TheRofli/mnemonic v5.6.0`**, `mneme-kv` is auto-enabled by default whenever context length is **`≥ 16K`** (staying on lightweight stock RAM KV at `4K`). End-to-end pure-CPU (`4T`) measurement on `MiniCPM5-15B-A2.5B` at **`256K`** context:

| Engine / KV Mode | Context | Peak RAM | Decode Speed (`4T` CPU) | NIAH Retrieval | Notes |
|---|---:|---:|---:|---:|---|
| Stock `llama.cpp` (`FP16` KV) | `256K` | `12.45 GiB` | `7.0 tok/s` | Dense baseline | Full dense KV scan |
| Stock `llama.cpp` (`Q8_0` KV) | `256K` | `9.17 GiB` | `6.3 tok/s` | Dense baseline | Dequant overhead on dense scan |
| **`mnemonic v5.6.0` + `mneme-kv` (`20/80`)** | **`256K`** | **`7.07 GiB`** | **`11.9 tok/s`** | **`100%`** | **`+70–89%` faster, `-5.4 GiB` RAM vs FP16, `100%` NIAH after NVMe eviction** |

### 4.4. Numerical Parity & Bit-Exactness (`test_mneme_kv.exe`, `8/8 PASS`)
- **Test 1 — AVX2 `Q4/Q8/FP32` MatVec:** `fp32_max_err = 4.61e-6`, `Q8_cos = 0.999986`, `Q4_cos = 0.997488`.
- **Test 2 — Quest Upper-Bound Invariant:** `100%` satisfied across `51,200` checks.
- **Test 3 — AVX2 Online-Softmax GQA Attention** (with partial tail page, `T = 107`): `max_abs_err = 5.84e-8` vs FP64.
- **Test 4 — AdaptivePageCache (`LRU` vs `S3-FIFO`):** `lru_hits = 0` vs `s3_hits = 23` under cyclic scan thrashing (`slots <= 10` strictly bounded).
- **Test 5 — Windows `OVERLAPPED | NO_BUFFERING` NVMe `25/75` Roundtrip:** `dense_diff = 0.0`, `async_sparse_diff = 0.0` vs Pure-RAM (`155` NVMe writes, `19` async prefetch reads).
- **Test 6 — Pure C99 ABI:** All entrypoints (`create`, `append`, `quantize_wq`, `prefetch_next_mid`, `attend_layer`, `get_stats`, `reset`, `destroy`) verified.
- **Test 7 — `step_batch_fp32` Causal Prefill + Decode across Hybrid NVMe (`T = 180`):** `max_fp64_err = 8.10e-8` vs exact FP64 causal reference.
- **Test 8 — `mneme_kv_truncate` Mid-Page NVMe Rollback (`192 → 75 → +40`):** `max_diff = 0.0` vs clean Pure-RAM reference.

---

## 5. Active Research Direction — Potential GPU VRAM KV-Cache Offloading

> *Status: Exploratory / Active Research — not yet implemented or benchmarked on GPU.*

Sections 1–3 establish that transformer attention sparsity is highly localized (`93–95%` hit rate within a `20%` hot page budget) and predictable one layer ahead without training (`SpecQ_Q4_Mid`, `cos_sim 0.978–0.987`). Future work explores applying the same **`Quest + 20% Hot / 80% Cold`** tiered architecture to **GPU VRAM KV-cache offloading** — retaining hot KV pages and the `~3.1%` Quest index in VRAM while streaming cold `64 KiB` pages asynchronously across PCIe / Host RAM / NVMe to unlock `128K–1M` contexts on consumer GPUs without retraining or heavy KV quantization loss.

# `mneme-kv` Benchmarks & Cross-Architecture Validation (`v1.0` & `v2.0`)

All measurements below were collected on real models (`Qwen/Qwen2.5-7B-Instruct`, `ibm-granite/granite-3.1-3b-a800m-instruct` MoE, `MiniCPM5-15B-A2.5B`, and hybrid DeltaNet+QSA `Qwen4-35B-A3B` inside `TheRofli/mnemonic v6.0`) and real hardware (`AMD Ryzen 7 5800XT` 8C/16T Dual-Channel DDR4-3200 + `Samsung SSD 970 EVO Plus 1TB NVMe`, Windows 11, `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`).

> **Raw Provenance:**
> - **v2.0 Live `llama.cpp` + `16K–32K` RULER JSONs & Scripts:** [`../experiments/v2_live_benchmarks/`](../experiments/v2_live_benchmarks/) (`phase_b2_live_kv_results.json`, `ruler_eval_results.json`, `run_phase_b2_live_kv.py`, `run_phase_b2_qwen4.py`, `run_ruler_eval.py`).
> - **v1.0 Gate Studies (Qwen2.5-7B & Granite-3.1 MoE):** [`../experiments/raw_gate_studies/`](../experiments/raw_gate_studies/) (`kv_gate1_results.json`, `kv_moe_results.json`, `kv_pareto_svd_results.json`, `win_pareto_nvme_results.json`, `win_nvme_true_overlap.json`).

---

## 1. `mneme-kv v2.0` Live `llama.cpp` End-to-End Benchmarks (`16K–32K`)

Measured inside `TheRofli/mnemonic v6.0` (`CUDA_VISIBLE_DEVICES=""`, `-ngl 0`, `-tb 8 -b 512 -ub 512`, `LLAMA_MNEME_KV_THREADS=6–8`, strict post-prompt reply verification, `phase_b2_live_kv_results.json`):

### 1.1. `MiniCPM5-15B-A2.5B` (28L GQA, `28Q / 4KV / d=128`, `-t 4 -nr`)

| Context | Engine / KV Mode | Prefill (`t/s`) | Decode (`tok/s`) | Peak RAM WS | `ram_hit` | `pf_rd` / `sync_rd` | `io_wait` | UI Drops (`>16.6ms`) | Strict NIAH |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `16K` | Stock `llama.cpp` `FP16` KV | `66.8` | `5.70` | `8.28 GiB` | — | — | — | `0` | `PASS` |
| `16K` | Stock `llama.cpp` `Q8_0` KV (`-fa on`) | `20.6` | `4.40` | `8.08 GiB` | — | — | — | `130` (`73 ms`) | `PASS` |
| `16K` | **`mneme-kv v2.0 FP16`** (`20/80` NVMe) | **`77.9`** | **`11.20` (`1.96×`)** | `7.93 GiB` | `87.4%` | `1,044` / `3,784` | `225.1 ms` | `10` | **`PASS`** |
| `16K` | **`mneme-kv v2.0 Q8_0`** (`20/80` NVMe) | **`77.4`** | **`11.50` (`2.02×` / `2.61×`)** | **`7.90 GiB`** | **`87.8%`** | `1,059` / `3,674` | `237.1 ms` | `2` | **`PASS`** |
| `32K` | Stock `llama.cpp` `FP16` KV | `42.7` | `3.10` | `8.73 GiB` | — | — | — | `9` | `PASS` |
| `32K` | **`mneme-kv v2.0 FP16`** (`20/80` NVMe) | **`56.7`** | **`8.60` (`2.77×`)** | `8.04 GiB` | `84.5%` | `1,132` / `14,451` | `709.1 ms` | `3` | **`PASS`** |
| `32K` | **`mneme-kv v2.0 Q8_0`** (`20/80` NVMe) | **`56.1`** | **`9.10` (`2.94×`!)** | **`7.98 GiB`** | **`84.6%`** | `1,129` / `14,343` | **`673.2 ms`** | `47` | **`PASS`** |
| `32K` | **`mnemonic 4600M + mneme-kv v2.0 Q8_0`** | **`47.5`** | **`6.10` (`1.97×` vs Full-RAM Stock!)** | **`5.65 GiB` (`-3.08 GiB`)** | **`84.6%`** | `1,129` / `14,343` | `719.7 ms` | **`1`** | **`PASS`** |

*Key takeaway:* Stock `llama.cpp`'s CPU `-fa on -ctk q8_0 -ctv q8_0` regresses prefill by **`3.2×`** (`20.6` vs `66.8 t/s`) and decode by **`-23%`** (`4.40` vs `5.70 tok/s`). In contrast, `mneme-kv v2.0 Q8_0 + Sparse-V skip` beats even `FP16` on live decode (**`9.10` vs `8.60 tok/s` at 32K**) while cutting KV RAM & NVMe writes by `1.88×`.

### 1.2. `Qwen4-35B-A3B` Native QSA External-Index NVMe Offloading (`10` Full-Attn QSA Layers, `16Q / 2KV / d=256`, `4250 MiB` MoE-SSD, `-t 5`)

| Context | Engine / KV Mode | Prefill (`t/s`) | Decode (`tok/s`) | Peak RAM WS | `ram_hit` | `pf_rd` / `sync_rd` | `io_wait` | Strict NIAH |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `16K` | Stock `Qwen4 QSA FP16` | `44.6` | `5.00` | `7.10 GiB` | — | — | — | `PASS` |
| `16K` | **`mneme-kv v2.0 Native QSA FP16`** (`25/75`) | `43.1` | **`5.40` (`+8.0%`)** | `6.88 GiB` | `94.9%` | `540` / `1,190` | **`94.9 ms`** | **`PASS`** |
| `16K` | **`mneme-kv v2.0 Native QSA Q8_0`** (`25/75`) | `41.7` | **`5.50` (`+10.0%`)** | **`6.84 GiB`** | **`95.0%`** | `540` / `1,173` | `100.8 ms` | **`PASS`** |
| `32K` | Stock `Qwen4 QSA FP16` | `42.2` | `6.00` | `7.51 GiB` | — | — | — | `PASS` |
| `32K` | **`mneme-kv v2.0 Native QSA Q8_0`** (`20/80`) | `41.3` | `5.50` | **`6.98 GiB` (`-0.53 GiB`)** | **`92.7%`** | `1,620` / `5,165` | `320.1 ms` | *(cut off at `-n 32` preamble; `100%` in 16K RULER with `-n 128`)* |

*Architecture insight:* Projecting scattered 4-token QSA pools onto 32-token pages without ranking touched ~80% of pages (`47.4%` hit, `66K` sync reads). Switching to **QSA cell-density page ranking** capped at `ram_slots` cut sync NVMe reads by **`55.6×`** (`66,148 → 1,190`), cut `io_wait` by **`52.0×`** (`4,932 ms → 94.9 ms`), and lifted RAM hit rate to **`95.0%`**.

---

## 2. Real End-to-End `16K–32K` RULER Evaluation (`ruler_eval_results.json`)

Strict post-prompt verification (`temp=0`, `seed=42`, `-n 128`) across all 4 RULER families: Single Needle (`S-NIAH`), Multi-Key (`MK-NIAH`, 2 of 4 keys), 4-Hop Variable Tracking (`VT-4hop`), and Global Common Word Extraction (`CWE-top5`, 5 frequent words × 12 occurrences amidst 32 distractors):

| Model & Context | KV Mode | `S-NIAH-50` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **RULER Avg** | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM5 `16K`** | Stock `Dense FP16` | `1.00 (1/1)` | `1.00 (2/2)` | `1.00 (1/1)` | `1.00 (5/5)` | **`100.0%`** | `7.4–7.7` |
| **MiniCPM5 `16K`** | `mneme-kv v1.x` (`alpha=1.0, no co-fetch`) | `1.00 (1/1)` | **`0.00 (0/2)`** | `1.00 (1/1)`* | `1.00 (5/5)` | `75.0%` | `14.8–15.3` |
| **MiniCPM5 `16K`** | **`mneme-kv v2.0 FP16`** (`alpha=0.25 + b+1`) | **`1.00 (1/1)`** | **`1.00 (2/2)`** | **`1.00 (1/1)`** | **`1.00 (5/5)`** | **`100.0%`** | **`12.0–13.8`** |
| **MiniCPM5 `16K`** | **`mneme-kv v2.0 Q8_0`** (`alpha=0.25 + b+1`) | **`1.00 (1/1)`** | **`1.00 (2/2)`** | **`1.00 (1/1)`** | **`1.00 (5/5)`** | **`100.0%`** | **`8.6–13.4`** |
| **Qwen4-35B `16K`** | Stock `Qwen4 QSA FP16` (`4250M` MoE-SSD) | `1.00 (1/1)` | `1.00 (2/2)` | `1.00 (1/1)` | `1.00 (5/5)` | **`100.0%`** | `5.9–6.8` |
| **Qwen4-35B `16K`** | **`mneme-kv v2.0 Native QSA Q8_0`** (`25/75`) | **`1.00 (1/1)`** | **`1.00 (2/2)`** | **`1.00 (1/1)`** | **`1.00 (5/5)`** | **`100.0%`** | **`6.4–6.9`** |
| **MiniCPM5 `32K`** | Stock `Dense FP16` | `1.00 (1/1)` | `1.00 (2/2)` | `1.00 (1/1)` | `1.00 (5/5)` | **`100.0%`** | `4.7` |
| **MiniCPM5 `32K`** | `mneme-kv v1.x` (`alpha=1.0, no co-fetch`) | `1.00 (1/1)` | `1.00 (2/2)` | `1.00 (1/1)`* | **`0.40 (2/5)`** | `85.0%` | `12.1–13.0` |
| **MiniCPM5 `32K`** | **`mneme-kv v2.0 Q8_0`** (`alpha=0.25 + b+1`) | **`1.00 (1/1)`** | **`1.00 (2/2)`** | **`1.00 (1/1)`** | **`1.00 (5/5)`** | **`100.0%`** | **`10.6–10.9` (`2.3×`)** |

*\*Note: On `VT-4hop`, `v1.x` skipped the intermediate `VAR_GAMMA` hop in its explanation (`VAR_OMEGA = VAR_BETA = VAR_ALPHA = 73915`), whereas `v2.0` (`FP16` & `Q8_0`) recovered the exact 4-hop chain identically to Dense FP16.*

---

## 3. Standalone Kernel & Hybrid NVMe Microbenchmark (`bench_mneme_kv.exe` v2.0)

Seeded Gaussian + RoPE-like KV (`28Q / 4KV / d=128`, 8T AVX2, `Sparse-V` skip `diff > -13.8f`):

| Context | FP16 Dense (1L) | FP16 Sparse 12.5% (1L) | **`Q8_0 Sparse-V 12.5%` (1L)** | Speedup vs Dense |
|---|---:|---:|---:|---:|
| `8,192` | `1,300.8 µs` | `359.1 µs` (`3.62×`) | **`286.5 µs`** | **`4.54×`** |
| `32,768` | `8,818.5 µs` | `1,285.8 µs` (`6.86×`) | **`1,197.7 µs`** | **`7.36×`** |
| `65,536` | `19,677.8 µs` | `2,742.2 µs` (`7.18×`) | **`2,392.7 µs`** | **`8.22×`** |

Hybrid `20% RAM / 80% NVMe` (`16K` ctx, `8L`, `24 ms` FFN overlap):
- **`FP16`** (`64 KiB` chunk): `204 MiB` written, `RAM hit = 78.77%`, `pf_reads = 630`, `io_wait = 4.87 ms/tok`, `42.25 ms/tok` total.
- **`Q8_0`** (`36 KiB` chunk): **`115 MiB` written (`-44%`)**, `RAM hit = 78.77%`, `pf_reads = 630`, **`io_wait = 3.98 ms/tok`**, **`40.87 ms/tok` total**.

---

## 4. Unit Verification (`test_mneme_kv.exe`, `12/12 PASS`, `/W4` 0 Warnings)

1. **Test 1 (AVX2 `Q4/Q8/FP32` MatVec):** `fp32_max_err = 4.61e-6`, `Q8_cos = 0.999986`, `Q4_cos = 0.997488`.
2. **Test 2 (Quest Upper-Bound Invariant):** `100%` satisfied across `51,200` checks.
3. **Test 3 (AVX2 Online-Softmax GQA Parity, `T=107` w/ tail):** `max_abs_err = 5.84e-8` vs FP64.
4. **Test 4 (AdaptivePageCache `LRU` vs `S3-FIFO` scan):** `lru_hits = 0` vs `s3_hits = 23` (`slots <= 10`).
5. **Test 5 (Windows `OVERLAPPED | NO_BUFFERING` NVMe `25/75`):** `dense_diff = 0`, `async_sparse_diff = 0`.
6. **Test 6 (Pure C99 ABI):** all entrypoints verified.
7. **Test 7 (`step_batch_fp32` Causal Prefill+Decode Hybrid NVMe):** `max_fp64_err = 8.10e-8`.
8. **Test 8 (`mneme_kv_truncate` Mid-Page NVMe Rollback):** `max_diff = 0`.
9. **Test 9 (`Quest alpha=0.25 + (b+1)` Co-Fetch, `D=256`):** `old_hit20 = 0 -> new_hit20 = 1, new_cofetch21 = 1`.
10. **Test 10 (`Q8_0` KV Hybrid NVMe Parity):** `cos = 0.999987`, `max_err = 6.73e-4`.
11. **Test 11 (Cross-Step Async Prefetch Exact Parity):** `max_diff = 0`.
12. **Test 12 (Native QSA External-Index `D=256` Hybrid NVMe Parity):** `max_diff = 0`.

---

## 5. `v1.0` Cross-Architecture Gate Studies (`Qwen2.5-7B` & `Granite-3.1-3B-A800M` MoE)

*(Raw JSONs & scripts in [`../experiments/raw_gate_studies/`](../experiments/raw_gate_studies/).)*

| Model | Mode (`B = 12.5%`) | Cosine `q̂_{L+1}` | Held-out PPL (`ΔPPL`) | NIAH (`24` tests) | RAM Hit (`20/80`) |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-7B-Instruct** | `SpecQ_Q4_Mid` (`16 / 64 KiB`) | `0.9784` | `6.0547` (`+0.014`) / `6.0903` (`+0.050`) | **`100.0%` (`24/24`)** | **`93.9%`** |
| **IBM Granite-3.1-3B-A800M** | `SpecQ_Q4_Mid` (`16 / 64 KiB`) | **`0.9873`** | `6.2500` / `6.2054` *(beats Quest)* | **`100.0%` / `95.8%`** | **`93.0%`** |
| **Live `MiniCPM5 256K` (`v1.0` sync Quest)** | `20/80` NVMe (`4T` CPU) | — | — | **`100%` NIAH** | **`11.9 tok/s` (`7.07 GiB` vs `12.45 GiB` FP16)** |

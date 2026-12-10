# `mneme-kv` Benchmarks & Cross-Architecture Validation (`v1.0`–`v4.3`)

All measurements below were collected on real models (`Qwen/Qwen2.5-7B-Instruct`, `ibm-granite/granite-3.1-3b-a800m-instruct` MoE, `MiniCPM5-15B-A2.5B`, `Flint v1.1 40B-A2.5B`, `LFM2.5-24B-A2B`, and hybrid DeltaNet+QSA `Qwen4-35B-A3B` inside `TheRofli/mnemonic v6.0–v6.4`) and real hardware (`AMD Ryzen 7 5800XT` 8C/16T Dual-Channel DDR4-3200 + `Samsung SSD 970 EVO Plus 1TB NVMe`, Windows 11, `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`).

> **Raw Provenance:**
> - **v4.1 Deep-Position KLD (`16K` & `32K`) + Multi-Sample Paired `32K`/`128K`/Cross-Model RULER + `alpha` Ablation:** [`benchmarks/v41_deep_kld_16k.jsonl`](benchmarks/v41_deep_kld_16k.jsonl), [`benchmarks/v41_deep_kld_16k_32k_summary.json`](benchmarks/v41_deep_kld_16k_32k_summary.json), [`benchmarks/v41_multisample_ruler_32k.json`](benchmarks/v41_multisample_ruler_32k.json), [`benchmarks/v41_multisample_ruler_128k.json`](benchmarks/v41_multisample_ruler_128k.json), [`benchmarks/v41_multisample_ruler_crossmodel_32k.json`](benchmarks/v41_multisample_ruler_crossmodel_32k.json), [`benchmarks/v41_alpha_ablation_32k.json`](benchmarks/v41_alpha_ablation_32k.json)
> - **v4.0 Live `32K / 64K / 128K / 256K` + 2-Level Hierarchical Quest + `HiSparse` Cap + `Flint v1.1` ISWA + RULER:** [`benchmarks/v40_ultralong_ruler.json`](benchmarks/v40_ultralong_ruler.json)
> - **v3.0 Live `4K / 16K / 32K` + Offset-Binary AVX2 + `ggml-MT` + `StepReuse=4` + `12/12` RULER:** [`benchmarks/v30_live_speed_and_ruler.json`](benchmarks/v30_live_speed_and_ruler.json)
> - **v2.1 Live `4K / 16K / 32K` + `K8V4` + Score-Adaptive + `Qwen4` MTP + `18/18` RULER:** [`benchmarks/v21_live_benchmarks.json`](benchmarks/v21_live_benchmarks.json)
> - **v2.0 Live `llama.cpp` + `16K–32K` RULER JSONs:** [`benchmarks/v20_live_benchmarks.json`](benchmarks/v20_live_benchmarks.json), [`benchmarks/v20_ruler_eval.json`](benchmarks/v20_ruler_eval.json)

---

## With GPU Assist in `mnemonic v6.8.8` (128K)

`mneme-kv` on the CPU, the model's dense weights on an `RTX 4070 SUPER` (Vulkan, 2 GB at most, 2.5 GB for Qwen4's
`MAX`), the KV cache of the last layers in VRAM where the preset has room, `Balanced`, 20% RAM / 80% NVMe, four
2.1K-2.8K-token prompts, 160 new tokens, mean of runs 2-4. Every preset and context:
[`mnemonic` Benchmarks, section 10](https://github.com/TheRofli/mnemonic/blob/main/docs/BENCHMARKS.md#10-gpu-assist-v688-qwen4s-own-mtp-25-gb-max-for-qwen4-three-tier-kv).

| Model, 128K context | CPU only | GPU Assist `GENERATE` | GPU Assist `MAX` |
| --- | ---: | ---: | ---: |
| MiniCPM5-15B-A2.5B | 23.3 tok/s | **29.8 tok/s** *(1.0 GB VRAM)* | **32.1 tok/s** *(1.6 GB VRAM, KV of 7 of 28 layers in VRAM)* |
| Qwen4-35B-A3B *(own MTP)* | 14.7 tok/s | **16.4 tok/s** *(1.3 GB VRAM)* | **24.9 tok/s** *(2.2 GB VRAM)* |

v6.8.6, all of the KV cache in RAM: MiniCPM5 29.2 / 29.2, Qwen4 14.5 / 18.2 tok/s (CPU 12.4, no MTP).

---

## v4.1 — Per-Head Anchor & Cosine Guard, Focused-Head Coverage Auto-Expansion, Deep KLD & Paired Multi-Sample RULER

**Upgrades (`25/25` C++20/C99 Unit Tests PASS, `/W4` 0 Warnings):**
1. **Per-head `min`-cosine guard (`query_cosine_stats_avx2`, `reuse_min_head_cosine`):** prevents 30 streaming heads from masking a single pivoting retrieval head during `FreeKV` step reuse (**Test 21**).
2. **Per-head Top-1/Top-2 anchor protection + per-head safe `adaptive_top_p`:** protects sharp retrieval peaks in both Level-1 superblocks and Level-2 fine Quest so streaming heads cannot starve retrieval heads (**Tests 22, 24**).
3. **Focused-head Twilight/UB coverage telemetry & auto-expansion (`coverage_target`, `expand_max_pages`, `avgP / cov_exp / cov_warn / uncov`):** dynamically expands budget only for starved focused heads with Cache-Aware LRU Headroom (`≤ 7/8 ram_slots`) (**Test 23**).
4. **Recent-page safety fix (`spill_temp` fallback):** fixes `budget_pages > ram_slots` hybrid NVMe case so `recent_pages` are never truncated (**Test 25**).
5. **Hierarchical threshold `>= 1024` pages (`>= 32K`):** makes `16K` 100% exact flat Quest with zero superblock overhead.

### 1. Teacher-Forced Deep-Position KLD Audit (`16K` & `32K`, `128` Real 1-Token Decode Steps)
`MiniCPM5-15B-A2.5B` (`-t 3`, `64` deep technical/code tokens + `64` distant-fact retrieval tokens evaluated 1 token at a time with `cache_prompt=true` against `Stock Dense FP16` reference logits):

| Depth & Arm | Steady `tg` | vs Stock FP16 | `KLD (all)` | `KLD (text)` | `KLD (retr)` | `Top-1 (all)` | `Top-1 (retr)` | `ΔPPL` | `avgP` / `ram_hit` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `16K` (`13.8K`) Stock Dense FP16 | `3.10–4.28` | `1.00×` | `0.0000` | `0.0000` | `0.0000` | `100.0%` | `100.0%` | `+0.00%` | — |
| **`16K` Dense `K8V4` (`0` sparsity)** | **`8.40`** | **`1.96×–2.71×`** | **`0.0474`** | `0.0691` | **`0.0258`** | **`95.3%`** | **`96.9%`** | `+3.92%` | `431` / `100%` |
| `16K` `v4.0` Turbo *(old)* | `14.57` | `3.40×` | `0.2081` | `0.2367` | `0.1795` | `85.2%` | `92.2%` | `+7.02%` | `48.6` / `91.0%` |
| `16K` `v4.1` Turbo | `12.52` | `2.93×` | **`0.1275`** *(-39%)* | `0.1644` | **`0.0906`** *(2×↓)* | `87.5%` | `93.8%` | `+2.57%` | `74.9` / `83.4%` |
| `16K` `v4.1` Balanced | `12.87` | `3.01×` | `0.1330` | `0.1758` | **`0.0903`** *(2×↓)* | `89.1%` | `93.8%` | `+2.39%` | `75.4` / `83.1%` |
| **`16K` `v4.1` Agent-Safe** | **`11.70`** | **`2.73×`** | **`0.1060`** ***(-49%)*** | `0.1505` | **`0.0616`** ***(2.9×↓)*** | **`91.4%`** | **`95.3%`** | **`+2.02%`** | `88.5` / `81.2%` |
| `32K` (`26.0K`) Stock Dense FP16 | `2.32` | `1.00×` | `0.0000` | `0.0000` | `0.0000` | `100.0%` | `100.0%` | `+0.00%` | — |
| **`32K` Dense `K8V4` (`0` sparsity)** | **`5.84`** | **`2.52×`** | **`0.0548`** | `0.0789` | **`0.0306`** | **`93.8%`** | **`98.4%`** | `+1.73%` | `812` / `100%` |
| `32K` `v4.0` Turbo *(old)* | `14.41` | `6.21×` | `0.2469` | `0.2960` | `0.1978` | `85.2%` | `93.8%` | `+3.84%` | `57.8` / `93.6%` |
| `32K` `v4.1` Turbo | `9.95` | `4.29×` | **`0.1638`** *(-34%)* | `0.2072` | **`0.1205`** *(-39%)* | `89.8%` | `95.3%` | **`+0.58%`** | `148.7` / `85.5%` |
| `32K` `v4.1` Balanced | `9.29` | `4.00×` | `0.1672` | `0.2000` | `0.1344` | `91.4%` | **`98.4%`** | `+6.66%` | `168.4` / `82.9%` |
| **`32K` `v4.1` Agent-Safe** | **`8.18`** | **`3.53×`** | **`0.1191`** ***(-52%)*** | **`0.1637`** | **`0.0745`** ***(2.65×↓)*** | **`93.0%`** | `95.3%` | **`-0.90%`** | `173.6` / `78.4%` |

### 2. Multi-Sample Paired Chat-Templated `32K` RULER (`MiniCPM5 4600M SSD`, `23,804` tok, 49 Queries / 69 Items, `0` UI Drops)

| Arm (`6.05 GiB` SSD / `9.52 GiB` Stock) | `tg` (`tok/s`) | `S-NIAH` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **Overall Items** | **Exact Pass [95% CI]** | **McNemar vs `v4.0`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stock Dense FP16` | `2.74` | `20/20` | `32/32` | `12/12` | `5/5` | **`69/69` (`100.0%`)** | `100.0%` [100–100] | — |
| `v4.0` Turbo *(old)* | `14.29` | `13/20` | `25/32` | `0/12` | `0/5` | `38/69` (`55.1%`) | `49.0%` [34.7–63.3] | baseline |
| **`v4.1` Turbo** (`cov=0.86, exp=112`) | **`11.78`** | `18/20` | `30/32` | `3/12` | `0/5` | **`51/69` (`73.9%`)** | **`71.4%`** [57.1–83.7] | **`p = 0.0034`** |
| **`v4.1` Balanced** (`cov=0.90, exp=144`) | **`10.75`** | `19/20` | `30/32` | `3/12` | `0/5` | **`52/69` (`75.4%`)** | **`73.5%`** [61.2–85.7] | **`p = 0.0018`** |
| **`v4.1` Agent-Safe** (`cov=0.92, exp=192`) | **`7.80`** | **`19/20`** | **`30/32`** | `4/12` *(6/12 @ `α=0.6`)* | **`5/5`** | **`58/69` (`84.1%`)** | **`77.6%`** [65.3–89.8] | **`p = 0.0005`** |

*Note on `VT-4hop` & `alpha` ablation:* Raising `quest_alpha` from `0.25 → 0.60` lifted `VT-4hop` from `4/12 → 6/12` at the same `58/69 (84.1%)` total (`alpha=0.85` regressed `MK-NIAH` to `26/32`). For multi-hop workloads up to `32K`, `LOSSLESS` Pure-RAM uses Zero-Sparsity **Dense `K8V4`** (`5.84 tok/s = 2.52×` Stock FP16, `0` sparsity).

### 3. Multi-Sample `128K` (`81,836` tok, 25 Queries / 37 Items) & Cross-Model `32K` RULER
- **`MiniCPM5 128K` (`4600M` SSD, `6.22 GiB` WS):** `v4.0 Turbo` (`13.32 tok/s`) scored `19/37 (51.4%)` (`S 8/10`, `MK 10/16` = `2/8` exact pairs, `VT 1/6`, `CWE 0/5`) → **`v4.1 Turbo`** (`11.75 tok/s`) jumped to **`25/37 (67.6%, +16.2pp)`** (`MK 13/16` = `5/8` pairs, `CWE 4/5`) and **`v4.1 Balanced`** (`10.13 tok/s`) jumped to **`25/37 (67.6%)`** (`S 9/10`, `MK 14/16` = **`6/8` exact pairs = `3×` vs `v4.0`**, `VT 2/6`; `17/24 = 70.8%` vs `11/24 = 45.8%` retrieval pass).
- **Cross-Model `32K` (`19` queries / `29` items, `0` UI drops):**
  - **`Qwen4-35B` (`4250M` SSD + `65k` MTP + `v4.1` Native QSA):** **`29/29 (100.0%)`** (`S 8/8`, `MK 12/12`, `VT 4/4`, `CWE 5/5`) at **`8.03–11.0 tok/s`**, `ram_hit = 97.4%`.
  - **`Flint v1.1` (`6500M` SSD, `14L+sinks`):** **`25/29 (86.2%)`** (`MK 12/12`, `VT 4/4` = `100%`; both `S-NIAH` misses hit the 384-token `<think>` cap).
  - **`LFM2.5-24B` (`6000M` SSD, NO `DSpark` draft at `32K`):** **`9.22 tok/s`** (**`+77%` faster** than `DSpark` dense-KV!), `WS = 6.91 GiB`, `CWE-top5 = 5/5 (100%)`.

---

## v4.0 — Sub-Linear `64K / 128K / 256K` KV (`2.78 ms/t` @ 128K), `HiSparse` RAM Cap & Native `attn_sinks`

Raw JSON: [`benchmarks/v40_ultralong_ruler.json`](benchmarks/v40_ultralong_ruler.json) (`20/20` C++ unit tests PASS with `/W4` 0 warnings).

### Live End-to-End `32K / 64K / 128K / 256K` Speed & Real RULER (`0` UI Drops Across All Runs)

| Model & Context | Configuration (`mneme-kv v4.0` `20/80` NVMe) | Prompt Toks | Prefill (`t/s`) | Steady Decode (`tok/s`) | Peak WS | `kv_attn` / `kv_io` | `ram_hit` | Live RULER |
|---|---|---:|---:|---:|---:|---|---:|---|
| `MiniCPM5 32K` | `v3.0` baseline (`4600M` SSD, `-t 3`) | `22,955` | `60.8` | `13.82` | `6.04 GiB` | `4.53` / `0.46 ms/t` | `97.6%` | `S 1/1, MK 2/2, VT 1/1` |
| **`MiniCPM5 32K`** | **`v4.0` (`4600M` SSD, `-t 3`, `maxP=64`)** | `22,955` | **`68.8`** | **`14.71`** | `6.04 GiB` | **`2.89` / `0.53 ms/t`** | `97.4%` | **`S 1/1, MK 2/2, VT 1/1` (100%)** |
| **`MiniCPM5 64K`** | **`v4.0` (`4600M` SSD, `-t 3`, `maxP=64`)** | **`46,686`** | **`65.4`** | **`15.07`** | **`6.12 GiB`** | **`3.40` / `0.71 ms/t`** | **`95.8%`** | **`S 1/1, MK 2/2, VT 1/1` (100%)** |
| **`MiniCPM5 128K`** | **`v4.0` (`4600M` SSD, `-t 3`, `maxP=64`)** | **`94,070`** | **`68.4`** | **`16.00`!** | **`6.23 GiB`** | **`2.78` / `0.96 ms/t`** | **`92.6%`** | **`S 1/1, CWE 5/5` (100%)** *(`maxP=96` for MK/VT)* |
| **`Flint v1.1 32K`** | **`v4.0` ISWA `14L+sinks` (`6500M` SSD, `-t 4`)** | `22,562` | `63.9` | **`8.79`** | `8.99 GiB` | **`1.32` / `0.86 ms/t`** | `96.0%` | **`S 1/1, MK 2/2, VT 1/1` (100%)** |
| **`Flint v1.1 256K`** | **`v4.0` `262,144` ctx smoke (`6500M` SSD, `-t 4`)** | `4,387` | `62.8` | **`9.63`** | **`9.32 GiB`** | **`0.65` / `0.00 ms/t`** | `100.0%` | `322 MiB KV vs 7,168 MiB FP16 (22.3×)` |
| **`Qwen4-35B 32K`** | **`v4.0` QSA + `65k` MTP + Turbo-3% (`4250M`, `-t 4`)** | `26,053` | `55.8` | **`8.92` (`+48.7%`)** | `9.24 GiB` | **`1.71` / `1.81 ms/t`** | `92.6%` | **`S 1/1, MK 2/2` (100%)** |
| `LFM2.5 32K` | `v4.0` `10L` + `DSpark-Q4` (`6000M` SSD, `-t 4`) | `25,859` | **`104.2`** | `6.40`* | `7.79 GiB` | **`0.22` / `0.22 ms/t`** | **`95.0%`** | *`DSpark` draft uses dense 26K KV* |

### Standalone C++ `32K → 256K` Scaling (`bench_mneme_kv.exe --v40-only`, Real DDR4-3200 + NVMe `20/80`)

| Model Profile | `32K` (`v3.0 → v4.0`) | `64K` (`v3.0 → v4.0`) | `128K` (`v3.0 → v4.0` RAM / NVMe) | `256K` (`v3.0 → v4.0` RAM / NVMe) | `256K` Speedup |
|---|---:|---:|---:|---:|---:|
| **`MiniCPM5` (`28L`, `-t 3`)** | `15.08 →` **`7.94 ms`** | `30.20 →` **`7.66 ms`** (`9.46` NVMe) | `60.30 →` **`8.76`** / **`13.22 ms`** | `179.83 →` **`13.69`** / **`14.19 ms`** | **`13.14×`** |
| **`Flint v1.1` (`14L+sinks`, `-t 4`)** | — | `26.85 →` **`7.23 ms`** | `50.09 →` **`8.00`** / **`9.48 ms`** | `98.55 →` **`7.46`** / **`11.96 ms`** | **`13.21×`** |
| **`LFM2.5` (`10L`, `-t 4`)** | — | — | `30.09 →` **`4.61 ms`** | `62.52 →` **`4.19`** / **`6.24 ms`** | **`14.92×`** |
| **`Qwen4` (`10L`, `-t 4`)** | — | — | `32.63 →` **`4.46 ms`** | `66.64 →` **`5.20`** / **`4.78 ms`** | **`12.82×`** |

### `v4.0` New Unit Tests (`20/20 PASS`, `/W4` 0 Warnings)
- **Test 17:** 2-level Hierarchical Quest (`SUPER_PAGES=8`) upper-bound soundness & exact top-K parity.
- **Test 18:** Constant-budget `max_budget_pages` / `min_budget_pages` + `HiSparse` `max_ram_pages = 256` NVMe spillover exactness.
- **Test 19:** `FreeKV` cosine-guarded `step_reuse_interval = 6` (`reuse_cosine_thresh = 0.85`): reuses on coherent queries, immediately refreshes on orthogonal topic shift.
- **Test 20:** Native `attn_sinks` softmax (`mneme_kv_step_batch_sinks_mt_fp32`) vs FP64 reference (`max_err < 1e-6`) across dense & sparse paths.

---

## v3.0 — Zero-Oversubscription `ggml-MT`, Zero-`vpsignb` Offset-Binary AVX2 & `LServe StepReuse=4`

Raw JSON: [`benchmarks/v30_live_speed_and_ruler.json`](benchmarks/v30_live_speed_and_ruler.json) (Zero-Lag **`-t 3`** on `MiniCPM5`, **`-t 4`** on `Qwen4-35B`, `16/16` C++ unit tests PASS with 0 warnings).

### Live Steady-State `4K / 16K / 32K` Throughput (`n_gen=64`, `--ignore-eos`)

| Model & Context | Configuration | Prefill (`t/s`) | Decode (`tok/s`) | Peak WS | `attn` / `io_wait` | `ram_hit` | Speedup vs Stock / `v2.1` |
|---|---|---:|---:|---:|---|---:|---|
| `MiniCPM5 4K` | `5.56 GiB` SSD + Pure-RAM `K8V4` (`-t 3`) | `65.1` | **`14.70`** | `5.56 GiB` | **`2.28` / `0.00 ms/t`** | `100.0%` | **`1.75×` vs Stock Q8** (`8.4`) |
| `MiniCPM5 4K` | Full-RAM + Pure-RAM `K8V4` (`-t 3`) | `71.2` | **`15.30–19.40`** | `7.84 GiB` | **`2.55–3.39` / `0.00 ms/t`** | `100.0%` | **`1.8×–2.3×` vs Stock Q8** |
| **`MiniCPM5 16K`** | **`5.57 GiB` SSD + `20/80` NVMe Turbo (`-t 3`)** | **`73.3`** | **`14.50`** | **`5.57 GiB`** | **`6.27` / `1.68 ms/t`** | **`94.3%`** | **`+66.7%` vs v2.1 · `2.54×` vs Stock FR** |
| **`MiniCPM5 16K`** | **Full-RAM + `20/80` NVMe Lossless / Turbo (`-t 3`)** | **`84.5`** | **`17.00`** | `7.96–8.00 GiB` | **`7.33–7.55` / `1.74 ms/t`** | **`94.7%`** | **`+39.3%` vs v2.1 · `2.98×` vs Stock** |
| **`MiniCPM5 32K`** | **`5.64 GiB` SSD + `20/80` NVMe Turbo (`-t 3`)** | **`74.6`** | **`14.10`** | **`5.64 GiB`** | **`10.50` / `2.30 ms/t`** | **`91.2%`** | **`+88.0%` vs v2.1 · `4.55×` vs Stock FR** |
| **`MiniCPM5 32K`** | **Full-RAM + `20/80` NVMe Lossless (`-t 3`)** | `78.5` | **`14.30`** | `8.07 GiB` | `14.79` / `2.84 ms/t` | `93.0%` | **`+50.5%` vs v2.1 · `4.61×` vs Stock** |
| **`MiniCPM5 32K`** | **Full-RAM + `20/80` NVMe Turbo (`-t 3`)** | **`83.9`** | **`17.80`** | **`8.04 GiB`** | **`10.43` / `2.22 ms/t`** | **`91.1%`** | **`+49.6%` vs v2.1 · `5.74×` vs Stock `3.1`!** |
| **`Qwen4 16K` QSA** | **`4250M` SSD + `65k` MTP + `v3.0 QSA` Turbo (`-t 4`)** | `42.9` | **`9.10`** | `8.18 GiB` | **`4.68` / `4.60 ms/t`** | `88.3%` | **`+82.0%` vs Stock `5.0`** |
| **`Qwen4 32K` QSA** | **`4250M` SSD + `65k` MTP + `v3.0 QSA` Turbo (`-t 4`)** | **`42.0`** | **`7.50`** | `8.37 GiB` | **`9.05` / `7.31 ms/t`** | **`91.0%`** | **`+25.0%` vs Stock `6.0`** (`-t 4` Zero-Lag) |

### `v3.0` Real End-to-End `16K–32K` RULER (`12/12` = `100.0%` PASS)

| Model & Context | KV Mode (`20/80` NVMe, `StepReuse=4`) | `S-NIAH-50` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **RULER Avg** | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM5 `16K`** | **`v3.0 K8V4 + StepReuse=4 + adapt=0.75` (`-t 3`)** | **`1.00`** (`14.6`) | **`1.00`** (`16.1`) | **`1.00`** (**`17.3`**) | **`1.00`** (`12.8`) | **`100.0%`** | **`12.8–17.3`** |
| **MiniCPM5 `32K`** | **`v3.0 K8V4 + StepReuse=4 + adapt=0.75` (`-t 3`)** | **`1.00`** (`13.6`) | **`1.00`** (**`15.2`**) | **`1.00`** (`13.5`) | **`1.00`** (`8.6`) | **`100.0%`** | **`8.6–15.2`** |
| **Qwen4-35B `16K`** | **`v3.0 QSA K8V4 + 65k MTP` (`-t 4`, `4250M`)** | **`1.00`** (`5.5`) | **`1.00`** (`6.7`) | **`1.00`** (`5.7`) | **`1.00`** (`5.8`) | **`100.0%`** | **`5.5–6.7`** |

### `v3.0` Standalone Kernel Microbenchmark (`bench_mneme_kv.exe`, `28Q / 4KV / d=128`) & Tests (`16/16 PASS`)
- `8,192` ctx: **`K8V4 Sparse = 123.1 µs`** (`10.87×` vs FP16 Dense, `1.59×` vs `v2.1` `196.3 µs`).
- `32,768` ctx: **`Q8_0 Sparse = 428.7 µs`** (`20.6×` vs `v2.0` Dense `8,818.5 µs`) / **`K8V4 Sparse = 450.0–482.0 µs`** (`1.3×` vs `v2.1`).
- `65,536` ctx: **`K8V4 Sparse = 1,008.9 µs`** (`19.5×` vs `v2.0` Dense).
- **Test 16 (`v3.0` Cooperative MT `nth=3, 4` + Offset-Binary K + `StepReuse=4` + Truncate):** `nth=3 max_diff = 3.73e-8`, `nth=4 max_diff = 0`, `Test 10 Q8 cos = 0.999986`, `Test 14 K8V4 cos = 0.995706`.

---

## 0. `mneme-kv v2.1` Upgrades: GQA+Token-Tiled AVX2, `K8V4`, Score-Adaptive Pruning & MTP

Raw JSON: [`benchmarks/v21_live_benchmarks.json`](benchmarks/v21_live_benchmarks.json) (`4` KV threads on `MiniCPM5`, `4250M` MoE-SSD + `FR-Spec 65k` MTP on `Qwen4-35B`).

### 0.1 Live `llama.cpp` `4K / 16K / 32K` Throughput & Memory

| Model & Context | Configuration | Prefill (`t/s`) | Decode (`tok/s`) | Peak RAM WS | `ram_hit` | `pf_rd` / `sync_rd` | SSD Rd / Wr | `io_wait` | UI Drops |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `MiniCPM5 4K` | Stock `llama.cpp` `FP16` KV | `62.6` | `11.90` | `8.54 GiB` | — | — | `0` | — | `0` |
| **`MiniCPM5 4K`** | **`mneme-kv v2.1 K8V4`** (Full-RAM) | **`75.6`** | **`16.90` (`+42.0%`!)** | **`8.02 GiB`** | `100.0%` | `0 / 0` | `0 / 0` | `0.0 ms` | **`0`** |
| **`MiniCPM5 4K`** | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | **`66.1`** | **`14.10` (`+29.4%` vs Stock SSD)** | **`5.62 GiB`** | `100.0%` | `0 / 0` | `0 / 0` | `0.0 ms` | **`0`** |
| `MiniCPM5 16K` | `mneme-kv v2.1 Q8_0` (`20/80`, `4T`) | `64.1` | `11.80` | `7.90 GiB` | `84.4%` | `1,107 / 5,587` | `130.7 / 222.7 MiB` | `312.7 ms` | `1` |
| **`MiniCPM5 16K`** | **`mneme-kv v2.1 K8V4`** (`20/80`, `4T`) | **`68.0`** | **`12.20` (`2.14×` vs Stock)** | **`7.88 GiB`** | `85.0%` | `1,115 / 5,380` | **`101.5 / 178.2 MiB`** | `280.8 ms` | **`0`** |
| **`MiniCPM5 16K`** | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | `57.3` | **`8.70` (`1.53×` vs Full-RAM Stock)** | **`5.56 GiB`** | `85.0%` | `1,117 / 5,388` | `101.6 / 178.1 MiB` | `309.8 ms` | `2` |
| `MiniCPM5 32K` | `mneme-kv v2.1 Q8_0` (`20/80`, `4T`) | `52.8` | `9.20` | `7.98 GiB` | `82.2%` | `1,134 / 19,628` | `405.5 / 445.7 MiB` | `903.6 ms` | `22` |
| **`MiniCPM5 32K`** | **`mneme-kv v2.1 K8V4`** (`20/80`, `4T`) | `52.2` | **`9.50` (`3.06×` vs Stock!)** | **`7.96 GiB`** | `82.1%` | `1,134 / 19,754` | **`326.4 / 356.4 MiB`** | `905.5 ms` | **`4`** *(vs `47` v2.0)* |
| **`MiniCPM5 32K`** | **`mnemonic 4600M + Turbo + v2.1 K8V4`** | `50.6` | **`7.50` (`2.42×` vs Stock, `+23%` vs v2.0)** | **`5.63 GiB`** | `81.9%` | `1,134 / 19,957` | `329.5 / 356.7 MiB` | `835.9 ms` | `5` |
| `Qwen4 16K` QSA | `v2.1 Native QSA K8V4` (NO-SPEC, `4250M`) | **`45.2`** | **`5.80` (`+16.0%` vs Stock)** | **`6.83 GiB`** | `91.8%` | `3,392 / 4,478` | `215.2 / 98.1 MiB` | `284.7 ms` | `9` |
| **`Qwen4 16K` QSA** | **`v2.1 QSA K8V4 + FR-Spec 65k MTP`** | `40.7` | **`7.10` (`+42.0%` vs Stock!)** | `8.19 GiB` | `94.1%` | `1,295 / 2,044` | `91.3 / 96.3 MiB` | `161.4 ms` | **`0`** |
| **`Qwen4 16K` QSA** | **`v2.1 QSA K8V4 + 65k MTP + Turbo-A`** | `39.7` | **`7.20` (`+44.0%`, `8.0` RULER)** | `8.19 GiB` | **`96.1%`** | `270 / 711` | **`26.8 / 90.6 MiB`** | **`56.0 ms`** | `1` |
| `Qwen4 32K` QSA | `v2.1 QSA K8V4 + 65k MTP` (Balanced) | `40.2` | `5.50` (`wall 606.8 s`) | `8.36 GiB` | **`95.6%`** | `270 / 1,705` | `54.0 / 185.8 MiB` | `102.7 ms` | `8` |
| **`Qwen4 32K` QSA** | **`v2.1 QSA K8V4 + 65k MTP + Turbo-A`** | `39.1` | **`7.70` (`+28.3%` vs Stock `6.0`)** | `8.36 GiB` | `91.8%` | `1,566 / 5,253` | `186.5 / 198.2 MiB` | `287.3 ms` | `5` |

### 0.2 `v2.1` Real End-to-End `16K–32K` RULER (`18/18` = `100.0%` PASS)

| Model & Context | KV Mode | `S-NIAH-50` | `MK-NIAH` | `VT-4hop` | `CWE-top5` | **RULER Avg** | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **MiniCPM5 `16K`** | **`v2.1 K8V4`** | `1.00 (1/1)` | `1.00 (2/2)` | `1.00 (1/1)` | `1.00 (5/5)` | **`100.0%`** | `10.4–13.0` |
| **MiniCPM5 `16K`** | **`v2.1 K8V4 + Adaptive 0.75`** | **`1.00 (1/1)`** | **`1.00 (2/2)`** | **`1.00 (1/1)`** | **`1.00 (5/5)`** | **`100.0%`** | **`11.5–16.1` (`MK 16.1, VT 15.9`)** |
| **Qwen4-35B `16K`** | **`v2.1 Native QSA K8V4 + 65k MTP + Turbo-A`** | **`1.00 (1/1)`** | **`1.00 (2/2)`** | **`1.00 (1/1)`** | **`1.00 (5/5)`** | **`100.0%`** | **`7.1–8.0` (`MK 8.0, CWE 7.7`)** |
| **MiniCPM5 `32K`** | **`v2.1 K8V4`** | — | `1.00 (2/2)` | `1.00 (1/1)` | `1.00 (5/5)` | **`100.0%`** | **`10.1–11.9` (`2.53×` vs Dense)** |
| **MiniCPM5 `32K`** | **`v2.1 K8V4 + Adaptive 0.75`** | — | `1.00 (2/2)` | `1.00 (1/1)` | `1.00 (5/5)` | **`100.0%`** | **`10.3–11.4` (`2.43×` vs Dense)** |

### 0.3 `v2.1` Kernel Microbenchmark (`bench_mneme_kv.exe`, 8T AVX2, `28Q / 4KV / d=128`) & Tests (`15/15 PASS`)

| Context | `v2.0` Dense | `v2.1` Dense (GQA-Tiled) | `v2.0` Q8_0 Sparse | `v2.1` Q8_0 Sparse | **`v2.1` K8V4 Sparse (`28 KiB`)** | Speedup vs `v2.0` Q8 / Dense |
|---|---:|---:|---:|---:|---:|---:|
| `8,192` | `1,300.8 µs` | `1,055.2 µs` | `286.5 µs` | `202.4 µs` | **`196.3 µs`** | **`1.46×`** / **`6.63×`** |
| `32,768` | `8,818.5 µs` | `4,306.1 µs` | `1,197.7 µs` | `652.4 µs` | **`592.5 µs`** | **`2.02×`** / **`14.88×`** |
| `65,536` | `19,677.8 µs` | `10,560.9 µs` | `2,392.7 µs` | `1,522.0 µs` | **`1,300.4 µs`** | **`1.84×`** / **`15.13×`** |

Hybrid `20% RAM / 80% NVMe` (`16K` ctx, `8L`, `24 ms` FFN overlap): `FP16` (`64 KiB`, `204 MiB` wr, `40.99 ms/tok`) → `Q8_0` (`36 KiB`, `115 MiB` wr, `39.16 ms/tok`) → **`K8V4` (`28 KiB`, `89 MiB` wr = `2.29×` less SSD wear, `39.57 ms/tok`, `io_wait = 3.99 ms/tok`)**.  
Added unit tests (`15/15 PASS`, `/W4` 0 warnings): **Test 13** (GQA+Token-Tiled AVX2 `28Q/4KV`, `max_fp64_err = 9.85e-8`), **Test 14** (`K8V4` Hybrid NVMe parity, `cos = 0.995707`, `bytes_wr = 28,672`), **Test 15** (Adaptive Budget `local_pages = 10/32` + MTP `n=2` mid-page rollback, `rollback_max_diff = 0`).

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

*(Historical `v1.0` validation on dense and MoE transformers.)*

| Model | Mode (`B = 12.5%`) | Cosine `q̂_{L+1}` | Held-out PPL (`ΔPPL`) | NIAH (`24` tests) | RAM Hit (`20/80`) |
|---|---|---:|---:|---:|---:|
| **Qwen2.5-7B-Instruct** | `SpecQ_Q4_Mid` (`16 / 64 KiB`) | `0.9784` | `6.0547` (`+0.014`) / `6.0903` (`+0.050`) | **`100.0%` (`24/24`)** | **`93.9%`** |
| **IBM Granite-3.1-3B-A800M** | `SpecQ_Q4_Mid` (`16 / 64 KiB`) | **`0.9873`** | `6.2500` / `6.2054` *(beats Quest)* | **`100.0%` / `95.8%`** | **`93.0%`** |
| **Live `MiniCPM5 256K` (`v1.0` sync Quest)** | `20/80` NVMe (`4T` CPU) | — | — | **`100%` NIAH** | **`11.9 tok/s` (`7.07 GiB` vs `12.45 GiB` FP16)** |

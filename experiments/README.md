# Reproducible Experiments & Raw Data (`mneme-kv`)

This directory contains the raw experiment scripts, JSON logs, CSV traces, and design reports backing the cross-architecture quality and NVMe Pareto benchmarks in [`../docs/BENCHMARKS.md`](../docs/BENCHMARKS.md) and [`../README.md`](../README.md).

## Inventory (`raw_gate_studies/`)

| File | Purpose | Key Metrics Backed |
|---|---|---|
| [`colab_kv_gate1.py`](raw_gate_studies/colab_kv_gate1.py) | Quality & NIAH evaluation harness (`Qwen2.5-7B-Instruct`, 8 held-out `8,192`-token docs, `24` NIAH probes, `B=12.5%`) | `SpecQ_Q4_Mid` cosine `0.9784`, `ΔPPL +0.014 / +0.050`, `24/24` NIAH |
| [`kv_gate1_results.json`](raw_gate_studies/kv_gate1_results.json) | Raw JSON output from `colab_kv_gate1.py` | Full per-document PPL, NIAH, and RAM hit rate breakdown |
| [`colab_kv_moe_check.py`](raw_gate_studies/colab_kv_moe_check.py) | Cross-architecture MoE validation (`IBM Granite-3.1-3B-A800M`, 40-expert top-8, 32L) | `SpecQ_Q4_Mid` cosine `0.9873`, `ΔPPL +0.093`, `24/24` (`16 KiB`) / `23/24` (`64 KiB`) NIAH |
| [`kv_moe_results.json`](raw_gate_studies/kv_moe_results.json) | Raw JSON output from `colab_kv_moe_check.py` | Full MoE quality & cache hit rate metrics |
| [`colab_kv_pareto_svd.py`](raw_gate_studies/colab_kv_pareto_svd.py) | RAM-fraction (`5%..100%`) Pareto sweep & LRU vs S3-FIFO + SVD ablation | `20% RAM / 80% NVMe` Pareto sweet spot (`93–95%` hit rate), `AUTO` LRU/S3-FIFO crossover |
| [`kv_pareto_svd_results.json`](raw_gate_studies/kv_pareto_svd_results.json) | Raw JSON output from `colab_kv_pareto_svd.py` | RAM-tier hit rates across policies |
| [`win_kv_pareto_bench.cpp`](raw_gate_studies/win_kv_pareto_bench.cpp) | Standalone Windows Direct I/O (`FILE_FLAG_OVERLAPPED \| FILE_FLAG_NO_BUFFERING`) `16 KiB` vs `64 KiB` NVMe benchmark | `0.876 GB/s`, `p50 = 0.97 ms` (`2.5×` faster coalesced `64 KiB` pages) |
| [`win_pareto_nvme_results.json`](raw_gate_studies/win_pareto_nvme_results.json) | Raw JSON from `win_kv_pareto_bench.cpp` on Samsung 970 EVO Plus 1TB | Physical NVMe bandwidth & latency percentiles |
| [`win_nvme_overlap_verify.cpp`](raw_gate_studies/win_nvme_overlap_verify.cpp) | Standalone overlap verification of async NVMe prefetch vs CPU FFN compute window | `94.2%–97.4%` of Pure-RAM throughput at `128K` (`+47.6%` vs sync Quest) |
| [`win_nvme_true_overlap.json`](raw_gate_studies/win_nvme_true_overlap.json) | Raw JSON from `win_nvme_overlap_verify.cpp` | Measured overlap latency & stall elimination |
| [`kv_nvme_scenarios.csv`](raw_gate_studies/kv_nvme_scenarios.csv) / [`pareto_nvme_grid.csv`](raw_gate_studies/pareto_nvme_grid.csv) | Tabulated NVMe scenario & RAM-fraction grid summaries | Cross-tier latency modeling |
| [`REPORT-KV-GATE1.md`](raw_gate_studies/REPORT-KV-GATE1.md) / [`REPORT-KV-PARETO-DESIGN.md`](raw_gate_studies/REPORT-KV-PARETO-DESIGN.md) | Detailed engineering notes & falsified hypotheses (e.g., SVD prefill penalty, naive `16 KiB` page I/O) | Design rationale |

## Note on Live `llama.cpp` Integration & Upcoming `v2.0` Benchmarks

- The earlier `v1.x` live `256K` integration in `mnemonic` (`11.9 tok/s`, `7.07 GiB` WS on `MiniCPM5-15B-A2.5B`) used synchronous Quest (`mneme_kv_step_batch_fp32`) without `SpecQ` wired into `llama-mneme-kv.cpp`.
- **`mneme-kv v2.0`** (in progress) wires real async cross-step / mid-layer prefetch into `llama-mneme-kv.cpp`, upgrades Quest with `alpha=0.25` + 1-hop successor `(b+1)` co-fetch, adds `Q8_0` KV pages + `Sparse-V` skip, adds native QSA support for hybrid models (`Qwen4-35B-A3B`), and adds full `32K–128K` RULER (`S-NIAH`, `MK`, `VT`, `CWE`) raw JSONs here.

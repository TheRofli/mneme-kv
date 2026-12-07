# `mneme-kv` Experiments & Raw Provenance

- **[`v21_live_benchmarks/`](v21_live_benchmarks/)** — Live `llama.cpp` `4K / 16K / 32K` benchmarks for **`v2.1`** (`GQA+Token-Tiled AVX2`, `K8V4`, score-adaptive layer pruning `top_p=0.75`, `Qwen4` Native QSA + `FR-Spec 65k` MTP, & `18/18` = `100.0%` real `16K–32K` RULER) backing `v2.1` in `README.md` and `docs/BENCHMARKS.md`.
- **[`v2_live_benchmarks/`](v2_live_benchmarks/)** — Live `llama.cpp` end-to-end `16K–32K` benchmarks (`MiniCPM5-15B-A2.5B` & `Qwen4-35B-A3B` Native QSA) and real `16K–32K` RULER (`S-NIAH`, `MK-NIAH`, `VT-4hop`, `CWE-top5`) raw JSON logs & reproduction scripts backing `v2.0` in `README.md` and `docs/BENCHMARKS.md`.
- **[`raw_gate_studies/`](raw_gate_studies/)** — Original `v1.0` cross-architecture gate studies (`Qwen2.5-7B-Instruct` & `IBM Granite-3.1-3B-A800M` MoE), `LRU <-> S3-FIFO` Pareto CSV grids, and Windows `OVERLAPPED | NO_BUFFERING` NVMe overlap verification logs.

---
name: Benchmark Report
about: Share verified CPU + RAM + NVMe benchmark results from bench_mnemo_kv or mnemonic
title: "[Bench]: <CPU> + <NVMe> — <Context / Model>"
labels: benchmark
assignees: ""
---

## Hardware & OS
- **CPU:** (exact model, physical cores / threads, AVX2 / AVX-512 support)
- **RAM:** (total GB, DDR4/DDR5 speed, channel count)
- **NVMe SSD:** (model, PCIe Gen3 / Gen4 / Gen5, filesystem)
- **OS & Compiler:** (e.g., Windows 11 + MSVC 2022 Release / Linux + GCC 13)

## Test Configuration
- **Commit SHA / Release:**
- **Suite Run:** `bench_mnemo_kv` / `ctest` / `TheRofli/mnemonic` live `llama.cpp` run
- **Context Length & Split:** (e.g., `64K` Pure-RAM, `128K` `20% RAM / 80% NVMe`, or `256K` live model)
- **Threads (`num_threads`):**

## Verification Gate
- [ ] `ctest --test-dir build -C Release --output-on-failure` passed `8/8` tests on this machine.
- [ ] Results are raw, unedited console outputs (no estimated or extrapolated figures).

## Raw Output
Paste the complete `bench_mnemo_kv` or live run telemetry below:

```text

```

## Notes
Any relevant observations (background load, UI responsiveness, NVMe thermal throttling, eviction policy hit rate, etc.):

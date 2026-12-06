# Contributing to `mneme-kv`

Thank you for your interest in contributing to **`mneme-kv`**! Whether you are submitting CPU + NVMe benchmarks, reporting numerical or I/O edge cases, optimizing AVX2/AVX-512/NEON sparse attention kernels, or exploring future GPU VRAM KV-cache offloading, this guide covers how to get started.

---

## Contributor License Agreement (CLA) & Licensing

This repository is licensed under the **[Source-Available Non-Commercial License (v1.0)](LICENSE)** (`Copyright (c) 2026 TheRofli`).

- **Free for Non-Commercial Use:** Anyone may freely download, build from source, customize, modify, and share non-commercial forks with attribution for personal, academic, educational, and research use.
- **Commercial Rights Reserved:** Commercial sale, resale, bundling into paid/commercial products, or offering as a paid hosted service requires a separate written commercial license from **TheRofli**.

By submitting a pull request, patch, code snippet, documentation change, benchmark dataset, or other contribution ("Contribution") to this repository, you agree to the following Contributor Terms:

1. **Right to Contribute:** You represent that your Contribution is your original work (or that you have all necessary rights and permissions to submit it) and that submitting it does not violate any third-party intellectual property rights or obligations.
2. **Grant of Rights:** You retain copyright in your Contribution, and you grant **TheRofli** a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright and patent license to reproduce, prepare derivative works of, publicly display, publicly perform, sublicense, and distribute your Contribution and any derivative works thereof — including under the [Source-Available Non-Commercial License](LICENSE) and under separate commercial licenses granted by TheRofli.
3. **No Obligation & As-Is:** Your Contribution is provided on an "AS IS" basis without warranty, and TheRofli is under no obligation to accept or merge any Contribution.

If you cannot agree to these terms, please do not submit a pull request. You are still welcome to fork and modify the repository privately or non-commercially under the terms of [LICENSE](LICENSE).

---

## Ways to Contribute

1. **Hardware Benchmarks (High Impact):** Build and run `bench_mneme_kv` (or test live inside [`TheRofli/mnemonic`](https://github.com/TheRofli/mnemonic)) on your CPU / DDR4 / DDR5 / NVMe setup and submit a [Benchmark Report](.github/ISSUE_TEMPLATE/benchmark_report.md).
2. **Bug Reports & Edge Cases:** Report crashes, numerical discrepancies, Windows/POSIX async I/O quirks, or build failures using the [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.md).
3. **Kernels & Engine (`include/mneme_kv/`, `src/`):** Improve AVX2/F16C kernels, add AVX-512 / ARM NEON backends, optimize POSIX `io_uring` async NVMe paths, or refine `Quest` / `SpecQ` / `S3-FIFO` policies.
4. **Bindings & Integrations (`python/`, `include/mneme_kv/mneme_kv.h`):** Keep the pure C99 ABI clean and extend Python / Rust / `llama.cpp` integrations.
5. **Research Discussions:** Share ideas, traces, or design proposals for the active research direction on **GPU VRAM KV-Cache Offloading** (`Quest + 20% Hot / 80% Cold` across VRAM / PCIe / RAM / NVMe).

---

## Building & Testing from Source

### Prerequisites
- **CMake** `>= 3.20`
- **C++20 / C11 compiler** with AVX2 + FMA + F16C support:
  - Windows: Visual Studio 2022 Build Tools / MSVC 19.3+ (or `clang-cl`)
  - Linux / macOS: GCC 11+ or Clang 14+
- Optional: Python 3.9+ with `numpy` to run `examples/quickstart.py`

### Windows (MSVC 2022)

```powershell
# Configure & build static library, shared DLL, unit tests, and benchmark
cmake -S . -B build -A x64
cmake --build build --config Release --parallel 8

# Run all 8 C++ unit, FP64 parity, & live Windows OVERLAPPED|NO_BUFFERING NVMe tests
ctest --test-dir build -C Release --output-on-failure -V

# Optional: run live Pure-RAM (8K-64K) + Hybrid 20/80 NVMe benchmark
.\build\Release\bench_mneme_kv.exe

# Optional: run zero-dependency Python ctypes quickstart
python examples/quickstart.py
```

### Linux / macOS (GCC / Clang)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -V
./build/bench_mneme_kv
```

---

## Engineering Standards & PR Checklist

Before opening a pull request, please verify:

- [ ] **All 8 Tests Pass (`ctest`):** `test_mneme_kv` passes **8/8** (`Q4/Q8/FP32` MatVec, `Quest` upper-bound invariant, FP64 GQA online-softmax parity, `LRU` vs `S3-FIFO` scan protection, `0.0`-diff Direct I/O `25/75` NVMe roundtrip, C99 ABI, `step_batch_fp32` causal parity, and mid-page `mneme_kv_truncate` NVMe rollback).
- [ ] **Zero New Compiler Warnings:** Clean Release build under `/W4` (MSVC) or `-Wall -Wextra` (GCC/Clang).
- [ ] **C99 ABI Stability:** Changes to [`include/mneme_kv/mneme_kv.h`](include/mneme_kv/mneme_kv.h) preserve C99 compatibility and mirror updates in `python/mneme_kv.py` when relevant.
- [ ] **Direct I/O & Alignment Discipline:** Maintain `4 KiB`-aligned buffers and immutable `64 KiB` coalesced page semantics (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING`) with zero write amplification.
- [ ] **Clean Repo Hygiene:** Remove any temporary `build/` folder or `.bin` slab files before committing (`git status` spotless; no binaries or personal absolute paths).
- [ ] **Honest Metrics:** Never fabricate or extrapolate unmeasured benchmark numbers as measured hardware results; include raw hardware specs and reproduction commands in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) or Benchmark issues.
- [ ] **License & CLA:** You have read and agree to the Contributor License Agreement above and [LICENSE](LICENSE).

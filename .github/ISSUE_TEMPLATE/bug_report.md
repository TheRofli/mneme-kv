---
name: Bug Report
about: Report a crash, numerical discrepancy, NVMe I/O error, or build failure in mneme-kv
title: "[Bug]: "
labels: bug
assignees: ""
---

## Summary
A clear, concise description of the bug.

## Environment
- **OS & Version:** (e.g., Windows 11 24H2 / Ubuntu 24.04)
- **CPU & SIMD:** (e.g., AMD Ryzen 7 5800XT — AVX2 + FMA + F16C)
- **RAM:** (e.g., 16 GB DDR4-3200 dual-channel)
- **NVMe SSD & Filesystem:** (e.g., Samsung 970 EVO Plus 1TB, NTFS)
- **Compiler & CMake:** (e.g., MSVC 19.4x / Clang 23 / GCC 13, CMake 3.28)
- **Commit / Integration:** (standalone `mneme-kv` commit SHA, or `TheRofli/mnemonic` version)

## Configuration
- `num_layers` / `num_q_heads` / `num_kv_heads` / `head_dim`:
- `max_seq_len` / `page_tokens` / `head_group_size`:
- `attn_budget_frac` / `ram_fraction` / `eviction_mode`:
- Mode: Pure-RAM (`ram_fraction = 1.0`) or Hybrid NVMe (`nvme_slab_path` set)

## Steps to Reproduce
1. Build command:
   ```
   cmake -S . -B build ...
   ```
2. Run command or minimal C99 / Python snippet:
   ```
   ```

## Expected vs. Actual Behavior
- **Expected:**
- **Actual:**

## Logs / Test Output
Paste the output of `ctest --test-dir build -C Release --output-on-failure` or the error trace below:

```text

```

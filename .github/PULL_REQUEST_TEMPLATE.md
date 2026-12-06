## Summary
Describe what this PR changes and why.

## Changes
-

## Verification
- [ ] Built in `Release` mode with zero new compiler warnings (`/W4` on MSVC or `-Wall -Wextra` on GCC/Clang).
- [ ] `ctest --test-dir build -C Release --output-on-failure` passes **8/8** tests (including Windows `OVERLAPPED | NO_BUFFERING` NVMe parity, batch causal, and truncate tests).
- [ ] No temporary build artifacts, `.bin` NVMe slabs, or compiled binaries are tracked in `git status`.
- [ ] If performance numbers were added or modified, raw hardware specs and reproduction commands are included (no fabricated or unmeasured numbers).
- [ ] Documentation remains in English with valid local links.

## License & Contributor Confirmation
- [ ] I confirm that I have read [`CONTRIBUTING.md`](https://github.com/TheRofli/mneme-kv/blob/main/CONTRIBUTING.md) and [`LICENSE`](https://github.com/TheRofli/mneme-kv/blob/main/LICENSE), and that my contribution is original work submitted under the contributor grant in `CONTRIBUTING.md`.

"""Phase B2 Live End-to-End `mneme-kv v2.0` Benchmark Suite (16K, 32K, 64K):
  1. MiniCPM5-15B-A2.5B (GQA 28Q/4KV/d=128, -t 4 -tb 8 -b 512 -ub 512 --reasoning off):
     - Stock llama.cpp FP16 KV vs Stock Q8_0 KV vs mneme-kv v2.0 FP16 (20/80 NVMe) vs mneme-kv v2.0 Q8_0 (20/80 NVMe)
     - Plus combined `mnemonic 4600 MiB MoE-SSD + mneme-kv v2.0 Q8_0` at 32K & 64K!
  2. Qwen4-35B-A3B (Hybrid 30 DeltaNet + 10 QSA Full-Attn, 16Q/2KV/d=256, -t 5 -tb 8 -b 512 -ub 512 --reasoning-budget 0):
     - Stock Qwen4 QSA FP16/Q8_0 KV vs mneme-kv v2.0 Native QSA External-Index NVMe Offloading (FP16 & Q8_0) at 16K & 32K!
  Strict post-question NIAH answer verification (no prompt-echo false positives), Peak WS, UI Jitter, and live NVMe stats.
"""
from __future__ import annotations

import ctypes as C
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

STAGE2_DIR  = Path(r"D:\Research\moe-ssd-cpu\experiments\step07_stage2_local")
STAGE12_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step12_qwen4_opt")
sys.path.insert(0, str(STAGE2_DIR))
sys.path.insert(0, str(STAGE12_DIR))

import bench_part2_mmap_16gb as m
from bench_stage1_e1_e2_e4 import UIJitterMonitor, RE_TIMINGS

ROOT      = Path(r"D:\Research\moe-ssd-cpu")
CLI_OMP   = ROOT / "third_party" / "llama.cpp" / "build-mnemo-clang" / "bin" / "llama-cli.exe"
CLI_NOOMP = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-cli.exe"

M_MINICPM = Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
M_Q4_V2A  = Path(r"D:\mnemonic-models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf")
SLAB_DIR  = Path(r"D:\mnemonic-models\_mneme_kv_tmp")
SLAB_DIR.mkdir(parents=True, exist_ok=True)

OUT_DIR   = ROOT / "experiments" / "step18_v6_phase_b2_kv"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON  = OUT_DIR / "phase_b2_live_kv_results.json"

NEEDLE_CODE = "ALPHA-7942-ORION"
ANSWER_MARKER = "Reply with ONLY the exact code."

FILLER_PARAGRAPHS = [
    "In distributed storage engines, write-ahead logs ensure crash recovery by sequentially flushing mutation records to non-volatile media before acknowledging client writes. Checkpointing periodically compacts log segments into immutable sorted string tables.",
    "Modern out-of-order superscalar processors decouple instruction fetch and decode from execution via reorder buffers, reservation stations, and register renaming files that eliminate false write-after-read and write-after-write hazards.",
    "PCIe NVMe controllers expose thousands of lock-free submission and completion queues directly over memory-mapped doorbell registers, allowing host threads to sustain high IOPS without kernel-level cross-core spinlock contention.",
    "Numerical linear algebra routines optimize cache locality through register blocking, L1/L2/L3 tiling, and panel packing so that fused multiply-accumulate units stay fed despite the widening arithmetic intensity gap against DRAM.",
    "Sparse Mixture-of-Experts transformers route each token through a learned gating network to a small subset of feed-forward subnetworks, decoupling total parameter capacity from active per-token FLOPs and memory bandwidth.",
    "Hardware page tables map virtual addresses to physical frames across four-level radix trees; translation lookaside buffers cache hot mappings while huge pages drastically cut TLB misses over gigabyte-scale tensor buffers.",
]

def build_needle_prompt(target_tokens: int, out_path: Path) -> Path:
    # Calibrated from live 5,319-tok run: ~5.25 bytes/tok, each paragraph ~248 chars (~47 tokens)
    n_paras = max(20, int(target_tokens / 49))
    mid = n_paras // 2
    lines = ["Read the technical archive below carefully.\n"]
    for i in range(n_paras):
        if i == mid:
            lines.append(
                f"\n[ARCHIVAL RECORD #{i} - CRITICAL ACCESS KEY] "
                f"The verified master deployment code for Reactor Station Seven is {NEEDLE_CODE}. "
                f"Record this exact code verbatim.\n"
            )
        p = FILLER_PARAGRAPHS[i % len(FILLER_PARAGRAPHS)]
        lines.append(f"[DOC {i:04d}] {p}\n")
    lines.append(
        "\nQuestion: Based solely on the archival record above, what is the exact verified master "
        f"deployment code for Reactor Station Seven? {ANSWER_MARKER}"
    )
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path

def extract_assistant_reply(stdout: str) -> str:
    idx = stdout.rfind(ANSWER_MARKER)
    reply = stdout[idx + len(ANSWER_MARKER):] if idx >= 0 else stdout
    reply = RE_TIMINGS.sub("", reply)
    reply = reply.replace("Exiting...", "").strip()
    return reply

def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    prefixes = ("LLAMA_MOE_", "LLAMA_MNEME_", "OMP_", "KMP_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LLAMA_MOE_SSD_STATS"] = "1"
    if extra:
        env.update(extra)
    return env

def cleanup_slabs() -> None:
    for f in SLAB_DIR.glob("mneme_kv_slab_*.bin"):
        try:
            f.unlink()
        except OSError:
            pass

def run_case(
    tag: str,
    cli: Path,
    model: Path,
    extra_args: list[str],
    threads: int,
    prompt_file: Path,
    n_gen: int = 48,
    env_extra: dict[str, str] | None = None,
    timeout_s: int = 1200,
) -> dict:
    cleanup_slabs()
    cmd = [
        str(cli), "-m", str(model),
        "-ngl", "0", "-t", str(threads), "-tb", "8", "-td", str(threads),
        "--temp", "0", "--seed", "42",
        "-n", str(n_gen), "--single-turn", "--simple-io", "--show-timings",
        "-f", str(prompt_file),
        *extra_args,
    ]
    env = clean_env(env_extra)
    ui = UIJitterMonitor()
    mon = m.DiskAndMemMonitor()
    mon.start()
    ui.start()
    time.sleep(0.15)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=env,
    )
    out_buf: list[str] = []
    err_buf: list[str] = []
    t_out = threading.Thread(target=lambda: out_buf.append(proc.stdout.read()) if proc.stdout else None, daemon=True)
    t_err = threading.Thread(target=lambda: err_buf.append(proc.stderr.read()) if proc.stderr else None, daemon=True)
    t_out.start()
    t_err.start()

    h = m.kernel32.OpenProcess(0x0400 | 0x0010, False, proc.pid)
    peak_ws = 0
    peak_priv = 0
    try:
        while proc.poll() is None:
            if time.perf_counter() - t0 > timeout_s:
                proc.kill()
                raise TimeoutError(f"Timeout ({timeout_s}s) on {tag}")
            if h:
                pmc = m.PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = C.sizeof(pmc)
                if m.psapi.GetProcessMemoryInfo(h, C.byref(pmc), pmc.cb):
                    peak_ws = max(peak_ws, pmc.PeakWorkingSetSize)
                    peak_priv = max(peak_priv, pmc.PrivateUsage, pmc.PeakPagefileUsage)
            time.sleep(0.10)
        t_out.join(timeout=15)
        t_err.join(timeout=15)
    finally:
        if h:
            m.kernel32.CloseHandle(h)
        wall = time.perf_counter() - t0
        ui_stats = ui.stop()
        disk_stats = mon.stop()
        cleanup_slabs()

    stdout = out_buf[0] if out_buf else ""
    stderr = err_buf[0] if err_buf else ""
    if proc.returncode != 0:
        raise RuntimeError(f"[{tag}] failed rc={proc.returncode}:\n{stderr[-1500:]}\n{stdout[-600:]}")

    combined = stdout + "\n" + stderr
    m_tim = RE_TIMINGS.search(combined)
    pp_tps = float(m_tim.group(1)) if m_tim else None
    tg_tps = float(m_tim.group(2)) if m_tim else None

    kv_lines = [ln.strip() for ln in combined.splitlines() if "[mneme-kv]" in ln or "KV buffer size" in ln]
    m_kv_end = re.search(
        r"\[mneme-kv\]\s+summary:\s+final_ctx=(\d+)\s+reqs=(\d+)\s+ram_hit=([\d.]+)%\s+pf_rd=(\d+)\s+sync_rd=(\d+)\s+ssd_rd=([\d.]+)MiB\s+ssd_wr=([\d.]+)MiB\s+attend=([\d.]+)ms\s+io_wait=([\d.]+)ms",
        combined,
    )
    m_kv_init = re.search(
        r"\[mneme-kv\].*?RAM=([\d.]+)\s*MiB.*?NVMe=([\d.]+)\s*MiB",
        combined,
    )

    reply = extract_assistant_reply(stdout)
    needle_hit = NEEDLE_CODE in reply

    return {
        "tag": tag,
        "wall_s": round(wall, 2),
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "peak_ws_gib": round(peak_ws / (1024**3), 3),
        "peak_priv_gib": round(peak_priv / (1024**3), 3),
        "disk_read_total_gib": round(float(disk_stats.get("total_read_gib", 0.0)), 3) if isinstance(disk_stats, dict) else 0.0,
        "ui_p99_ms": ui_stats["p99_ms"],
        "ui_max_ms": ui_stats["max_ms"],
        "ui_drops_16ms": ui_stats["over_16ms"],
        "needle_hit": needle_hit,
        "assistant_reply": reply[:200].replace("\n", " "),
        "mneme_kv_ram_mib": float(m_kv_init.group(1)) if m_kv_init else None,
        "mneme_kv_nvme_mib": float(m_kv_init.group(2)) if m_kv_init else None,
        "mneme_kv_ctx": int(m_kv_end.group(1)) if m_kv_end else None,
        "mneme_kv_ram_hit_pct": float(m_kv_end.group(3)) if m_kv_end else None,
        "mneme_kv_pf_rd": int(m_kv_end.group(4)) if m_kv_end else None,
        "mneme_kv_sync_rd": int(m_kv_end.group(5)) if m_kv_end else None,
        "mneme_kv_ssd_rd_mib": float(m_kv_end.group(6)) if m_kv_end else None,
        "mneme_kv_ssd_wr_mib": float(m_kv_end.group(7)) if m_kv_end else None,
        "mneme_kv_io_wait_ms": float(m_kv_end.group(9)) if m_kv_end else None,
        "kv_log_lines": kv_lines[-5:],
    }

def save(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def main() -> None:
    p16k = build_needle_prompt(13500, OUT_DIR / "prompt_16k_cal.txt")
    p32k = build_needle_prompt(27000, OUT_DIR / "prompt_32k_cal.txt")
    p64k = build_needle_prompt(54000, OUT_DIR / "prompt_64k_cal.txt")

    results: dict = {
        "hardware": "AMD Ryzen 7 5800XT + Dual-Channel DDR4-3200 + Samsung 970 EVO Plus NVMe (Pure CPU)",
        "minicpm5_kv": [],
        "qwen4_qsa_kv": [],
    }

    kv_env_fp16 = {
        "LLAMA_MNEME_KV": "1",
        "LLAMA_MNEME_KV_DIR": str(SLAB_DIR),
        "LLAMA_MNEME_KV_QUANT": "fp16",
        "LLAMA_MNEME_KV_RAM_FRAC": "0.20",
        "LLAMA_MNEME_KV_BUDGET": "0.125",
        "LLAMA_MNEME_KV_ALPHA": "0.25",
        "LLAMA_MNEME_KV_COFETCH": "1",
        "LLAMA_MNEME_KV_PREFETCH": "1",
        "LLAMA_MNEME_KV_THREADS": "8",
    }
    kv_env_q8 = {**kv_env_fp16, "LLAMA_MNEME_KV_QUANT": "q8_0"}

    print("\n================ PART A: MiniCPM5-15B-A2.5B Live mneme-kv v2.0 ================", flush=True)
    mc_base = ["-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
    mc_cases = [
        # 16K
        ("mc_16k_stock_fp16",       ["-c", "16384", "-fa", "on", "-ctk", "f16",  "-ctv", "f16"],  p16k, 48, {}),
        ("mc_16k_stock_q8",         ["-c", "16384", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"], p16k, 48, {}),
        ("mc_16k_mneme_fp16",       ["-c", "16384"],                                              p16k, 48, kv_env_fp16),
        ("mc_16k_mneme_q8",         ["-c", "16384"],                                              p16k, 48, kv_env_q8),
        # 32K
        ("mc_32k_stock_fp16",       ["-c", "32768", "-fa", "on", "-ctk", "f16",  "-ctv", "f16"],  p32k, 48, {}),
        ("mc_32k_stock_q8",         ["-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"], p32k, 48, {}),
        ("mc_32k_mneme_fp16",       ["-c", "32768"],                                              p32k, 48, kv_env_fp16),
        ("mc_32k_mneme_q8",         ["-c", "32768"],                                              p32k, 48, kv_env_q8),
        ("mc_32k_ssd4600_mneme_q8", ["-c", "32768", "--moe-ssd-mb", "4600"],                      p32k, 48, kv_env_q8),
        # 64K
        ("mc_64k_stock_q8",         ["-c", "65536", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"], p64k, 32, {}),
        ("mc_64k_mneme_q8",         ["-c", "65536"],                                              p64k, 32, kv_env_q8),
        ("mc_64k_ssd4600_mneme_q8", ["-c", "65536", "--moe-ssd-mb", "4600"],                      p64k, 32, kv_env_q8),
    ]
    for tag, args, pf, ng, eenv in mc_cases:
        r = run_case(tag, CLI_NOOMP, M_MINICPM, mc_base + args, threads=4, prompt_file=pf, n_gen=ng, env_extra=eenv, timeout_s=1800)
        results["minicpm5_kv"].append(r)
        save(results)
        print(
            f"  {tag:26s}: pp={r['pp_tps']:6.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:5.2f}G | "
            f"hit={r['mneme_kv_ram_hit_pct']}% pf={r['mneme_kv_pf_rd']} sync={r['mneme_kv_sync_rd']} io={r['mneme_kv_io_wait_ms']}ms | "
            f"NIAH={'PASS' if r['needle_hit'] else 'MISS'} ({r['assistant_reply'][:40]}) | ui_dr={r['ui_drops_16ms']}",
            flush=True,
        )

    print("\n================ PART B: Qwen4-35B-A3B Native QSA mneme-kv v2.0 ================", flush=True)
    q4_omp     = {"KMP_BLOCKTIME": "1"}
    q4_kv_16fp = {**q4_omp, **kv_env_fp16, "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q4_kv_16q8 = {**q4_omp, **kv_env_q8,   "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q4_kv_32q8 = {**q4_omp, **kv_env_q8,   "LLAMA_MNEME_KV_RAM_FRAC": "0.20"}
    q4_base    = ["-b", "512", "-ub", "512", "--moe-ssd-mb", "4250", "--reasoning-budget", "0"]
    q4_cases = [
        # 16K
        ("q4_16k_stock_qsa_fp16", ["-c", "16384", "-fa", "on", "-ctk", "f16",  "-ctv", "f16"],  p16k, 32, q4_omp),
        ("q4_16k_stock_qsa_q8",   ["-c", "16384", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"], p16k, 32, q4_omp),
        ("q4_16k_mneme_qsa_fp16", ["-c", "16384"],                                              p16k, 32, q4_kv_16fp),
        ("q4_16k_mneme_qsa_q8",   ["-c", "16384"],                                              p16k, 32, q4_kv_16q8),
        # 32K
        ("q4_32k_stock_qsa_fp16", ["-c", "32768", "-fa", "on", "-ctk", "f16",  "-ctv", "f16"],  p32k, 32, q4_omp),
        ("q4_32k_stock_qsa_q8",   ["-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"], p32k, 32, q4_omp),
        ("q4_32k_mneme_qsa_q8",   ["-c", "32768"],                                              p32k, 32, q4_kv_32q8),
    ]
    for tag, args, pf, ng, eenv in q4_cases:
        r = run_case(tag, CLI_OMP, M_Q4_V2A, q4_base + args, threads=5, prompt_file=pf, n_gen=ng, env_extra=eenv, timeout_s=1800)
        results["qwen4_qsa_kv"].append(r)
        save(results)
        print(
            f"  {tag:26s}: pp={r['pp_tps']:6.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:5.2f}G | "
            f"hit={r['mneme_kv_ram_hit_pct']}% pf={r['mneme_kv_pf_rd']} sync={r['mneme_kv_sync_rd']} io={r['mneme_kv_io_wait_ms']}ms | "
            f"NIAH={'PASS' if r['needle_hit'] else 'MISS'} ({r['assistant_reply'][:40]}) | ui_dr={r['ui_drops_16ms']}",
            flush=True,
        )

    print(f"\nALL_PHASE_B2_LIVE_KV_COMPLETE -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()

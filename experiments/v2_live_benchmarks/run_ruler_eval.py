"""Phase C — Real End-to-End Long-Context RULER Evaluation (S-NIAH, MK-NIAH, VT-4hop, CWE-top5):
  Strict post-prompt reply verification (zero echo false positives), temp=0, seed=42, real llama-cli generation:
    1. MiniCPM5-15B-A2.5B @ 16K (all 4 RULER families: S-NIAH-50, MK-NIAH, VT-4hop, CWE-top5):
       - Stock Dense FP16 KV (exact ground-truth reference)
       - mneme-kv v1.x baseline (Quest alpha=1.0, cofetch=0, FP16, 20/80 NVMe)
       - mneme-kv v2.0 FP16 (Quest alpha=0.25 + (b+1) cofetch + Cross-Step PF, 20/80 NVMe)
       - mneme-kv v2.0 Q8_0 (Quest alpha=0.25 + (b+1) cofetch + Q8_0 Sparse-V + Cross-Step PF, 20/80 NVMe)
    2. Qwen4-35B-A3B Native QSA (E5 V2a + 4250 MiB MoE-SSD) @ 16K (all 4 RULER families):
       - Stock Qwen4 QSA FP16 KV
       - mneme-kv v2.0 Native QSA Q8_0 (density-ranked 25/75 NVMe)
    3. MiniCPM5-15B-A2.5B @ 32K (MK-NIAH, VT-4hop, CWE-top5 — S-NIAH-50 already PASS in Phase B2!):
       - Stock Dense FP16 KV vs mneme-kv v1.x (alpha=1.0) vs mneme-kv v2.0 Q8_0 (alpha=0.25 + b+1)
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

ROOT      = Path(r"D:\Research\moe-ssd-cpu")
CLI_OMP   = ROOT / "third_party" / "llama.cpp" / "build-mnemo-clang" / "bin" / "llama-cli.exe"
CLI_NOOMP = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-cli.exe"

M_MINICPM = Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
M_Q4_V2A  = Path(r"D:\mnemonic-models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf")
SLAB_DIR  = Path(r"D:\mnemonic-models\_mneme_kv_ruler_tmp")
SLAB_DIR.mkdir(parents=True, exist_ok=True)

OUT_DIR   = ROOT / "experiments" / "step19_v6_phase_c_ruler"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON  = OUT_DIR / "ruler_eval_results.json"

RE_TIMINGS = re.compile(r"\[\s*Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s\s*\]")

FILLER = [
    "Distributed transaction managers coordinate two-phase commit protocols across partitioned storage nodes so that durability and serializability hold even across unexpected power failures or network partitions.",
    "Modern out-of-order CPU pipelines dispatch micro-operations into independent ALU, load/store, and vector execution ports while tracking register dependencies through physical register rename tables.",
    "Flash translation layers maintain logical-to-physical block maps over NAND dies, balancing erase counts through dynamic wear leveling and reclaiming fragmented blocks during background garbage collection.",
    "Vectorized matrix multiplication kernels pack weight panels into contiguous L2-resident tiles to maximize FMA throughput and minimize TLB misses across multi-gigabyte neural network parameter files.",
    "Operating system virtual memory subsystems manage working-set page lists, separating active anonymous pages from clean file-backed standby caches that can be reclaimed under allocation pressure.",
    "Sparse Mixture-of-Experts architectures route each hidden token representation to a small subset of feed-forward experts using a learned linear gating layer, decoupling parameter count from compute cost.",
]

def build_sniah(target_toks: int, depth_frac: float, code: str) -> tuple[str, list[str], str]:
    n_p = max(40, int(target_toks / 49))
    ins = min(n_p - 2, max(1, int(n_p * depth_frac)))
    parts = ["Read the botanical and engineering archive below and answer the final question accurately.\n"]
    for i in range(n_p):
        if i == ins:
            parts.append(f"\n[CATALOG ENTRY #{i}] The verified museum specimen ID for Alpine Cedar is {code}.\n")
        parts.append(f"[REC {i:04d}] {FILLER[i % len(FILLER)]}\n")
    marker = "Reply with ONLY the specimen ID."
    parts.append(f"\nQuestion: What is the exact verified museum specimen ID for Alpine Cedar? {marker}")
    return "".join(parts), [code], marker

def build_mkniah(target_toks: int) -> tuple[str, list[str], str]:
    n_p = max(60, int(target_toks / 49))
    keys = [
        (int(n_p * 0.15), "Gallery Alpha", "K9-3104-ZEBRA"),
        (int(n_p * 0.38), "Gallery Beta",  "M4-8821-COBALT"),
        (int(n_p * 0.62), "Gallery Gamma", "R7-5590-QUARTZ"),
        (int(n_p * 0.85), "Gallery Delta", "T2-1467-FALCON"),
    ]
    key_map = {pos: (name, val) for pos, name, val in keys}
    parts = ["Read the museum archive carefully. Multiple gallery catalog numbers are recorded at different sections.\n"]
    for i in range(n_p):
        if i in key_map:
            name, val = key_map[i]
            parts.append(f"\n[GALLERY RECORD] The official catalog number for {name} is {val}.\n")
        parts.append(f"[REC {i:04d}] {FILLER[i % len(FILLER)]}\n")
    marker = "List BOTH catalog numbers concisely."
    parts.append(f"\nQuestion: List the exact official catalog numbers for BOTH Gallery Beta AND Gallery Delta. {marker}")
    return "".join(parts), ["M4-8821-COBALT", "T2-1467-FALCON"], marker

def build_vt(target_toks: int) -> tuple[str, list[str], str]:
    n_p = max(60, int(target_toks / 49))
    hops = {
        int(n_p * 0.18): "VAR_ALPHA = 73915",
        int(n_p * 0.40): "VAR_BETA = VAR_ALPHA",
        int(n_p * 0.62): "VAR_GAMMA = VAR_BETA",
        int(n_p * 0.82): "VAR_OMEGA = VAR_GAMMA",
    }
    parts = ["Read the log carefully and track all variable assignments across the entire document.\n"]
    for i in range(n_p):
        if i in hops:
            parts.append(f"\n[ASSIGNMENT] Remember this assignment: {hops[i]}.\n")
        parts.append(f"[REC {i:04d}] {FILLER[i % len(FILLER)]}\n")
    marker = "State the final numeric value clearly."
    parts.append(f"\nQuestion: Following the chain of assignments in the document, what is the exact numeric value assigned to VAR_OMEGA? {marker}")
    return "".join(parts), ["73915"], marker

def build_cwe(target_toks: int) -> tuple[str, list[str], str]:
    rng = random.Random(2026)
    common = ["amber", "cobalt", "granite", "lotus", "zephyr"]
    rare = [
        "basalt", "cedar", "drizzle", "elm", "flint", "garnet", "hazel", "ivory",
        "jasper", "kelp", "larch", "mica", "nickel", "ochre", "pewter", "quartz",
        "russet", "slate", "thistle", "umber", "velvet", "willow", "yarrow", "zinc",
        "acorn", "birch", "coral", "dusk", "ember", "fern", "gale", "heath",
    ]
    n_p = max(60, int(target_toks / 52))
    tags: dict[int, list[str]] = {i: [] for i in range(n_p)}
    for w in common:
        for k in range(12):
            pos = min(n_p - 1, int((k + 0.5) * n_p / 12) + rng.randint(-1, 1))
            pos = max(0, min(n_p - 1, pos))
            tags[pos].append(w)
    for w in rare:
        for _ in range(rng.randint(1, 2)):
            tags[rng.randint(0, n_p - 1)].append(w)

    parts = ["Read the entire document below. Several lines contain TAG words. Count which TAG words appear most frequently across the whole document.\n"]
    for i in range(n_p):
        if tags[i]:
            parts.append(f"[TAGS {i:04d}] " + " ".join(tags[i]) + "\n")
        parts.append(f"[REC {i:04d}] {FILLER[i % len(FILLER)]}\n")
    marker = "List ONLY the 5 most frequent TAG words."
    parts.append(f"\nQuestion: Which 5 TAG words appeared most frequently in the document above? {marker}")
    return "".join(parts), common, marker

def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    prefixes = ("LLAMA_MOE_", "LLAMA_MNEME_", "OMP_", "KMP_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if extra:
        env.update(extra)
    return env

def cleanup_slabs() -> None:
    for f in SLAB_DIR.glob("mneme_kv_slab_*.bin"):
        try:
            f.unlink()
        except OSError:
            pass

def eval_one(cli: Path, model: Path, base_args: list[str], threads: int, env_extra: dict[str, str], prompt_text: str, targets: list[str], marker: str, tag: str) -> dict:
    cleanup_slabs()
    pf = OUT_DIR / "_tmp_ruler_prompt.txt"
    pf.write_text(prompt_text, encoding="utf-8")
    cmd = [
        str(cli), "-m", str(model), "-ngl", "0", "-t", str(threads), "-tb", "8", "-td", str(threads),
        "--temp", "0", "--seed", "42", "-n", "128",
        "--single-turn", "--simple-io", "--show-timings",
        "-f", str(pf), *base_args,
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, env=clean_env(env_extra), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1500)
    finally:
        cleanup_slabs()
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"[{tag}] rc={proc.returncode}:\n{proc.stderr[-1200:]}")
    combined = proc.stdout + "\n" + proc.stderr
    m_tim = RE_TIMINGS.search(combined)
    idx = proc.stdout.rfind(marker)
    if idx >= 0:
        reply = proc.stdout[idx + len(marker):]
    elif "... (truncated)" in proc.stdout:
        reply = proc.stdout.rsplit("... (truncated)", 1)[-1]
    else:
        reply = proc.stdout[-400:]
    reply = RE_TIMINGS.sub("", reply).replace("Exiting...", "").strip()
    out_lower = reply.lower()
    hits = [t for t in targets if t.lower() in out_lower]
    score = round(len(hits) / max(1, len(targets)), 3)
    return {
        "tag": tag,
        "score": score,
        "hits": len(hits),
        "total": len(targets),
        "pp_tps": float(m_tim.group(1)) if m_tim else None,
        "tg_tps": float(m_tim.group(2)) if m_tim else None,
        "wall_s": round(wall, 1),
        "answer": reply[:240].replace("\n", " "),
    }

def main() -> None:
    results = {"minicpm5_16k": {}, "qwen4_16k": {}, "minicpm5_32k": {}}

    tasks_16k = {
        "S-NIAH-50": build_sniah(12500, 0.50, "QX-8274-LYRA"),
        "MK-NIAH":   build_mkniah(12500),
        "VT-4hop":   build_vt(12500),
        "CWE-top5":  build_cwe(12500),
    }
    tasks_32k = {
        "MK-NIAH":   build_mkniah(25000),
        "VT-4hop":   build_vt(25000),
        "CWE-top5":  build_cwe(25000),
    }

    kv_v1 = {
        "LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_DIR": str(SLAB_DIR),
        "LLAMA_MNEME_KV_QUANT": "fp16", "LLAMA_MNEME_KV_RAM_FRAC": "0.20",
        "LLAMA_MNEME_KV_BUDGET": "0.125", "LLAMA_MNEME_KV_ALPHA": "1.0",
        "LLAMA_MNEME_KV_COFETCH": "0", "LLAMA_MNEME_KV_PREFETCH": "0", "LLAMA_MNEME_KV_THREADS": "6",
    }
    kv_v2_fp16 = {**kv_v1, "LLAMA_MNEME_KV_ALPHA": "0.25", "LLAMA_MNEME_KV_COFETCH": "1", "LLAMA_MNEME_KV_PREFETCH": "1"}
    kv_v2_q8   = {**kv_v2_fp16, "LLAMA_MNEME_KV_QUANT": "q8_0"}

    print("=== 1. RULER 16K: MiniCPM5-15B-A2.5B (Dense FP16 vs v1.x alpha=1.0 vs v2.0 FP16 vs v2.0 Q8_0) ===", flush=True)
    mc16_base = ["-c", "16384", "-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
    for mname, margs, menv in [
        ("dense_fp16",    mc16_base + ["-fa", "on", "-ctk", "f16", "-ctv", "f16"], {}),
        ("mneme_v1_a10",  mc16_base, kv_v1),
        ("mneme_v2_fp16", mc16_base, kv_v2_fp16),
        ("mneme_v2_q8",   mc16_base, kv_v2_q8),
    ]:
        results["minicpm5_16k"][mname] = {}
        for tname, (ptxt, tgts, mrk) in tasks_16k.items():
            r = eval_one(CLI_NOOMP, M_MINICPM, margs, 4, menv, ptxt, tgts, mrk, f"mc16_{mname}_{tname}")
            results["minicpm5_16k"][mname][tname] = r
            OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  [MC 16K][{mname:13s}][{tname:9s}]: score={r['score']:.2f} ({r['hits']}/{r['total']}) | tg={r['tg_tps']} tok/s | {r['wall_s']}s | {r['answer'][:55]}", flush=True)

    print("\n=== 2. RULER 16K: Qwen4-35B-A3B Native QSA (Stock QSA FP16 vs mneme-kv v2.0 Native QSA Q8_0) ===", flush=True)
    q4_omp = {"KMP_BLOCKTIME": "1"}
    q4_kv_q8 = {**q4_omp, **kv_v2_q8, "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q416_base = ["-c", "16384", "-b", "512", "-ub", "512", "--moe-ssd-mb", "4250", "--reasoning-budget", "0"]
    for mname, margs, menv in [
        ("stock_qsa_fp16",  q416_base + ["-fa", "on", "-ctk", "f16", "-ctv", "f16"], q4_omp),
        ("mneme_v2_qsa_q8", q416_base, q4_kv_q8),
    ]:
        results["qwen4_16k"][mname] = {}
        for tname, (ptxt, tgts, mrk) in tasks_16k.items():
            r = eval_one(CLI_OMP, M_Q4_V2A, margs, 5, menv, ptxt, tgts, mrk, f"q416_{mname}_{tname}")
            results["qwen4_16k"][mname][tname] = r
            OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  [Q4 16K][{mname:15s}][{tname:9s}]: score={r['score']:.2f} ({r['hits']}/{r['total']}) | tg={r['tg_tps']} tok/s | {r['wall_s']}s | {r['answer'][:55]}", flush=True)

    print("\n=== 3. RULER 32K: MiniCPM5-15B-A2.5B (Dense FP16 vs v1.x vs v2.0 Q8_0 on MK-NIAH, VT-4hop, CWE-top5) ===", flush=True)
    mc32_base = ["-c", "32768", "-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
    for mname, margs, menv in [
        ("dense_fp16",   mc32_base + ["-fa", "on", "-ctk", "f16", "-ctv", "f16"], {}),
        ("mneme_v1_a10", mc32_base, kv_v1),
        ("mneme_v2_q8",  mc32_base, kv_v2_q8),
    ]:
        results["minicpm5_32k"][mname] = {}
        for tname, (ptxt, tgts, mrk) in tasks_32k.items():
            r = eval_one(CLI_NOOMP, M_MINICPM, margs, 4, menv, ptxt, tgts, mrk, f"mc32_{mname}_{tname}")
            results["minicpm5_32k"][mname][tname] = r
            OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"  [MC 32K][{mname:13s}][{tname:9s}]: score={r['score']:.2f} ({r['hits']}/{r['total']}) | tg={r['tg_tps']} tok/s | {r['wall_s']}s | {r['answer'][:55]}", flush=True)

    print(f"\nALL_RULER_EVAL_COMPLETE -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()

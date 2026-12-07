"""Step 21 — `mnemonic v6.1` Runtime Turbo (Q4-only, Cache-Aware) + `mneme-kv v2.1` (GQA-Tiled + K8V4 + Adaptive + MTP)
Complete End-to-End Verification & Context-Scaling Benchmark Suite:

  Part 1: Runtime Turbo Mode on the EXACT SAME Q4 Models (64-128 ctx) + 4,096-tok KLD Audit
          - MiniCPM5-15B Q4 (C2): Lossless vs Balanced vs Cache-Aware Turbo-A/B (4.0G & 5.4G RAM) + real SSD KLD
          - Qwen4-35B Q4 (V2a + 65k MTP): Lossless vs Balanced vs Cache-Aware Turbo-A/B (7.8G RAM) + real SSD KLD
  Part 2: Steady-State 4,000-Token Context (n_gen=128) + Prefill-LFU Warmup A/B (v6.0 vs v6.1)
          - MiniCPM5 Q4 C2 (4.0G & 5.4G RAM) & Qwen4 Q4 V2a + 65k MTP (7.8G RAM)
  Part 3: `mneme-kv v2.1` Live 16K & 32K Speed (GQA-Tiled + K8V4 + Adaptive Budget + Qwen4 Native QSA + 65k MTP!)
          - MiniCPM5 16K/32K (Full-RAM weights & 4600M MoE-SSD + Runtime Turbo + mneme-kv v2.1 K8V4/Adaptive)
          - Qwen4-35B 16K/32K (4250M MoE-SSD + Native QSA K8V4 + FR-Spec 65k MTP + Runtime Turbo!)
  Part 4: Real End-to-End 16K-32K RULER Accuracy Proof (S-NIAH, MK-NIAH, VT-4hop, CWE-top5)
          - Verify 100.0% RULER on MiniCPM5 16K/32K (v2.1 K8V4 & K8V4+Adaptive) and Qwen4 16K (QSA K8V4 + 65k MTP)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT       = Path(r"D:\Research\moe-ssd-cpu")
STAGE17    = ROOT / "experiments" / "step17_v6_phase_b1"
STAGE18    = ROOT / "experiments" / "step18_v6_phase_b2_kv"
STAGE19    = ROOT / "experiments" / "step19_v6_phase_c_ruler"
sys.path.insert(0, str(STAGE17))
sys.path.insert(0, str(STAGE18))
sys.path.insert(0, str(STAGE19))

import run_phase_b1_complete as b1
import run_phase_b2_live_kv as b2
import run_ruler_eval as rlr

OUT_DIR    = ROOT / "experiments" / "step21_v61_turbo_and_kv21"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON   = OUT_DIR / "v61_turbo_kv21_results.json"

CLI_OMP    = ROOT / "third_party" / "llama.cpp" / "build-mnemo-clang" / "bin" / "llama-cli.exe"
CLI_NOOMP  = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-cli.exe"
LCLI_OMP   = CLI_OMP
LCLI_NOOMP = CLI_NOOMP
PPL_OMP    = ROOT / "third_party" / "llama.cpp" / "build-mnemo-clang" / "bin" / "llama-perplexity.exe"
PPL_NOOMP  = ROOT / "third_party" / "llama.cpp" / "build-mnemo-noomp" / "bin" / "llama-perplexity.exe"

M_MINICPM  = Path(r"D:\mnemonic-models\minicpm5\MiniCPM5-15B-A2.5B-Q4_K_exps.gguf")
M_Q4_V2A   = Path(r"D:\mnemonic-models\qwen4\qwen4_e5_v2a-00001-of-00002.gguf")
D_Q4_65K   = Path(r"D:\mnemonic-models\qwen4\mtp-Qwen4-35B-A3B-Q4_0-65k.gguf")
CORPUS     = ROOT / "experiments" / "step12_qwen4_opt" / "eval_kld_corpus.txt"
SLAB_DIR   = Path(r"D:\mnemonic-models\_mneme_kv_v21_tmp")
SLAB_DIR.mkdir(parents=True, exist_ok=True)

RE_COLD_PRUNED = re.compile(r"cold_pruned=(\d+)")

def save(data: dict) -> None:
    OUT_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def cleanup_slabs() -> None:
    for f in SLAB_DIR.glob("mneme_kv_slab_*.bin"):
        try:
            f.unlink()
        except OSError:
            pass

def build_4k_prompt(out_path: Path) -> Path:
    # ~4,000 tokens calibrated benign technical archive + concise question for steady-state 128-tok generation
    n_p = 80
    parts = ["Read the technical systems notes below carefully.\n"]
    for i in range(n_p):
        parts.append(f"[NOTE {i:03d}] {rlr.FILLER[i % len(rlr.FILLER)]}\n")
    parts.append("\nQuestion: Based on the systems concepts described above, write a concise 3-paragraph technical explanation of how asynchronous NVMe I/O and sparse MoE routing interact on CPU-only PCs.")
    out_path.write_text("".join(parts), encoding="utf-8")
    return out_path

def run_kld_cached(model: Path, kld_base: Path, extra_args: list[str], env_extra: dict[str, str], label: str) -> dict:
    if not kld_base.exists():
        b1.run_kld(model, kld_base, f"{label}_base", extra_args=None, extra_env=None, build_base=True, nr=True)
    return b1.run_kld(model, kld_base, label, extra_args=extra_args, extra_env=env_extra, build_base=False, nr=True)

def run_part1_turbo_q4(results: dict) -> None:
    print("\n================ PART 1: RUNTIME TURBO MODE ON Q4 MODELS (64-128 CTX + 4K KLD) ================", flush=True)
    p1 = results.setdefault("part1_runtime_turbo_q4", {"minicpm5_speed": [], "minicpm5_kld": [], "qwen4_speed": [], "qwen4_kld": []})

    mc_base_args = ["-c", "4096", "-nr", "--prio", "-1", "--poll", "50"]
    mc_configs = [
        ("lossless_top16",       {}),
        ("balanced_tail_p085",   {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ("turbo_A_cache_aware",  {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "6"}),
        ("turbo_B_cache_aware",  {"LLAMA_MOE_TAIL_TOPP": "0.82", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.65", "LLAMA_MOE_TAIL_COLD_MIN_K": "5"}),
    ]

    if not p1["minicpm5_speed"]:
        for tier, mb in [("ssd_4600", "4600"), ("ssd_3100", "3100")]:
            for cname, cenv in mc_configs:
                for pkey in ("prose", "code"):
                    r = b1.run_cli_monitored(
                        CLI_NOOMP, M_MINICPM, mc_base_args + ["--moe-ssd-mb", mb],
                        threads=4, n_gen=192, prompt=b1.PROMPTS[pkey], env_extra=cenv,
                    )
                    row = {"tier": tier, "config": cname, "prompt": pkey, **r}
                    p1["minicpm5_speed"].append(row)
                    print(f"  [MiniCPM5 {tier:8s} {cname:20s}][{pkey:5s}]: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms | avg_k={r['avg_k']} | ui_drops={r['ui_drops_16ms']}", flush=True)
        save(results)

    if not p1["minicpm5_kld"]:
        mc_kld_base = OUT_DIR / "_tmp_mc_ref.kld"
        for cname, cenv in [
            ("turbo_A_cache_aware_3100M", {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "6", "LLAMA_MOE_TAIL_COLD_ALL": "1"}),
            ("turbo_B_cache_aware_3100M", {"LLAMA_MOE_TAIL_TOPP": "0.82", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.65", "LLAMA_MOE_TAIL_COLD_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_ALL": "1"}),
            ("turbo_fullram_p082",        {"LLAMA_MOE_TAIL_TOPP": "0.82", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ]:
            eargs = ["--moe-ssd-mb", "3100"] if "3100M" in cname else []
            kv = run_kld_cached(M_MINICPM, mc_kld_base, eargs, cenv, cname)
            p1["minicpm5_kld"].append(kv)
            print(f"  [MiniCPM5 KLD {cname:26s}]: PPL={kv['ppl']:.4f} ({kv['ppl_rel_pct']:+.2f}%) | KLD={kv['mean_kld']:.4f} | Top1={kv['same_top1_pct']:.2f}% | avg_k={kv['avg_k']}", flush=True)
        mc_kld_base.unlink(missing_ok=True)
        save(results)

    q4_omp = {"KMP_BLOCKTIME": "1"}
    q4_base_args = ["-c", "4096", "-ub", "128", "-ctk", "q8_0", "-ctv", "q8_0", "--moe-ssd-mb", "4250",
                    "-md", str(D_Q4_65K), "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
    q4_configs = [
        ("lossless_top8",        {}),
        ("balanced_tail_p088",   {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}),
        ("turbo_A_cache_aware",  {"LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "4"}),
        ("turbo_B_cache_aware",  {"LLAMA_MOE_TAIL_TOPP": "0.84", "LLAMA_MOE_TAIL_MIN_K": "4", "LLAMA_MOE_TAIL_COLD_TOPP": "0.62", "LLAMA_MOE_TAIL_COLD_MIN_K": "3"}),
    ]

    if not p1["qwen4_speed"]:
        for cname, cenv in q4_configs:
            for pkey in ("prose", "code"):
                r = b1.run_cli_monitored(
                    CLI_OMP, M_Q4_V2A, q4_base_args,
                    threads=5, n_gen=192, prompt=b1.PROMPTS[pkey], env_extra={**q4_omp, **cenv},
                )
                row = {"tier": "ssd_4250", "config": cname, "prompt": pkey, **r}
                p1["qwen4_speed"].append(row)
                print(f"  [Qwen4 V2a 4250M {cname:20s}][{pkey:5s}]: {r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms | avg_k={r['avg_k']} | ui_drops={r['ui_drops_16ms']}", flush=True)
        save(results)

    if not p1["qwen4_kld"]:
        q4_kld_base = OUT_DIR / "_tmp_q4_ref.kld"
        for cname, cenv in [
            ("turbo_A_cache_aware_4250M", {"LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "4", "LLAMA_MOE_TAIL_COLD_ALL": "1"}),
            ("turbo_B_cache_aware_4250M", {"LLAMA_MOE_TAIL_TOPP": "0.84", "LLAMA_MOE_TAIL_MIN_K": "4", "LLAMA_MOE_TAIL_COLD_TOPP": "0.62", "LLAMA_MOE_TAIL_COLD_MIN_K": "3", "LLAMA_MOE_TAIL_COLD_ALL": "1"}),
        ]:
            kv = run_kld_cached(M_Q4_V2A, q4_kld_base, ["--moe-ssd-mb", "4250"], {**q4_omp, **cenv}, cname)
            p1["qwen4_kld"].append(kv)
            print(f"  [Qwen4 KLD {cname:26s}]: PPL={kv['ppl']:.4f} ({kv['ppl_rel_pct']:+.2f}%) | KLD={kv['mean_kld']:.4f} | Top1={kv['same_top1_pct']:.2f}% | avg_k={kv['avg_k']}", flush=True)
        q4_kld_base.unlink(missing_ok=True)
        save(results)

def run_part2_4k_steady(results: dict) -> None:
    print("\n================ PART 2: TRUE 4,000-TOKEN CONTEXT (STEADY n=128) + PREFILL-LFU A/B ================", flush=True)
    p2 = results.setdefault("part2_context_4k_steady", {"minicpm5": [], "qwen4": []})
    p4k = build_4k_prompt(OUT_DIR / "_tmp_prompt_4k_steady.txt")

    if not p2["minicpm5"]:
        mc_args = ["-c", "8192", "-nr", "--prio", "-1", "--poll", "50", "-b", "2048", "-ub", "2048"]
        cases = [
            ("mc_4k_3100M_lossless_v60lfu", ["--moe-ssd-mb", "3100"], {"LLAMA_MOE_SSD_PREFILL_LFU_MODE": "0"}),
            ("mc_4k_3100M_lossless_v61lfu", ["--moe-ssd-mb", "3100"], {"LLAMA_MOE_SSD_PREFILL_LFU_MODE": "1"}),
            ("mc_4k_3100M_balanced",        ["--moe-ssd-mb", "3100"], {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
            ("mc_4k_3100M_turbo_A",         ["--moe-ssd-mb", "3100"], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "6"}),
            ("mc_4k_4600M_lossless",        ["--moe-ssd-mb", "4600"], {}),
            ("mc_4k_4600M_turbo_A",         ["--moe-ssd-mb", "4600"], {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "6"}),
            ("mc_4k_fullram_lossless",      [],                       {}),
            ("mc_4k_fullram_balanced",      [],                       {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8"}),
        ]
        for tag, eargs, eenv in cases:
            r = b1.run_cli_monitored(CLI_NOOMP, M_MINICPM, mc_args + eargs, threads=4, n_gen=128, prompt_file=p4k, env_extra=eenv, timeout_s=480)
            p2["minicpm5"].append({"tag": tag, **r})
            print(f"  [{tag:28s}]: pp={r['pp_tps']:5.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms | ui_drops={r['ui_drops_16ms']}", flush=True)
        save(results)

    if not p2["qwen4"]:
        q4_omp = {"KMP_BLOCKTIME": "1"}
        q4_args = ["-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "2048", "-ub", "2048",
                   "--moe-ssd-mb", "4250", "-md", str(D_Q4_65K), "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
        cases = [
            ("q4_4k_4250M_mtp_lossless_v60lfu", {"LLAMA_MOE_SSD_PREFILL_LFU_MODE": "0"}),
            ("q4_4k_4250M_mtp_lossless_v61lfu", {"LLAMA_MOE_SSD_PREFILL_LFU_MODE": "1"}),
            ("q4_4k_4250M_mtp_balanced",        {"LLAMA_MOE_TAIL_TOPP": "0.88", "LLAMA_MOE_TAIL_MIN_K": "4"}),
            ("q4_4k_4250M_mtp_turbo_A",         {"LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "4"}),
        ]
        for tag, eenv in cases:
            r = b1.run_cli_monitored(CLI_OMP, M_Q4_V2A, q4_args, threads=5, n_gen=128, prompt_file=p4k, env_extra={**q4_omp, **eenv}, timeout_s=480)
            p2["qwen4"].append({"tag": tag, **r})
            print(f"  [{tag:32s}]: pp={r['pp_tps']:5.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:.2f}G | hit+pf={r['hit_pf_pct']}% wait={r['decode_wait_ms']}ms | ui_drops={r['ui_drops_16ms']}", flush=True)
        save(results)

    p4k.unlink(missing_ok=True)

def run_kv_case(tag: str, cli: Path, model: Path, extra_args: list[str], threads: int, prompt_file: Path, n_gen: int, env_extra: dict[str, str], needle: str) -> dict:
    cleanup_slabs()
    env_full = {**env_extra, "LLAMA_MNEME_KV_DIR": str(SLAB_DIR)}
    r = b2.run_case(tag, cli, model, extra_args, threads, prompt_file, n_gen=n_gen, env_extra=env_full, timeout_s=1200)
    r["needle_hit"] = needle in r.get("assistant_reply", "")
    cleanup_slabs()
    return r

def run_part3_kv_v21_speed(results: dict) -> None:
    print("\n================ PART 3: mneme-kv v2.1 LIVE 16K & 32K (GQA-TILED + K8V4 + ADAPTIVE + MTP) ================", flush=True)
    p3 = results.setdefault("part3_kv_v21_live", {"minicpm5": [], "qwen4": []})

    p4_mc  = build_4k_prompt(OUT_DIR / "_tmp_mc_4k_kv.txt")
    p16_mc = b2.build_needle_prompt(15000, OUT_DIR / "_tmp_mc_16k.txt")
    p32_mc = b2.build_needle_prompt(30000, OUT_DIR / "_tmp_mc_32k.txt")

    if not p3["minicpm5"]:
        mc_common = ["-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
        kv_base = {
            "LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_RAM_FRAC": "0.20", "LLAMA_MNEME_KV_BUDGET": "0.125",
            "LLAMA_MNEME_KV_ALPHA": "0.25", "LLAMA_MNEME_KV_COFETCH": "1", "LLAMA_MNEME_KV_PREFETCH": "1",
            "LLAMA_MNEME_KV_THREADS": "4",
        }
        mc_turbo_safe = {"LLAMA_MOE_TAIL_TOPP": "0.85", "LLAMA_MOE_TAIL_MIN_K": "8", "LLAMA_MOE_TAIL_COLD_TOPP": "0.78", "LLAMA_MOE_TAIL_COLD_MIN_K": "8"}
        cases = [
            ("mc_4k_v21_k8v4_fullram",     p4_mc,  ["-c", "8192"]  + mc_common, {**kv_base, "LLAMA_MNEME_KV_RAM_FRAC": "1.0", "LLAMA_MNEME_KV_QUANT": "k8v4"}),
            ("mc_4k_4600M_turbo_kv_v21",   p4_mc,  ["-c", "8192",  "--moe-ssd-mb", "4600"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_RAM_FRAC": "1.0", "LLAMA_MNEME_KV_QUANT": "k8v4", **mc_turbo_safe}),
            ("mc_16k_v21_q8",              p16_mc, ["-c", "16384"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "q8_0"}),
            ("mc_16k_v21_k8v4",            p16_mc, ["-c", "16384"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4"}),
            ("mc_16k_v21_k8v4_adapt095",   p16_mc, ["-c", "16384"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.95", "LLAMA_MNEME_KV_MIN_BUDGET": "0.04"}),
            ("mc_16k_4600M_turbo_kv_v21",  p16_mc, ["-c", "16384", "--moe-ssd-mb", "4600"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.95", "LLAMA_MNEME_KV_MIN_BUDGET": "0.04", **mc_turbo_safe}),
            ("mc_32k_v21_q8",              p32_mc, ["-c", "32768"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "q8_0"}),
            ("mc_32k_v21_k8v4",            p32_mc, ["-c", "32768"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4"}),
            ("mc_32k_v21_k8v4_adapt095",   p32_mc, ["-c", "32768"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.95", "LLAMA_MNEME_KV_MIN_BUDGET": "0.04"}),
            ("mc_32k_4600M_turbo_kv_v21",  p32_mc, ["-c", "32768", "--moe-ssd-mb", "4600"] + mc_common, {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.95", "LLAMA_MNEME_KV_MIN_BUDGET": "0.04", **mc_turbo_safe}),
        ]
        for tag, pf, eargs, eenv in cases:
            r = run_kv_case(tag, LCLI_NOOMP, M_MINICPM, eargs, 4, pf, 64, eenv, b2.NEEDLE_CODE)
            p3["minicpm5"].append(r)
            print(f"  [{tag:28s}]: pp={r['pp_tps']:5.1f} | tg={r['tg_tps']:5.2f} tok/s | wall={r['wall_s']:5.1f}s | ws={r['peak_ws_gib']:.2f}G | hit={r['mneme_kv_ram_hit_pct']}% io={r['mneme_kv_io_wait_ms']}ms | drops={r['ui_drops_16ms']} | NIAH={r['needle_hit']}", flush=True)
        save(results)

    # Benign botanical archive for Qwen4 (no false prompt-injection refusal!)
    def build_q4_needle(target_toks: int, out_path: Path) -> Path:
        txt, _, _ = rlr.build_sniah(target_toks, 0.50, "FERN-8472-PINE")
        out_path.write_text(txt, encoding="utf-8")
        return out_path

    p16_q4 = build_q4_needle(14500, OUT_DIR / "_tmp_q4_16k.txt")
    p32_q4 = build_q4_needle(28500, OUT_DIR / "_tmp_q4_32k.txt")

    if not p3["qwen4"]:
        q4_common = ["-b", "512", "-ub", "512", "--moe-ssd-mb", "4250", "--reasoning-budget", "0"]
        q4_mtp = ["-md", str(D_Q4_65K), "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
        kv_q4 = {
            "KMP_BLOCKTIME": "1",
            "LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_RAM_FRAC": "0.25", "LLAMA_MNEME_KV_BUDGET": "0.125",
            "LLAMA_MNEME_KV_ALPHA": "0.25", "LLAMA_MNEME_KV_COFETCH": "1", "LLAMA_MNEME_KV_PREFETCH": "1",
            "LLAMA_MNEME_KV_THREADS": "4",
        }
        cases = [
            ("q4_16k_v21_qsa_k8v4_nospec",        p16_q4, ["-c", "16384"] + q4_common, {**kv_q4, "LLAMA_MNEME_KV_QUANT": "k8v4"}),
            ("q4_16k_v21_qsa_k8v4_mtp65k",        p16_q4, ["-c", "16384"] + q4_common + q4_mtp, {**kv_q4, "LLAMA_MNEME_KV_QUANT": "k8v4"}),
            ("q4_16k_v21_qsa_k8v4_mtp65k_turbo",  p16_q4, ["-c", "16384"] + q4_common + q4_mtp, {**kv_q4, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "4"}),
            ("q4_32k_v21_qsa_k8v4_mtp65k",        p32_q4, ["-c", "32768"] + q4_common + q4_mtp, {**kv_q4, "LLAMA_MNEME_KV_RAM_FRAC": "0.20", "LLAMA_MNEME_KV_QUANT": "k8v4"}),
            ("q4_32k_v21_qsa_k8v4_mtp65k_turbo",  p32_q4, ["-c", "32768"] + q4_common + q4_mtp, {**kv_q4, "LLAMA_MNEME_KV_RAM_FRAC": "0.20", "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "4"}),
        ]
        for tag, pf, eargs, eenv in cases:
            r = run_kv_case(tag, LCLI_OMP, M_Q4_V2A, eargs, 5, pf, 64, eenv, "FERN-8472-PINE")
            p3["qwen4"].append(r)
            print(f"  [{tag:34s}]: pp={r['pp_tps']:5.1f} | tg={r['tg_tps']:5.2f} tok/s | wall={r['wall_s']:5.1f}s | ws={r['peak_ws_gib']:.2f}G | hit={r['mneme_kv_ram_hit_pct']}% io={r['mneme_kv_io_wait_ms']}ms | drops={r['ui_drops_16ms']} | NIAH={r['needle_hit']}", flush=True)
        save(results)

    for pf in (p4_mc, p16_mc, p32_mc, p16_q4, p32_q4):
        pf.unlink(missing_ok=True)

def run_part4_ruler_v21(results: dict) -> None:
    print("\n================ PART 4: REAL 16K-32K RULER VERIFICATION (mneme-kv v2.1 K8V4 + ADAPTIVE + MTP) ================", flush=True)
    p4 = results.setdefault("part4_ruler_v21", {"minicpm5_16k": {}, "qwen4_16k": {}, "minicpm5_32k": {}})

    # Point run_ruler_eval's SLAB_DIR & OUT_DIR cleanly and ensure cleanup
    rlr.SLAB_DIR = SLAB_DIR
    rlr.OUT_DIR = OUT_DIR

    tasks_16k = [
        ("S-NIAH-50", *rlr.build_sniah(13500, 0.50, "QX-8274-LYRA")),
        ("MK-NIAH",   *rlr.build_mkniah(13500)),
        ("VT-4hop",   *rlr.build_vt(13500)),
        ("CWE-top5",  *rlr.build_cwe(13500)),
    ]
    tasks_32k = [
        ("MK-NIAH",   *rlr.build_mkniah(27000)),
        ("VT-4hop",   *rlr.build_vt(27000)),
        ("CWE-top5",  *rlr.build_cwe(27000)),
    ]

    mc_args_16 = ["-c", "16384", "-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
    mc_args_32 = ["-c", "32768", "-nr", "--prio", "-1", "--poll", "50", "-b", "512", "-ub", "512", "--reasoning", "off"]
    kv_base = {
        "LLAMA_MNEME_KV": "1", "LLAMA_MNEME_KV_DIR": str(SLAB_DIR), "LLAMA_MNEME_KV_RAM_FRAC": "0.20",
        "LLAMA_MNEME_KV_BUDGET": "0.125", "LLAMA_MNEME_KV_ALPHA": "0.25", "LLAMA_MNEME_KV_COFETCH": "1",
        "LLAMA_MNEME_KV_PREFETCH": "1", "LLAMA_MNEME_KV_THREADS": "4",
    }

    for mode_name, m_env in [
        ("v21_k8v4",          {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4"}),
        ("v21_k8v4_adapt075", {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.75", "LLAMA_MNEME_KV_MIN_BUDGET": "0.04"}),
    ]:
        if mode_name not in p4["minicpm5_16k"]:
            p4["minicpm5_16k"][mode_name] = {}
            for tname, ptxt, targets, marker in tasks_16k:
                res = rlr.eval_one(LCLI_NOOMP, M_MINICPM, mc_args_16, 4, m_env, ptxt, targets, marker, f"mc16_{mode_name}_{tname}")
                p4["minicpm5_16k"][mode_name][tname] = res
                print(f"  [MiniCPM5 16K {mode_name:18s}][{tname:9s}]: score={res['score']:.2f} ({res['hits']}/{res['total']}) | pp={res['pp_tps']} tg={res['tg_tps']} | ans={res['answer'][:90]!r}", flush=True)
            save(results)

    q4_args_16 = ["-c", "16384", "-b", "512", "-ub", "512", "--moe-ssd-mb", "4250", "--reasoning-budget", "0",
                  "-md", str(D_Q4_65K), "--spec-draft-n-max", "1", "--spec-draft-p-min", "0.0"]
    q4_env = {**kv_base, "KMP_BLOCKTIME": "1", "LLAMA_MNEME_KV_RAM_FRAC": "0.25", "LLAMA_MNEME_KV_QUANT": "k8v4",
              "LLAMA_MOE_TAIL_TOPP": "0.90", "LLAMA_MOE_TAIL_MIN_K": "5", "LLAMA_MOE_TAIL_COLD_TOPP": "0.72", "LLAMA_MOE_TAIL_COLD_MIN_K": "4"}
    if "v21_qsa_k8v4_mtp65k_turbo" not in p4["qwen4_16k"]:
        p4["qwen4_16k"]["v21_qsa_k8v4_mtp65k_turbo"] = {}
        for tname, ptxt, targets, marker in tasks_16k:
            res = rlr.eval_one(LCLI_OMP, M_Q4_V2A, q4_args_16, 5, q4_env, ptxt, targets, marker, f"q416_v21_qsa_k8v4_mtp_{tname}")
            p4["qwen4_16k"]["v21_qsa_k8v4_mtp65k_turbo"][tname] = res
            print(f"  [Qwen4 16K QSA+K8V4+MTP+Turbo][{tname:9s}]: score={res['score']:.2f} ({res['hits']}/{res['total']}) | pp={res['pp_tps']} tg={res['tg_tps']} | ans={res['answer'][:90]!r}", flush=True)
        save(results)

    for mode_name, m_env in [
        ("v21_k8v4",          {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4"}),
        ("v21_k8v4_adapt075", {**kv_base, "LLAMA_MNEME_KV_QUANT": "k8v4", "LLAMA_MNEME_KV_ADAPTIVE_TOPP": "0.75", "LLAMA_MNEME_KV_MIN_BUDGET": "0.04"}),
    ]:
        if mode_name not in p4["minicpm5_32k"]:
            p4["minicpm5_32k"][mode_name] = {}
            for tname, ptxt, targets, marker in tasks_32k:
                res = rlr.eval_one(LCLI_NOOMP, M_MINICPM, mc_args_32, 4, m_env, ptxt, targets, marker, f"mc32_{mode_name}_{tname}")
                p4["minicpm5_32k"][mode_name][tname] = res
                print(f"  [MiniCPM5 32K {mode_name:18s}][{tname:9s}]: score={res['score']:.2f} ({res['hits']}/{res['total']}) | pp={res['pp_tps']} tg={res['tg_tps']} wall={res['wall_s']}s | ans={res['answer'][:90]!r}", flush=True)
            save(results)
    (OUT_DIR / "_tmp_ruler_prompt.txt").unlink(missing_ok=True)

    cleanup_slabs()

def main() -> None:
    results = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {
        "hardware": "AMD Ryzen 7 5800XT + Dual-Channel DDR4-3200 + Samsung 970 EVO Plus NVMe (Pure CPU, LLVM 23.1.7 clang-cl)"
    }
    parts = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4"}
    if "1" in parts:
        run_part1_turbo_q4(results)
    if "2" in parts:
        run_part2_4k_steady(results)
    if "3" in parts:
        run_part3_kv_v21_speed(results)
    if "4" in parts:
        run_part4_ruler_v21(results)
    cleanup_slabs()
    print(f"\nSTEP21_COMPLETE -> {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()

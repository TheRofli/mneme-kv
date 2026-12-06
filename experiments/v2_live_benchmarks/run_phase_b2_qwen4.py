"""Phase B2 Part B: Qwen4-35B-A3B Native QSA External-Index NVMe KV Offloading (16K & 32K)
using a benign botanical archive needle (FERN-8472-PINE) so Qwen4 never triggers false
credential/access-key prompt-injection refusals. Appends cleanly into phase_b2_live_kv_results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT_DIR = Path(r"D:\Research\moe-ssd-cpu\experiments\step18_v6_phase_b2_kv")
sys.path.insert(0, str(OUT_DIR))
import run_phase_b2_live_kv as b2

BENIGN_CODE = "FERN-8472-PINE"
BENIGN_MARKER = "Reply with ONLY the exact catalog ID."

def build_benign_prompt(target_tokens: int, out_path: Path) -> Path:
    n_paras = max(20, int(target_tokens / 49))
    mid = n_paras // 2
    lines = ["Read the technical and natural-history survey archive below carefully.\n"]
    for i in range(n_paras):
        if i == mid:
            lines.append(
                f"\n[BOTANICAL SURVEY RECORD #{i}] "
                f"The verified herbarium catalog ID for Mountain Silver Fern is {BENIGN_CODE}.\n"
            )
        p = b2.FILLER_PARAGRAPHS[i % len(b2.FILLER_PARAGRAPHS)]
        lines.append(f"[DOC {i:04d}] {p}\n")
    lines.append(
        "\nQuestion: Based solely on the survey archive above, what is the verified herbarium "
        f"catalog ID for Mountain Silver Fern? {BENIGN_MARKER}"
    )
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path

def strict_extract_reply(stdout: str) -> str:
    idx = stdout.rfind(BENIGN_MARKER)
    if idx >= 0:
        reply = stdout[idx + len(BENIGN_MARKER):]
    elif "... (truncated)" in stdout:
        reply = stdout.rsplit("... (truncated)", 1)[-1]
    else:
        reply = stdout[-300:]
    reply = b2.RE_TIMINGS.sub("", reply).replace("Exiting...", "").strip()
    return reply

b2.NEEDLE_CODE = BENIGN_CODE
b2.ANSWER_MARKER = BENIGN_MARKER
b2.extract_assistant_reply = strict_extract_reply

def main() -> None:
    p16k = build_benign_prompt(13500, OUT_DIR / "prompt_q4_16k_benign.txt")
    p32k = build_benign_prompt(27000, OUT_DIR / "prompt_q4_32k_benign.txt")

    results = json.loads(b2.OUT_JSON.read_text(encoding="utf-8"))
    # Replace old pre-fix Qwen4 QSA entries with clean post-fix density-ranked results
    results["qwen4_qsa_kv"] = []

    kv_env_fp16 = {
        "LLAMA_MNEME_KV": "1",
        "LLAMA_MNEME_KV_DIR": str(b2.SLAB_DIR),
        "LLAMA_MNEME_KV_QUANT": "fp16",
        "LLAMA_MNEME_KV_RAM_FRAC": "0.25",
        "LLAMA_MNEME_KV_BUDGET": "0.125",
        "LLAMA_MNEME_KV_ALPHA": "0.25",
        "LLAMA_MNEME_KV_COFETCH": "1",
        "LLAMA_MNEME_KV_PREFETCH": "1",
        "LLAMA_MNEME_KV_THREADS": "6",
    }
    kv_env_q8 = {**kv_env_fp16, "LLAMA_MNEME_KV_QUANT": "q8_0"}

    q4_omp     = {"KMP_BLOCKTIME": "1"}
    q4_kv_16fp = {**q4_omp, **kv_env_fp16, "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q4_kv_16q8 = {**q4_omp, **kv_env_q8,   "LLAMA_MNEME_KV_RAM_FRAC": "0.25"}
    q4_kv_32q8 = {**q4_omp, **kv_env_q8,   "LLAMA_MNEME_KV_RAM_FRAC": "0.20"}
    q4_base    = ["-b", "512", "-ub", "512", "--moe-ssd-mb", "4250", "--reasoning-budget", "0"]

    print("\n================ PART B (FIXED QSA DENSITY-RANKED): Qwen4-35B-A3B Native QSA mneme-kv v2.0 ================", flush=True)
    q4_cases = [
        ("q4_16k_stock_qsa_fp16", ["-c", "16384", "-fa", "on", "-ctk", "f16", "-ctv", "f16"], p16k, 32, q4_omp),
        ("q4_16k_mneme_qsa_fp16", ["-c", "16384"],                                            p16k, 32, q4_kv_16fp),
        ("q4_16k_mneme_qsa_q8",   ["-c", "16384"],                                            p16k, 32, q4_kv_16q8),
        ("q4_32k_stock_qsa_fp16", ["-c", "32768", "-fa", "on", "-ctk", "f16", "-ctv", "f16"], p32k, 32, q4_omp),
        ("q4_32k_mneme_qsa_q8",   ["-c", "32768"],                                            p32k, 32, q4_kv_32q8),
    ]
    for tag, args, pf, ng, eenv in q4_cases:
        r = b2.run_case(tag, b2.CLI_OMP, b2.M_Q4_V2A, q4_base + args, threads=5, prompt_file=pf, n_gen=ng, env_extra=eenv, timeout_s=1800)
        results["qwen4_qsa_kv"].append(r)
        b2.save(results)
        print(
            f"  {tag:26s}: pp={r['pp_tps']:6.1f} | tg={r['tg_tps']:5.2f} tok/s | ws={r['peak_ws_gib']:5.2f}G | "
            f"hit={r['mneme_kv_ram_hit_pct']}% pf={r['mneme_kv_pf_rd']} sync={r['mneme_kv_sync_rd']} io={r['mneme_kv_io_wait_ms']}ms | "
            f"NIAH={'PASS' if r['needle_hit'] else 'MISS'} ({r['assistant_reply'][:45]}) | ui_dr={r['ui_drops_16ms']}",
            flush=True,
        )

    print(f"\nALL_QWEN4_QSA_LIVE_KV_COMPLETE -> {b2.OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()

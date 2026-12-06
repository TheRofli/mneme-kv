"""
Quickstart example for mneme-kv (Pure-RAM Sparse KV & Hybrid 20% RAM / 80% NVMe SSD).
Build first:
    cmake -S . -B build -A x64
    cmake --build build --config Release --parallel 8
Run:
    python examples/quickstart.py
"""
import os
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from mneme_kv import MnemeKVCache, WQ_Q4_0


def run_demo():
    rng = np.random.default_rng(20261206)
    num_layers, n_q, n_kv, d_head = 4, 16, 4, 128
    hidden = n_q * d_head
    seq_len = 1600  # 50 pages of 32 tokens

    # 1. Pure-RAM Sparse KV mode (ram_fraction=1.0 -> zero SSD file, 4x-10.7x faster AVX2 attention!)
    kv_ram = MnemeKVCache(
        num_layers=num_layers, num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d_head,
        max_seq_len=2048, attn_budget_frac=0.125, ram_fraction=1.0, num_threads=4,
    )

    # 2. Hybrid 20% RAM / 80% NVMe SSD mode (Pareto optimum!)
    slab_path = os.path.join(tempfile.gettempdir(), "mneme_kv_quickstart_slab.bin")
    kv_nvme = MnemeKVCache(
        num_layers=num_layers, num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d_head,
        max_seq_len=2048, attn_budget_frac=0.125, ram_fraction=0.20,
        nvme_slab_path=slab_path, num_threads=4,
    )

    # Quantize next-layer W_Q to Q4_0 (zero training!)
    wq_q4 = kv_nvme.quantize_wq(rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.04, WQ_Q4_0)
    rms_w = np.ones(hidden, dtype=np.float32)

    print(f"Populating {seq_len} tokens across {num_layers} layers...")
    for L in range(num_layers):
        for _ in range(seq_len):
            k = rng.standard_normal((n_kv, d_head)).astype(np.float32)
            v = rng.standard_normal((n_kv, d_head)).astype(np.float32)
            kv_ram.append_token(L, k, v)
            kv_nvme.append_token(L, k, v)

    # Decode step: Mid-layer SpecQ_Q4_Mid prefetch + Sparse GQA Attention
    h_mid = rng.standard_normal(hidden).astype(np.float32)
    q_rot = rng.standard_normal(hidden).astype(np.float32)

    max_diff = 0.0
    for L in range(num_layers - 1):
        kv_ram.prefetch_next_mid(L, h_mid, seq_len, wq_q4, WQ_Q4_0, rms_w_next=rms_w)
        kv_nvme.prefetch_next_mid(L, h_mid, seq_len, wq_q4, WQ_Q4_0, rms_w_next=rms_w)
        # ... CPU computes Layer L FFN/MoE in parallel with NVMe DMA ...
        out_ram = kv_ram.attend(L + 1, q_rot)
        out_nvme = kv_nvme.attend(L + 1, q_rot)
        max_diff = max(max_diff, float(np.max(np.abs(out_ram - out_nvme))))

    st = kv_nvme.stats()
    print(f"Pure-RAM vs 20/80 NVMe max output diff: {max_diff:.2e}")
    print(f"Hybrid 20/80 stats: SSD writes={st['total_ssd_writes']}, "
          f"RAM hits={st['ram_hits']}, Async SSD reads={st['async_prefetch_hits']}, "
          f"SpecQ={st['total_specq_ms']:.2f} ms, Attend={st['total_attend_ms']:.2f} ms")

    kv_ram.close()
    kv_nvme.close()
    if os.path.exists(slab_path):
        os.remove(slab_path)


if __name__ == "__main__":
    run_demo()

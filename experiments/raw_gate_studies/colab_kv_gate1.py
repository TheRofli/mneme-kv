#!/usr/bin/env python3
"""
Gate -1 Prototype 1: Sparse KV-Cache (30% RAM + 70% NVMe SSD) on CPU
Real Qwen2.5-7B-Instruct evaluation on Colab L4.
Follows frozen protocol: prototypes/kv_ram_ssd_gate/GATE-MINUS-1-KV.md
"""
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 20261206
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
CTX_LEN = 8192       # 256 pages * 32 tokens
PAGE_SIZE = 32
NUM_PAGES = CTX_LEN // PAGE_SIZE  # 256
DECODE_STEPS = 64
SINK_PAGES = 2       # 64 tokens always in RAM & attended
RECENT_PAGES = 4     # 128 tokens always in RAM & attended
RAM_FRAC = 0.30      # 30% RAM + 70% NVMe SSD
BUDGETS = [0.125, 0.25]  # 32 pages (12.5%) and 64 pages (25%)
ADAPTER_RANK = 64
TRAIN_POS_PER_DOC = 1024  # sampled prefill + decode positions per train doc
OUT_DIR = Path("/content/kv_gate1_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def set_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Exact Validated S3-FIFO Cache Simulator (for 30% RAM + 70% NVMe SSD)
# ---------------------------------------------------------------------------
class S3FIFOPageCache:
    """Validated S3-FIFO cache (same algorithm validated <=0.0048 pp vs libCacheSim)."""
    def __init__(self, cap: int, pinned: set):
        self.cap = cap
        self.pinned = set(pinned)
        self.dyn_cap = max(1, cap - len(self.pinned))
        self.small_cap = max(1, int(round(self.dyn_cap * 0.10)))
        self.main_cap = max(1, self.dyn_cap - self.small_cap)
        self.ghost_cap = self.dyn_cap

        self.small = deque()
        self.main = deque()
        self.ghost = deque()
        self.ghost_set = set()
        self.in_small = {}  # key -> freq (0..3)
        self.in_main = {}   # key -> freq (0..3)

    def contains(self, key: int) -> bool:
        return (key in self.pinned) or (key in self.in_small) or (key in self.in_main)

    def _evict_small(self):
        while self.small:
            k = self.small.popleft()
            freq = self.in_small.pop(k)
            if freq > 0:
                if len(self.in_main) >= self.main_cap:
                    self._evict_main()
                self.in_main[k] = 0
                self.main.append(k)
                return
            else:
                if k not in self.ghost_set:
                    if len(self.ghost) >= self.ghost_cap:
                        old = self.ghost.popleft()
                        self.ghost_set.discard(old)
                    self.ghost.append(k)
                    self.ghost_set.add(k)
                return

    def _evict_main(self):
        while self.main:
            k = self.main.popleft()
            freq = self.in_main[k]
            if freq > 0:
                self.in_main[k] = freq - 1
                self.main.append(k)
            else:
                del self.in_main[k]
                return

    def access(self, key: int) -> bool:
        """Returns True if RAM hit, False if SSD miss (and inserts into RAM)."""
        if key in self.pinned:
            return True
        if key in self.in_small:
            self.in_small[key] = min(3, self.in_small[key] + 1)
            return True
        if key in self.in_main:
            self.in_main[key] = min(3, self.in_main[key] + 1)
            return True

        # Miss -> insert
        if key in self.ghost_set:
            if len(self.in_main) >= self.main_cap:
                self._evict_main()
            self.in_main[key] = 0
            self.main.append(key)
        else:
            if len(self.in_small) >= self.small_cap:
                self._evict_small()
            self.in_small[key] = 0
            self.small.append(key)
        return False


# ---------------------------------------------------------------------------
# 2. Load 16 Real Long-Context Documents Across 4 Domains (8,256 tokens each)
# ---------------------------------------------------------------------------
def build_16_real_docs(tokenizer):
    from datasets import load_dataset

    needed_tokens = CTX_LEN + DECODE_STEPS + 1  # 8192 prefix + 64 decode inputs/targets
    docs = []

    def pack_texts_into_docs(text_iter, domain_name, source_name, n_docs=4, gap_tokens=20000):
        buf = []
        created = []
        skip_rem = 0
        for txt in text_iter:
            if not txt or len(txt) < 200:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if skip_rem > 0:
                skip_rem -= len(ids)
                continue
            buf.extend(ids)
            if len(buf) >= needed_tokens:
                chunk = buf[:needed_tokens]
                h = hashlib.sha256(bytes(str(chunk[:256]), "utf-8")).hexdigest()[:12]
                created.append({
                    "domain": domain_name,
                    "source": source_name,
                    "idx_in_domain": len(created),
                    "tokens": chunk,
                    "sha256_prefix": h,
                })
                buf = []
                skip_rem = gap_tokens
                if len(created) >= n_docs:
                    break
        assert len(created) == n_docs, f"Only got {len(created)}/{n_docs} for {domain_name}"
        return created

    # Domain 0: Encyclopedia / Prose (Salesforce/wikitext wikitext-103-raw-v1)
    log("Loading Domain 0 (prose/encyclopedia): Salesforce/wikitext...")
    ds0 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    docs.extend(pack_texts_into_docs((r["text"] for r in ds0), "prose_wiki", "Salesforce/wikitext-103-raw-v1", 4, 30000))

    # Domain 1: Source Code (real Python/C++ source code)
    log("Loading Domain 1 (source_code)...")
    code_loaded = False
    try:
        ds1 = load_dataset("bigcode/the-stack-smol", data_dir="data/python", split="train", streaming=True)
        docs.extend(pack_texts_into_docs((r["content"] for r in ds1), "source_code", "bigcode/the-stack-smol/python", 4, 15000))
        code_loaded = True
    except Exception as e:
        log(f"  the-stack-smol fallback ({e}); loading real torch/transformers source files...")
    if not code_loaded:
        import transformers, torch as _t
        roots = [Path(transformers.__file__).parent / "models", Path(_t.__file__).parent / "nn"]
        py_files = sorted([p for root in roots for p in root.rglob("*.py") if p.stat().st_size > 4000])
        def local_code_iter():
            for p in py_files:
                try:
                    yield f"\n# FILE: {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
        docs.extend(pack_texts_into_docs(local_code_iter(), "source_code", "local_transformers_torch_py", 4, 8000))

    # Domain 2: Technical / Scientific / Math (HuggingFaceFW/fineweb-edu sample-10BT)
    log("Loading Domain 2 (tech_science): HuggingFaceFW/fineweb-edu...")
    tech_loaded = False
    try:
        ds2 = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        def tech_iter():
            for r in ds2:
                txt = r.get("text", "")
                if len(txt) > 3000:
                    yield txt
        docs.extend(pack_texts_into_docs(tech_iter(), "tech_science", "HuggingFaceFW/fineweb-edu/sample-10BT", 4, 20000))
        tech_loaded = True
    except Exception as e:
        log(f"  fineweb-edu fallback ({e}); loading ccdv/arxiv-summarization...")
    if not tech_loaded:
        ds2 = load_dataset("ccdv/arxiv-summarization", split="train", streaming=True)
        docs.extend(pack_texts_into_docs((r["article"] for r in ds2), "tech_science", "ccdv/arxiv-summarization", 4, 10000))

    # Domain 3: Multi-hop QA / Reasoning (hotpotqa/hotpot_qa distractor)
    log("Loading Domain 3 (multihop_qa): hotpotqa/hotpot_qa...")
    qa_loaded = False
    try:
        ds3 = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
        def qa_iter():
            for r in ds3:
                ctx_parts = []
                for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
                    ctx_parts.append(f"Title: {title}\n" + " ".join(sents))
                yield "\n\n".join(ctx_parts) + f"\nQuestion: {r['question']}\nAnswer: {r['answer']}\n---\n"
        docs.extend(pack_texts_into_docs(qa_iter(), "multihop_qa", "hotpotqa/hotpot_qa/distractor", 4, 15000))
        qa_loaded = True
    except Exception as e:
        log(f"  hotpotqa fallback ({e}); loading rajpurkar/squad_v2...")
    if not qa_loaded:
        ds3 = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
        def sq_iter():
            for r in ds3:
                ans = r["answers"]["text"][0] if r["answers"]["text"] else "Unanswerable"
                yield f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer: {ans}\n---\n"
        docs.extend(pack_texts_into_docs(sq_iter(), "multihop_qa", "rajpurkar/squad_v2", 4, 15000))

    # Deterministic stratified train/heldout split via PCG64(20261206)
    rng = np.random.Generator(np.random.PCG64(SEED))
    train_docs, heldout_docs = [], []
    for d_idx in range(4):
        group = docs[d_idx * 4 : (d_idx + 1) * 4]
        perm = rng.permutation(4)
        for i in perm[:2]:
            group[i]["split"] = "train"
            train_docs.append(group[i])
        for i in perm[2:]:
            group[i]["split"] = "heldout"
            heldout_docs.append(group[i])

    for i, d in enumerate(train_docs):
        d["doc_id"] = f"train_{i:02d}_{d['domain']}"
    for i, d in enumerate(heldout_docs):
        d["doc_id"] = f"heldout_{i:02d}_{d['domain']}"

    log(f"Prepared {len(train_docs)} train docs + {len(heldout_docs)} held-out docs ({needed_tokens} tokens each).")
    return train_docs, heldout_docs


# ---------------------------------------------------------------------------
# 3. Exact Qwen2.5 RoPE + Quest Bounding Box + Custom Decode Step
# ---------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_single(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # q: [B, H, 1, D], cos/sin: [1, 1, D] -> unsqueeze(1) -> [1, 1, 1, D]
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (rotate_half(q) * s)


def compute_quest_boxes(k_cache_list, num_pages: int, page_size: int):
    """
    k_cache_list: list of 28 tensors [1, 4, CTX_LEN, 128] bf16
    Returns k_min, k_max: list of 28 tensors [4, num_pages, 128] bf16
    """
    k_min_list, k_max_list = [], []
    for k in k_cache_list:
        # k: [1, 4, CTX_LEN, 128] -> [4, num_pages, page_size, 128]
        kp = k[0, :, : num_pages * page_size, :].view(4, num_pages, page_size, -1)
        k_min_list.append(kp.amin(dim=2).contiguous())
        k_max_list.append(kp.amax(dim=2).contiguous())
    return k_min_list, k_max_list


def quest_page_scores_gqa(q_post_rope: torch.Tensor, k_min: torch.Tensor, k_max: torch.Tensor, head_dim: int = 128):
    """
    Exact Quest upper bound aggregated fairly over GQA groups:
    q_post_rope: [28, 128] float32/bf16
    k_min, k_max: [4, P, 128]
    Returns page scores [4, P] float32 = sum_{h in group} softmax_p(u(q_h, p) / sqrt(d))
    """
    # q -> [4, 7, 1, 128]
    q = q_post_rope.float().view(4, 7, 1, head_dim)
    km = k_min.float().unsqueeze(1)  # [4, 1, P, 128]
    kx = k_max.float().unsqueeze(1)  # [4, 1, P, 128]
    u = torch.maximum(q * km, q * kx).sum(dim=-1) / math.sqrt(head_dim)  # [4, 7, P]
    probs = F.softmax(u, dim=-1)  # [4, 7, P]
    return probs.mean(dim=1)  # [4, P], sums to 1.0 per kv_head


def select_pages_from_scores(scores: torch.Tensor, budget_pages: int, num_pages: int, sink_pages: int = SINK_PAGES, recent_pages: int = RECENT_PAGES):
    """
    scores: [4, num_pages]
    Always selects sink [0..sink_pages-1] and recent [num_pages-recent_pages..num_pages-1],
    plus top-(budget_pages - sink - recent) from the middle.
    Returns bool mask [4, num_pages] and list of 4 lists of dynamic page indices.
    """
    dyn_k = max(1, budget_pages - sink_pages - recent_pages)
    mid_scores = scores.clone()
    mid_scores[:, :sink_pages] = -1e9
    mid_scores[:, num_pages - recent_pages :] = -1e9
    topk_idx = torch.topk(mid_scores, k=dyn_k, dim=-1).indices  # [4, dyn_k]
    mask = torch.zeros((4, num_pages), dtype=torch.bool, device=scores.device)
    mask[:, :sink_pages] = True
    mask[:, num_pages - recent_pages :] = True
    mask.scatter_(1, topk_idx, True)
    return mask, topk_idx


@torch.no_grad()
def chunked_prefill_with_capture(model, token_ids, capture_positions=None, chunk_size=2048):
    """
    Runs chunked prefill with SDPA for minimal VRAM (~16.5 GB on L4),
    returning exact prefix KV cache (28 layers x [1, 4, CTX_LEN, 128] bf16)
    and optionally captured hidden states h_L at capture_positions for training MicroModel.
    """
    device = model.device
    num_layers = len(model.model.layers)
    n_kv = model.config.num_key_value_heads
    n_q = model.config.num_attention_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv

    seq_len = len(token_ids)
    k_caches = [torch.empty((1, n_kv, seq_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    v_caches = [torch.empty((1, n_kv, seq_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

    cap_set = None
    captured_h = None
    if capture_positions is not None:
        cap_pos = np.array(sorted(capture_positions), dtype=np.int64)
        captured_h = [torch.empty((len(cap_pos), model.config.hidden_size), dtype=torch.float16, device="cpu") for _ in range(num_layers)]
        cap_map = {int(p): idx for idx, p in enumerate(cap_pos)}
        cap_set = cap_map

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        chunk_ids = torch.tensor(token_ids[start:end], dtype=torch.long, device=device).unsqueeze(0)
        pos_ids = torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0)
        h = model.model.embed_tokens(chunk_ids)  # [1, C, D]
        cos, sin = model.model.rotary_emb(h, pos_ids)  # [1, C, d_head]

        # Build chunk causal mask if start > 0
        c_len = end - start
        if start == 0:
            attn_mask = None
            is_causal = True
        else:
            # Query positions [start..end-1] attend to keys [0..end-1] where key <= query
            q_idx = torch.arange(start, end, device=device).unsqueeze(1)
            k_idx = torch.arange(0, end, device=device).unsqueeze(0)
            attn_mask = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)  # [1, 1, C, end] bool
            is_causal = False

        # Find capture indices in this chunk
        local_pos, dst_idx = [], []
        if cap_set is not None:
            for p in range(start, end):
                if p in cap_set:
                    local_pos.append(p - start)
                    dst_idx.append(cap_set[p])
            if local_pos:
                lp_t = torch.tensor(local_pos, dtype=torch.long, device=device)

        for L, layer in enumerate(model.model.layers):
            if cap_set is not None and local_pos:
                captured_h[L][dst_idx] = h[0, lp_t].to(torch.float16).cpu()

            residual = h
            x = layer.input_layernorm(h)
            q = layer.self_attn.q_proj(x).view(1, c_len, n_q, d_head).transpose(1, 2)
            k = layer.self_attn.k_proj(x).view(1, c_len, n_kv, d_head).transpose(1, 2)
            v = layer.self_attn.v_proj(x).view(1, c_len, n_kv, d_head).transpose(1, 2)

            c_u = cos.unsqueeze(1)
            s_u = sin.unsqueeze(1)
            q = (q * c_u) + (rotate_half(q) * s_u)
            k = (k * c_u) + (rotate_half(k) * s_u)

            k_caches[L][:, :, start:end, :] = k
            v_caches[L][:, :, start:end, :] = v

            k_full = k_caches[L][:, :, :end, :].repeat_interleave(g_rep, dim=1)
            v_full = v_caches[L][:, :, :end, :].repeat_interleave(g_rep, dim=1)

            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask, is_causal=is_causal)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, c_len, -1)
            h = residual + layer.self_attn.o_proj(attn_out)

            residual = h
            h = residual + layer.mlp(layer.post_attention_layernorm(h))

    return k_caches, v_caches, captured_h


@torch.no_grad()
def verify_exact_parity(model):
    """Sanity-check our manual Qwen2.5 forward matches HF model.forward to bf16 precision."""
    test_ids = [151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198]
    inp = torch.tensor([test_ids], dtype=torch.long, device=model.device)
    hf_out = model(inp, use_cache=True)
    hf_logits = hf_out.logits[0, -1].float()

    k_c, v_c, _ = chunked_prefill_with_capture(model, test_ids[:-1], chunk_size=4)
    # Run manual single-token step for test_ids[-1]
    pos = len(test_ids) - 1
    tok = torch.tensor([[test_ids[-1]]], dtype=torch.long, device=model.device)
    pos_ids = torch.tensor([[pos]], dtype=torch.long, device=model.device)
    h = model.model.embed_tokens(tok)
    cos, sin = model.model.rotary_emb(h, pos_ids)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv

    for L, layer in enumerate(model.model.layers):
        res = h
        x = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(x).view(1, 1, n_q, d_head).transpose(1, 2)
        k = layer.self_attn.k_proj(x).view(1, 1, n_kv, d_head).transpose(1, 2)
        v = layer.self_attn.v_proj(x).view(1, 1, n_kv, d_head).transpose(1, 2)
        q = apply_rope_single(q, cos, sin)
        k = apply_rope_single(k, cos, sin)
        k_all = torch.cat([k_c[L], k], dim=2).repeat_interleave(g_rep, dim=1)
        v_all = torch.cat([v_c[L], v], dim=2).repeat_interleave(g_rep, dim=1)
        scores = torch.matmul(q.float(), k_all.float().transpose(-2, -1)) / math.sqrt(d_head)
        probs = F.softmax(scores, dim=-1).to(v_all.dtype)
        out = torch.matmul(probs, v_all).transpose(1, 2).contiguous().view(1, 1, -1)
        h = res + layer.self_attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    h = model.model.norm(h)
    our_logits = model.lm_head(h)[0, 0].float()
    max_diff = (our_logits - hf_logits).abs().max().item()
    mean_diff = (our_logits - hf_logits).abs().mean().item()
    cos_sim = F.cosine_similarity(our_logits.unsqueeze(0), hf_logits.unsqueeze(0)).item()
    top1_hf = int(hf_logits.argmax().item())
    top1_our = int(our_logits.argmax().item())
    top5_hf = set(hf_logits.topk(5).indices.tolist())
    top5_our = set(our_logits.topk(5).indices.tolist())
    log(
        f"PARITY CHECK vs HF Qwen2.5-7B-Instruct (bf16): max_diff={max_diff:.5f}, mean_diff={mean_diff:.5f}, "
        f"cos_sim={cos_sim:.7f}, top1_match={top1_hf==top1_our} ({top1_hf} vs {top1_our}), top5_overlap={len(top5_hf & top5_our)}/5"
    )
    assert cos_sim > 0.999 and top1_hf == top1_our and max_diff < 1.0, f"Parity check failed: {max_diff}, {cos_sim}, {top1_hf} vs {top1_our}"
    return {"max_abs_diff": max_diff, "mean_abs_diff": mean_diff, "cos_sim": cos_sim, "top1_match": top1_hf == top1_our}


# ---------------------------------------------------------------------------
# 4. MicroModel_ResidualQ_Async (exact architecture from GATE-MINUS-1-KV.md)
# ---------------------------------------------------------------------------
class ResidualQAdapter(nn.Module):
    """
    Δh_L = W_2 * GELU(W_1 * RMSNorm(h_L) + b_1) + b_2  (rank r=64)
    Zero-initialized output projection -> starts identical to Speculative_Q_0NN!
    """
    def __init__(self, hidden_size: int = 3584, rank: int = ADAPTER_RANK):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, rank, bias=True)
        self.w2 = nn.Linear(rank, hidden_size, bias=True)
        nn.init.normal_(self.w1.weight, std=0.02)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x_norm)))


def train_micro_adapters(model, train_docs):
    """
    Collects exact (h_L, h_{L+1}) pairs strictly from the 8 train docs,
    uses 6 train docs + 2 internal validation docs (100% inside train_docs!)
    to select best checkpoint per layer, NEVER touching heldout_docs!
    """
    device = model.device
    num_layers = len(model.model.layers)
    hidden_size = model.config.hidden_size
    n_q = model.config.num_attention_heads
    d_head = hidden_size // n_q

    # Sample 1024 evenly spaced positions from [256, CTX_LEN) per train doc
    sample_positions = np.linspace(256, CTX_LEN - 1, TRAIN_POS_PER_DOC, dtype=np.int64).tolist()
    n_train_docs = len(train_docs)
    n_per_doc = len(sample_positions)
    total_n = n_train_docs * n_per_doc

    log(f"Collecting training states from {n_train_docs} train docs ({total_n} states/layer)...")
    all_h = [torch.empty((total_n, hidden_size), dtype=torch.float16, device="cpu") for _ in range(num_layers)]
    doc_ids_arr = np.empty(total_n, dtype=np.int64)

    t0 = time.time()
    for d_i, doc in enumerate(train_docs):
        k_c, v_c, cap_h = chunked_prefill_with_capture(model, doc["tokens"][:CTX_LEN], capture_positions=sample_positions, chunk_size=2048)
        s = d_i * n_per_doc
        e = s + n_per_doc
        doc_ids_arr[s:e] = d_i
        for L in range(num_layers):
            all_h[L][s:e] = cap_h[L]
        del k_c, v_c, cap_h
        torch.cuda.empty_cache()
    log(f"Collected all train states in {time.time() - t0:.1f}s.")

    # Internal split: docs [0, 2, 4, 6] + [1, 3] = 6 fit, docs [5, 7] = 2 internal val (zero heldout touch!)
    val_mask = (doc_ids_arr == 5) | (doc_ids_arr == 7)
    tr_idx = np.where(~val_mask)[0]
    va_idx = np.where(val_mask)[0]

    adapters = []
    layer_train_stats = []
    t_tr = time.time()

    for L in range(num_layers - 1):
        next_layer = model.model.layers[L + 1]
        norm_w = next_layer.input_layernorm.weight.detach().float()
        norm_eps = getattr(next_layer.input_layernorm, "variance_epsilon", getattr(next_layer.input_layernorm, "eps", 1e-6))
        wq_w = next_layer.self_attn.q_proj.weight.detach().float()
        wq_b = next_layer.self_attn.q_proj.bias.detach().float() if next_layer.self_attn.q_proj.bias is not None else None

        def rms_norm_fp32(z):
            var = z.pow(2).mean(dim=-1, keepdim=True)
            return z * torch.rsqrt(var + norm_eps) * norm_w

        def proj_q(z):
            q = F.linear(rms_norm_fp32(z), wq_w, wq_b)
            return q.view(-1, n_q, d_head)

        h_in = all_h[L].to(device=device, dtype=torch.float32)
        h_out = all_h[L + 1].to(device=device, dtype=torch.float32)

        with torch.no_grad():
            x_in_norm = rms_norm_fp32(h_in)
            q_true = proj_q(h_out)
            q_0nn = proj_q(h_in)
            q_true_norm2 = q_true.pow(2).sum(dim=-1) + 1e-6

            cos_0nn_val = F.cosine_similarity(q_0nn[va_idx], q_true[va_idx], dim=-1).mean().item()

        adapter = ResidualQAdapter(hidden_size, ADAPTER_RANK).to(device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=1e-2)
        epochs = 35
        batch_size = 256
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val_loss = float("inf")
        best_val_cos = cos_0nn_val
        best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
        va_t = torch.tensor(va_idx, dtype=torch.long, device=device)

        for ep in range(epochs):
            adapter.train()
            perm = tr_t[torch.randperm(len(tr_t), device=device)]
            for b0 in range(0, len(perm), batch_size):
                bi = perm[b0 : b0 + batch_size]
                dh = adapter(x_in_norm[bi])
                q_hat = proj_q(h_in[bi] + dh)
                qt = q_true[bi]
                cos_l = (1.0 - F.cosine_similarity(q_hat, qt, dim=-1)).mean()
                rel_mse = ((q_hat - qt).pow(2).sum(dim=-1) / q_true_norm2[bi]).mean()
                loss = cos_l + 0.5 * rel_mse
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
            sched.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                adapter.eval()
                with torch.no_grad():
                    dh_v = adapter(x_in_norm[va_t])
                    q_hv = proj_q(h_in[va_t] + dh_v)
                    qt_v = q_true[va_t]
                    v_cos = F.cosine_similarity(q_hv, qt_v, dim=-1).mean().item()
                    v_loss = (1.0 - v_cos) + 0.5 * ((q_hv - qt_v).pow(2).sum(dim=-1) / q_true_norm2[va_t]).mean().item()
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_val_cos = v_cos
                        best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        adapter.eval()
        adapters.append(adapter.to(torch.bfloat16))
        layer_train_stats.append({
            "layer_from": L,
            "layer_to": L + 1,
            "val_cos_0nn": round(cos_0nn_val, 5),
            "val_cos_micro": round(best_val_cos, 5),
            "delta_cos": round(best_val_cos - cos_0nn_val, 5),
        })
        del h_in, h_out, x_in_norm, q_true, q_0nn
        torch.cuda.empty_cache()

    del all_h
    gc.collect()
    mean_0nn = float(np.mean([s["val_cos_0nn"] for s in layer_train_stats]))
    mean_mic = float(np.mean([s["val_cos_micro"] for s in layer_train_stats]))
    log(f"Trained 27 rank-{ADAPTER_RANK} adapters in {time.time() - t_tr:.1f}s | internal val cos: 0NN={mean_0nn:.4f} -> Micro={mean_mic:.4f} (+{mean_mic - mean_0nn:.4f})")
    return adapters, layer_train_stats


# ---------------------------------------------------------------------------
# 5. Held-Out Evaluation: Attention Mass, Top-B Recall, End-to-End PPL, S3-FIFO SSD Trace
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_heldout_doc_full(model, adapters, doc):
    """
    Runs 1 unseen held-out doc:
      1) Exact prefix prefill (8192 tokens = 256 pages) + Quest K_min/K_max boxes
      2) Reference dense trace over 64 decode tokens capturing:
         - Exact attention mass captured & Top-B recall for ALL systems at B=12.5% and B=25%
         - Pre-RoPE cosine similarity of SpecQ_0NN, SpecQ_Mid_0NN, MicroModel_ResidualQ
         - Exact 30% RAM (S3-FIFO) + 70% NVMe SSD hit/miss stats + Mode A & Mode B SSD page counts!
      3) Batched End-to-End Sparse Forward (batch=9: Dense + 4 systems x 2 budgets)
         measuring REAL end-to-end held-out NLL / PPL over the 64 continuation tokens!
    """
    device = model.device
    num_layers = len(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv

    prefix_ids = doc["tokens"][:CTX_LEN]
    cont_ids = doc["tokens"][CTX_LEN : CTX_LEN + DECODE_STEPS + 1]

    k_pref, v_pref, _ = chunked_prefill_with_capture(model, prefix_ids, chunk_size=2048)
    k_min_list, k_max_list = compute_quest_boxes(k_pref, NUM_PAGES, PAGE_SIZE)

    # Pre-cache next-layer Q projection params for fast speculative Q computation
    # Methods for batched end-to-end forward:
    # 0: Dense_Exact
    # 1: Quest_0NN_Sync @12.5%
    # 2: CrossLayer_Copy_0NN @12.5%
    # 3: Speculative_Q_0NN_Async @12.5%
    # 4: MicroModel_ResidualQ_Async @12.5%
    # 5: Quest_0NN_Sync @25%
    # 6: CrossLayer_Copy_0NN @25%
    # 7: Speculative_Q_0NN_Async @25%
    # 8: MicroModel_ResidualQ_Async @25%
    branch_names = [
        "Dense_Exact",
        "Quest_0NN_Sync@12.5",
        "CrossLayer_Copy_0NN@12.5",
        "Speculative_Q_0NN_Async@12.5",
        "MicroModel_ResidualQ_Async@12.5",
        "Quest_0NN_Sync@25.0",
        "CrossLayer_Copy_0NN@25.0",
        "Speculative_Q_0NN_Async@25.0",
        "MicroModel_ResidualQ_Async@25.0",
    ]
    n_branches = len(branch_names)
    budget_pages_map = {0.125: int(round(NUM_PAGES * 0.125)), 0.25: int(round(NUM_PAGES * 0.25))}
    branch_budget = [None, 32, 32, 32, 32, 64, 64, 64, 64]

    # Decode KV caches for the 64 new tokens across the 9 branches (tiny: ~33 MB total)
    k_dec = [torch.empty((n_branches, n_kv, DECODE_STEPS, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    v_dec = [torch.empty((n_branches, n_kv, DECODE_STEPS, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

    nll_sums = np.zeros(n_branches, dtype=np.float64)

    # Accumulators on Dense_Exact trajectory (layer transitions L=0..26 -> L+1=1..27)
    methods_eval = ["Quest_0NN_Sync", "CrossLayer_Copy_0NN", "Speculative_Q_0NN_Async", "Speculative_Q_Mid_0NN_Async", "MicroModel_ResidualQ_Async"]
    attn_mass = {b: {m: [] for m in methods_eval} for b in BUDGETS}
    oracle_recall = {b: {m: [] for m in methods_eval} for b in BUDGETS}
    quest_recall = {b: {m: [] for m in methods_eval} for b in BUDGETS}
    cos_scores = {"Speculative_Q_0NN_Async": [], "Speculative_Q_Mid_0NN_Async": [], "MicroModel_ResidualQ_Async": []}
    cos_by_layer = {m: [[] for _ in range(num_layers - 1)] for m in cos_scores}

    # 30% RAM (S3-FIFO) + 70% NVMe SSD simulation per (budget, method, layer 1..27, kv_head 0..3)
    ram_cap_pages = int(round(NUM_PAGES * RAM_FRAC))  # 77 pages
    pinned_pages = set(range(SINK_PAGES)) | set(range(NUM_PAGES - RECENT_PAGES, NUM_PAGES))
    ssd_methods = ["Quest_0NN_Sync", "CrossLayer_Copy_0NN", "Speculative_Q_0NN_Async", "MicroModel_ResidualQ_Async"]
    caches = {
        b: {
            m: [[S3FIFOPageCache(ram_cap_pages, pinned_pages) for _ in range(n_kv)] for _ in range(num_layers)]
            for m in ssd_methods
        }
        for b in BUDGETS
    }
    # Separate caches for Mode B (Verify-and-Fix) so Mode A and Mode B never cross-contaminate!
    caches_mode_b = {
        b: {
            m: [[S3FIFOPageCache(ram_cap_pages, pinned_pages) for _ in range(n_kv)] for _ in range(num_layers)]
            for m in ssd_methods
        }
        for b in BUDGETS
    }

    # Pre-warm RAM caches with the last prefill token's Quest top pages? No: cold/natural warm over decode steps
    # Actually at step 0, RAM holds 30% most-recently-active or sequentially warmed pages? Let's pre-warm
    # identically for ALL methods with pages [0..ram_cap_pages-1] (or pinned + recent 71 pages) so starting RAM state is 100% identical!
    init_warm = list(range(NUM_PAGES - RECENT_PAGES - (ram_cap_pages - len(pinned_pages)), NUM_PAGES - RECENT_PAGES))
    for b in BUDGETS:
        for m in ssd_methods:
            for L in range(num_layers):
                for kh in range(n_kv):
                    for p in init_warm:
                        caches[b][m][L][kh].access(p)
                        caches_mode_b[b][m][L][kh].access(p)

    ssd_stats = {
        b: {
            m: {
                "total_selected": 0,
                "modeA_ram_hits": 0,
                "modeA_ssd_reads": 0,
                "modeB_ram_hits": 0,
                "modeB_async_prefetched": 0,
                "modeB_sync_stalls": 0,
                "modeB_wasted_prefetches": 0,
            }
            for m in ssd_methods
        }
        for b in BUDGETS
    }
    # Compact trace for Windows NVMe replay (save per-step, per-layer SSD read counts at B=12.5% and B=25%)
    step_layer_trace = {b: {m: [] for m in ssd_methods} for b in BUDGETS}

    for step in range(DECODE_STEPS):
        cur_tok = cont_ids[step]
        target_tok = cont_ids[step + 1]
        pos = CTX_LEN + step

        tok_t = torch.full((n_branches, 1), cur_tok, dtype=torch.long, device=device)
        pos_ids = torch.tensor([[pos]], dtype=torch.long, device=device)
        h = model.model.embed_tokens(tok_t)  # [9, 1, D]
        cos, sin = model.model.rotary_emb(h[:1], pos_ids)  # [1, 1, d_head]

        # Prefetch plans computed at layer L for layer L+1
        # Store per-branch page masks [4, NUM_PAGES] for next layer
        next_branch_masks = [None] * n_branches
        # Dense trajectory prefetch predictions for layer L+1 (to evaluate against exact L+1!)
        dense_pred_scores = None  # dict method -> [4, NUM_PAGES]
        dense_pred_q_pre = None   # dict method -> [28, 128]

        for L, layer in enumerate(model.model.layers):
            h_in_all = h  # [9, 1, D]
            res = h
            x = layer.input_layernorm(h)
            q_pre = layer.self_attn.q_proj(x).view(n_branches, 1, n_q, d_head).transpose(1, 2)  # [9, 28, 1, 128]
            k_pre = layer.self_attn.k_proj(x).view(n_branches, 1, n_kv, d_head).transpose(1, 2)
            v_cur = layer.self_attn.v_proj(x).view(n_branches, 1, n_kv, d_head).transpose(1, 2)

            q_rot = apply_rope_single(q_pre, cos, sin)  # [9, 28, 1, 128]
            k_rot = apply_rope_single(k_pre, cos, sin)  # [9, 4, 1, 128]

            k_dec[L][:, :, step : step + 1, :] = k_rot
            v_dec[L][:, :, step : step + 1, :] = v_cur

            # Compute exact dense attention for branch 0 (against prefix [0..CTX_LEN-1] + new [0..step])
            k_p = k_pref[L]  # [1, 4, CTX_LEN, 128]
            v_p = v_pref[L]

            # Prefix logits for ALL 9 branches simultaneously:
            # q_rot: [9, 4, 7, 128], k_p: [1, 4, CTX_LEN, 128]
            q_g = q_rot.squeeze(2).view(n_branches, n_kv, g_rep, d_head).float()
            kp_f = k_p[0].float()  # [4, CTX_LEN, 128]
            # einsum: b k g d, k t d -> b k g t
            logits_pref = torch.einsum("bkgd,ktd->bkgt", q_g, kp_f) / math.sqrt(d_head)  # [9, 4, 7, CTX_LEN]

            # New decode tokens logits [9, 4, 7, step+1]
            kd_f = k_dec[L][:, :, : step + 1, :].float()  # [9, 4, step+1, 128]
            logits_dec = torch.einsum("bkgd,bktd->bkgt", q_g, kd_f) / math.sqrt(d_head)

            # Evaluate Dense branch (branch 0) exact page attention mass BEFORE masking
            full_logits_0 = torch.cat([logits_pref[0], logits_dec[0]], dim=-1)  # [4, 7, CTX_LEN+step+1]
            full_probs_0 = F.softmax(full_logits_0, dim=-1)
            pref_probs_0 = full_probs_0[:, :, :CTX_LEN]  # [4, 7, CTX_LEN]
            # Exact mass per page: [4, NUM_PAGES] (averaged over 7 Q-heads in group)
            exact_page_mass_0 = pref_probs_0.view(n_kv, g_rep, NUM_PAGES, PAGE_SIZE).sum(dim=-1).mean(dim=1)  # [4, NUM_PAGES]
            total_pref_mass_0 = exact_page_mass_0.sum(dim=-1).clamp_min(1e-8)  # [4]

            # Exact Quest scores on Dense branch 0
            quest_scores_0 = quest_page_scores_gqa(q_rot[0, :, 0, :], k_min_list[L], k_max_list[L], d_head)

            # Evaluate layer L predictions that were made at layer L-1!
            if L > 0 and dense_pred_scores is not None:
                q_true_pre_0 = q_pre[0, :, 0, :].float()  # [28, 128]
                for cm in cos_scores:
                    c_val = F.cosine_similarity(dense_pred_q_pre[cm].float(), q_true_pre_0, dim=-1).mean().item()
                    cos_scores[cm].append(c_val)
                    cos_by_layer[cm][L - 1].append(c_val)

                all_scores_L = {"Quest_0NN_Sync": quest_scores_0}
                all_scores_L.update(dense_pred_scores)

                for b in BUDGETS:
                    bp = budget_pages_map[b]
                    oracle_mask, oracle_dyn = select_pages_from_scores(exact_page_mass_0, bp, NUM_PAGES)
                    quest_mask, quest_dyn = select_pages_from_scores(quest_scores_0, bp, NUM_PAGES)
                    dyn_k = oracle_dyn.shape[1]

                    # Build sets for recall & SSD simulation
                    oracle_sets = [set(oracle_dyn[kh].tolist()) for kh in range(n_kv)]
                    quest_sets = [set(quest_dyn[kh].tolist()) for kh in range(n_kv)]

                    for m in methods_eval:
                        m_mask, m_dyn = select_pages_from_scores(all_scores_L[m], bp, NUM_PAGES)
                        # Captured fraction of exact prefix attention mass
                        cap_mass = ((exact_page_mass_0 * m_mask.float()).sum(dim=-1) / total_pref_mass_0).mean().item()
                        attn_mass[b][m].append(cap_mass)
                        # Dynamic page recall vs Oracle & vs Quest
                        o_rec = np.mean([len(set(m_dyn[kh].tolist()) & oracle_sets[kh]) / dyn_k for kh in range(n_kv)])
                        q_rec = np.mean([len(set(m_dyn[kh].tolist()) & quest_sets[kh]) / dyn_k for kh in range(n_kv)])
                        oracle_recall[b][m].append(float(o_rec))
                        quest_recall[b][m].append(float(q_rec))

                        if m in ssd_methods:
                            st = ssd_stats[b][m]
                            layer_modeA_reads = 0
                            layer_modeB_async = 0
                            layer_modeB_sync = 0
                            for kh in range(n_kv):
                                pred_list = m_dyn[kh].tolist()
                                req_list = quest_dyn[kh].tolist()
                                st["total_selected"] += len(pred_list)

                                # Mode A: direct speculative execution (only selected pred_list)
                                cA = caches[b][m][L][kh]
                                for p in pred_list:
                                    if cA.access(p):
                                        st["modeA_ram_hits"] += 1
                                    else:
                                        st["modeA_ssd_reads"] += 1
                                        layer_modeA_reads += 1

                                # Mode B: Verify-and-Fix (prefetch pred_list async during L-1;
                                # then at L demand req_list = exact Quest!)
                                cB = caches_mode_b[b][m][L][kh]
                                if m == "Quest_0NN_Sync":
                                    for p in req_list:
                                        if cB.access(p):
                                            st["modeB_ram_hits"] += 1
                                        else:
                                            st["modeB_sync_stalls"] += 1
                                            layer_modeB_sync += 1
                                else:
                                    prefetched_now = set()
                                    req_set = set(req_list)
                                    # Async prefetch misses from pred_list
                                    for p in pred_list:
                                        if not cB.contains(p):
                                            prefetched_now.add(p)
                                            layer_modeB_async += 1
                                            if p not in req_set:
                                                st["modeB_wasted_prefetches"] += 1
                                    # Insert prefetched pages into RAM before demand check
                                    for p in prefetched_now:
                                        cB.access(p)
                                    # Now demand exact req_list
                                    for p in req_list:
                                        if p in prefetched_now:
                                            st["modeB_async_prefetched"] += 1
                                        elif cB.access(p):
                                            st["modeB_ram_hits"] += 1
                                        else:
                                            st["modeB_sync_stalls"] += 1
                                            layer_modeB_sync += 1

                            step_layer_trace[b][m].append((layer_modeA_reads, layer_modeB_async, layer_modeB_sync))

            # Apply per-branch sparse page masks to logits_pref[1..8]
            # Branch 1 & 5 (Quest_0NN_Sync) ALWAYS use exact current-layer Quest scores!
            # Layer 0 has no predecessor -> all sparse branches use exact Quest at Layer 0 (fair!)
            for bi in range(1, n_branches):
                bp = branch_budget[bi]
                if L == 0 or bi in (1, 5):
                    qs_b = quest_page_scores_gqa(q_rot[bi, :, 0, :], k_min_list[L], k_max_list[L], d_head)
                    b_mask, _ = select_pages_from_scores(qs_b, bp, NUM_PAGES)
                else:
                    b_mask = next_branch_masks[bi]
                # Expand [4, NUM_PAGES] -> [4, 1, CTX_LEN]
                tok_mask = b_mask.unsqueeze(-1).expand(n_kv, NUM_PAGES, PAGE_SIZE).reshape(n_kv, 1, CTX_LEN)
                logits_pref[bi].masked_fill_(~tok_mask, -1e9)

            # Softmax & weighted sum over prefix + decode tokens for ALL 9 branches
            full_logits = torch.cat([logits_pref, logits_dec], dim=-1)  # [9, 4, 7, CTX_LEN+step+1]
            full_probs = F.softmax(full_logits, dim=-1).to(torch.bfloat16)
            p_pref = full_probs[:, :, :, :CTX_LEN]
            p_dec = full_probs[:, :, :, CTX_LEN:]

            out_pref = torch.einsum("bkgt,ktd->bkgd", p_pref, v_p[0])
            out_dec = torch.einsum("bkgt,bktd->bkgd", p_dec, v_dec[L][:, :, : step + 1, :])
            attn_out = (out_pref + out_dec).reshape(n_branches, 1, n_q * d_head)
            h_mid = res + layer.self_attn.o_proj(attn_out)

            # Prepare predictions for layer L+1 BEFORE MLP finishes (and also Mid diagnostic!)
            if L < num_layers - 1:
                nxt = model.model.layers[L + 1]
                # 1) Dense branch diagnostics: SpecQ_0NN (from h_in), SpecQ_Mid_0NN (from h_mid), Micro (from h_in), CrossLayer (from exact_page_mass_0)
                x0_nxt = nxt.input_layernorm(h_in_all[0:1])
                q_0nn_pre_0 = nxt.self_attn.q_proj(x0_nxt).view(1, 1, n_q, d_head).transpose(1, 2)
                q_0nn_rot_0 = apply_rope_single(q_0nn_pre_0, cos, sin)[0, :, 0, :]

                xmid_nxt = nxt.input_layernorm(h_mid[0:1])
                q_mid_pre_0 = nxt.self_attn.q_proj(xmid_nxt).view(1, 1, n_q, d_head).transpose(1, 2)
                q_mid_rot_0 = apply_rope_single(q_mid_pre_0, cos, sin)[0, :, 0, :]

                dh_0 = adapters[L](x0_nxt)
                xmic_nxt = nxt.input_layernorm(h_in_all[0:1] + dh_0)
                q_mic_pre_0 = nxt.self_attn.q_proj(xmic_nxt).view(1, 1, n_q, d_head).transpose(1, 2)
                q_mic_rot_0 = apply_rope_single(q_mic_pre_0, cos, sin)[0, :, 0, :]

                dense_pred_q_pre = {
                    "Speculative_Q_0NN_Async": q_0nn_pre_0[0, :, 0, :],
                    "Speculative_Q_Mid_0NN_Async": q_mid_pre_0[0, :, 0, :],
                    "MicroModel_ResidualQ_Async": q_mic_pre_0[0, :, 0, :],
                }
                dense_pred_scores = {
                    "CrossLayer_Copy_0NN": exact_page_mass_0.detach(),
                    "Speculative_Q_0NN_Async": quest_page_scores_gqa(q_0nn_rot_0, k_min_list[L + 1], k_max_list[L + 1], d_head),
                    "Speculative_Q_Mid_0NN_Async": quest_page_scores_gqa(q_mid_rot_0, k_min_list[L + 1], k_max_list[L + 1], d_head),
                    "MicroModel_ResidualQ_Async": quest_page_scores_gqa(q_mic_rot_0, k_min_list[L + 1], k_max_list[L + 1], d_head),
                }

                # 2) Per-branch next-layer masks for true end-to-end sparse PPL propagation!
                next_branch_masks = [None] * n_branches
                for bi in [2, 6]:  # CrossLayer_Copy_0NN (uses THIS branch's layer-L attention mass!)
                    pm_b = p_pref[bi].float().view(n_kv, g_rep, NUM_PAGES, PAGE_SIZE).sum(dim=-1).mean(dim=1)
                    next_branch_masks[bi], _ = select_pages_from_scores(pm_b, branch_budget[bi], NUM_PAGES)
                for bi in [3, 7]:  # Speculative_Q_0NN_Async (from THIS branch's h_in_all[bi])
                    xb = nxt.input_layernorm(h_in_all[bi : bi + 1])
                    qb = apply_rope_single(nxt.self_attn.q_proj(xb).view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)[0, :, 0, :]
                    sb = quest_page_scores_gqa(qb, k_min_list[L + 1], k_max_list[L + 1], d_head)
                    next_branch_masks[bi], _ = select_pages_from_scores(sb, branch_budget[bi], NUM_PAGES)
                for bi in [4, 8]:  # MicroModel_ResidualQ_Async (from THIS branch's h_in_all[bi])
                    xb = nxt.input_layernorm(h_in_all[bi : bi + 1])
                    dh_b = adapters[L](xb)
                    xm = nxt.input_layernorm(h_in_all[bi : bi + 1] + dh_b)
                    qb = apply_rope_single(nxt.self_attn.q_proj(xm).view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)[0, :, 0, :]
                    sb = quest_page_scores_gqa(qb, k_min_list[L + 1], k_max_list[L + 1], d_head)
                    next_branch_masks[bi], _ = select_pages_from_scores(sb, branch_budget[bi], NUM_PAGES)

            # Finish MLP for layer L
            h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

        # LM head NLL for all 9 branches
        h_final = model.model.norm(h)
        logits_vocab = model.lm_head(h_final)[:, 0, :].float()  # [9, V]
        log_probs = F.log_softmax(logits_vocab, dim=-1)
        nll_step = -log_probs[:, target_tok].cpu().numpy()
        nll_sums += nll_step

    del k_pref, v_pref, k_dec, v_dec, k_min_list, k_max_list
    torch.cuda.empty_cache()

    ppls = {branch_names[i]: float(math.exp(nll_sums[i] / DECODE_STEPS)) for i in range(n_branches)}
    summary = {
        "doc_id": doc["doc_id"],
        "domain": doc["domain"],
        "source": doc["source"],
        "ppls": ppls,
        "cos_mean": {m: float(np.mean(cos_scores[m])) for m in cos_scores},
        "cos_by_layer": {m: [float(np.mean(x)) for x in cos_by_layer[m]] for m in cos_scores},
        "attn_mass": {str(b): {m: float(np.mean(attn_mass[b][m])) for m in methods_eval} for b in BUDGETS},
        "oracle_recall": {str(b): {m: float(np.mean(oracle_recall[b][m])) for m in methods_eval} for b in BUDGETS},
        "quest_recall": {str(b): {m: float(np.mean(quest_recall[b][m])) for m in methods_eval} for b in BUDGETS},
        "ssd_stats": {str(b): ssd_stats[b] for b in BUDGETS},
    }
    return summary, step_layer_trace


# ---------------------------------------------------------------------------
# 6. Needle-in-a-Haystack Exact Retrieval Test (8 heldout docs x 3 depths = 24 tests)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_niah_suite(model, tokenizer, adapters, heldout_docs):
    device = model.device
    num_layers = len(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv

    depths = [0.15, 0.50, 0.85]
    rng = np.random.Generator(np.random.PCG64(SEED + 777))
    branch_names = [
        "Dense_Exact",
        "Quest_0NN_Sync@12.5",
        "CrossLayer_Copy_0NN@12.5",
        "Speculative_Q_0NN_Async@12.5",
        "MicroModel_ResidualQ_Async@12.5",
        "Quest_0NN_Sync@25.0",
        "CrossLayer_Copy_0NN@25.0",
        "Speculative_Q_0NN_Async@25.0",
        "MicroModel_ResidualQ_Async@25.0",
    ]
    n_branches = len(branch_names)
    branch_budget = [None, 32, 32, 32, 32, 64, 64, 64, 64]

    results = []
    hits = {bn: 0 for bn in branch_names}
    total_tests = 0

    for d_i, doc in enumerate(heldout_docs):
        for depth in depths:
            passkey = str(int(rng.integers(100000, 999999)))
            needle_text = f"\n\n[ARCHIVE RECORD #{d_i+1}: The secret verification passkey for archive {d_i+1} is {passkey}. Remember this exact 6-digit number.]\n\n"
            query_text = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for archive {d_i+1}? Respond with only the 6 digits.\nAnswer:"
            needle_ids = tokenizer.encode(needle_text, add_special_tokens=False)
            query_ids = tokenizer.encode(query_text, add_special_tokens=False)

            hay_budget = CTX_LEN - len(needle_ids) - (len(query_ids) - 1)
            hay_ids = doc["tokens"][:hay_budget]
            ins_pos = int(hay_budget * depth)
            prompt_ids = hay_ids[:ins_pos] + needle_ids + hay_ids[ins_pos:] + query_ids[:-1]
            assert len(prompt_ids) == CTX_LEN

            k_pref, v_pref, _ = chunked_prefill_with_capture(model, prompt_ids, chunk_size=2048)
            k_min_list, k_max_list = compute_quest_boxes(k_pref, NUM_PAGES, PAGE_SIZE)

            gen_len = 8
            k_dec = [torch.empty((n_branches, n_kv, gen_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            v_dec = [torch.empty((n_branches, n_kv, gen_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

            cur_toks = torch.full((n_branches, 1), query_ids[-1], dtype=torch.long, device=device)
            generated = [[] for _ in range(n_branches)]

            for step in range(gen_len):
                pos = CTX_LEN + step
                pos_ids = torch.tensor([[pos]], dtype=torch.long, device=device)
                h = model.model.embed_tokens(cur_toks)
                cos, sin = model.model.rotary_emb(h[:1], pos_ids)
                next_branch_masks = [None] * n_branches

                for L, layer in enumerate(model.model.layers):
                    h_in_all = h
                    res = h
                    x = layer.input_layernorm(h)
                    q_pre = layer.self_attn.q_proj(x).view(n_branches, 1, n_q, d_head).transpose(1, 2)
                    k_pre = layer.self_attn.k_proj(x).view(n_branches, 1, n_kv, d_head).transpose(1, 2)
                    v_cur = layer.self_attn.v_proj(x).view(n_branches, 1, n_kv, d_head).transpose(1, 2)

                    q_rot = apply_rope_single(q_pre, cos, sin)
                    k_rot = apply_rope_single(k_pre, cos, sin)
                    k_dec[L][:, :, step : step + 1, :] = k_rot
                    v_dec[L][:, :, step : step + 1, :] = v_cur

                    q_g = q_rot.squeeze(2).view(n_branches, n_kv, g_rep, d_head).float()
                    logits_pref = torch.einsum("bkgd,ktd->bkgt", q_g, k_pref[L][0].float()) / math.sqrt(d_head)
                    logits_dec = torch.einsum("bkgd,bktd->bkgt", q_g, k_dec[L][:, :, : step + 1, :].float()) / math.sqrt(d_head)

                    for bi in range(1, n_branches):
                        bp = branch_budget[bi]
                        if L == 0 or bi in (1, 5):
                            qs_b = quest_page_scores_gqa(q_rot[bi, :, 0, :], k_min_list[L], k_max_list[L], d_head)
                            b_mask, _ = select_pages_from_scores(qs_b, bp, NUM_PAGES)
                        else:
                            b_mask = next_branch_masks[bi]
                        tok_mask = b_mask.unsqueeze(-1).expand(n_kv, NUM_PAGES, PAGE_SIZE).reshape(n_kv, 1, CTX_LEN)
                        logits_pref[bi].masked_fill_(~tok_mask, -1e9)

                    full_probs = F.softmax(torch.cat([logits_pref, logits_dec], dim=-1), dim=-1).to(torch.bfloat16)
                    p_pref = full_probs[:, :, :, :CTX_LEN]
                    p_dec = full_probs[:, :, :, CTX_LEN:]
                    out_pref = torch.einsum("bkgt,ktd->bkgd", p_pref, v_pref[L][0])
                    out_dec = torch.einsum("bkgt,bktd->bkgd", p_dec, v_dec[L][:, :, : step + 1, :])
                    h_mid = res + layer.self_attn.o_proj((out_pref + out_dec).reshape(n_branches, 1, n_q * d_head))

                    if L < num_layers - 1:
                        nxt = model.model.layers[L + 1]
                        next_branch_masks = [None] * n_branches
                        for bi in [2, 6]:
                            pm_b = p_pref[bi].float().view(n_kv, g_rep, NUM_PAGES, PAGE_SIZE).sum(dim=-1).mean(dim=1)
                            next_branch_masks[bi], _ = select_pages_from_scores(pm_b, branch_budget[bi], NUM_PAGES)
                        for bi in [3, 7]:
                            xb = nxt.input_layernorm(h_in_all[bi : bi + 1])
                            qb = apply_rope_single(nxt.self_attn.q_proj(xb).view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)[0, :, 0, :]
                            sb = quest_page_scores_gqa(qb, k_min_list[L + 1], k_max_list[L + 1], d_head)
                            next_branch_masks[bi], _ = select_pages_from_scores(sb, branch_budget[bi], NUM_PAGES)
                        for bi in [4, 8]:
                            xb = nxt.input_layernorm(h_in_all[bi : bi + 1])
                            dh_b = adapters[L](xb)
                            xm = nxt.input_layernorm(h_in_all[bi : bi + 1] + dh_b)
                            qb = apply_rope_single(nxt.self_attn.q_proj(xm).view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)[0, :, 0, :]
                            sb = quest_page_scores_gqa(qb, k_min_list[L + 1], k_max_list[L + 1], d_head)
                            next_branch_masks[bi], _ = select_pages_from_scores(sb, branch_budget[bi], NUM_PAGES)

                    h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

                logits_v = model.lm_head(model.model.norm(h))[:, 0, :]
                next_toks = logits_v.argmax(dim=-1, keepdim=True)
                for bi in range(n_branches):
                    generated[bi].append(int(next_toks[bi, 0].item()))
                cur_toks = next_toks

            row = {"doc_id": doc["doc_id"], "depth": depth, "passkey": passkey, "exact_match": {}}
            for bi, bn in enumerate(branch_names):
                txt = tokenizer.decode(generated[bi], skip_special_tokens=True)
                ok = int(passkey in txt)
                row["exact_match"][bn] = ok
                hits[bn] += ok
            results.append(row)
            total_tests += 1

            del k_pref, v_pref, k_dec, v_dec, k_min_list, k_max_list
            torch.cuda.empty_cache()

    acc = {bn: round(100.0 * hits[bn] / total_tests, 2) for bn in branch_names}
    log(f"NIAH ({total_tests} tests) accuracy %: " + ", ".join(f"{k}={v}%" for k, v in acc.items()))
    return {"total_tests": total_tests, "accuracy_pct": acc, "details": results}


# ---------------------------------------------------------------------------
# 7. Paired Bootstrap + Exact Wilcoxon + Holm-Bonferroni Statistics
# ---------------------------------------------------------------------------
def paired_stats(a, b, seed=SEED):
    """Computes paired diff (a - b), 95% bootstrap CI, exact two-sided Wilcoxon p-value."""
    from scipy.stats import wilcoxon
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = np.empty(10000, dtype=np.float64)
    for i in range(10000):
        idx = rng.integers(0, n, size=n)
        boot[i] = diff[idx].mean()
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    if np.allclose(diff, 0.0):
        p_val = 1.0
    else:
        p_val = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    return {
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "wins_a": int(np.sum(diff > 0)),
        "n": int(n),
        "p_raw": p_val,
    }


def holm_adjust(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p_vals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def main():
    t_start = time.time()
    set_seeds(SEED)
    log(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    log(f"Loading tokenizer & model: {MODEL_ID} (bf16)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    parity = verify_exact_parity(model)
    train_docs, heldout_docs = build_16_real_docs(tokenizer)

    # Train MicroModel_ResidualQ strictly on 8 train docs
    adapters, train_stats = train_micro_adapters(model, train_docs)

    # Evaluate on 8 unseen held-out docs (single-open!)
    log("Evaluating on 8 unseen held-out docs (Attention Mass, Recall, End-to-End PPL, 30% RAM S3-FIFO)...")
    heldout_summaries = []
    compact_traces = {}
    for idx, doc in enumerate(heldout_docs):
        t_d = time.time()
        summ, trace = eval_heldout_doc_full(model, adapters, doc)
        heldout_summaries.append(summ)
        compact_traces[doc["doc_id"]] = trace
        log(
            f"  [{idx+1}/8] {doc['doc_id']} ({time.time()-t_d:.1f}s) | "
            f"PPL Dense={summ['ppls']['Dense_Exact']:.2f}, "
            f"Quest@12.5={summ['ppls']['Quest_0NN_Sync@12.5']:.2f}, "
            f"SpecQ@12.5={summ['ppls']['Speculative_Q_0NN_Async@12.5']:.2f}, "
            f"Micro@12.5={summ['ppls']['MicroModel_ResidualQ_Async@12.5']:.2f} | "
            f"Mass@12.5 SpecQ={100*summ['attn_mass']['0.125']['Speculative_Q_0NN_Async']:.2f}%, "
            f"Micro={100*summ['attn_mass']['0.125']['MicroModel_ResidualQ_Async']:.2f}%"
        )

    # Run Needle-in-a-Haystack suite (24 tests)
    log("Running Needle-in-a-Haystack suite (8 heldout docs x 3 depths = 24 tests)...")
    niah_res = eval_niah_suite(model, tokenizer, adapters, heldout_docs)

    # Aggregate statistics across 8 unseen held-out docs
    agg = {"attn_mass_pct": {}, "oracle_recall_pct": {}, "quest_recall_pct": {}, "ppl": {}, "ssd_agg": {}}
    methods_eval = ["Quest_0NN_Sync", "CrossLayer_Copy_0NN", "Speculative_Q_0NN_Async", "Speculative_Q_Mid_0NN_Async", "MicroModel_ResidualQ_Async"]
    for b in BUDGETS:
        bs = str(b)
        agg["attn_mass_pct"][bs] = {m: round(100.0 * float(np.mean([s["attn_mass"][bs][m] for s in heldout_summaries])), 3) for m in methods_eval}
        agg["oracle_recall_pct"][bs] = {m: round(100.0 * float(np.mean([s["oracle_recall"][bs][m] for s in heldout_summaries])), 3) for m in methods_eval}
        agg["quest_recall_pct"][bs] = {m: round(100.0 * float(np.mean([s["quest_recall"][bs][m] for s in heldout_summaries])), 3) for m in methods_eval}
        agg["ssd_agg"][bs] = {}
        for m in ["Quest_0NN_Sync", "CrossLayer_Copy_0NN", "Speculative_Q_0NN_Async", "MicroModel_ResidualQ_Async"]:
            tot = sum(s["ssd_stats"][bs][m]["total_selected"] for s in heldout_summaries)
            mA_hit = sum(s["ssd_stats"][bs][m]["modeA_ram_hits"] for s in heldout_summaries)
            mA_ssd = sum(s["ssd_stats"][bs][m]["modeA_ssd_reads"] for s in heldout_summaries)
            mB_hit = sum(s["ssd_stats"][bs][m]["modeB_ram_hits"] for s in heldout_summaries)
            mB_async = sum(s["ssd_stats"][bs][m]["modeB_async_prefetched"] for s in heldout_summaries)
            mB_sync = sum(s["ssd_stats"][bs][m]["modeB_sync_stalls"] for s in heldout_summaries)
            mB_waste = sum(s["ssd_stats"][bs][m]["modeB_wasted_prefetches"] for s in heldout_summaries)
            agg["ssd_agg"][bs][m] = {
                "total_selected": tot,
                "modeA_ram_hit_pct": round(100.0 * mA_hit / tot, 2),
                "modeA_ssd_pages_per_tok": round(mA_ssd / (8 * DECODE_STEPS), 2),
                "modeB_ram_hit_pct": round(100.0 * mB_hit / tot, 2),
                "modeB_async_hit_pct": round(100.0 * mB_async / tot, 2),
                "modeB_sync_stall_pages_per_tok": round(mB_sync / (8 * DECODE_STEPS), 2),
                "modeB_total_ssd_pages_per_tok": round((mB_async + mB_waste + mB_sync) / (8 * DECODE_STEPS), 2),
                "modeB_wasted_pages_per_tok": round(mB_waste / (8 * DECODE_STEPS), 2),
            }
        # Compute Mode B Bandwidth RA relative to Quest_0NN_Sync
        q_ssd = agg["ssd_agg"][bs]["Quest_0NN_Sync"]["modeB_total_ssd_pages_per_tok"]
        for m in ["Quest_0NN_Sync", "CrossLayer_Copy_0NN", "Speculative_Q_0NN_Async", "MicroModel_ResidualQ_Async"]:
            agg["ssd_agg"][bs][m]["modeB_bw_ra_vs_quest"] = round(agg["ssd_agg"][bs][m]["modeB_total_ssd_pages_per_tok"] / max(1e-6, q_ssd), 3)

    for bn in heldout_summaries[0]["ppls"]:
        vals = [s["ppls"][bn] for s in heldout_summaries]
        agg["ppl"][bn] = {
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "geom_mean": round(float(np.exp(np.mean(np.log(vals)))), 4),
        }

    # Pre-registered paired statistical tests (MicroModel vs SpecQ_0NN and vs CrossLayer_0NN)
    comparisons = {}
    p_list = []
    keys_order = []
    for b in BUDGETS:
        bs = str(b)
        btag = "12.5" if b == 0.125 else "25.0"
        for rival in ["Speculative_Q_0NN_Async", "CrossLayer_Copy_0NN"]:
            k_mass = f"attn_mass_pp_B{btag}_Micro_vs_{rival}"
            a_v = [100.0 * s["attn_mass"][bs]["MicroModel_ResidualQ_Async"] for s in heldout_summaries]
            b_v = [100.0 * s["attn_mass"][bs][rival] for s in heldout_summaries]
            comparisons[k_mass] = paired_stats(a_v, b_v, seed=SEED + len(keys_order))
            p_list.append(comparisons[k_mass]["p_raw"])
            keys_order.append(k_mass)

            k_rec = f"quest_recall_pp_B{btag}_Micro_vs_{rival}"
            a_r = [100.0 * s["quest_recall"][bs]["MicroModel_ResidualQ_Async"] for s in heldout_summaries]
            b_r = [100.0 * s["quest_recall"][bs][rival] for s in heldout_summaries]
            comparisons[k_rec] = paired_stats(a_r, b_r, seed=SEED + len(keys_order))
            p_list.append(comparisons[k_rec]["p_raw"])
            keys_order.append(k_rec)

            k_ppl = f"delta_ppl_B{btag}_Micro_minus_{rival}"
            a_p = [s["ppls"][f"MicroModel_ResidualQ_Async@{btag}"] for s in heldout_summaries]
            b_p = [s["ppls"][f"{rival}@{btag}"] for s in heldout_summaries]
            comparisons[k_ppl] = paired_stats(a_p, b_p, seed=SEED + len(keys_order))
            p_list.append(comparisons[k_ppl]["p_raw"])
            keys_order.append(k_ppl)

    p_holm = holm_adjust(p_list)
    for k, ph in zip(keys_order, p_holm):
        comparisons[k]["p_holm"] = ph

    # Cosine summary on held-out
    cos_heldout = {
        m: round(float(np.mean([s["cos_mean"][m] for s in heldout_summaries])), 5)
        for m in ["Speculative_Q_0NN_Async", "Speculative_Q_Mid_0NN_Async", "MicroModel_ResidualQ_Async"]
    }

    full_results = {
        "meta": {
            "model_id": MODEL_ID,
            "seed": SEED,
            "ctx_len": CTX_LEN,
            "page_size": PAGE_SIZE,
            "num_pages": NUM_PAGES,
            "decode_steps": DECODE_STEPS,
            "ram_frac": RAM_FRAC,
            "adapter_rank": ADAPTER_RANK,
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_sec": round(time.time() - t_start, 1),
            "parity_check": parity,
        },
        "train_docs_meta": [{k: v for k, v in d.items() if k != "tokens"} for d in train_docs],
        "heldout_docs_meta": [{k: v for k, v in d.items() if k != "tokens"} for d in heldout_docs],
        "train_layer_stats": train_stats,
        "heldout_cos_mean": cos_heldout,
        "aggregate": agg,
        "comparisons_paired": comparisons,
        "niah": niah_res,
        "per_doc": heldout_summaries,
    }

    res_path = OUT_DIR / "kv_gate1_results.json"
    res_path.write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    # Save compact SSD replay trace (for Windows 970 EVO Plus overlapped I/O benchmark!)
    trace_path = OUT_DIR / "kv_ssd_trace.json"
    trace_payload = {
        "meta": {"ctx_len": CTX_LEN, "page_size": PAGE_SIZE, "decode_steps": DECODE_STEPS, "num_layers": 28, "n_kv": 4, "page_bytes_per_kv_head": 16384},
        "traces": {doc_id: {str(b): compact_traces[doc_id][b] for b in BUDGETS} for doc_id in compact_traces},
    }
    trace_path.write_text(json.dumps(trace_payload), encoding="utf-8")

    log(f"DONE in {time.time() - t_start:.1f}s! Saved {res_path} and {trace_path}")
    print("\n=== SUMMARY ===")
    print("Held-out Q Cosine:", json.dumps(cos_heldout))
    print("Attn Mass %:", json.dumps(agg["attn_mass_pct"], indent=2))
    print("Quest Recall %:", json.dumps(agg["quest_recall_pct"], indent=2))
    print("PPL:", json.dumps(agg["ppl"], indent=2))
    print("NIAH %:", json.dumps(niah_res["accuracy_pct"], indent=2))
    print("30% RAM + 70% SSD:", json.dumps(agg["ssd_agg"], indent=2))
    print("Paired Tests (Micro vs 0-NN):", json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()

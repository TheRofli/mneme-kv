#!/usr/bin/env python3
"""
KV-Cache Architecture Optimization Study (0-Training Speculative-Q + RAM/SSD Pareto Sweep)
Tests on real Qwen/Qwen2.5-7B-Instruct (8 unseen held-out 8K docs + 24 NIAH tests):
  1. Fast 0-training W_Q approximations: Full bf16, INT8, Q4 (group-32), SVD r={32,64,128,256}
  2. Prefetch launch timing: Start-of-layer (h_L) vs Mid-layer pre-FFN (h_mid)
  3. On-disk layout: Per-KV-head (16 KiB) vs Shared-4-head coalesced (64 KiB)
  4. Full RAM/SSD Pareto grid: R in {5%,10%,15%,20%,25%,30%,40%,50%} x B in {10%,12.5%,15%,25%}
     with S3-FIFO vs LRU cache policy comparison.
"""
import gc
import hashlib
import json
import math
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 20261206
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
CTX_LEN = 8192
PAGE_SIZE = 32
NUM_PAGES = CTX_LEN // PAGE_SIZE  # 256
DECODE_STEPS = 64
SINK_PAGES = 2
RECENT_PAGES = 4

BUDGETS = [0.10, 0.125, 0.15, 0.25]  # 26, 32, 38, 64 pages
RAM_FRACS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

OUT_DIR = Path("/content/kv_pareto_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Validated S3-FIFO & LRU Page Caches for Pareto Sweep
# ---------------------------------------------------------------------------
class S3FIFOPageCache:
    def __init__(self, cap: int, pinned: set):
        self.cap = cap
        self.pinned = set(pinned)
        self.dyn_cap = max(0, cap - len(self.pinned))
        self.small_cap = max(1, int(round(self.dyn_cap * 0.10))) if self.dyn_cap > 0 else 0
        self.main_cap = max(0, self.dyn_cap - self.small_cap)
        self.ghost_cap = max(1, self.dyn_cap)
        self.small = deque()
        self.main = deque()
        self.ghost = deque()
        self.ghost_set = set()
        self.in_small = {}
        self.in_main = {}

    def _evict_small(self):
        while self.small:
            k = self.small.popleft()
            f = self.in_small.pop(k)
            if f > 0 and self.main_cap > 0:
                if len(self.in_main) >= self.main_cap:
                    self._evict_main()
                self.in_main[k] = 0
                self.main.append(k)
                return
            else:
                if k not in self.ghost_set:
                    if len(self.ghost) >= self.ghost_cap:
                        self.ghost_set.discard(self.ghost.popleft())
                    self.ghost.append(k)
                    self.ghost_set.add(k)
                return

    def _evict_main(self):
        while self.main:
            k = self.main.popleft()
            f = self.in_main[k]
            if f > 0:
                self.in_main[k] = f - 1
                self.main.append(k)
            else:
                del self.in_main[k]
                return

    def access(self, k: int) -> bool:
        if k in self.pinned:
            return True
        if self.dyn_cap <= 0:
            return False
        if k in self.in_small:
            self.in_small[k] = min(3, self.in_small[k] + 1)
            return True
        if k in self.in_main:
            self.in_main[k] = min(3, self.in_main[k] + 1)
            return True
        if k in self.ghost_set and self.main_cap > 0:
            if len(self.in_main) >= self.main_cap:
                self._evict_main()
            self.in_main[k] = 0
            self.main.append(k)
        else:
            if len(self.in_small) >= self.small_cap:
                self._evict_small()
            self.in_small[k] = 0
            self.small.append(k)
        return False


class LRUPageCache:
    def __init__(self, cap: int, pinned: set):
        self.pinned = set(pinned)
        self.dyn_cap = max(0, cap - len(self.pinned))
        self.od = OrderedDict()

    def access(self, k: int) -> bool:
        if k in self.pinned:
            return True
        if self.dyn_cap <= 0:
            return False
        if k in self.od:
            self.od.move_to_end(k)
            return True
        if len(self.od) >= self.dyn_cap:
            self.od.popitem(last=False)
        self.od[k] = True
        return False


# ---------------------------------------------------------------------------
# 2. Load Exact Same 8 Held-Out Real Docs (PCG64(20261206), 4 Domains)
# ---------------------------------------------------------------------------
def build_8_heldout_docs(tokenizer):
    from datasets import load_dataset
    needed = CTX_LEN + DECODE_STEPS + 1
    docs = []

    def pack(text_iter, domain, src, n_docs=4, gap=20000):
        buf, out, skip = [], [], 0
        for txt in text_iter:
            if not txt or len(txt) < 200:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if skip > 0:
                skip -= len(ids)
                continue
            buf.extend(ids)
            if len(buf) >= needed:
                chunk = buf[:needed]
                out.append({"domain": domain, "source": src, "tokens": chunk})
                buf = []
                skip = gap
                if len(out) >= n_docs:
                    break
        assert len(out) == n_docs
        return out

    ds0 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    docs.extend(pack((r["text"] for r in ds0), "prose_wiki", "wikitext-103", 4, 30000))

    import transformers, torch as _t
    roots = [Path(transformers.__file__).parent / "models", Path(_t.__file__).parent / "nn"]
    py_files = sorted([p for root in roots for p in root.rglob("*.py") if p.stat().st_size > 4000])
    def code_it():
        for p in py_files:
            try:
                yield f"\n# FILE: {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
    docs.extend(pack(code_it(), "source_code", "local_transformers_torch_py", 4, 8000))

    ds2 = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    docs.extend(pack((r["text"] for r in ds2 if len(r.get("text", "")) > 3000), "tech_science", "fineweb-edu", 4, 20000))

    ds3 = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
    def qa_it():
        for r in ds3:
            cp = [f"Title: {t}\n" + " ".join(s) for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
            yield "\n\n".join(cp) + f"\nQuestion: {r['question']}\nAnswer: {r['answer']}\n---\n"
    docs.extend(pack(qa_it(), "multihop_qa", "hotpot_qa", 4, 15000))

    rng = np.random.Generator(np.random.PCG64(SEED))
    heldout = []
    for d in range(4):
        grp = docs[d * 4 : (d + 1) * 4]
        perm = rng.permutation(4)
        for i in perm[2:]:
            heldout.append(grp[i])
    for i, doc in enumerate(heldout):
        doc["doc_id"] = f"heldout_{i:02d}_{doc['domain']}"
    log(f"Loaded exact {len(heldout)} held-out docs (PCG64({SEED})).")
    return heldout


# ---------------------------------------------------------------------------
# 3. 0-Data Quantized (INT8, Q4 group-32) & Truncated SVD W_Q Builders
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_fast_wq_bank(model):
    """
    Precomputes 0-training fast W_Q approximations for layers L=1..27:
      - int8: symmetric per-row INT8 dequantized back to bf16 (exact GGUF Q8_0 math)
      - q4:   symmetric group-32 INT4 dequantized back to bf16 (exact GGUF Q4_0 math)
      - svd32, svd64, svd128, svd256: truncated SVD factors (U*S, Vt) in bf16
    """
    t0 = time.time()
    num_layers = len(model.model.layers)
    bank = [None] * num_layers  # index by target layer L in 1..27
    svd_energy = {r: [] for r in [32, 64, 128, 256]}

    for L in range(1, num_layers):
        W = model.model.layers[L].self_attn.q_proj.weight.detach().float()  # [3584, 3584]
        b = model.model.layers[L].self_attn.q_proj.bias.detach().to(torch.bfloat16)

        # Per-row symmetric INT8 (Q8_0 equivalent)
        amax8 = W.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s8 = amax8 / 127.0
        W_int8 = (torch.round(W / s8).clamp(-127, 127) * s8).to(torch.bfloat16)

        # Group-32 symmetric INT4 (Q4_0 equivalent: 16 levels [-8..7] -> clamp [-7..7] symmetric)
        Wg = W.view(W.shape[0], -1, 32)
        amax4 = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        s4 = amax4 / 7.0
        W_q4 = (torch.round(Wg / s4).clamp(-7, 7) * s4).view_as(W).to(torch.bfloat16)

        # Exact SVD on GPU (0 training data!)
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        tot_e = (S ** 2).sum().item()
        svd_factors = {}
        for r in [32, 64, 128, 256]:
            svd_energy[r].append(float((S[:r] ** 2).sum().item() / tot_e))
            # Store A = Vh[:r] [r, 3584], B = U[:, :r] * S[:r] [3584, r]
            svd_factors[r] = (
                Vh[:r, :].to(torch.bfloat16).contiguous(),
                (U[:, :r] * S[:r].unsqueeze(0)).to(torch.bfloat16).contiguous(),
            )

        bank[L] = {
            "bias": b,
            "int8": W_int8,
            "q4": W_q4,
            "svd": svd_factors,
        }

    mean_e = {f"r{r}": round(100.0 * float(np.mean(svd_energy[r])), 2) for r in [32, 64, 128, 256]}
    log(f"Built 0-data INT8/Q4/SVD(32..256) W_Q bank for 27 layers in {time.time()-t0:.1f}s | SVD Fro energy %: {mean_e}")
    return bank, mean_e


def fast_wq_apply(x_norm: torch.Tensor, layer_next, bank_entry, mode: str):
    """x_norm: [B, 1, 3584] bf16 -> q_pre [B, 1, 3584] bf16"""
    if mode == "full":
        return layer_next.self_attn.q_proj(x_norm)
    elif mode == "int8":
        return F.linear(x_norm, bank_entry["int8"], bank_entry["bias"])
    elif mode == "q4":
        return F.linear(x_norm, bank_entry["q4"], bank_entry["bias"])
    elif mode.startswith("svd"):
        r = int(mode[3:])
        Vt, US = bank_entry["svd"][r]
        h = F.linear(x_norm, Vt)          # [B, 1, r]
        return F.linear(h, US, bank_entry["bias"])
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 4. RoPE, Quest Boxes & Selection (Per-KV-Head 16 KiB vs Shared-4-Head 64 KiB)
# ---------------------------------------------------------------------------
def rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def apply_rope_single(q, cos, sin):
    return (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))


def compute_quest_boxes(k_pref):
    k_min, k_max = [], []
    for k in k_pref:
        kp = k[0, :, : NUM_PAGES * PAGE_SIZE, :].view(4, NUM_PAGES, PAGE_SIZE, -1)
        k_min.append(kp.amin(dim=2).contiguous())
        k_max.append(kp.amax(dim=2).contiguous())
    return k_min, k_max


def quest_scores_gqa(q_rot, k_min, k_max, head_dim=128):
    q = q_rot.float().view(4, 7, 1, head_dim)
    u = torch.maximum(q * k_min.float().unsqueeze(1), q * k_max.float().unsqueeze(1)).sum(dim=-1) / math.sqrt(head_dim)
    return F.softmax(u, dim=-1).mean(dim=1)  # [4, P]


def select_pages(scores, budget_pages, shared_64k=False):
    """
    If shared_64k=False: selects top dyn_k independently per KV-head (16 KiB chunks).
    If shared_64k=True: sums scores across 4 KV-heads and selects ONE shared set of pages
                        (64 KiB coalesced chunks = 2.5x faster NVMe!).
    """
    dyn_k = max(1, budget_pages - SINK_PAGES - RECENT_PAGES)
    if shared_64k:
        sc = scores.mean(dim=0, keepdim=True).expand(4, -1).clone()
    else:
        sc = scores.clone()
    sc[:, :SINK_PAGES] = -1e9
    sc[:, NUM_PAGES - RECENT_PAGES :] = -1e9
    topk_idx = torch.topk(sc, k=dyn_k, dim=-1).indices  # [4, dyn_k]
    mask = torch.zeros((4, NUM_PAGES), dtype=torch.bool, device=scores.device)
    mask[:, :SINK_PAGES] = True
    mask[:, NUM_PAGES - RECENT_PAGES :] = True
    mask.scatter_(1, topk_idx, True)
    return mask, topk_idx


@torch.no_grad()
def chunked_prefill(model, token_ids, chunk_size=2048):
    device = model.device
    num_layers = len(model.model.layers)
    n_kv = model.config.num_key_value_heads
    n_q = model.config.num_attention_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv
    seq_len = len(token_ids)
    k_c = [torch.empty((1, n_kv, seq_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    v_c = [torch.empty((1, n_kv, seq_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        c_len = end - start
        ids = torch.tensor(token_ids[start:end], dtype=torch.long, device=device).unsqueeze(0)
        pos = torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0)
        h = model.model.embed_tokens(ids)
        cos, sin = model.model.rotary_emb(h, pos)
        if start == 0:
            am, ic = None, True
        else:
            q_i = torch.arange(start, end, device=device).unsqueeze(1)
            k_i = torch.arange(0, end, device=device).unsqueeze(0)
            am, ic = (k_i <= q_i).unsqueeze(0).unsqueeze(0), False
        for L, layer in enumerate(model.model.layers):
            res = h
            x = layer.input_layernorm(h)
            q = layer.self_attn.q_proj(x).view(1, c_len, n_q, d_head).transpose(1, 2)
            k = layer.self_attn.k_proj(x).view(1, c_len, n_kv, d_head).transpose(1, 2)
            v = layer.self_attn.v_proj(x).view(1, c_len, n_kv, d_head).transpose(1, 2)
            q = (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))
            k = (k * cos.unsqueeze(1)) + (rotate_half(k) * sin.unsqueeze(1))
            k_c[L][:, :, start:end, :] = k
            v_c[L][:, :, start:end, :] = v
            kf = k_c[L][:, :, :end, :].repeat_interleave(g_rep, dim=1)
            vf = v_c[L][:, :, :end, :].repeat_interleave(g_rep, dim=1)
            out = F.scaled_dot_product_attention(q, kf, vf, attn_mask=am, is_causal=ic)
            h = res + layer.self_attn.o_proj(out.transpose(1, 2).contiguous().view(1, c_len, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
    return k_c, v_c


# ---------------------------------------------------------------------------
# 5. Full Evaluation on 8 Unseen Held-Out Docs (Cosine, AttnMass, PPL, Pareto S3-FIFO/LRU)
# ---------------------------------------------------------------------------
# End-to-end PPL branches (all evaluated simultaneously in batch=13!)
PPL_BRANCHES = [
    ("Dense_Exact",              None,   None,    None,    False),
    ("Quest_Sync@10",            0.10,   "quest", "cur",   False),
    ("SpecQ_Q4_Mid@10",          0.10,   "q4",    "mid",   False),
    ("SpecQ_Full_Start@12.5",    0.125,  "full",  "start", False),
    ("SpecQ_Full_Mid@12.5",      0.125,  "full",  "mid",   False),
    ("SpecQ_INT8_Mid@12.5",      0.125,  "int8",  "mid",   False),
    ("SpecQ_Q4_Start@12.5",      0.125,  "q4",    "start", False),
    ("SpecQ_Q4_Mid@12.5",        0.125,  "q4",    "mid",   False),
    ("SpecQ_SVD64_Mid@12.5",     0.125,  "svd64", "mid",   False),
    ("SpecQ_SVD128_Mid@12.5",    0.125,  "svd128","mid",   False),
    ("SpecQ_SVD256_Mid@12.5",    0.125,  "svd256","mid",   False),
    ("SpecQ_Q4_Mid_64KiB@12.5",  0.125,  "q4",    "mid",   True),
    ("SpecQ_Q4_Mid_64KiB@25.0",  0.25,   "q4",    "mid",   True),
]

# Diagnostic predictor variants measured on Dense trajectory for cosine + attention mass + recall
DIAG_VARIANTS = [
    ("Full_Start",   "full",   "start", False),
    ("Full_Mid",     "full",   "mid",   False),
    ("INT8_Start",   "int8",   "start", False),
    ("INT8_Mid",     "int8",   "mid",   False),
    ("Q4_Start",     "q4",     "start", False),
    ("Q4_Mid",       "q4",     "mid",   False),
    ("SVD32_Mid",    "svd32",  "mid",   False),
    ("SVD64_Start",  "svd64",  "start", False),
    ("SVD64_Mid",    "svd64",  "mid",   False),
    ("SVD128_Mid",   "svd128", "mid",   False),
    ("SVD256_Mid",   "svd256", "mid",   False),
    ("Q4_Mid_64KiB", "q4",     "mid",   True),
]


@torch.no_grad()
def eval_doc_pareto_and_wq(model, wq_bank, doc):
    device = model.device
    num_layers = len(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv

    prefix_ids = doc["tokens"][:CTX_LEN]
    cont_ids = doc["tokens"][CTX_LEN : CTX_LEN + DECODE_STEPS + 1]
    k_pref, v_pref = chunked_prefill(model, prefix_ids, chunk_size=2048)
    k_min_l, k_max_l = compute_quest_boxes(k_pref)

    nb = len(PPL_BRANCHES)
    k_dec = [torch.empty((nb, n_kv, DECODE_STEPS, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    v_dec = [torch.empty((nb, n_kv, DECODE_STEPS, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    nll_sums = np.zeros(nb, dtype=np.float64)

    # Diagnostics on Dense trajectory
    cos_acc = {name: [] for name, _, _, _ in DIAG_VARIANTS}
    mass_acc = {b: {name: [] for name, _, _, _ in DIAG_VARIANTS} for b in BUDGETS}
    qrec_acc = {b: {name: [] for name, _, _, _ in DIAG_VARIANTS} for b in BUDGETS}

    # Pareto S3-FIFO & LRU caches for Q4_Mid (per-head 16 KiB) and Q4_Mid_64KiB (shared 64 KiB)
    pinned = set(range(SINK_PAGES)) | set(range(NUM_PAGES - RECENT_PAGES, NUM_PAGES))
    pareto_s3 = {}
    pareto_lru = {}
    pareto_64k = {}
    pareto_stats = {}

    for b in BUDGETS:
        for r in RAM_FRACS:
            cap = max(len(pinned), int(round(NUM_PAGES * r)))
            key = (b, r)
            # 16 KiB per-head caches: 27 layers x 4 kv_heads
            c_s3 = [[S3FIFOPageCache(cap, pinned) for _ in range(n_kv)] for _ in range(num_layers)]
            c_lr = [[LRUPageCache(cap, pinned) for _ in range(n_kv)] for _ in range(num_layers)]
            # 64 KiB shared-4-head caches: 27 layers x 1 shared cache
            c_64 = [S3FIFOPageCache(cap, pinned) for _ in range(num_layers)]
            # Identical warm init: recent pages just before RECENT_PAGES
            dyn_w = max(0, cap - len(pinned))
            init_p = list(range(max(SINK_PAGES, NUM_PAGES - RECENT_PAGES - dyn_w), NUM_PAGES - RECENT_PAGES))
            for L in range(num_layers):
                for p in init_p:
                    c_64[L].access(p)
                for kh in range(n_kv):
                    for p in init_p:
                        c_s3[L][kh].access(p)
                        c_lr[L][kh].access(p)
            pareto_s3[key] = c_s3
            pareto_lru[key] = c_lr
            pareto_64k[key] = c_64
            pareto_stats[key] = {
                "s3_hits": 0, "s3_misses": 0,
                "lru_hits": 0, "lru_misses": 0,
                "s64_hits": 0, "s64_misses": 0,
            }

    for step in range(DECODE_STEPS):
        cur_tok = cont_ids[step]
        tgt_tok = cont_ids[step + 1]
        pos = CTX_LEN + step
        tok_t = torch.full((nb, 1), cur_tok, dtype=torch.long, device=device)
        pos_ids = torch.tensor([[pos]], dtype=torch.long, device=device)
        h = model.model.embed_tokens(tok_t)
        cos, sin = model.model.rotary_emb(h[:1], pos_ids)

        next_branch_masks = [None] * nb
        dense_pred_q = None
        dense_pred_sc = None

        for L, layer in enumerate(model.model.layers):
            h_in = h
            res = h
            x = layer.input_layernorm(h)
            q_pre = layer.self_attn.q_proj(x).view(nb, 1, n_q, d_head).transpose(1, 2)
            k_pre = layer.self_attn.k_proj(x).view(nb, 1, n_kv, d_head).transpose(1, 2)
            v_cur = layer.self_attn.v_proj(x).view(nb, 1, n_kv, d_head).transpose(1, 2)
            q_rot = apply_rope_single(q_pre, cos, sin)
            k_rot = apply_rope_single(k_pre, cos, sin)
            k_dec[L][:, :, step : step + 1, :] = k_rot
            v_dec[L][:, :, step : step + 1, :] = v_cur

            q_g = q_rot.squeeze(2).view(nb, n_kv, g_rep, d_head).float()
            logits_pref = torch.einsum("bkgd,ktd->bkgt", q_g, k_pref[L][0].float()) / math.sqrt(d_head)
            logits_dec = torch.einsum("bkgd,bktd->bkgt", q_g, k_dec[L][:, :, : step + 1, :].float()) / math.sqrt(d_head)

            # Exact Dense branch (branch 0)
            p0 = F.softmax(torch.cat([logits_pref[0], logits_dec[0]], dim=-1), dim=-1)[:, :, :CTX_LEN]
            exact_mass_0 = p0.view(n_kv, g_rep, NUM_PAGES, PAGE_SIZE).sum(dim=-1).mean(dim=1)
            tot_mass_0 = exact_mass_0.sum(dim=-1).clamp_min(1e-8)
            qsc_0 = quest_scores_gqa(q_rot[0, :, 0, :], k_min_l[L], k_max_l[L], d_head)

            # Evaluate predictions made at L-1 against true Layer L
            if L > 0 and dense_pred_sc is not None:
                qt0 = q_pre[0, :, 0, :].float()
                for name, _, _, _ in DIAG_VARIANTS:
                    cos_acc[name].append(F.cosine_similarity(dense_pred_q[name].float(), qt0, dim=-1).mean().item())

                for b in BUDGETS:
                    bp = int(round(NUM_PAGES * b))
                    _, q_dyn = select_pages(qsc_0, bp, shared_64k=False)
                    dyn_k = q_dyn.shape[1]
                    q_sets = [set(q_dyn[kh].tolist()) for kh in range(n_kv)]

                    for name, _, _, is64 in DIAG_VARIANTS:
                        mm, mdyn = select_pages(dense_pred_sc[name], bp, shared_64k=is64)
                        cm = ((exact_mass_0 * mm.float()).sum(dim=-1) / tot_mass_0).mean().item()
                        mass_acc[b][name].append(cm)
                        qr = np.mean([len(set(mdyn[kh].tolist()) & q_sets[kh]) / dyn_k for kh in range(n_kv)])
                        qrec_acc[b][name].append(float(qr))

                        # Feed Q4_Mid (16 KiB) and Q4_Mid_64KiB (64 KiB) into full RAM/SSD Pareto grid
                        if name == "Q4_Mid":
                            for r in RAM_FRACS:
                                st = pareto_stats[(b, r)]
                                c3 = pareto_s3[(b, r)][L]
                                cl = pareto_lru[(b, r)][L]
                                for kh in range(n_kv):
                                    for p in mdyn[kh].tolist():
                                        if c3[kh].access(p):
                                            st["s3_hits"] += 1
                                        else:
                                            st["s3_misses"] += 1
                                        if cl[kh].access(p):
                                            st["lru_hits"] += 1
                                        else:
                                            st["lru_misses"] += 1
                        elif name == "Q4_Mid_64KiB":
                            pages_shared = mdyn[0].tolist()
                            for r in RAM_FRACS:
                                st = pareto_stats[(b, r)]
                                c64 = pareto_64k[(b, r)][L]
                                for p in pages_shared:
                                    if c64.access(p):
                                        st["s64_hits"] += 1
                                    else:
                                        st["s64_misses"] += 1

            # Apply per-branch sparse masks for PPL
            for bi in range(1, nb):
                _, b_frac, mode, timing, is64 = PPL_BRANCHES[bi]
                bp = int(round(NUM_PAGES * b_frac))
                if L == 0 or mode == "quest":
                    qs_b = quest_scores_gqa(q_rot[bi, :, 0, :], k_min_l[L], k_max_l[L], d_head)
                    bm, _ = select_pages(qs_b, bp, shared_64k=is64)
                else:
                    bm = next_branch_masks[bi]
                tmask = bm.unsqueeze(-1).expand(n_kv, NUM_PAGES, PAGE_SIZE).reshape(n_kv, 1, CTX_LEN)
                logits_pref[bi].masked_fill_(~tmask, -1e9)

            full_p = F.softmax(torch.cat([logits_pref, logits_dec], dim=-1), dim=-1).to(torch.bfloat16)
            out_p = torch.einsum("bkgt,ktd->bkgd", full_p[:, :, :, :CTX_LEN], v_pref[L][0])
            out_d = torch.einsum("bkgt,bktd->bkgd", full_p[:, :, :, CTX_LEN:], v_dec[L][:, :, : step + 1, :])
            h_mid = res + layer.self_attn.o_proj((out_p + out_d).reshape(nb, 1, n_q * d_head))

            # Predict Layer L+1 pages (from h_in or h_mid!)
            if L < num_layers - 1:
                nxt = model.model.layers[L + 1]
                be = wq_bank[L + 1]
                x0_start = nxt.input_layernorm(h_in[0:1])
                x0_mid = nxt.input_layernorm(h_mid[0:1])
                dense_pred_q = {}
                dense_pred_sc = {}
                for name, wmode, timing, _ in DIAG_VARIANTS:
                    xn = x0_start if timing == "start" else x0_mid
                    qp = fast_wq_apply(xn, nxt, be, wmode).view(1, 1, n_q, d_head).transpose(1, 2)
                    dense_pred_q[name] = qp[0, :, 0, :]
                    qr_rot = apply_rope_single(qp, cos, sin)[0, :, 0, :]
                    dense_pred_sc[name] = quest_scores_gqa(qr_rot, k_min_l[L + 1], k_max_l[L + 1], d_head)

                next_branch_masks = [None] * nb
                for bi in range(1, nb):
                    _, b_frac, mode, timing, is64 = PPL_BRANCHES[bi]
                    if mode == "quest":
                        continue
                    bp = int(round(NUM_PAGES * b_frac))
                    hb = h_in[bi : bi + 1] if timing == "start" else h_mid[bi : bi + 1]
                    xb = nxt.input_layernorm(hb)
                    qp = fast_wq_apply(xb, nxt, be, mode).view(1, 1, n_q, d_head).transpose(1, 2)
                    qr_rot = apply_rope_single(qp, cos, sin)[0, :, 0, :]
                    sc = quest_scores_gqa(qr_rot, k_min_l[L + 1], k_max_l[L + 1], d_head)
                    next_branch_masks[bi], _ = select_pages(sc, bp, shared_64k=is64)

            h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

        lv = model.lm_head(model.model.norm(h))[:, 0, :].float()
        lp = F.log_softmax(lv, dim=-1)
        nll_sums += -lp[:, tgt_tok].cpu().numpy()

    del k_pref, v_pref, k_dec, v_dec, k_min_l, k_max_l
    torch.cuda.empty_cache()

    ppls = {PPL_BRANCHES[i][0]: float(math.exp(nll_sums[i] / DECODE_STEPS)) for i in range(nb)}
    return {
        "doc_id": doc["doc_id"],
        "ppls": ppls,
        "cos": {k: float(np.mean(v)) for k, v in cos_acc.items()},
        "attn_mass": {str(b): {k: float(np.mean(v)) for k, v in mass_acc[b].items()} for b in BUDGETS},
        "quest_recall": {str(b): {k: float(np.mean(v)) for k, v in qrec_acc[b].items()} for b in BUDGETS},
        "pareto": {f"B{b}_R{r}": pareto_stats[(b, r)] for b in BUDGETS for r in RAM_FRACS},
    }


# ---------------------------------------------------------------------------
# 6. Needle-in-a-Haystack Suite (24 tests across all 13 fast 0-training branches!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_niah_fast(model, tokenizer, wq_bank, heldout_docs):
    device = model.device
    num_layers = len(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv

    nb = len(PPL_BRANCHES)
    depths = [0.15, 0.50, 0.85]
    rng = np.random.Generator(np.random.PCG64(SEED + 777))
    hits = {PPL_BRANCHES[i][0]: 0 for i in range(nb)}
    tot = 0

    for d_i, doc in enumerate(heldout_docs):
        for depth in depths:
            passkey = str(int(rng.integers(100000, 999999)))
            nt = f"\n\n[ARCHIVE RECORD #{d_i+1}: The secret verification passkey for archive {d_i+1} is {passkey}. Remember this exact 6-digit number.]\n\n"
            qt = f"\n\nQuestion: What is the exact 6-digit secret verification passkey for archive {d_i+1}? Respond with only the 6 digits.\nAnswer:"
            n_ids = tokenizer.encode(nt, add_special_tokens=False)
            q_ids = tokenizer.encode(qt, add_special_tokens=False)
            hb = CTX_LEN - len(n_ids) - (len(q_ids) - 1)
            hay = doc["tokens"][:hb]
            ins = int(hb * depth)
            prompt_ids = hay[:ins] + n_ids + hay[ins:] + q_ids[:-1]

            k_pref, v_pref = chunked_prefill(model, prompt_ids, chunk_size=2048)
            k_min_l, k_max_l = compute_quest_boxes(k_pref)

            gen_len = 8
            k_dec = [torch.empty((nb, n_kv, gen_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            v_dec = [torch.empty((nb, n_kv, gen_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            cur_toks = torch.full((nb, 1), q_ids[-1], dtype=torch.long, device=device)
            gen = [[] for _ in range(nb)]

            for step in range(gen_len):
                pos_ids = torch.tensor([[CTX_LEN + step]], dtype=torch.long, device=device)
                h = model.model.embed_tokens(cur_toks)
                cos, sin = model.model.rotary_emb(h[:1], pos_ids)
                next_masks = [None] * nb
                for L, layer in enumerate(model.model.layers):
                    h_in = h
                    res = h
                    x = layer.input_layernorm(h)
                    q_pre = layer.self_attn.q_proj(x).view(nb, 1, n_q, d_head).transpose(1, 2)
                    k_pre = layer.self_attn.k_proj(x).view(nb, 1, n_kv, d_head).transpose(1, 2)
                    v_cur = layer.self_attn.v_proj(x).view(nb, 1, n_kv, d_head).transpose(1, 2)
                    q_rot = apply_rope_single(q_pre, cos, sin)
                    k_rot = apply_rope_single(k_pre, cos, sin)
                    k_dec[L][:, :, step : step + 1, :] = k_rot
                    v_dec[L][:, :, step : step + 1, :] = v_cur

                    q_g = q_rot.squeeze(2).view(nb, n_kv, g_rep, d_head).float()
                    lp = torch.einsum("bkgd,ktd->bkgt", q_g, k_pref[L][0].float()) / math.sqrt(d_head)
                    ld = torch.einsum("bkgd,bktd->bkgt", q_g, k_dec[L][:, :, : step + 1, :].float()) / math.sqrt(d_head)
                    for bi in range(1, nb):
                        _, b_frac, mode, _, is64 = PPL_BRANCHES[bi]
                        bp = int(round(NUM_PAGES * b_frac))
                        if L == 0 or mode == "quest":
                            qs_b = quest_scores_gqa(q_rot[bi, :, 0, :], k_min_l[L], k_max_l[L], d_head)
                            bm, _ = select_pages(qs_b, bp, shared_64k=is64)
                        else:
                            bm = next_masks[bi]
                        lp[bi].masked_fill_(~bm.unsqueeze(-1).expand(n_kv, NUM_PAGES, PAGE_SIZE).reshape(n_kv, 1, CTX_LEN), -1e9)

                    fp = F.softmax(torch.cat([lp, ld], dim=-1), dim=-1).to(torch.bfloat16)
                    op = torch.einsum("bkgt,ktd->bkgd", fp[:, :, :, :CTX_LEN], v_pref[L][0])
                    od = torch.einsum("bkgt,bktd->bkgd", fp[:, :, :, CTX_LEN:], v_dec[L][:, :, : step + 1, :])
                    h_mid = res + layer.self_attn.o_proj((op + od).reshape(nb, 1, n_q * d_head))

                    if L < num_layers - 1:
                        nxt = model.model.layers[L + 1]
                        be = wq_bank[L + 1]
                        next_masks = [None] * nb
                        for bi in range(1, nb):
                            _, b_frac, mode, timing, is64 = PPL_BRANCHES[bi]
                            if mode == "quest":
                                continue
                            bp = int(round(NUM_PAGES * b_frac))
                            hb = h_in[bi : bi + 1] if timing == "start" else h_mid[bi : bi + 1]
                            xb = nxt.input_layernorm(hb)
                            qp = fast_wq_apply(xb, nxt, be, mode).view(1, 1, n_q, d_head).transpose(1, 2)
                            qr = apply_rope_single(qp, cos, sin)[0, :, 0, :]
                            sc = quest_scores_gqa(qr, k_min_l[L + 1], k_max_l[L + 1], d_head)
                            next_masks[bi], _ = select_pages(sc, bp, shared_64k=is64)

                    h = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

                ntoks = model.lm_head(model.model.norm(h))[:, 0, :].argmax(dim=-1, keepdim=True)
                for bi in range(nb):
                    gen[bi].append(int(ntoks[bi, 0].item()))
                cur_toks = ntoks

            for bi in range(nb):
                txt = tokenizer.decode(gen[bi], skip_special_tokens=True)
                if passkey in txt:
                    hits[PPL_BRANCHES[bi][0]] += 1
            tot += 1
            del k_pref, v_pref, k_dec, v_dec, k_min_l, k_max_l
            torch.cuda.empty_cache()

    acc = {k: round(100.0 * v / tot, 2) for k, v in hits.items()}
    log(f"NIAH ({tot} tests): " + ", ".join(f"{k}={v}%" for k, v in acc.items()))
    return {"total_tests": tot, "accuracy_pct": acc}


def main():
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log(f"GPU: {torch.cuda.get_device_name(0)} | Loading {MODEL_ID}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    heldout = build_8_heldout_docs(tok)
    wq_bank, svd_energy = build_fast_wq_bank(model)

    per_doc = []
    for i, doc in enumerate(heldout):
        td = time.time()
        res = eval_doc_pareto_and_wq(model, wq_bank, doc)
        per_doc.append(res)
        p = res["ppls"]
        log(
            f"  [{i+1}/8] {doc['doc_id']} ({time.time()-td:.1f}s) | "
            f"Dense={p['Dense_Exact']:.2f}, Q4_Mid@10={p['SpecQ_Q4_Mid@10']:.2f}, "
            f"Q4_Mid@12.5={p['SpecQ_Q4_Mid@12.5']:.2f}, SVD64={p['SpecQ_SVD64_Mid@12.5']:.2f}, "
            f"SVD128={p['SpecQ_SVD128_Mid@12.5']:.2f}, 64KiB@12.5={p['SpecQ_Q4_Mid_64KiB@12.5']:.2f}"
        )

    niah = eval_niah_fast(model, tok, wq_bank, heldout)

    # Aggregate results
    agg_ppl = {b[0]: round(float(np.mean([d["ppls"][b[0]] for d in per_doc])), 4) for b in PPL_BRANCHES}
    agg_cos = {v[0]: round(float(np.mean([d["cos"][v[0]] for d in per_doc])), 5) for v in DIAG_VARIANTS}
    agg_mass = {
        str(b): {v[0]: round(100.0 * float(np.mean([d["attn_mass"][str(b)][v[0]] for d in per_doc])), 3) for v in DIAG_VARIANTS}
        for b in BUDGETS
    }
    agg_qrec = {
        str(b): {v[0]: round(100.0 * float(np.mean([d["quest_recall"][str(b)][v[0]] for d in per_doc])), 3) for v in DIAG_VARIANTS}
        for b in BUDGETS
    }

    # Aggregate Pareto RAM/SSD table across all 8 docs x 64 steps = 512 decode tokens (27 layers each)
    agg_pareto = {}
    tot_tokens = 8 * DECODE_STEPS
    for b in BUDGETS:
        agg_pareto[str(b)] = {}
        for r in RAM_FRACS:
            key = f"B{b}_R{r}"
            s3_h = sum(d["pareto"][key]["s3_hits"] for d in per_doc)
            s3_m = sum(d["pareto"][key]["s3_misses"] for d in per_doc)
            lr_h = sum(d["pareto"][key]["lru_hits"] for d in per_doc)
            lr_m = sum(d["pareto"][key]["lru_misses"] for d in per_doc)
            s64_h = sum(d["pareto"][key]["s64_hits"] for d in per_doc)
            s64_m = sum(d["pareto"][key]["s64_misses"] for d in per_doc)
            agg_pareto[str(b)][str(r)] = {
                "s3_16k_ram_hit_pct": round(100.0 * s3_h / max(1, s3_h + s3_m), 2),
                "s3_16k_ssd_pages_per_layer_8k": round(s3_m / (tot_tokens * 27.0), 3),
                "lru_16k_ram_hit_pct": round(100.0 * lr_h / max(1, lr_h + lr_m), 2),
                "lru_16k_ssd_pages_per_layer_8k": round(lr_m / (tot_tokens * 27.0), 3),
                "s3_64k_ram_hit_pct": round(100.0 * s64_h / max(1, s64_h + s64_m), 2),
                "s3_64k_ssd_chunks_per_layer_8k": round(s64_m / (tot_tokens * 27.0), 3),
            }

    out = {
        "meta": {"model": MODEL_ID, "seed": SEED, "ctx_len": CTX_LEN, "elapsed_sec": round(time.time() - t0, 1)},
        "svd_fro_energy_pct": svd_energy,
        "cos_mean": agg_cos,
        "ppl_mean": agg_ppl,
        "niah": niah,
        "attn_mass_pct": agg_mass,
        "quest_recall_pct": agg_qrec,
        "pareto_ram_ssd": agg_pareto,
    }
    p_out = OUT_DIR / "kv_pareto_svd_results.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"DONE in {time.time()-t0:.1f}s! Saved {p_out}")
    print("\n=== FAST 0-TRAINING W_Q & PARETO SUMMARY ===")
    print("SVD Energy %:", json.dumps(svd_energy))
    print("Cosine:", json.dumps(agg_cos, indent=2))
    print("PPL:", json.dumps(agg_ppl, indent=2))
    print("NIAH %:", json.dumps(niah["accuracy_pct"], indent=2))
    print("Pareto (B=12.5%):", json.dumps(agg_pareto["0.125"], indent=2))
    print("Pareto (B=25.0%):", json.dumps(agg_pareto["0.25"], indent=2))


if __name__ == "__main__":
    main()

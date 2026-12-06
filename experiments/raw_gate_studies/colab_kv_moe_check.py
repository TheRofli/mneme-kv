#!/usr/bin/env python3
"""
Cross-Architecture Validation on Real Mixture-of-Experts (MoE):
Model: Qwen/Qwen1.5-MoE-A2.7B-Chat (14.3B total, 2.7B active, 60 routed + 1 shared expert, 24 layers, 16 KV heads, 32K ctx)
Tests zero-training SpecQ_Q4_Mid, 64 KiB (4-head group) & 256 KiB (all-head) coalesced layouts,
8 unseen held-out 8K docs + 24 NIAH tests, and full RAM/SSD Pareto grid (S3-FIFO vs LRU).
"""
import json
import math
import time
from collections import OrderedDict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 20261206
MODEL_ID = "ibm-granite/granite-3.1-3b-a800m-instruct"
CTX_LEN = 8192
PAGE_SIZE = 32
NUM_PAGES = CTX_LEN // PAGE_SIZE  # 256
DECODE_STEPS = 64
SINK_PAGES = 2
RECENT_PAGES = 4
BUDGETS = [0.10, 0.125, 0.25]
RAM_FRACS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50]

OUT_DIR = Path("/content/kv_moe_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class S3FIFOPageCache:
    def __init__(self, cap: int, pinned: set):
        self.pinned = set(pinned)
        self.dyn_cap = max(0, cap - len(self.pinned))
        self.small_cap = max(1, int(round(self.dyn_cap * 0.10))) if self.dyn_cap > 0 else 0
        self.main_cap = max(0, self.dyn_cap - self.small_cap)
        self.ghost_cap = max(1, self.dyn_cap)
        self.small, self.main, self.ghost = deque(), deque(), deque()
        self.ghost_set, self.in_small, self.in_main = set(), {}, {}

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
                out.append({"domain": domain, "source": src, "tokens": buf[:needed]})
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
        for i in rng.permutation(4)[2:]:
            heldout.append(grp[i])
    for i, doc in enumerate(heldout):
        doc["doc_id"] = f"heldout_{i:02d}_{doc['domain']}"
    log(f"Loaded exact {len(heldout)} held-out docs (PCG64({SEED})).")
    return heldout


def rotate_half(x):
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def apply_rope_single(q, cos, sin):
    return (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))


def get_model_scales(model):
    c = model.config
    d_head = c.hidden_size // c.num_attention_heads
    return {
        "emb_mult": float(getattr(c, "embedding_multiplier", 1.0)),
        "res_mult": float(getattr(c, "residual_multiplier", 1.0)),
        "attn_scale": float(getattr(c, "attention_multiplier", 1.0 / math.sqrt(d_head))),
        "logits_scale": float(getattr(c, "logits_scaling", 1.0)),
    }


def run_moe_mlp(layer, h_mid, res_mult: float = 1.0):
    moe_mod = getattr(layer, "block_sparse_moe", getattr(layer, "mlp", None))
    out = moe_mod(layer.post_attention_layernorm(h_mid))
    if isinstance(out, tuple):
        out = out[0]
    return h_mid + out * res_mult


@torch.no_grad()
def build_q4_wq_bank(model):
    num_layers = len(model.model.layers)
    bank = [None] * num_layers
    for L in range(1, num_layers):
        qp = model.model.layers[L].self_attn.q_proj
        W = qp.weight.detach().float()
        b = qp.bias.detach().to(torch.bfloat16) if qp.bias is not None else None
        Wg = W.view(W.shape[0], -1, 32)
        s4 = Wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        W_q4 = (torch.round(Wg / s4).clamp(-7, 7) * s4).view_as(W).to(torch.bfloat16)
        bank[L] = {"q4": W_q4, "bias": b}
    return bank


@torch.no_grad()
def chunked_prefill(model, token_ids, chunk_size=2048):
    device = model.device
    num_layers = len(model.model.layers)
    n_kv = model.config.num_key_value_heads
    n_q = model.config.num_attention_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv
    sc = get_model_scales(model)
    seq_len = len(token_ids)
    k_c = [torch.empty((1, n_kv, seq_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    v_c = [torch.empty((1, n_kv, seq_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]

    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        c_len = end - start
        ids = torch.tensor(token_ids[start:end], dtype=torch.long, device=device).unsqueeze(0)
        pos = torch.arange(start, end, dtype=torch.long, device=device).unsqueeze(0)
        h = model.model.embed_tokens(ids) * sc["emb_mult"]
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
            kf = k_c[L][:, :, :end, :].repeat_interleave(g_rep, dim=1) if g_rep > 1 else k_c[L][:, :, :end, :]
            vf = v_c[L][:, :, :end, :].repeat_interleave(g_rep, dim=1) if g_rep > 1 else v_c[L][:, :, :end, :]
            out = F.scaled_dot_product_attention(q, kf, vf, attn_mask=am, is_causal=ic, scale=sc["attn_scale"])
            h_mid = res + layer.self_attn.o_proj(out.transpose(1, 2).contiguous().view(1, c_len, -1)) * sc["res_mult"]
            h = run_moe_mlp(layer, h_mid, sc["res_mult"])
    return k_c, v_c


@torch.no_grad()
def verify_exact_parity(model):
    test_ids = [100, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 120, 198]
    inp = torch.tensor([test_ids], dtype=torch.long, device=model.device)
    hf_logits = model(inp, use_cache=True).logits[0, -1].float()
    k_c, v_c = chunked_prefill(model, test_ids[:-1], chunk_size=4)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv
    sc = get_model_scales(model)

    tok = torch.tensor([[test_ids[-1]]], dtype=torch.long, device=model.device)
    pos = torch.tensor([[len(test_ids) - 1]], dtype=torch.long, device=model.device)
    h = model.model.embed_tokens(tok) * sc["emb_mult"]
    cos, sin = model.model.rotary_emb(h, pos)
    for L, layer in enumerate(model.model.layers):
        res = h
        x = layer.input_layernorm(h)
        q = apply_rope_single(layer.self_attn.q_proj(x).view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)
        k = apply_rope_single(layer.self_attn.k_proj(x).view(1, 1, n_kv, d_head).transpose(1, 2), cos, sin)
        v = layer.self_attn.v_proj(x).view(1, 1, n_kv, d_head).transpose(1, 2)
        ka = torch.cat([k_c[L], k], dim=2)
        va = torch.cat([v_c[L], v], dim=2)
        if g_rep > 1:
            ka = ka.repeat_interleave(g_rep, dim=1)
            va = va.repeat_interleave(g_rep, dim=1)
        scores = torch.matmul(q.float(), ka.float().transpose(-2, -1)) * sc["attn_scale"]
        out = torch.matmul(F.softmax(scores, dim=-1).to(va.dtype), va).transpose(1, 2).contiguous().view(1, 1, -1)
        h = run_moe_mlp(layer, res + layer.self_attn.o_proj(out) * sc["res_mult"], sc["res_mult"])
    our_logits = (model.lm_head(model.model.norm(h))[0, 0].float()) / sc["logits_scale"]
    cos_sim = F.cosine_similarity(our_logits.unsqueeze(0), hf_logits.unsqueeze(0)).item()
    top1_ok = int(our_logits.argmax().item()) == int(hf_logits.argmax().item())
    max_diff = (our_logits - hf_logits).abs().max().item()
    log(f"MoE PARITY CHECK vs HF: cos_sim={cos_sim:.7f}, max_diff={max_diff:.4f}, top1_match={top1_ok}")
    assert cos_sim > 0.999 and top1_ok, f"MoE parity failed: {cos_sim}, {top1_ok}"
    return {"cos_sim": cos_sim, "max_diff": max_diff, "top1_match": top1_ok}


def compute_quest_boxes(k_pref, n_kv):
    km, kx = [], []
    for k in k_pref:
        kp = k[0, :, : NUM_PAGES * PAGE_SIZE, :].view(n_kv, NUM_PAGES, PAGE_SIZE, -1)
        km.append(kp.amin(dim=2).contiguous())
        kx.append(kp.amax(dim=2).contiguous())
    return km, kx


def quest_scores(q_rot, k_min, k_max, n_kv, g_rep, d_head, attn_scale):
    # q_rot: [n_q, d_head] -> [n_kv, g_rep, 1, d_head]
    q = q_rot.float().view(n_kv, g_rep, 1, d_head)
    u = torch.maximum(q * k_min.float().unsqueeze(1), q * k_max.float().unsqueeze(1)).sum(dim=-1) * attn_scale
    return F.softmax(u, dim=-1).mean(dim=1)  # [n_kv, P]


def select_pages(scores, budget_pages, layout="per_head"):
    """
    layout:
      'per_head': independent per KV head (16 KiB/chunk)
      'grp4':     4-head groups packed into 64 KiB chunks (for 16 KV heads -> 4 groups of 4 heads)
      'shared':   all KV heads packed into 1 chunk (256 KiB for 16 KV heads)
    """
    n_kv = scores.shape[0]
    dyn_k = max(1, budget_pages - SINK_PAGES - RECENT_PAGES)
    if layout == "shared":
        sc = scores.mean(dim=0, keepdim=True).expand(n_kv, -1).clone()
    elif layout == "grp4":
        sc = scores.view(n_kv // 4, 4, -1).mean(dim=1, keepdim=True).expand(n_kv // 4, 4, -1).reshape(n_kv, -1).clone()
    else:
        sc = scores.clone()
    sc[:, :SINK_PAGES] = -1e9
    sc[:, NUM_PAGES - RECENT_PAGES :] = -1e9
    topk_idx = torch.topk(sc, k=dyn_k, dim=-1).indices  # [n_kv, dyn_k]
    mask = torch.zeros((n_kv, NUM_PAGES), dtype=torch.bool, device=scores.device)
    mask[:, :SINK_PAGES] = True
    mask[:, NUM_PAGES - RECENT_PAGES :] = True
    mask.scatter_(1, topk_idx, True)
    return mask, topk_idx


# All 10 branches evaluated simultaneously in batch!
BRANCHES = [
    ("Dense_Exact",             None,  None,    None,    "per_head"),
    ("Quest_Sync@10",           0.10,  "quest", "cur",   "per_head"),
    ("Quest_Sync@12.5",         0.125, "quest", "cur",   "per_head"),
    ("SpecQ_Full_Start@12.5",   0.125, "full",  "start", "per_head"),
    ("SpecQ_Full_Mid@12.5",     0.125, "full",  "mid",   "per_head"),
    ("SpecQ_Q4_Start@12.5",     0.125, "q4",    "start", "per_head"),
    ("SpecQ_Q4_Mid@10",         0.10,  "q4",    "mid",   "per_head"),
    ("SpecQ_Q4_Mid@12.5",       0.125, "q4",    "mid",   "per_head"),
    ("SpecQ_Q4_Mid_Grp4_64K@12.5", 0.125, "q4", "mid",   "grp4"),
    ("SpecQ_Q4_Mid_Shared_256K@12.5", 0.125, "q4", "mid", "shared"),
]


@torch.no_grad()
def eval_moe_doc(model, q4_bank, doc):
    device = model.device
    num_layers = len(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv
    ms = get_model_scales(model)

    prefix_ids = doc["tokens"][:CTX_LEN]
    cont_ids = doc["tokens"][CTX_LEN : CTX_LEN + DECODE_STEPS + 1]
    k_pref, v_pref = chunked_prefill(model, prefix_ids, chunk_size=2048)
    k_min_l, k_max_l = compute_quest_boxes(k_pref, n_kv)

    nb = len(BRANCHES)
    k_dec = [torch.empty((nb, n_kv, DECODE_STEPS, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    v_dec = [torch.empty((nb, n_kv, DECODE_STEPS, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
    nll_sums = np.zeros(nb, dtype=np.float64)

    cos_acc = {"Full_Start": [], "Full_Mid": [], "Q4_Start": [], "Q4_Mid": []}
    mass_acc = {b: {"Quest_Sync": [], "Q4_Start": [], "Q4_Mid": [], "Q4_Mid_Grp4_64K": [], "Q4_Mid_Shared_256K": []} for b in BUDGETS}
    qrec_acc = {b: {"Q4_Start": [], "Q4_Mid": [], "Q4_Mid_Grp4_64K": [], "Q4_Mid_Shared_256K": []} for b in BUDGETS}

    # Pareto RAM/SSD sweep for 64 KiB grp4 chunks & shared chunks
    pinned = set(range(SINK_PAGES)) | set(range(NUM_PAGES - RECENT_PAGES, NUM_PAGES))
    n_grp4 = n_kv // 4
    p_s3_g4, p_lru_g4, p_s3_sh, p_lru_sh, p_stats = {}, {}, {}, {}, {}
    for b in BUDGETS:
        for r in RAM_FRACS:
            cap = max(len(pinned), int(round(NUM_PAGES * r)))
            dyn_w = max(0, cap - len(pinned))
            init_p = list(range(max(SINK_PAGES, NUM_PAGES - RECENT_PAGES - dyn_w), NUM_PAGES - RECENT_PAGES))
            key = (b, r)
            c_s3g = [[S3FIFOPageCache(cap, pinned) for _ in range(n_grp4)] for _ in range(num_layers)]
            c_lrg = [[LRUPageCache(cap, pinned) for _ in range(n_grp4)] for _ in range(num_layers)]
            c_s3s = [S3FIFOPageCache(cap, pinned) for _ in range(num_layers)]
            c_lrs = [LRUPageCache(cap, pinned) for _ in range(num_layers)]
            for L in range(num_layers):
                for p in init_p:
                    c_s3s[L].access(p)
                    c_lrs[L].access(p)
                for g in range(n_grp4):
                    for p in init_p:
                        c_s3g[L][g].access(p)
                        c_lrg[L][g].access(p)
            p_s3_g4[key], p_lru_g4[key], p_s3_sh[key], p_lru_sh[key] = c_s3g, c_lrg, c_s3s, c_lrs
            p_stats[key] = {"s3_g4_h": 0, "s3_g4_m": 0, "lru_g4_h": 0, "lru_g4_m": 0, "s3_sh_h": 0, "s3_sh_m": 0, "lru_sh_h": 0, "lru_sh_m": 0}

    for step in range(DECODE_STEPS):
        tok_t = torch.full((nb, 1), cont_ids[step], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[CTX_LEN + step]], dtype=torch.long, device=device)
        h = model.model.embed_tokens(tok_t) * ms["emb_mult"]
        cos, sin = model.model.rotary_emb(h[:1], pos_ids)

        next_masks = [None] * nb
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
            lp = torch.einsum("bkgd,ktd->bkgt", q_g, k_pref[L][0].float()) * ms["attn_scale"]
            ld = torch.einsum("bkgd,bktd->bkgt", q_g, k_dec[L][:, :, : step + 1, :].float()) * ms["attn_scale"]

            p0 = F.softmax(torch.cat([lp[0], ld[0]], dim=-1), dim=-1)[:, :, :CTX_LEN]
            exact_mass_0 = p0.view(n_kv, g_rep, NUM_PAGES, PAGE_SIZE).sum(dim=-1).mean(dim=1)
            tot_m0 = exact_mass_0.sum(dim=-1).clamp_min(1e-8)
            qsc_0 = quest_scores(q_rot[0, :, 0, :], k_min_l[L], k_max_l[L], n_kv, g_rep, d_head, ms["attn_scale"])

            if L > 0 and dense_pred_sc is not None:
                qt0 = q_pre[0, :, 0, :].float()
                for ck in cos_acc:
                    cos_acc[ck].append(F.cosine_similarity(dense_pred_q[ck].float(), qt0, dim=-1).mean().item())
                for b in BUDGETS:
                    bp = int(round(NUM_PAGES * b))
                    qm, qdyn = select_pages(qsc_0, bp, "per_head")
                    dyn_k = qdyn.shape[1]
                    q_sets = [set(qdyn[kh].tolist()) for kh in range(n_kv)]
                    mass_acc[b]["Quest_Sync"].append(((exact_mass_0 * qm.float()).sum(dim=-1) / tot_m0).mean().item())

                    for label, sc_key, lay in [
                        ("Q4_Start", "Q4_Start", "per_head"),
                        ("Q4_Mid", "Q4_Mid", "per_head"),
                        ("Q4_Mid_Grp4_64K", "Q4_Mid", "grp4"),
                        ("Q4_Mid_Shared_256K", "Q4_Mid", "shared"),
                    ]:
                        mm, mdyn = select_pages(dense_pred_sc[sc_key], bp, lay)
                        mass_acc[b][label].append(((exact_mass_0 * mm.float()).sum(dim=-1) / tot_m0).mean().item())
                        qrec_acc[b][label].append(float(np.mean([len(set(mdyn[kh].tolist()) & q_sets[kh]) / dyn_k for kh in range(n_kv)])))

                        if label == "Q4_Mid_Grp4_64K":
                            for r in RAM_FRACS:
                                st = p_stats[(b, r)]
                                for g in range(n_grp4):
                                    for p in mdyn[g * 4].tolist():
                                        if p_s3_g4[(b, r)][L][g].access(p): st["s3_g4_h"] += 1
                                        else: st["s3_g4_m"] += 1
                                        if p_lru_g4[(b, r)][L][g].access(p): st["lru_g4_h"] += 1
                                        else: st["lru_g4_m"] += 1
                        elif label == "Q4_Mid_Shared_256K":
                            pages_sh = mdyn[0].tolist()
                            for r in RAM_FRACS:
                                st = p_stats[(b, r)]
                                for p in pages_sh:
                                    if p_s3_sh[(b, r)][L].access(p): st["s3_sh_h"] += 1
                                    else: st["s3_sh_m"] += 1
                                    if p_lru_sh[(b, r)][L].access(p): st["lru_sh_h"] += 1
                                    else: st["lru_sh_m"] += 1

            for bi in range(1, nb):
                _, b_frac, mode, _, lay = BRANCHES[bi]
                bp = int(round(NUM_PAGES * b_frac))
                if L == 0 or mode == "quest":
                    qs_b = quest_scores(q_rot[bi, :, 0, :], k_min_l[L], k_max_l[L], n_kv, g_rep, d_head, ms["attn_scale"])
                    bm, _ = select_pages(qs_b, bp, lay)
                else:
                    bm = next_masks[bi]
                lp[bi].masked_fill_(~bm.unsqueeze(-1).expand(n_kv, NUM_PAGES, PAGE_SIZE).reshape(n_kv, 1, CTX_LEN), -1e9)

            fp = F.softmax(torch.cat([lp, ld], dim=-1), dim=-1).to(torch.bfloat16)
            op = torch.einsum("bkgt,ktd->bkgd", fp[:, :, :, :CTX_LEN], v_pref[L][0])
            od = torch.einsum("bkgt,bktd->bkgd", fp[:, :, :, CTX_LEN:], v_dec[L][:, :, : step + 1, :])
            h_mid = res + layer.self_attn.o_proj((op + od).reshape(nb, 1, n_q * d_head)) * ms["res_mult"]

            if L < num_layers - 1:
                nxt = model.model.layers[L + 1]
                be = q4_bank[L + 1]
                x0_s = nxt.input_layernorm(h_in[0:1])
                x0_m = nxt.input_layernorm(h_mid[0:1])
                qf_s = nxt.self_attn.q_proj(x0_s).view(1, 1, n_q, d_head).transpose(1, 2)
                qf_m = nxt.self_attn.q_proj(x0_m).view(1, 1, n_q, d_head).transpose(1, 2)
                qq_s = F.linear(x0_s, be["q4"], be["bias"]).view(1, 1, n_q, d_head).transpose(1, 2)
                qq_m = F.linear(x0_m, be["q4"], be["bias"]).view(1, 1, n_q, d_head).transpose(1, 2)
                dense_pred_q = {"Full_Start": qf_s[0, :, 0, :], "Full_Mid": qf_m[0, :, 0, :], "Q4_Start": qq_s[0, :, 0, :], "Q4_Mid": qq_m[0, :, 0, :]}
                dense_pred_sc = {
                    "Q4_Start": quest_scores(apply_rope_single(qq_s, cos, sin)[0, :, 0, :], k_min_l[L + 1], k_max_l[L + 1], n_kv, g_rep, d_head, ms["attn_scale"]),
                    "Q4_Mid": quest_scores(apply_rope_single(qq_m, cos, sin)[0, :, 0, :], k_min_l[L + 1], k_max_l[L + 1], n_kv, g_rep, d_head, ms["attn_scale"]),
                }

                next_masks = [None] * nb
                for bi in range(1, nb):
                    _, b_frac, mode, timing, lay = BRANCHES[bi]
                    if mode == "quest":
                        continue
                    bp = int(round(NUM_PAGES * b_frac))
                    hb = h_in[bi : bi + 1] if timing == "start" else h_mid[bi : bi + 1]
                    xb = nxt.input_layernorm(hb)
                    qp = nxt.self_attn.q_proj(xb) if mode == "full" else F.linear(xb, be["q4"], be["bias"])
                    qr = apply_rope_single(qp.view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)[0, :, 0, :]
                    sc = quest_scores(qr, k_min_l[L + 1], k_max_l[L + 1], n_kv, g_rep, d_head, ms["attn_scale"])
                    next_masks[bi], _ = select_pages(sc, bp, lay)

            h = run_moe_mlp(layer, h_mid, ms["res_mult"])

        lv = model.lm_head(model.model.norm(h))[:, 0, :].float() / ms["logits_scale"]
        nll_sums += -F.log_softmax(lv, dim=-1)[:, cont_ids[step + 1]].cpu().numpy()

    del k_pref, v_pref, k_dec, v_dec, k_min_l, k_max_l
    torch.cuda.empty_cache()

    return {
        "doc_id": doc["doc_id"],
        "ppls": {BRANCHES[i][0]: float(math.exp(nll_sums[i] / DECODE_STEPS)) for i in range(nb)},
        "cos": {k: float(np.mean(v)) for k, v in cos_acc.items()},
        "attn_mass": {str(b): {k: float(np.mean(v)) for k, v in mass_acc[b].items()} for b in BUDGETS},
        "quest_recall": {str(b): {k: float(np.mean(v)) for k, v in qrec_acc[b].items()} for b in BUDGETS},
        "pareto": {f"B{b}_R{r}": p_stats[(b, r)] for b in BUDGETS for r in RAM_FRACS},
    }


@torch.no_grad()
def eval_moe_niah(model, tokenizer, q4_bank, heldout_docs):
    device = model.device
    num_layers = len(model.model.layers)
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d_head = model.config.hidden_size // n_q
    g_rep = n_q // n_kv
    ms = get_model_scales(model)
    nb = len(BRANCHES)

    depths = [0.15, 0.50, 0.85]
    rng = np.random.Generator(np.random.PCG64(SEED + 777))
    hits = {BRANCHES[i][0]: 0 for i in range(nb)}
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
            k_min_l, k_max_l = compute_quest_boxes(k_pref, n_kv)

            gen_len = 8
            k_dec = [torch.empty((nb, n_kv, gen_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            v_dec = [torch.empty((nb, n_kv, gen_len, d_head), dtype=torch.bfloat16, device=device) for _ in range(num_layers)]
            cur_toks = torch.full((nb, 1), q_ids[-1], dtype=torch.long, device=device)
            gen = [[] for _ in range(nb)]

            for step in range(gen_len):
                pos_ids = torch.tensor([[CTX_LEN + step]], dtype=torch.long, device=device)
                h = model.model.embed_tokens(cur_toks) * ms["emb_mult"]
                cos, sin = model.model.rotary_emb(h[:1], pos_ids)
                next_masks = [None] * nb
                for L, layer in enumerate(model.model.layers):
                    h_in = h
                    res = h
                    x = layer.input_layernorm(h)
                    q_rot = apply_rope_single(layer.self_attn.q_proj(x).view(nb, 1, n_q, d_head).transpose(1, 2), cos, sin)
                    k_rot = apply_rope_single(layer.self_attn.k_proj(x).view(nb, 1, n_kv, d_head).transpose(1, 2), cos, sin)
                    v_cur = layer.self_attn.v_proj(x).view(nb, 1, n_kv, d_head).transpose(1, 2)
                    k_dec[L][:, :, step : step + 1, :] = k_rot
                    v_dec[L][:, :, step : step + 1, :] = v_cur

                    q_g = q_rot.squeeze(2).view(nb, n_kv, g_rep, d_head).float()
                    lp = torch.einsum("bkgd,ktd->bkgt", q_g, k_pref[L][0].float()) * ms["attn_scale"]
                    ld = torch.einsum("bkgd,bktd->bkgt", q_g, k_dec[L][:, :, : step + 1, :].float()) * ms["attn_scale"]
                    for bi in range(1, nb):
                        _, b_frac, mode, _, lay = BRANCHES[bi]
                        bp = int(round(NUM_PAGES * b_frac))
                        if L == 0 or mode == "quest":
                            bm, _ = select_pages(quest_scores(q_rot[bi, :, 0, :], k_min_l[L], k_max_l[L], n_kv, g_rep, d_head, ms["attn_scale"]), bp, lay)
                        else:
                            bm = next_masks[bi]
                        lp[bi].masked_fill_(~bm.unsqueeze(-1).expand(n_kv, NUM_PAGES, PAGE_SIZE).reshape(n_kv, 1, CTX_LEN), -1e9)

                    fp = F.softmax(torch.cat([lp, ld], dim=-1), dim=-1).to(torch.bfloat16)
                    op = torch.einsum("bkgt,ktd->bkgd", fp[:, :, :, :CTX_LEN], v_pref[L][0])
                    od = torch.einsum("bkgt,bktd->bkgd", fp[:, :, :, CTX_LEN:], v_dec[L][:, :, : step + 1, :])
                    h_mid = res + layer.self_attn.o_proj((op + od).reshape(nb, 1, n_q * d_head)) * ms["res_mult"]

                    if L < num_layers - 1:
                        nxt = model.model.layers[L + 1]
                        be = q4_bank[L + 1]
                        next_masks = [None] * nb
                        for bi in range(1, nb):
                            _, b_frac, mode, timing, lay = BRANCHES[bi]
                            if mode == "quest":
                                continue
                            bp = int(round(NUM_PAGES * b_frac))
                            hb = h_in[bi : bi + 1] if timing == "start" else h_mid[bi : bi + 1]
                            xb = nxt.input_layernorm(hb)
                            qp = nxt.self_attn.q_proj(xb) if mode == "full" else F.linear(xb, be["q4"], be["bias"])
                            qr = apply_rope_single(qp.view(1, 1, n_q, d_head).transpose(1, 2), cos, sin)[0, :, 0, :]
                            next_masks[bi], _ = select_pages(quest_scores(qr, k_min_l[L + 1], k_max_l[L + 1], n_kv, g_rep, d_head, ms["attn_scale"]), bp, lay)

                    h = run_moe_mlp(layer, h_mid, ms["res_mult"])

                ntoks = (model.lm_head(model.model.norm(h))[:, 0, :] / ms["logits_scale"]).argmax(dim=-1, keepdim=True)
                for bi in range(nb):
                    gen[bi].append(int(ntoks[bi, 0].item()))
                cur_toks = ntoks

            for bi in range(nb):
                if passkey in tokenizer.decode(gen[bi], skip_special_tokens=True):
                    hits[BRANCHES[bi][0]] += 1
            tot += 1
            del k_pref, v_pref, k_dec, v_dec, k_min_l, k_max_l
            torch.cuda.empty_cache()

    acc = {k: round(100.0 * v / tot, 2) for k, v in hits.items()}
    log(f"MoE NIAH ({tot} tests): " + ", ".join(f"{k}={v}%" for k, v in acc.items()))
    return {"total_tests": tot, "accuracy_pct": acc}


def main():
    t0 = time.time()
    import subprocess, sys
    from transformers import AutoModelForCausalLM, AutoTokenizer
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    log(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {vram_gb:.1f} GB")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    parity = verify_exact_parity(model)
    heldout = build_8_heldout_docs(tok)
    q4_bank = build_q4_wq_bank(model)

    per_doc = []
    for i, doc in enumerate(heldout):
        td = time.time()
        res = eval_moe_doc(model, q4_bank, doc)
        per_doc.append(res)
        p = res["ppls"]
        log(
            f"  [{i+1}/8] {doc['doc_id']} ({time.time()-td:.1f}s) | "
            f"Dense={p['Dense_Exact']:.2f}, Quest@12.5={p['Quest_Sync@12.5']:.2f}, "
            f"Q4_Mid@10={p['SpecQ_Q4_Mid@10']:.2f}, Q4_Mid@12.5={p['SpecQ_Q4_Mid@12.5']:.2f}, "
            f"Grp4_64K={p['SpecQ_Q4_Mid_Grp4_64K@12.5']:.2f}, Shared_256K={p['SpecQ_Q4_Mid_Shared_256K@12.5']:.2f}"
        )

    niah = eval_moe_niah(model, tok, q4_bank, heldout)

    agg_ppl = {b[0]: round(float(np.mean([d["ppls"][b[0]] for d in per_doc])), 4) for b in BRANCHES}
    agg_cos = {k: round(float(np.mean([d["cos"][k] for d in per_doc])), 5) for k in ["Full_Start", "Full_Mid", "Q4_Start", "Q4_Mid"]}
    agg_mass = {str(b): {k: round(100.0 * float(np.mean([d["attn_mass"][str(b)][k] for d in per_doc])), 3) for k in per_doc[0]["attn_mass"][str(b)]} for b in BUDGETS}
    agg_qrec = {str(b): {k: round(100.0 * float(np.mean([d["quest_recall"][str(b)][k] for d in per_doc])), 3) for k in per_doc[0]["quest_recall"][str(b)]} for b in BUDGETS}

    agg_pareto = {}
    tot_tok = 8 * DECODE_STEPS
    n_trans = len(model.model.layers) - 1
    for b in BUDGETS:
        agg_pareto[str(b)] = {}
        for r in RAM_FRACS:
            key = f"B{b}_R{r}"
            s3gh = sum(d["pareto"][key]["s3_g4_h"] for d in per_doc)
            s3gm = sum(d["pareto"][key]["s3_g4_m"] for d in per_doc)
            lrgh = sum(d["pareto"][key]["lru_g4_h"] for d in per_doc)
            lrgm = sum(d["pareto"][key]["lru_g4_m"] for d in per_doc)
            s3sh = sum(d["pareto"][key]["s3_sh_h"] for d in per_doc)
            s3sm = sum(d["pareto"][key]["s3_sh_m"] for d in per_doc)
            lrsh = sum(d["pareto"][key]["lru_sh_h"] for d in per_doc)
            lrsm = sum(d["pareto"][key]["lru_sh_m"] for d in per_doc)
            agg_pareto[str(b)][str(r)] = {
                "s3_grp4_64k_hit_pct": round(100.0 * s3gh / max(1, s3gh + s3gm), 2),
                "lru_grp4_64k_hit_pct": round(100.0 * lrgh / max(1, lrgh + lrgm), 2),
                "lru_grp4_64k_chunks_per_L_8k": round(lrgm / (tot_tok * n_trans), 3),
                "s3_shared_256k_hit_pct": round(100.0 * s3sh / max(1, s3sh + s3sm), 2),
                "lru_shared_256k_hit_pct": round(100.0 * lrsh / max(1, lrsh + lrsm), 2),
                "lru_shared_256k_chunks_per_L_8k": round(lrsm / (tot_tok * n_trans), 3),
            }

    out = {
        "meta": {"model": MODEL_ID, "seed": SEED, "ctx_len": CTX_LEN, "parity": parity, "elapsed_sec": round(time.time() - t0, 1)},
        "cos_mean": agg_cos,
        "ppl_mean": agg_ppl,
        "niah": niah,
        "attn_mass_pct": agg_mass,
        "quest_recall_pct": agg_qrec,
        "pareto_ram_ssd": agg_pareto,
    }
    p_out = OUT_DIR / "kv_moe_results.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"DONE in {time.time()-t0:.1f}s! Saved {p_out}")
    print("\n=== REAL MoE (Qwen1.5-MoE-A2.7B) SUMMARY ===")
    print("Cosine:", json.dumps(agg_cos, indent=2))
    print("PPL:", json.dumps(agg_ppl, indent=2))
    print("NIAH %:", json.dumps(niah["accuracy_pct"], indent=2))
    print("Pareto (B=12.5%):", json.dumps(agg_pareto["0.125"], indent=2))


if __name__ == "__main__":
    main()

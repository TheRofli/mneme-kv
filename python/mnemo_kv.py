"""
mnemo_kv.py — Zero-dependency Python ctypes binding for the C++20 mnemo-kv DLL.
Works seamlessly with NumPy arrays and PyTorch CPU tensors.
"""
import ctypes
from pathlib import Path
import numpy as np

WQ_FP32 = 0
WQ_Q4_0 = 1
WQ_Q8_0 = 2

EVICT_AUTO = 0
EVICT_LRU = 1
EVICT_S3FIFO = 2

QUANT_FP16 = 0
QUANT_Q8_0 = 1
QUANT_K8V4 = 2


class MnemoKVConfig(ctypes.Structure):
    _fields_ = [
        ("num_layers", ctypes.c_int32),
        ("num_q_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("page_tokens", ctypes.c_int32),
        ("max_seq_len", ctypes.c_int32),
        ("head_group_size", ctypes.c_int32),
        ("attn_budget_frac", ctypes.c_float),
        ("sink_pages", ctypes.c_int32),
        ("recent_pages", ctypes.c_int32),
        ("ram_fraction", ctypes.c_float),
        ("eviction_mode", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("rope_theta", ctypes.c_float),
        ("nvme_slab_path", ctypes.c_char_p),
        ("quest_alpha", ctypes.c_float),
        ("enable_successor_cofetch", ctypes.c_int32),
        ("enable_cross_step_prefetch", ctypes.c_int32),
        ("kv_quant_mode", ctypes.c_int32),
        ("adaptive_top_p", ctypes.c_float),
        ("min_budget_frac", ctypes.c_float),
        ("step_reuse_interval", ctypes.c_int32),
        ("max_budget_pages", ctypes.c_int32),
        ("min_budget_pages", ctypes.c_int32),
        ("max_ram_pages", ctypes.c_int32),
        ("enable_hierarchical_quest", ctypes.c_int32),
        ("reuse_cosine_thresh", ctypes.c_float),
        ("coverage_target", ctypes.c_float),
        ("expand_max_pages", ctypes.c_int32),
        ("reuse_min_head_cosine", ctypes.c_float),
    ]


class MnemoKVStats(ctypes.Structure):
    _fields_ = [
        ("total_page_requests", ctypes.c_uint64),
        ("ram_hits", ctypes.c_uint64),
        ("async_prefetch_hits", ctypes.c_uint64),
        ("sync_ssd_reads", ctypes.c_uint64),
        ("total_ssd_reads", ctypes.c_uint64),
        ("total_ssd_writes", ctypes.c_uint64),
        ("ssd_bytes_read", ctypes.c_uint64),
        ("ssd_bytes_written", ctypes.c_uint64),
        ("total_specq_ms", ctypes.c_double),
        ("total_attend_ms", ctypes.c_double),
        ("total_io_wait_ms", ctypes.c_double),
        ("active_eviction_policy", ctypes.c_int32),
        ("coverage_expansions", ctypes.c_uint64),
        ("coverage_warnings", ctypes.c_uint64),
        ("last_uncovered_mass_mean", ctypes.c_double),
        ("last_uncovered_mass_worst", ctypes.c_double),
        ("avg_selected_pages", ctypes.c_double),
    ]


def _load_dll(dll_path=None):
    if dll_path is None:
        here = Path(__file__).resolve().parent.parent
        candidates = [
            here / "bin" / "mnemo_kv.dll",                 # the release zip
            here / "build" / "Release" / "mnemo_kv.dll",
            here / "build" / "mnemo_kv.dll",
            here / "build" / "libmnemo_kv.so",
        ]
        for c in candidates:
            if c.exists():
                dll_path = str(c)
                break
        if dll_path is None:
            raise FileNotFoundError(f"mnemo_kv shared library not found in {candidates}")
    lib = ctypes.CDLL(str(dll_path))
    lib.mnemo_kv_default_config.argtypes = [ctypes.POINTER(MnemoKVConfig)]
    lib.mnemo_kv_create.argtypes = [ctypes.POINTER(MnemoKVConfig)]
    lib.mnemo_kv_create.restype = ctypes.c_void_p
    lib.mnemo_kv_destroy.argtypes = [ctypes.c_void_p]
    lib.mnemo_kv_reset.argtypes = [ctypes.c_void_p]
    lib.mnemo_kv_append_token_fp32.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
    ]
    lib.mnemo_kv_append_token_fp32.restype = ctypes.c_int
    lib.mnemo_kv_append_token_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16)
    ]
    lib.mnemo_kv_append_token_fp16.restype = ctypes.c_int
    lib.mnemo_kv_prefetch_next_mid.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_void_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.mnemo_kv_prefetch_next_mid.restype = ctypes.c_int
    lib.mnemo_kv_attend_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32
    ]
    lib.mnemo_kv_attend_layer.restype = ctypes.c_int
    lib.mnemo_kv_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(MnemoKVStats)]
    lib.mnemo_kv_seq_len.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mnemo_kv_seq_len.restype = ctypes.c_int32
    lib.mnemo_kv_quantized_bytes.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.mnemo_kv_quantized_bytes.restype = ctypes.c_size_t
    lib.mnemo_kv_quantize_wq.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p
    ]
    lib.mnemo_kv_quantize_wq.restype = ctypes.c_int
    return lib


class MnemoKVCache:
    def __init__(
        self,
        num_layers=28,
        num_q_heads=28,
        num_kv_heads=4,
        head_dim=128,
        max_seq_len=131072,
        attn_budget_frac=0.125,
        ram_fraction=0.20,
        nvme_slab_path=None,
        head_group_size=4,
        num_threads=0,
        rope_theta=1000000.0,
        kv_quant_mode=QUANT_K8V4,
        adaptive_top_p=0.0,
        step_reuse_interval=1,
        max_budget_pages=0,
        min_budget_pages=0,
        max_ram_pages=0,
        enable_hierarchical_quest=1,
        reuse_cosine_thresh=0.0,
        dll_path=None,
    ):
        self._lib = _load_dll(dll_path)
        self.cfg = MnemoKVConfig()
        self._lib.mnemo_kv_default_config(ctypes.byref(self.cfg))
        self.cfg.num_layers = num_layers
        self.cfg.num_q_heads = num_q_heads
        self.cfg.num_kv_heads = num_kv_heads
        self.cfg.head_dim = head_dim
        self.cfg.max_seq_len = max_seq_len
        self.cfg.head_group_size = head_group_size
        self.cfg.attn_budget_frac = attn_budget_frac
        self.cfg.ram_fraction = ram_fraction
        self.cfg.num_threads = num_threads
        self.cfg.rope_theta = rope_theta
        self.cfg.kv_quant_mode = kv_quant_mode
        self.cfg.adaptive_top_p = adaptive_top_p
        self.cfg.step_reuse_interval = step_reuse_interval
        self.cfg.max_budget_pages = max_budget_pages
        self.cfg.min_budget_pages = min_budget_pages
        self.cfg.max_ram_pages = max_ram_pages
        self.cfg.enable_hierarchical_quest = int(enable_hierarchical_quest)
        self.cfg.reuse_cosine_thresh = reuse_cosine_thresh
        self._slab_bytes = nvme_slab_path.encode("utf-8") if nvme_slab_path else None
        self.cfg.nvme_slab_path = self._slab_bytes

        self._h = self._lib.mnemo_kv_create(ctypes.byref(self.cfg))
        if not self._h:
            raise RuntimeError("mnemo_kv_create failed (check dimensions and NVMe path)")
        self.hidden_size = num_q_heads * head_dim

    def close(self):
        if getattr(self, "_h", None):
            self._lib.mnemo_kv_destroy(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def quantize_wq(self, wq_fp32: np.ndarray, wq_type: int = WQ_Q4_0) -> np.ndarray:
        w = np.ascontiguousarray(wq_fp32, dtype=np.float32)
        rows, cols = w.shape
        nbytes = self._lib.mnemo_kv_quantized_bytes(rows, cols, wq_type)
        buf = np.empty(nbytes, dtype=np.uint8)
        rc = self._lib.mnemo_kv_quantize_wq(
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, wq_type, buf.ctypes.data
        )
        if rc != 0:
            raise RuntimeError(f"mnemo_kv_quantize_wq failed: {rc}")
        return buf

    def append_token(self, layer: int, k: np.ndarray, v: np.ndarray):
        if k.dtype == np.float16 and v.dtype == np.float16:
            k16 = np.ascontiguousarray(k.view(np.uint16))
            v16 = np.ascontiguousarray(v.view(np.uint16))
            rc = self._lib.mnemo_kv_append_token_fp16(
                self._h, layer,
                k16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                v16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
        else:
            k32 = np.ascontiguousarray(k, dtype=np.float32)
            v32 = np.ascontiguousarray(v, dtype=np.float32)
            rc = self._lib.mnemo_kv_append_token_fp32(
                self._h, layer,
                k32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        if rc != 0:
            raise RuntimeError(f"append_token failed: {rc}")

    def prefetch_next_mid(self, current_layer: int, h_mid: np.ndarray, pos: int, wq_buf: np.ndarray,
                          wq_type: int = WQ_Q4_0, rms_w_next: np.ndarray = None, rms_eps: float = 1e-6,
                          wq_bias: np.ndarray = None) -> int:
        hm = np.ascontiguousarray(h_mid, dtype=np.float32)
        rw_ptr = np.ascontiguousarray(rms_w_next, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rms_w_next is not None else None
        b_ptr = np.ascontiguousarray(wq_bias, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if wq_bias is not None else None
        wb = np.ascontiguousarray(wq_buf)
        return self._lib.mnemo_kv_prefetch_next_mid(
            self._h, current_layer, hm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pos, rw_ptr, rms_eps, wb.ctypes.data, wq_type, b_ptr
        )

    def attend(self, layer: int, q_rot: np.ndarray, dense_override: bool = False) -> np.ndarray:
        q = np.ascontiguousarray(q_rot, dtype=np.float32)
        out = np.empty(self.hidden_size, dtype=np.float32)
        rc = self._lib.mnemo_kv_attend_layer(
            self._h, layer, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(dense_override)
        )
        if rc != 0:
            raise RuntimeError(f"attend failed: {rc}")
        return out

    def stats(self) -> dict:
        s = MnemoKVStats()
        self._lib.mnemo_kv_get_stats(self._h, ctypes.byref(s))
        return {f[0]: getattr(s, f[0]) for f in MnemoKVStats._fields_}

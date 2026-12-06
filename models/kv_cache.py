"""3-Tier Paged Hierarchical KV Cache for sublinear 1M-4M token scaling."""

from __future__ import annotations

import math
from typing import Literal

import torch

from kernels.fp8_quant import (
    dequantize_k_block_int8_ref,
    dequantize_k_block_ref,
    dequantize_tensor_per_block_fp8,
    quantize_k_block_int8_ref,
    quantize_k_block_ref,
    quantize_kv_blocks_int8_triton,
    quantize_kv_blocks_triton,
    quantize_tensor_per_block_fp8,
    quantize_v_block_int8_ref,
    quantize_v_block_ref,
    ssa_paged_attention_fwd_triton,
    ssa_paged_attention_ref,
)
from models.config import SSAConfig


def resolve_kv_backend(
    config: SSAConfig,
    device: torch.device,
) -> Literal["unified_zero_copy", "offload_lossless", "evict_sublinear"]:
    """Auto-select optimal KV cache backend for discrete vs. unified-memory GPUs."""
    if config.kv_backend != "auto":
        return config.kv_backend
    if device.type != "cuda":
        return "unified_zero_copy"
    props = torch.cuda.get_device_properties(device)
    if getattr(props, "is_integrated", 0) or (props.major, props.minor) == (12, 1):
        return "unified_zero_copy"
    return "offload_lossless"


class SSAKVCache:
    """3-Tier Hierarchical Paged KV Cache with FP8 KIVI quantization and DuoAttention."""

    def __init__(
        self,
        config: SSAConfig,
        batch_size: int = 1,
        device: torch.device | str = "cuda",
        max_seq_len: int | None = None,
        num_layers: int | None = None,
        gpu_hot_blocks_per_head: int | None = None,
        allocate_landmarks: bool | None = None,
        duo_head_mask: torch.Tensor | None = None,
        pin_cpu_memory: bool = True,
        utility_decay: float = 0.95,
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.num_layers = config.num_hidden_layers if num_layers is None else num_layers
        self.h_kv = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.block_size = config.block_size
        self.blocks_per_sb = config.superblock_size // config.block_size
        self.utility_decay = utility_decay
        self.pin_cpu_memory = pin_cpu_memory and (self.device.type == "cuda")

        self.max_seq_len = config.max_context_length if max_seq_len is None else max_seq_len
        self.max_blks = math.ceil(self.max_seq_len / self.block_size)
        self.max_sblks = math.ceil(self.max_blks / self.blocks_per_sb)

        self.backend = resolve_kv_backend(config, self.device)
        self.is_fp8 = config.kv_dtype == "fp8"
        self.is_int8 = config.kv_dtype == "int8"
        self.is_quantized = self.is_fp8 or self.is_int8
        if config.kv_dtype == "int4":
            raise NotImplementedError("INT4 cold store is reserved for a later milestone; use fp8, int8, or bf16.")

        hot_cap = (
            config.gpu_hot_blocks_per_head
            if gpu_hot_blocks_per_head is None
            else gpu_hot_blocks_per_head
        )
        if self.backend == "unified_zero_copy" and gpu_hot_blocks_per_head is None:
            self.c_ret = self.max_blks
        else:
            self.c_ret = min(self.max_blks, hot_cap)
        self.c_stream = min(self.max_blks, config.n_sink_blocks + config.n_window_blocks + 2)

        # DuoAttention head-selective mapping: [L, H_kv]
        if duo_head_mask is None:
            self.duo_head_mask = torch.ones(
                (self.num_layers, self.h_kv), dtype=torch.bool, device=self.device
            )
        else:
            self.duo_head_mask = duo_head_mask.to(device=self.device, dtype=torch.bool)

        self.ret_head_map = torch.full(
            (self.num_layers, self.h_kv), -1, dtype=torch.int32
        )
        self.stream_head_map = torch.full(
            (self.num_layers, self.h_kv), -1, dtype=torch.int32
        )
        ret_idx = 0
        stream_idx = 0
        for l_idx in range(self.num_layers):
            for h_idx in range(self.h_kv):
                if bool(self.duo_head_mask[l_idx, h_idx].item()):
                    self.ret_head_map[l_idx, h_idx] = ret_idx
                    ret_idx += 1
                else:
                    self.stream_head_map[l_idx, h_idx] = stream_idx
                    stream_idx += 1
        self.num_ret_heads = ret_idx
        self.num_stream_heads = stream_idx

        self._ret_head_map_list: list[list[int]] = self.ret_head_map.tolist()
        self._slot_base_list: list[list[list[int]]] = []
        self._layer_ret_range: list[tuple[int, int] | None] = []
        for l_idx in range(self.num_layers):
            row = self._ret_head_map_list[l_idx]
            r0 = row[0]
            if r0 >= 0 and row == list(range(r0, r0 + self.h_kv)):
                self._layer_ret_range.append((r0, r0 + self.h_kv))
            else:
                self._layer_ret_range.append(None)

        self._is_direct_ret_map: bool = (
            self.backend == "unified_zero_copy" and self.c_ret == self.max_blks
        )

        # Assign contiguous GPU slot ranges per (layer, batch, h_kv)
        self._slot_base = torch.empty(
            (self.num_layers, self.batch_size, self.h_kv), dtype=torch.int32
        )
        self._slot_cap = torch.empty(
            (self.num_layers, self.batch_size, self.h_kv), dtype=torch.int32
        )
        self._free_slots: list[list[list[list[int]]]] = []
        cursor = 0
        for l_idx in range(self.num_layers):
            b_lists: list[list[list[int]]] = []
            for b_idx in range(self.batch_size):
                h_lists: list[list[int]] = []
                for h_idx in range(self.h_kv):
                    is_ret = self._ret_head_map_list[l_idx][h_idx] >= 0
                    cap = self.c_ret if is_ret else self.c_stream
                    self._slot_base[l_idx, b_idx, h_idx] = cursor
                    self._slot_cap[l_idx, b_idx, h_idx] = cap
                    # Stack: pop() returns lowest slot first (skip allocating Python lists on direct map)
                    if not self._is_direct_ret_map:
                        h_lists.append(list(range(cursor + cap - 1, cursor - 1, -1)))
                    else:
                        h_lists.append([])
                    cursor += cap
                b_lists.append(h_lists)
            self._free_slots.append(b_lists)
        self.total_gpu_slots = cursor
        self._slot_base_list = self._slot_base.tolist()
        self._slot_base_gpu = self._slot_base.to(device=self.device, dtype=torch.int32)

        # Tier 1: GPU Hot Pool
        pool_dtype = (
            torch.float8_e4m3fn
            if self.is_fp8
            else (torch.int8 if self.is_int8 else torch.bfloat16)
        )
        self.k_pool = torch.zeros(
            (self.total_gpu_slots, self.block_size, self.head_dim),
            device=self.device,
            dtype=pool_dtype,
        )
        self.v_pool = torch.zeros(
            (self.total_gpu_slots, self.block_size, self.head_dim),
            device=self.device,
            dtype=pool_dtype,
        )
        if self.is_quantized:
            scale_dt = torch.float32 if self.is_int8 else torch.bfloat16
            self.k_scales: torch.Tensor | None = torch.ones(
                (self.total_gpu_slots, self.head_dim), device=self.device, dtype=scale_dt
            )
            self.v_scales: torch.Tensor | None = torch.ones(
                (self.total_gpu_slots, self.block_size), device=self.device, dtype=scale_dt
            )
        else:
            self.k_scales = None
            self.v_scales = None

        if self.is_int8:
            self.k_zeros: torch.Tensor | None = torch.zeros(
                (self.total_gpu_slots, self.head_dim), device=self.device, dtype=torch.float32
            )
            self.v_zeros: torch.Tensor | None = torch.zeros(
                (self.total_gpu_slots, self.block_size), device=self.device, dtype=torch.float32
            )
        else:
            self.k_zeros = None
            self.v_zeros = None

        # Lossless bf16 active partial-tail staging buffer
        self.tail_k_buf = torch.zeros(
            (self.num_layers, self.batch_size, self.h_kv, self.block_size, self.head_dim),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.tail_v_buf = torch.zeros(
            (self.num_layers, self.batch_size, self.h_kv, self.block_size, self.head_dim),
            device=self.device,
            dtype=torch.bfloat16,
        )

        # Optional hybrid lossless BF16 sink + recent-window ring buffer when kv_dtype in ("fp8", "int8")
        self.bf16_recent_blocks = config.bf16_recent_blocks if self.is_quantized else 0
        self.bf16_sink_blocks = config.n_sink_blocks if self.bf16_recent_blocks > 0 else 0
        if self.bf16_recent_blocks > 0:
            self._bf16_slots_per_head = self.bf16_sink_blocks + self.bf16_recent_blocks
            total_bf16 = (
                self.num_layers * self.batch_size * self.h_kv * self._bf16_slots_per_head
            )
            self.bf16_k_pool: torch.Tensor | None = torch.zeros(
                (total_bf16, self.block_size, self.head_dim),
                device=self.device,
                dtype=torch.bfloat16,
            )
            self.bf16_v_pool: torch.Tensor | None = torch.zeros_like(self.bf16_k_pool)
            bf16_bases = (
                torch.arange(
                    self.num_layers * self.batch_size * self.h_kv,
                    device=self.device,
                    dtype=torch.int32,
                ).view(self.num_layers, self.batch_size, self.h_kv)
                * self._bf16_slots_per_head
            )
            self._bf16_base_gpu: torch.Tensor | None = bf16_bases
        else:
            self._bf16_slots_per_head = 0
            self.bf16_k_pool = None
            self.bf16_v_pool = None
            self._bf16_base_gpu = None

        # Tier 2: Always-GPU-resident 2-level routing index (Retrieval Heads only)
        self.allocate_landmarks = (
            (
                config.fusion_mode == "gated_tripath"
                or config.router_type == "hybrid_cmp"
                or self.backend == "evict_sublinear"
            )
            if allocate_landmarks is None
            else allocate_landmarks
        )
        idx_dtype = torch.float8_e4m3fn if self.is_fp8 else torch.bfloat16
        r_alloc = max(1, self.num_ret_heads)

        self.k_min = torch.zeros(
            (r_alloc, self.batch_size, self.max_blks, self.head_dim),
            device=self.device,
            dtype=idx_dtype,
        )
        self.k_max = torch.zeros(
            (r_alloc, self.batch_size, self.max_blks, self.head_dim),
            device=self.device,
            dtype=idx_dtype,
        )
        if self.is_fp8:
            self.k_min_scale: torch.Tensor | None = torch.ones(
                (r_alloc, self.batch_size, self.max_blks), device=self.device, dtype=torch.bfloat16
            )
            self.k_max_scale: torch.Tensor | None = torch.ones(
                (r_alloc, self.batch_size, self.max_blks), device=self.device, dtype=torch.bfloat16
            )
        else:
            self.k_min_scale = None
            self.k_max_scale = None

        self.k_min_0 = torch.full(
            (r_alloc, self.batch_size, self.max_sblks, self.head_dim),
            float("inf"),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.k_max_0 = torch.full(
            (r_alloc, self.batch_size, self.max_sblks, self.head_dim),
            float("-inf"),
            device=self.device,
            dtype=torch.bfloat16,
        )

        if self.allocate_landmarks:
            self.k_cmp: torch.Tensor | None = torch.zeros(
                (r_alloc, self.batch_size, self.max_blks, self.head_dim),
                device=self.device,
                dtype=idx_dtype,
            )
            self.v_cmp: torch.Tensor | None = torch.zeros(
                (r_alloc, self.batch_size, self.max_blks, self.head_dim),
                device=self.device,
                dtype=idx_dtype,
            )
            if self.is_fp8:
                self.k_cmp_scale: torch.Tensor | None = torch.ones(
                    (r_alloc, self.batch_size, self.max_blks),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                self.v_cmp_scale: torch.Tensor | None = torch.ones(
                    (r_alloc, self.batch_size, self.max_blks),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
            else:
                self.k_cmp_scale = None
                self.v_cmp_scale = None
        else:
            self.k_cmp = None
            self.v_cmp = None
            self.k_cmp_scale = None
            self.v_cmp_scale = None

        # Paging metadata
        self.gpu_block_table = torch.full(
            (r_alloc, self.batch_size, self.max_blks),
            -2,
            device=self.device,
            dtype=torch.int32,
        )
        self._host_block_table: torch.Tensor | None = (
            None
            if self._is_direct_ret_map
            else torch.full((r_alloc, self.batch_size, self.max_blks), -2, dtype=torch.int32)
        )
        self.block_utility = torch.zeros(
            (r_alloc, self.batch_size, self.max_blks),
            device=self.device,
            dtype=torch.float32,
        )
        self._resident_blocks: dict[tuple[int, int], set[int]] = (
            {}
            if self._is_direct_ret_map
            else {(r, b): set() for r in range(self.num_ret_heads) for b in range(self.batch_size)}
        )
        self._resident_mask: torch.Tensor | None = (
            None
            if self._is_direct_ret_map
            else torch.zeros(
                (r_alloc, self.batch_size, self.max_blks),
                device=self.device,
                dtype=torch.bool,
            )
        )
        self._seq_lens = [0] * self.num_layers

        # Tier 3: Cold store on pinned CPU RAM (offload_lossless only)
        self.copy_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self.cpu_k_pool: torch.Tensor | None = None
        self.cpu_v_pool: torch.Tensor | None = None
        self.cpu_k_scales: torch.Tensor | None = None
        self.cpu_v_scales: torch.Tensor | None = None
        self.cpu_k_zeros: torch.Tensor | None = None
        self.cpu_v_zeros: torch.Tensor | None = None
        self.cpu_block_table: torch.Tensor | None = None
        self._cpu_capacity = 0
        self._cpu_used = 0
        self._h2d_cap = 0
        self._h2d_k_buf: torch.Tensor | None = None
        self._h2d_v_buf: torch.Tensor | None = None
        self._h2d_ks_buf: torch.Tensor | None = None
        self._h2d_vs_buf: torch.Tensor | None = None
        self._h2d_kz_buf: torch.Tensor | None = None
        self._h2d_vz_buf: torch.Tensor | None = None
        self._h2d_event: torch.cuda.Event | None = None
        if self.backend == "offload_lossless" and self.num_ret_heads > 0:
            self.cpu_block_table = torch.full(
                (self.num_ret_heads, self.batch_size, self.max_blks),
                -1,
                dtype=torch.int32,
            )

        self.stats = {"allocs": 0, "evictions": 0, "offloads": 0, "reloads": 0}

    def seq_len(self, layer_idx: int) -> int:
        return self._seq_lens[layer_idx]

    def num_blocks(self, layer_idx: int) -> int:
        return math.ceil(self._seq_lens[layer_idx] / self.block_size)

    def _alloc_cpu_tensor(
        self, shape: tuple[int, ...], dtype: torch.dtype, *, pinned: bool | None = None
    ) -> torch.Tensor:
        use_pin = self.pin_cpu_memory if pinned is None else (pinned and self.pin_cpu_memory)
        if use_pin:
            try:
                return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                pass
        return torch.empty(shape, dtype=dtype, device="cpu")

    def _ensure_cpu_capacity(self, needed: int) -> None:
        if needed <= self._cpu_capacity:
            return
        if self.copy_stream is not None:
            self.copy_stream.synchronize()
        max_total_slots = max(1, self.num_ret_heads * self.batch_size * self.max_blks)
        if self._cpu_capacity == 0:
            # Allocate demand-paged anonymous mmap once upfront to avoid resize doubling
            new_cap = max(needed, max_total_slots)
        else:
            new_cap = max(needed + 64, int(self._cpu_capacity * 1.25))
        pool_dtype = (
            torch.float8_e4m3fn
            if self.is_fp8
            else (torch.int8 if self.is_int8 else torch.bfloat16)
        )

        new_k = self._alloc_cpu_tensor((new_cap, self.block_size, self.head_dim), pool_dtype, pinned=False)
        new_v = self._alloc_cpu_tensor((new_cap, self.block_size, self.head_dim), pool_dtype, pinned=False)
        if self.cpu_k_pool is not None and self._cpu_used > 0:
            new_k[: self._cpu_used].copy_(self.cpu_k_pool[: self._cpu_used])
            new_v[: self._cpu_used].copy_(self.cpu_v_pool[: self._cpu_used])  # type: ignore[index]
        self.cpu_k_pool = new_k
        self.cpu_v_pool = new_v

        if self.is_quantized:
            scale_dt = torch.float32 if self.is_int8 else torch.bfloat16
            new_ks = self._alloc_cpu_tensor((new_cap, self.head_dim), scale_dt, pinned=False)
            new_vs = self._alloc_cpu_tensor((new_cap, self.block_size), scale_dt, pinned=False)
            if self.cpu_k_scales is not None and self._cpu_used > 0:
                new_ks[: self._cpu_used].copy_(self.cpu_k_scales[: self._cpu_used])
                new_vs[: self._cpu_used].copy_(self.cpu_v_scales[: self._cpu_used])  # type: ignore[index]
            self.cpu_k_scales = new_ks
            self.cpu_v_scales = new_vs

        if self.is_int8:
            new_kz = self._alloc_cpu_tensor((new_cap, self.head_dim), torch.float32, pinned=False)
            new_vz = self._alloc_cpu_tensor((new_cap, self.block_size), torch.float32, pinned=False)
            if self.cpu_k_zeros is not None and self._cpu_used > 0:
                new_kz[: self._cpu_used].copy_(self.cpu_k_zeros[: self._cpu_used])
                new_vz[: self._cpu_used].copy_(self.cpu_v_zeros[: self._cpu_used])  # type: ignore[index]
            self.cpu_k_zeros = new_kz
            self.cpu_v_zeros = new_vz
        self._cpu_capacity = new_cap

    def _ensure_h2d_staging(self, n_rel: int) -> None:
        if n_rel <= self._h2d_cap:
            return
        cap = max(n_rel, min(max(1, self.c_ret), max(256, n_rel)))
        pool_dtype = (
            torch.float8_e4m3fn
            if self.is_fp8
            else (torch.int8 if self.is_int8 else torch.bfloat16)
        )
        self._h2d_k_buf = self._alloc_cpu_tensor((cap, self.block_size, self.head_dim), pool_dtype)
        self._h2d_v_buf = self._alloc_cpu_tensor((cap, self.block_size, self.head_dim), pool_dtype)
        if self.is_quantized:
            scale_dt = torch.float32 if self.is_int8 else torch.bfloat16
            self._h2d_ks_buf = self._alloc_cpu_tensor((cap, self.head_dim), scale_dt)
            self._h2d_vs_buf = self._alloc_cpu_tensor((cap, self.block_size), scale_dt)
        if self.is_int8:
            self._h2d_kz_buf = self._alloc_cpu_tensor((cap, self.head_dim), torch.float32)
            self._h2d_vz_buf = self._alloc_cpu_tensor((cap, self.block_size), torch.float32)
        self._h2d_cap = cap

    def _pinned_blocks(self, cur_num_blocks: int) -> set[int]:
        if cur_num_blocks <= 0:
            return set()
        cur_blk = cur_num_blocks - 1
        pinned = set(range(0, min(self.config.n_sink_blocks, cur_num_blocks)))
        win_start = max(0, cur_blk - self.config.n_window_blocks)
        pinned.update(range(win_start, cur_num_blocks))
        return pinned

    def _evict_one_ret_block(
        self,
        l_idx: int,
        b_idx: int,
        h_idx: int,
        ret_id: int,
        protected: set[int],
    ) -> int:
        res_set = self._resident_blocks[(ret_id, b_idx)]
        candidates = [blk for blk in res_set if blk not in protected]
        if not candidates:
            raise RuntimeError(
                f"No evictable blocks for (layer={l_idx}, b={b_idx}, h_kv={h_idx}); "
                f"increase gpu_hot_blocks_per_head (c_ret={self.c_ret})."
            )
        cand_t = torch.tensor(candidates, device=self.device, dtype=torch.long)
        utils = self.block_utility[ret_id, b_idx, cand_t]
        min_pos = int(utils.argmin().item())
        ev_blk = candidates[min_pos]
        ev_slot = int(self.gpu_block_table[ret_id, b_idx, ev_blk].item())
        res_set.remove(ev_blk)
        if self._resident_mask is not None:
            self._resident_mask[ret_id, b_idx, ev_blk] = False

        if self.backend == "offload_lossless":
            assert self.cpu_block_table is not None
            cpu_slot = int(self.cpu_block_table[ret_id, b_idx, ev_blk].item())
            if cpu_slot < 0:
                cpu_slot = self._cpu_used
                self._ensure_cpu_capacity(cpu_slot + 1)
                self._cpu_used = cpu_slot + 1
                assert self.cpu_k_pool is not None and self.cpu_v_pool is not None
                if self.copy_stream is not None:
                    self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(self.copy_stream):
                        self.cpu_k_pool[cpu_slot].copy_(self.k_pool[ev_slot], non_blocking=True)
                        self.cpu_v_pool[cpu_slot].copy_(self.v_pool[ev_slot], non_blocking=True)
                        if self.is_quantized:
                            assert (
                                self.k_scales is not None
                                and self.v_scales is not None
                                and self.cpu_k_scales is not None
                                and self.cpu_v_scales is not None
                            )
                            self.cpu_k_scales[cpu_slot].copy_(self.k_scales[ev_slot], non_blocking=True)
                            self.cpu_v_scales[cpu_slot].copy_(self.v_scales[ev_slot], non_blocking=True)
                        if self.is_int8:
                            assert (
                                self.k_zeros is not None
                                and self.v_zeros is not None
                                and self.cpu_k_zeros is not None
                                and self.cpu_v_zeros is not None
                            )
                            self.cpu_k_zeros[cpu_slot].copy_(self.k_zeros[ev_slot], non_blocking=True)
                            self.cpu_v_zeros[cpu_slot].copy_(self.v_zeros[ev_slot], non_blocking=True)
                    self.copy_stream.synchronize()
                else:
                    self.cpu_k_pool[cpu_slot].copy_(self.k_pool[ev_slot])
                    self.cpu_v_pool[cpu_slot].copy_(self.v_pool[ev_slot])
                    if self.is_quantized:
                        assert (
                            self.k_scales is not None
                            and self.v_scales is not None
                            and self.cpu_k_scales is not None
                            and self.cpu_v_scales is not None
                        )
                        self.cpu_k_scales[cpu_slot].copy_(self.k_scales[ev_slot])
                        self.cpu_v_scales[cpu_slot].copy_(self.v_scales[ev_slot])
                    if self.is_int8:
                        assert (
                            self.k_zeros is not None
                            and self.v_zeros is not None
                            and self.cpu_k_zeros is not None
                            and self.cpu_v_zeros is not None
                        )
                        self.cpu_k_zeros[cpu_slot].copy_(self.k_zeros[ev_slot])
                        self.cpu_v_zeros[cpu_slot].copy_(self.v_zeros[ev_slot])
                self.cpu_block_table[ret_id, b_idx, ev_blk] = cpu_slot
                self.stats["offloads"] += 1
            self.gpu_block_table[ret_id, b_idx, ev_blk] = -1
            if self._host_block_table is not None:
                self._host_block_table[ret_id, b_idx, ev_blk] = -1
        else:
            self.gpu_block_table[ret_id, b_idx, ev_blk] = -2
            if self._host_block_table is not None:
                self._host_block_table[ret_id, b_idx, ev_blk] = -2
            self.stats["evictions"] += 1

        return ev_slot

    def _alloc_ret_slot(
        self,
        l_idx: int,
        b_idx: int,
        h_idx: int,
        ret_id: int,
        blk_idx: int,
        protected: set[int],
    ) -> int:
        if self._host_block_table is not None:
            existing = int(self._host_block_table[ret_id, b_idx, blk_idx].item())
        else:
            existing = int(self.gpu_block_table[ret_id, b_idx, blk_idx].item())
        if existing >= 0:
            return existing
        free_list = self._free_slots[l_idx][b_idx][h_idx]
        if free_list:
            slot = free_list.pop()
        else:
            slot = self._evict_one_ret_block(l_idx, b_idx, h_idx, ret_id, protected)
        self.gpu_block_table[ret_id, b_idx, blk_idx] = slot
        if self._host_block_table is not None:
            self._host_block_table[ret_id, b_idx, blk_idx] = slot
        self._resident_blocks[(ret_id, b_idx)].add(blk_idx)
        if self._resident_mask is not None:
            self._resident_mask[ret_id, b_idx, blk_idx] = True
        self.stats["allocs"] += 1
        return slot

    def _alloc_ret_slots_batch(
        self,
        l_idx: int,
        b_idx: int,
        h_idx: int,
        ret_id: int,
        blk_ids: list[int],
        protected_ranges: tuple[int, int, int],
        extra_protected: torch.Tensor | None = None,
    ) -> tuple[list[int], bool]:
        """Allocate/evict GPU slots in batch for one retrieval head; returns `(slots, did_offload_async)`."""
        slots_out: list[int] = [-1] * len(blk_ids)
        missing_pos: list[int] = []
        missing_blks: list[int] = []
        tbl = self._host_block_table if self._host_block_table is not None else self.gpu_block_table
        for pos, blk_idx in enumerate(blk_ids):
            existing = int(tbl[ret_id, b_idx, blk_idx].item())
            if existing >= 0:
                slots_out[pos] = existing
            else:
                missing_pos.append(pos)
                missing_blks.append(blk_idx)

        if not missing_blks:
            return slots_out, False

        free_list = self._free_slots[l_idx][b_idx][h_idx]
        take_free = min(len(missing_blks), len(free_list))
        alloc_slots = [free_list.pop() for _ in range(take_free)]
        need_evict = len(missing_blks) - take_free
        did_offload_async = False

        if need_evict > 0:
            assert self._resident_mask is not None
            sink_end, win_start, win_end = protected_ranges
            cand_mask = self._resident_mask[ret_id, b_idx].clone()
            if sink_end > 0:
                cand_mask[:sink_end] = False
            if win_end > win_start:
                cand_mask[win_start:win_end] = False
            if extra_protected is not None and extra_protected.numel() > 0:
                cand_mask[extra_protected] = False

            if need_evict > self.max_blks:
                raise RuntimeError(
                    f"No evictable blocks for (layer={l_idx}, b={b_idx}, h_kv={h_idx}); "
                    f"increase gpu_hot_blocks_per_head (c_ret={self.c_ret})."
                )
            cand_util = torch.where(cand_mask, self.block_utility[ret_id, b_idx], float("inf"))
            ev_vals, ev_blks_gpu = torch.topk(cand_util, k=need_evict, largest=False)
            if not bool(torch.isfinite(ev_vals[-1]).item()):
                raise RuntimeError(
                    f"No evictable blocks for (layer={l_idx}, b={b_idx}, h_kv={h_idx}); "
                    f"increase gpu_hot_blocks_per_head (c_ret={self.c_ret})."
                )

            ev_slots_gpu = self.gpu_block_table[ret_id, b_idx, ev_blks_gpu].long()
            ev_blks_cpu = ev_blks_gpu.cpu()
            ev_blks_list = ev_blks_cpu.tolist()
            ev_slots_list = ev_slots_gpu.tolist()

            if self.backend == "offload_lossless":
                assert self.cpu_block_table is not None
                need_offload = self.cpu_block_table[ret_id, b_idx, ev_blks_cpu] < 0
                if bool(need_offload.any().item()):
                    off_blks_cpu = ev_blks_cpu[need_offload]
                    off_slots_gpu = ev_slots_gpu[need_offload.to(self.device)]
                    n_off = int(off_blks_cpu.numel())
                    cpu_start = self._cpu_used
                    cpu_end = cpu_start + n_off
                    self._ensure_cpu_capacity(cpu_end)
                    self._cpu_used = cpu_end
                    assert self.cpu_k_pool is not None and self.cpu_v_pool is not None

                    k_g = self.k_pool[off_slots_gpu]
                    v_g = self.v_pool[off_slots_gpu]
                    ks_g = self.k_scales[off_slots_gpu] if self.is_quantized and self.k_scales is not None else None
                    vs_g = self.v_scales[off_slots_gpu] if self.is_quantized and self.v_scales is not None else None
                    kz_g = self.k_zeros[off_slots_gpu] if self.is_int8 and self.k_zeros is not None else None
                    vz_g = self.v_zeros[off_slots_gpu] if self.is_int8 and self.v_zeros is not None else None

                    nb_d2h = self.cpu_k_pool.is_pinned()
                    if self.copy_stream is not None and nb_d2h:
                        self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(self.copy_stream):
                            k_g.record_stream(self.copy_stream)
                            v_g.record_stream(self.copy_stream)
                            self.cpu_k_pool[cpu_start:cpu_end].copy_(k_g, non_blocking=True)
                            self.cpu_v_pool[cpu_start:cpu_end].copy_(v_g, non_blocking=True)
                            if self.is_quantized:
                                assert ks_g is not None and vs_g is not None
                                assert self.cpu_k_scales is not None and self.cpu_v_scales is not None
                                ks_g.record_stream(self.copy_stream)
                                vs_g.record_stream(self.copy_stream)
                                self.cpu_k_scales[cpu_start:cpu_end].copy_(ks_g, non_blocking=True)
                                self.cpu_v_scales[cpu_start:cpu_end].copy_(vs_g, non_blocking=True)
                            if self.is_int8:
                                assert kz_g is not None and vz_g is not None
                                assert self.cpu_k_zeros is not None and self.cpu_v_zeros is not None
                                kz_g.record_stream(self.copy_stream)
                                vz_g.record_stream(self.copy_stream)
                                self.cpu_k_zeros[cpu_start:cpu_end].copy_(kz_g, non_blocking=True)
                                self.cpu_v_zeros[cpu_start:cpu_end].copy_(vz_g, non_blocking=True)
                        did_offload_async = True
                    else:
                        self.cpu_k_pool[cpu_start:cpu_end].copy_(k_g)
                        self.cpu_v_pool[cpu_start:cpu_end].copy_(v_g)
                        if self.is_quantized:
                            assert ks_g is not None and vs_g is not None
                            assert self.cpu_k_scales is not None and self.cpu_v_scales is not None
                            self.cpu_k_scales[cpu_start:cpu_end].copy_(ks_g)
                            self.cpu_v_scales[cpu_start:cpu_end].copy_(vs_g)
                        if self.is_int8:
                            assert kz_g is not None and vz_g is not None
                            assert self.cpu_k_zeros is not None and self.cpu_v_zeros is not None
                            self.cpu_k_zeros[cpu_start:cpu_end].copy_(kz_g)
                            self.cpu_v_zeros[cpu_start:cpu_end].copy_(vz_g)

                    self.cpu_block_table[ret_id, b_idx, off_blks_cpu] = torch.arange(
                        cpu_start, cpu_end, dtype=torch.int32
                    )
                    self.stats["offloads"] += n_off

                self.gpu_block_table[ret_id, b_idx, ev_blks_gpu] = -1
                if self._host_block_table is not None:
                    self._host_block_table[ret_id, b_idx, ev_blks_cpu] = -1
            else:
                self.gpu_block_table[ret_id, b_idx, ev_blks_gpu] = -2
                if self._host_block_table is not None:
                    self._host_block_table[ret_id, b_idx, ev_blks_cpu] = -2
                self.stats["evictions"] += need_evict

            self._resident_mask[ret_id, b_idx, ev_blks_gpu] = False
            self._resident_blocks[(ret_id, b_idx)].difference_update(ev_blks_list)
            alloc_slots.extend(ev_slots_list)

        miss_blks_gpu = torch.tensor(missing_blks, device=self.device, dtype=torch.long)
        alloc_slots_gpu = torch.tensor(alloc_slots, device=self.device, dtype=torch.int32)
        self.gpu_block_table[ret_id, b_idx, miss_blks_gpu] = alloc_slots_gpu
        if self._host_block_table is not None:
            self._host_block_table[ret_id, b_idx, missing_blks] = torch.tensor(
                alloc_slots, dtype=torch.int32
            )
        self._resident_mask[ret_id, b_idx, miss_blks_gpu] = True  # type: ignore[index]
        self._resident_blocks[(ret_id, b_idx)].update(missing_blks)
        self.stats["allocs"] += len(missing_blks)

        for pos, slot in zip(missing_pos, alloc_slots):
            slots_out[pos] = slot
        return slots_out, did_offload_async

    def _quantize_and_store_blocks(
        self,
        slots: list[int],
        k_blks: torch.Tensor,
        v_blks: torch.Tensor,
    ) -> None:
        """Write [M, block_size, D] blocks into GPU pool slots."""
        slot_t = torch.tensor(slots, device=self.device, dtype=torch.long)
        if self.is_fp8:
            assert self.k_scales is not None and self.v_scales is not None
            if self.device.type == "cuda":
                k_fp8, k_sc, v_fp8, v_sc = quantize_kv_blocks_triton(k_blks, v_blks)
            else:
                k_fp8, k_sc = quantize_k_block_ref(k_blks)
                v_fp8, v_sc = quantize_v_block_ref(v_blks)
            self.k_pool[slot_t] = k_fp8
            self.v_pool[slot_t] = v_fp8
            self.k_scales[slot_t] = k_sc
            self.v_scales[slot_t] = v_sc
        elif self.is_int8:
            assert (
                self.k_scales is not None
                and self.v_scales is not None
                and self.k_zeros is not None
                and self.v_zeros is not None
            )
            if self.device.type == "cuda":
                k_i8, k_sc, k_zr, v_i8, v_sc, v_zr = quantize_kv_blocks_int8_triton(k_blks, v_blks)
            else:
                k_i8, k_sc, k_zr = quantize_k_block_int8_ref(k_blks)
                v_i8, v_sc, v_zr = quantize_v_block_int8_ref(v_blks)
            self.k_pool[slot_t] = k_i8
            self.v_pool[slot_t] = v_i8
            self.k_scales[slot_t] = k_sc
            self.v_scales[slot_t] = v_sc
            self.k_zeros[slot_t] = k_zr
            self.v_zeros[slot_t] = v_zr
        else:
            self.k_pool[slot_t] = k_blks.to(self.k_pool.dtype)
            self.v_pool[slot_t] = v_blks.to(self.v_pool.dtype)

    def append(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append [B, T, H_kv, D] new keys/values to the paged cache for layer_idx."""
        bsz, t_new, h_kv, d = k_new.shape
        if bsz != self.batch_size or h_kv != self.h_kv or d != self.head_dim:
            raise ValueError("k_new/v_new shape mismatch with SSAKVCache.")
        if t_new == 0:
            return

        old_len = self._seq_lens[layer_idx]
        new_len = old_len + t_new
        if new_len > self.max_seq_len:
            raise ValueError(f"Sequence length {new_len} exceeds max_seq_len {self.max_seq_len}.")

        k_bf = k_new.to(device=self.device, dtype=torch.bfloat16)
        v_bf = v_new.to(device=self.device, dtype=torch.bfloat16)

        first_blk = old_len // self.block_size
        last_blk = (new_len - 1) // self.block_size
        new_num_blks = last_blk + 1
        protected = self._pinned_blocks(new_num_blks)

        # Build per-touched-block tensors from lossless tail buffer + k_new/v_new
        touched_blks = list(range(first_blk, last_blk + 1))
        m_touch = len(touched_blks)
        if old_len % self.block_size == 0 and new_len % self.block_size == 0:
            touched_k = (
                k_bf.view(bsz, m_touch, self.block_size, h_kv, d)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
            )
            touched_v = (
                v_bf.view(bsz, m_touch, self.block_size, h_kv, d)
                .permute(0, 3, 1, 2, 4)
                .contiguous()
            )
        elif t_new == 1:
            loc = old_len - first_blk * self.block_size
            self.tail_k_buf[layer_idx, :, :, loc : loc + 1, :] = k_bf.permute(0, 2, 1, 3)
            self.tail_v_buf[layer_idx, :, :, loc : loc + 1, :] = v_bf.permute(0, 2, 1, 3)
            if loc == 0 and self.block_size > 1:
                self.tail_k_buf[layer_idx, :, :, 1:, :] = 0.0
                self.tail_v_buf[layer_idx, :, :, 1:, :] = 0.0
            touched_k = self.tail_k_buf[layer_idx].unsqueeze(2)
            touched_v = self.tail_v_buf[layer_idx].unsqueeze(2)
        else:
            blk_k_list: list[torch.Tensor] = []
            blk_v_list: list[torch.Tensor] = []

            for blk_idx in touched_blks:
                blk_start = blk_idx * self.block_size
                blk_end = blk_start + self.block_size
                ov_start = max(old_len, blk_start)
                ov_end = min(new_len, blk_end)
                loc_start = ov_start - blk_start
                loc_end = ov_end - blk_start
                src_start = ov_start - old_len
                src_end = ov_end - old_len

                if loc_start > 0 or loc_end < self.block_size:
                    # Partial block: update lossless tail_buf so future appends don't re-quantize FP8
                    self.tail_k_buf[layer_idx, :, :, loc_start:loc_end, :] = k_bf[
                        :, src_start:src_end
                    ].permute(0, 2, 1, 3)
                    self.tail_v_buf[layer_idx, :, :, loc_start:loc_end, :] = v_bf[
                        :, src_start:src_end
                    ].permute(0, 2, 1, 3)
                    # Mask unused tail positions to zero for clean storage
                    if loc_end < self.block_size and blk_idx == last_blk:
                        self.tail_k_buf[layer_idx, :, :, loc_end:, :] = 0.0
                        self.tail_v_buf[layer_idx, :, :, loc_end:, :] = 0.0
                    blk_k_list.append(self.tail_k_buf[layer_idx].clone())
                    blk_v_list.append(self.tail_v_buf[layer_idx].clone())
                else:
                    # Full newly written block: copy directly without touching tail_buf
                    blk_k_list.append(k_bf[:, src_start:src_end].permute(0, 2, 1, 3))
                    blk_v_list.append(v_bf[:, src_start:src_end].permute(0, 2, 1, 3))

            # [B, H_kv, m_touch, block_size, D]
            touched_k = torch.stack(blk_k_list, dim=2)
            touched_v = torch.stack(blk_v_list, dim=2)

        # Mirror sink + recent blocks in lossless BF16 ring buffer when enabled
        if self.bf16_k_pool is not None:
            assert self.bf16_v_pool is not None and self._bf16_base_gpu is not None
            s_cnt = self.bf16_sink_blocks
            r_cnt = self.bf16_recent_blocks
            base_l = self._bf16_base_gpu[layer_idx].to(torch.int64).unsqueeze(-1)
            if first_blk < s_cnt:
                s_end = min(last_blk + 1, s_cnt)
                m_s = s_end - first_blk
                s_blks = torch.arange(first_blk, s_end, device=self.device, dtype=torch.int64)
                s_slots = (base_l + s_blks.view(1, 1, m_s)).reshape(-1)
                self.bf16_k_pool[s_slots] = touched_k[:, :, :m_s].reshape(
                    -1, self.block_size, self.head_dim
                )
                self.bf16_v_pool[s_slots] = touched_v[:, :, :m_s].reshape(
                    -1, self.block_size, self.head_dim
                )
            r_start = max(first_blk, s_cnt, last_blk + 1 - r_cnt)
            if r_start <= last_blk:
                m_r = last_blk + 1 - r_start
                off = r_start - first_blk
                r_blks = torch.arange(r_start, last_blk + 1, device=self.device, dtype=torch.int64)
                r_slots = (base_l + s_cnt + (r_blks % r_cnt).view(1, 1, m_r)).reshape(-1)
                self.bf16_k_pool[r_slots] = touched_k[:, :, off : off + m_r].reshape(
                    -1, self.block_size, self.head_dim
                )
                self.bf16_v_pool[r_slots] = touched_v[:, :, off : off + m_r].reshape(
                    -1, self.block_size, self.head_dim
                )

        # Pre-quantize all touched blocks in one batched Triton call, then store
        # block-by-block so any eviction during large chunked prefill offloads
        # complete, up-to-date block contents.
        flat_k = touched_k.reshape(-1, self.block_size, self.head_dim)
        flat_v = touched_v.reshape(-1, self.block_size, self.head_dim)
        if self.is_fp8:
            if self.device.type == "cuda":
                q_k, q_ks, q_v, q_vs = quantize_kv_blocks_triton(flat_k, flat_v)
            else:
                q_k, q_ks = quantize_k_block_ref(flat_k)
                q_v, q_vs = quantize_v_block_ref(flat_v)
            q_k = q_k.view(self.batch_size, self.h_kv, m_touch, self.block_size, self.head_dim)
            q_v = q_v.view(self.batch_size, self.h_kv, m_touch, self.block_size, self.head_dim)
            q_ks = q_ks.view(self.batch_size, self.h_kv, m_touch, self.head_dim)
            q_vs = q_vs.view(self.batch_size, self.h_kv, m_touch, self.block_size)
            q_kz = None
            q_vz = None
        elif self.is_int8:
            if self.device.type == "cuda":
                q_k, q_ks, q_kz, q_v, q_vs, q_vz = quantize_kv_blocks_int8_triton(flat_k, flat_v)
            else:
                q_k, q_ks, q_kz = quantize_k_block_int8_ref(flat_k)
                q_v, q_vs, q_vz = quantize_v_block_int8_ref(flat_v)
            q_k = q_k.view(self.batch_size, self.h_kv, m_touch, self.block_size, self.head_dim)
            q_v = q_v.view(self.batch_size, self.h_kv, m_touch, self.block_size, self.head_dim)
            q_ks = q_ks.view(self.batch_size, self.h_kv, m_touch, self.head_dim)
            q_vs = q_vs.view(self.batch_size, self.h_kv, m_touch, self.block_size)
            q_kz = q_kz.view(self.batch_size, self.h_kv, m_touch, self.head_dim)
            q_vz = q_vz.view(self.batch_size, self.h_kv, m_touch, self.block_size)
        else:
            q_k = flat_k.to(self.k_pool.dtype).view(
                self.batch_size, self.h_kv, m_touch, self.block_size, self.head_dim
            )
            q_v = flat_v.to(self.v_pool.dtype).view(
                self.batch_size, self.h_kv, m_touch, self.block_size, self.head_dim
            )
            q_ks = None
            q_vs = None
            q_kz = None
            q_vz = None

        ret_range = self._layer_ret_range[layer_idx]
        if self._is_direct_ret_map and ret_range is not None:
            r0, r1 = ret_range
            blk_arange = torch.arange(first_blk, last_blk + 1, device=self.device, dtype=torch.int64)
            slot_ids = (
                self._slot_base_gpu[layer_idx].to(torch.int64).unsqueeze(-1)
                + blk_arange.view(1, 1, m_touch)
            ).reshape(-1)
            self.k_pool[slot_ids] = q_k.reshape(-1, self.block_size, self.head_dim)
            self.v_pool[slot_ids] = q_v.reshape(-1, self.block_size, self.head_dim)
            if self.is_quantized:
                assert (
                    self.k_scales is not None
                    and self.v_scales is not None
                    and q_ks is not None
                    and q_vs is not None
                )
                self.k_scales[slot_ids] = q_ks.reshape(-1, self.head_dim)
                self.v_scales[slot_ids] = q_vs.reshape(-1, self.block_size)
            if self.is_int8:
                assert (
                    self.k_zeros is not None
                    and self.v_zeros is not None
                    and q_kz is not None
                    and q_vz is not None
                )
                self.k_zeros[slot_ids] = q_kz.reshape(-1, self.head_dim)
                self.v_zeros[slot_ids] = q_vz.reshape(-1, self.block_size)
            self.gpu_block_table[r0:r1, :, first_blk : last_blk + 1] = (
                self._slot_base_gpu[layer_idx].transpose(0, 1).unsqueeze(-1)
                + blk_arange.to(torch.int32).view(1, 1, m_touch)
            )
            self.stats["allocs"] += (
                self.batch_size * self.h_kv * max(0, (last_blk + 1) - math.ceil(old_len / self.block_size))
            )
        else:
            sink_end = min(self.config.n_sink_blocks, new_num_blks)
            win_start = max(0, (new_num_blks - 1) - self.config.n_window_blocks)
            protected_ranges = (sink_end, win_start, new_num_blks)
            max_step = max(1, self.c_ret - self.config.n_sink_blocks - self.config.n_window_blocks - 2)
            did_offload_async = False

            for sub_start in range(0, m_touch, max_step):
                sub_end = min(m_touch, sub_start + max_step)
                sub_blks = touched_blks[sub_start:sub_end]
                for b_idx in range(self.batch_size):
                    for h_idx in range(self.h_kv):
                        ret_id = self._ret_head_map_list[layer_idx][h_idx]
                        if ret_id >= 0:
                            sub_slots, off_async = self._alloc_ret_slots_batch(
                                layer_idx, b_idx, h_idx, ret_id, sub_blks, protected_ranges
                            )
                            did_offload_async = did_offload_async or off_async
                        else:
                            base = self._slot_base_list[layer_idx][b_idx][h_idx]
                            sub_slots = [base + (blk_idx % self.c_stream) for blk_idx in sub_blks]

                        slot_t = torch.tensor(sub_slots, device=self.device, dtype=torch.long)
                        self.k_pool[slot_t] = q_k[b_idx, h_idx, sub_start:sub_end]
                        self.v_pool[slot_t] = q_v[b_idx, h_idx, sub_start:sub_end]
                        if self.is_quantized:
                            assert (
                                self.k_scales is not None
                                and self.v_scales is not None
                                and q_ks is not None
                                and q_vs is not None
                            )
                            self.k_scales[slot_t] = q_ks[b_idx, h_idx, sub_start:sub_end]
                            self.v_scales[slot_t] = q_vs[b_idx, h_idx, sub_start:sub_end]
                        if self.is_int8:
                            assert (
                                self.k_zeros is not None
                                and self.v_zeros is not None
                                and q_kz is not None
                                and q_vz is not None
                            )
                            self.k_zeros[slot_t] = q_kz[b_idx, h_idx, sub_start:sub_end]
                            self.v_zeros[slot_t] = q_vz[b_idx, h_idx, sub_start:sub_end]

            if did_offload_async and self.copy_stream is not None:
                self.copy_stream.synchronize()

        # Update Tier-2 2-level routing index & optional landmarks for Retrieval Heads
        last_valid = new_len - last_blk * self.block_size
        if ret_range is not None:
            r0, r1 = ret_range
            if last_valid < self.block_size:
                tok_mask = torch.arange(self.block_size, device=self.device) < last_valid
                tk_min_in = touched_k.clone()
                tk_max_in = touched_k.clone()
                tk_min_in[:, :, -1, ~tok_mask, :] = float("inf")
                tk_max_in[:, :, -1, ~tok_mask, :] = float("-inf")
                k_min_all = tk_min_in.amin(dim=3).permute(1, 0, 2, 3)
                k_max_all = tk_max_in.amax(dim=3).permute(1, 0, 2, 3)
            else:
                k_min_all = touched_k.amin(dim=3).permute(1, 0, 2, 3)
                k_max_all = touched_k.amax(dim=3).permute(1, 0, 2, 3)

            if self.is_fp8:
                assert self.k_min_scale is not None and self.k_max_scale is not None
                km_fp8, km_sc = quantize_tensor_per_block_fp8(k_min_all)
                kx_fp8, kx_sc = quantize_tensor_per_block_fp8(k_max_all)
                self.k_min[r0:r1, :, first_blk : last_blk + 1] = km_fp8
                self.k_max[r0:r1, :, first_blk : last_blk + 1] = kx_fp8
                self.k_min_scale[r0:r1, :, first_blk : last_blk + 1] = km_sc
                self.k_max_scale[r0:r1, :, first_blk : last_blk + 1] = kx_sc
            else:
                self.k_min[r0:r1, :, first_blk : last_blk + 1] = k_min_all
                self.k_max[r0:r1, :, first_blk : last_blk + 1] = k_max_all

            sb_start = first_blk // self.blocks_per_sb
            sb_end = last_blk // self.blocks_per_sb
            for sb in range(sb_start, sb_end + 1):
                b_lo = max(first_blk, sb * self.blocks_per_sb) - first_blk
                b_hi = min(last_blk + 1, (sb + 1) * self.blocks_per_sb) - first_blk
                self.k_min_0[r0:r1, :, sb] = torch.minimum(
                    self.k_min_0[r0:r1, :, sb], k_min_all[:, :, b_lo:b_hi].amin(dim=2)
                )
                self.k_max_0[r0:r1, :, sb] = torch.maximum(
                    self.k_max_0[r0:r1, :, sb], k_max_all[:, :, b_lo:b_hi].amax(dim=2)
                )

            if self.allocate_landmarks:
                assert self.k_cmp is not None and self.v_cmp is not None
                if last_valid < self.block_size:
                    denoms = torch.full(
                        (1, 1, m_touch, 1), float(self.block_size), device=self.device, dtype=torch.float32
                    )
                    denoms[:, :, -1, :] = float(last_valid)
                    k_mean_all = (touched_k.float().sum(dim=3) / denoms).to(torch.bfloat16).permute(1, 0, 2, 3)
                    v_mean_all = (touched_v.float().sum(dim=3) / denoms).to(torch.bfloat16).permute(1, 0, 2, 3)
                else:
                    k_mean_all = touched_k.mean(dim=3).permute(1, 0, 2, 3)
                    v_mean_all = touched_v.mean(dim=3).permute(1, 0, 2, 3)

                if self.is_fp8:
                    assert self.k_cmp_scale is not None and self.v_cmp_scale is not None
                    kc_fp8, kc_sc = quantize_tensor_per_block_fp8(k_mean_all)
                    vc_fp8, vc_sc = quantize_tensor_per_block_fp8(v_mean_all)
                    self.k_cmp[r0:r1, :, first_blk : last_blk + 1] = kc_fp8
                    self.v_cmp[r0:r1, :, first_blk : last_blk + 1] = vc_fp8
                    self.k_cmp_scale[r0:r1, :, first_blk : last_blk + 1] = kc_sc
                    self.v_cmp_scale[r0:r1, :, first_blk : last_blk + 1] = vc_sc
                else:
                    self.k_cmp[r0:r1, :, first_blk : last_blk + 1] = k_mean_all
                    self.v_cmp[r0:r1, :, first_blk : last_blk + 1] = v_mean_all
        else:
            for h_idx in range(self.h_kv):
                ret_id = self._ret_head_map_list[layer_idx][h_idx]
                if ret_id < 0:
                    continue
                hk = touched_k[:, h_idx]  # [B, m_touch, block_size, D]
                hv = touched_v[:, h_idx]
                if last_valid < self.block_size:
                    tok_mask = torch.arange(self.block_size, device=self.device) < last_valid
                    hk_min_in = hk.clone()
                    hk_max_in = hk.clone()
                    hk_min_in[:, -1, ~tok_mask, :] = float("inf")
                    hk_max_in[:, -1, ~tok_mask, :] = float("-inf")
                    k_min_blk = hk_min_in.amin(dim=2)
                    k_max_blk = hk_max_in.amax(dim=2)
                else:
                    k_min_blk = hk.amin(dim=2)
                    k_max_blk = hk.amax(dim=2)

                blk_t = torch.tensor(touched_blks, device=self.device, dtype=torch.long)
                if self.is_fp8:
                    assert self.k_min_scale is not None and self.k_max_scale is not None
                    km_fp8, km_sc = quantize_tensor_per_block_fp8(k_min_blk)
                    kx_fp8, kx_sc = quantize_tensor_per_block_fp8(k_max_blk)
                    self.k_min[ret_id, :, blk_t] = km_fp8
                    self.k_max[ret_id, :, blk_t] = kx_fp8
                    self.k_min_scale[ret_id, :, blk_t] = km_sc
                    self.k_max_scale[ret_id, :, blk_t] = kx_sc
                else:
                    self.k_min[ret_id, :, blk_t] = k_min_blk
                    self.k_max[ret_id, :, blk_t] = k_max_blk

                for idx_pos, blk_idx in enumerate(touched_blks):
                    sb = blk_idx // self.blocks_per_sb
                    self.k_min_0[ret_id, :, sb] = torch.minimum(
                        self.k_min_0[ret_id, :, sb], k_min_blk[:, idx_pos]
                    )
                    self.k_max_0[ret_id, :, sb] = torch.maximum(
                        self.k_max_0[ret_id, :, sb], k_max_blk[:, idx_pos]
                    )

                if self.allocate_landmarks:
                    assert self.k_cmp is not None and self.v_cmp is not None
                    if last_valid < self.block_size:
                        denoms = torch.full(
                            (1, m_touch, 1), float(self.block_size), device=self.device, dtype=torch.float32
                        )
                        denoms[:, -1, :] = float(last_valid)
                        k_mean = (hk.float().sum(dim=2) / denoms).to(torch.bfloat16)
                        v_mean = (hv.float().sum(dim=2) / denoms).to(torch.bfloat16)
                    else:
                        k_mean = hk.mean(dim=2)
                        v_mean = hv.mean(dim=2)

                    if self.is_fp8:
                        assert self.k_cmp_scale is not None and self.v_cmp_scale is not None
                        kc_fp8, kc_sc = quantize_tensor_per_block_fp8(k_mean)
                        vc_fp8, vc_sc = quantize_tensor_per_block_fp8(v_mean)
                        self.k_cmp[ret_id, :, blk_t] = kc_fp8
                        self.v_cmp[ret_id, :, blk_t] = vc_fp8
                        self.k_cmp_scale[ret_id, :, blk_t] = kc_sc
                        self.v_cmp_scale[ret_id, :, blk_t] = vc_sc
                    else:
                        self.k_cmp[ret_id, :, blk_t] = k_mean
                        self.v_cmp[ret_id, :, blk_t] = v_mean

        self._seq_lens[layer_idx] = new_len

    def update_utility(
        self,
        layer_idx: int,
        logical_block_indices: torch.Tensor,
        block_scores: torch.Tensor | None = None,
    ) -> None:
        """Decay block utilities and accumulate routing mass/hits for Retrieval Heads."""
        m_cur = self.num_blocks(layer_idx)
        if m_cur == 0 or self._is_direct_ret_map:
            return
        ret_range = self._layer_ret_range[layer_idx]
        if ret_range is not None and block_scores is not None:
            r0, r1 = ret_range
            self.block_utility[r0:r1, :, :m_cur].mul_(self.utility_decay)
            self.block_utility[r0:r1, :, :m_cur].add_(block_scores.float().sum(dim=2).transpose(0, 1))
            return
        if ret_range is not None and block_scores is None:
            r0, r1 = ret_range
            self.block_utility[r0:r1, :, :m_cur].mul_(self.utility_decay)
            flat_idx = logical_block_indices.transpose(0, 1).reshape(self.h_kv, self.batch_size, -1)
            valid = (flat_idx >= 0) & (flat_idx < m_cur)
            safe_idx = flat_idx.clamp(0, max(0, m_cur - 1)).long()
            self.block_utility[r0:r1, :, :m_cur].scatter_add_(2, safe_idx, valid.to(torch.float32))
            return
        for h_idx in range(self.h_kv):
            ret_id = self._ret_head_map_list[layer_idx][h_idx]
            if ret_id < 0:
                continue
            self.block_utility[ret_id, :, :m_cur] *= self.utility_decay
            if block_scores is not None:
                # block_scores: [B, H_kv, M_q, M_cur] -> sum over M_q
                self.block_utility[ret_id, :, :m_cur] += block_scores[:, h_idx].float().sum(dim=1)
            else:
                for b_idx in range(self.batch_size):
                    idx_flat = logical_block_indices[b_idx, h_idx].reshape(-1)
                    valid = idx_flat[idx_flat >= 0].long()
                    if valid.numel() > 0:
                        self.block_utility[ret_id, b_idx].index_add_(
                            0, valid, torch.ones_like(valid, dtype=torch.float32)
                        )

    def get_envelopes(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return dequantized [B, M_cur, H_kv, D] (k_min, k_max) for routing."""
        m_cur = self.num_blocks(layer_idx)
        if m_cur == 0:
            z = torch.zeros(
                (self.batch_size, 0, self.h_kv, self.head_dim),
                device=self.device,
                dtype=torch.bfloat16,
            )
            return z, z.clone()
        ret_range = self._layer_ret_range[layer_idx]
        if ret_range is not None:
            r0, r1 = ret_range
            if self.is_fp8:
                assert self.k_min_scale is not None and self.k_max_scale is not None
                km = dequantize_tensor_per_block_fp8(
                    self.k_min[r0:r1, :, :m_cur], self.k_min_scale[r0:r1, :, :m_cur]
                )
                kx = dequantize_tensor_per_block_fp8(
                    self.k_max[r0:r1, :, :m_cur], self.k_max_scale[r0:r1, :, :m_cur]
                )
            else:
                km = self.k_min[r0:r1, :, :m_cur]
                kx = self.k_max[r0:r1, :, :m_cur]
            return km.permute(1, 2, 0, 3), kx.permute(1, 2, 0, 3)
        k_min_out = torch.zeros(
            (self.batch_size, m_cur, self.h_kv, self.head_dim),
            device=self.device,
            dtype=torch.bfloat16,
        )
        k_max_out = torch.zeros_like(k_min_out)
        for h_idx in range(self.h_kv):
            ret_id = self._ret_head_map_list[layer_idx][h_idx]
            if ret_id < 0:
                continue
            if self.is_fp8:
                assert self.k_min_scale is not None and self.k_max_scale is not None
                k_min_out[:, :, h_idx] = dequantize_tensor_per_block_fp8(
                    self.k_min[ret_id, :, :m_cur], self.k_min_scale[ret_id, :, :m_cur]
                )
                k_max_out[:, :, h_idx] = dequantize_tensor_per_block_fp8(
                    self.k_max[ret_id, :, :m_cur], self.k_max_scale[ret_id, :, :m_cur]
                )
            else:
                k_min_out[:, :, h_idx] = self.k_min[ret_id, :, :m_cur]
                k_max_out[:, :, h_idx] = self.k_max[ret_id, :, :m_cur]
        return k_min_out, k_max_out

    def get_superblock_envelopes(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Return [B, M_0, H_kv, D] (k_min_0, k_max_0) if all heads in layer_idx are retrieval."""
        m_cur = self.num_blocks(layer_idx)
        ret_range = self._layer_ret_range[layer_idx]
        if m_cur == 0 or ret_range is None:
            return None, None
        r0, r1 = ret_range
        m_0 = math.ceil(m_cur / self.blocks_per_sb)
        return (
            self.k_min_0[r0:r1, :, :m_0].permute(1, 2, 0, 3),
            self.k_max_0[r0:r1, :, :m_0].permute(1, 2, 0, 3),
        )

    def get_k_landmarks(self, layer_idx: int) -> torch.Tensor | None:
        """Return dequantized [B, M_cur, H_kv, D] block key landmarks (for hybrid_cmp), or None."""
        m_cur = self.num_blocks(layer_idx)
        if self.k_cmp is None or m_cur == 0:
            return None
        ret_range = self._layer_ret_range[layer_idx]
        if ret_range is not None:
            r0, r1 = ret_range
            if self.is_fp8:
                assert self.k_cmp_scale is not None
                kc = dequantize_tensor_per_block_fp8(
                    self.k_cmp[r0:r1, :, :m_cur], self.k_cmp_scale[r0:r1, :, :m_cur]
                )
            else:
                kc = self.k_cmp[r0:r1, :, :m_cur]
            return kc.permute(1, 2, 0, 3)

        k_cmp_out = torch.zeros(
            (self.batch_size, m_cur, self.h_kv, self.head_dim),
            device=self.device,
            dtype=torch.bfloat16,
        )
        for h_idx in range(self.h_kv):
            ret_id = self._ret_head_map_list[layer_idx][h_idx]
            if ret_id < 0:
                continue
            if self.is_fp8:
                assert self.k_cmp_scale is not None
                k_cmp_out[:, :, h_idx] = dequantize_tensor_per_block_fp8(
                    self.k_cmp[ret_id, :, :m_cur], self.k_cmp_scale[ret_id, :, :m_cur]
                )
            else:
                k_cmp_out[:, :, h_idx] = self.k_cmp[ret_id, :, :m_cur]
        return k_cmp_out

    def iter_dequantized_k_blocks(
        self,
        layer_idx: int,
        batch_idx: int = 0,
        chunk_blocks: int = 2048,
    ):
        """Yield `(blk_start, k_chunk [N_blk, H_kv, B, D] bf16, valid_tokens)` in $O(chunk)$ VRAM."""
        m_cur = self.num_blocks(layer_idx)
        cur_seq_len = self._seq_lens[layer_idx]
        if m_cur == 0 or cur_seq_len == 0:
            return

        s_cnt = self.bf16_sink_blocks
        r_cnt = self.bf16_recent_blocks
        recent_start = max(s_cnt, m_cur - r_cnt)

        for blk_start in range(0, m_cur, chunk_blocks):
            blk_end = min(m_cur, blk_start + chunk_blocks)
            n_blks = blk_end - blk_start
            valid_tokens = min(n_blks * self.block_size, cur_seq_len - blk_start * self.block_size)
            k_chunk = torch.zeros(
                (n_blks, self.h_kv, self.block_size, self.head_dim),
                device=self.device,
                dtype=torch.bfloat16,
            )

            for h_idx in range(self.h_kv):
                ret_id = self._ret_head_map_list[layer_idx][h_idx]
                if self._is_direct_ret_map and ret_id >= 0:
                    base = self._slot_base_list[layer_idx][batch_idx][h_idx]
                    slots = torch.arange(
                        base + blk_start, base + blk_end, device=self.device, dtype=torch.long
                    )
                    if self.is_fp8:
                        assert self.k_scales is not None
                        k_chunk[:, h_idx] = dequantize_k_block_ref(
                            self.k_pool[slots], self.k_scales[slots], out_dtype=torch.bfloat16
                        )
                    elif self.is_int8:
                        assert self.k_scales is not None and self.k_zeros is not None
                        k_chunk[:, h_idx] = dequantize_k_block_int8_ref(
                            self.k_pool[slots],
                            self.k_scales[slots],
                            self.k_zeros[slots],
                            out_dtype=torch.bfloat16,
                        )
                    else:
                        k_chunk[:, h_idx] = self.k_pool[slots]
                elif ret_id < 0:
                    base = self._slot_base_list[layer_idx][batch_idx][h_idx]
                    min_stream = max(0, m_cur - self.c_stream)
                    b_ids = torch.arange(blk_start, blk_end, device=self.device)
                    in_ring = (b_ids < self.config.n_sink_blocks) | (b_ids >= min_stream)
                    if in_ring.any():
                        slots = (base + (b_ids[in_ring] % self.c_stream)).long()
                        if self.is_fp8:
                            assert self.k_scales is not None
                            k_chunk[in_ring, h_idx] = dequantize_k_block_ref(
                                self.k_pool[slots], self.k_scales[slots], out_dtype=torch.bfloat16
                            )
                        elif self.is_int8:
                            assert self.k_scales is not None and self.k_zeros is not None
                            k_chunk[in_ring, h_idx] = dequantize_k_block_int8_ref(
                                self.k_pool[slots],
                                self.k_scales[slots],
                                self.k_zeros[slots],
                                out_dtype=torch.bfloat16,
                            )
                        else:
                            k_chunk[in_ring, h_idx] = self.k_pool[slots]
                else:
                    gpu_slots = self.gpu_block_table[ret_id, batch_idx, blk_start:blk_end]
                    on_gpu = gpu_slots >= 0
                    if on_gpu.any():
                        g_s = gpu_slots[on_gpu].long()
                        if self.is_fp8:
                            assert self.k_scales is not None
                            k_chunk[on_gpu, h_idx] = dequantize_k_block_ref(
                                self.k_pool[g_s], self.k_scales[g_s], out_dtype=torch.bfloat16
                            )
                        elif self.is_int8:
                            assert self.k_scales is not None and self.k_zeros is not None
                            k_chunk[on_gpu, h_idx] = dequantize_k_block_int8_ref(
                                self.k_pool[g_s],
                                self.k_scales[g_s],
                                self.k_zeros[g_s],
                                out_dtype=torch.bfloat16,
                            )
                        else:
                            k_chunk[on_gpu, h_idx] = self.k_pool[g_s]

                    miss = ~on_gpu
                    if (
                        miss.any()
                        and self.backend == "offload_lossless"
                        and self.cpu_block_table is not None
                        and self.cpu_k_pool is not None
                    ):
                        cpu_slots = self.cpu_block_table[ret_id, batch_idx, blk_start:blk_end].to(
                            self.device
                        )
                        on_cpu = miss & (cpu_slots >= 0)
                        if on_cpu.any():
                            c_s = cpu_slots[on_cpu].cpu().long()
                            c_k = self.cpu_k_pool[c_s].to(self.device)
                            if self.is_fp8:
                                assert self.cpu_k_scales is not None
                                c_sc = self.cpu_k_scales[c_s].to(self.device)
                                k_chunk[on_cpu, h_idx] = dequantize_k_block_ref(
                                    c_k, c_sc, out_dtype=torch.bfloat16
                                )
                            elif self.is_int8:
                                assert self.cpu_k_scales is not None and self.cpu_k_zeros is not None
                                c_sc = self.cpu_k_scales[c_s].to(self.device)
                                c_zr = self.cpu_k_zeros[c_s].to(self.device)
                                k_chunk[on_cpu, h_idx] = dequantize_k_block_int8_ref(
                                    c_k, c_sc, c_zr, out_dtype=torch.bfloat16
                                )
                            else:
                                k_chunk[on_cpu, h_idx] = c_k

                if self.bf16_k_pool is not None and self._bf16_base_gpu is not None:
                    b_ids = torch.arange(blk_start, blk_end, device=self.device)
                    is_bf16 = (b_ids < s_cnt) | (b_ids >= recent_start)
                    if is_bf16.any():
                        bf_base = int(self._bf16_base_gpu[layer_idx, batch_idx, h_idx].item())
                        loc_b = b_ids[is_bf16]
                        bf_slots = torch.where(
                            loc_b < s_cnt, bf_base + loc_b, bf_base + s_cnt + (loc_b % r_cnt)
                        ).long()
                        k_chunk[is_bf16, h_idx] = self.bf16_k_pool[bf_slots]

            yield blk_start, k_chunk, valid_tokens

    def resolve_slots(
        self,
        layer_idx: int,
        logical_block_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Map logical block IDs [B, H_kv, M_q, K_tot] to physical GPU slots (reloading CPU misses)."""
        m_cur = self.num_blocks(layer_idx)
        ret_range = self._layer_ret_range[layer_idx]
        if self._is_direct_ret_map and ret_range is not None:
            base = self._slot_base_gpu[layer_idx].view(self.batch_size, self.h_kv, 1, 1)
            return torch.where(logical_block_indices >= 0, base + logical_block_indices, -1).to(
                torch.int32
            )
        if self.backend != "offload_lossless" and ret_range is not None:
            r0, r1 = ret_range
            valid_mask = logical_block_indices >= 0
            safe_req = logical_block_indices.clamp(0, max(0, m_cur - 1)).long()
            tbl = self.gpu_block_table[r0:r1].transpose(0, 1)
            mapped = tbl.gather(
                2, safe_req.reshape(self.batch_size, self.h_kv, -1)
            ).view_as(logical_block_indices)
            return torch.where(valid_mask & (mapped >= 0), mapped, -1).to(torch.int32)

        sink_end = min(self.config.n_sink_blocks, m_cur)
        win_start = max(0, (m_cur - 1) - self.config.n_window_blocks) if m_cur > 0 else 0
        protected_ranges = (sink_end, win_start, m_cur)
        slots = torch.full_like(logical_block_indices, -1, dtype=torch.int32)
        did_offload_async = False

        for b_idx in range(self.batch_size):
            for h_idx in range(self.h_kv):
                req = logical_block_indices[b_idx, h_idx]  # [M_q, K_tot]
                valid_mask = req >= 0
                if not valid_mask.any():
                    continue
                ret_id = self._ret_head_map_list[layer_idx][h_idx]
                if ret_id < 0:
                    # Streaming Head: O(1) ring lookup
                    base = self._slot_base_list[layer_idx][b_idx][h_idx]
                    min_stream = max(0, m_cur - self.c_stream)
                    in_ring = valid_mask & ((req < self.config.n_sink_blocks) | (req >= min_stream))
                    mapped = torch.where(
                        in_ring, base + (req.clamp_min(0) % self.c_stream), -1
                    ).to(torch.int32)
                    slots[b_idx, h_idx] = mapped
                    continue

                safe_req = req.clamp(0, max(0, m_cur - 1)).long()
                mapped = self.gpu_block_table[ret_id, b_idx, safe_req]

                if self.backend == "offload_lossless":
                    miss_mask = valid_mask & (mapped == -1)
                    if miss_mask.any():
                        req_unique = req[valid_mask].unique().long()
                        missed_cpu = req[miss_mask].unique().cpu().long()
                        assert self.cpu_block_table is not None
                        assert self.cpu_k_pool is not None and self.cpu_v_pool is not None

                        cpu_slots = self.cpu_block_table[ret_id, b_idx, missed_cpu]
                        valid_cpu = cpu_slots >= 0
                        if bool(valid_cpu.any().item()):
                            rel_blks = missed_cpu[valid_cpu].tolist()
                            rel_cpu_slots = cpu_slots[valid_cpu].long()
                            n_rel = int(rel_cpu_slots.numel())

                            gpu_slots_list, off_async = self._alloc_ret_slots_batch(
                                layer_idx,
                                b_idx,
                                h_idx,
                                ret_id,
                                rel_blks,
                                protected_ranges,
                                extra_protected=req_unique,
                            )
                            did_offload_async = did_offload_async or off_async
                            gpu_slots_t = torch.tensor(gpu_slots_list, device=self.device, dtype=torch.long)

                            if self._h2d_event is not None:
                                self._h2d_event.synchronize()
                            self._ensure_h2d_staging(n_rel)
                            assert self._h2d_k_buf is not None and self._h2d_v_buf is not None

                            k_stage = self._h2d_k_buf[:n_rel]
                            v_stage = self._h2d_v_buf[:n_rel]
                            torch.index_select(self.cpu_k_pool, 0, rel_cpu_slots, out=k_stage)
                            torch.index_select(self.cpu_v_pool, 0, rel_cpu_slots, out=v_stage)

                            nb = k_stage.is_pinned()
                            self.k_pool[gpu_slots_t] = k_stage.to(self.device, non_blocking=nb)
                            self.v_pool[gpu_slots_t] = v_stage.to(self.device, non_blocking=nb)

                            if self.is_quantized:
                                assert (
                                    self.k_scales is not None
                                    and self.v_scales is not None
                                    and self.cpu_k_scales is not None
                                    and self.cpu_v_scales is not None
                                    and self._h2d_ks_buf is not None
                                    and self._h2d_vs_buf is not None
                                )
                                ks_stage = self._h2d_ks_buf[:n_rel]
                                vs_stage = self._h2d_vs_buf[:n_rel]
                                torch.index_select(self.cpu_k_scales, 0, rel_cpu_slots, out=ks_stage)
                                torch.index_select(self.cpu_v_scales, 0, rel_cpu_slots, out=vs_stage)
                                self.k_scales[gpu_slots_t] = ks_stage.to(self.device, non_blocking=nb)
                                self.v_scales[gpu_slots_t] = vs_stage.to(self.device, non_blocking=nb)

                            if self.is_int8:
                                assert (
                                    self.k_zeros is not None
                                    and self.v_zeros is not None
                                    and self.cpu_k_zeros is not None
                                    and self.cpu_v_zeros is not None
                                    and self._h2d_kz_buf is not None
                                    and self._h2d_vz_buf is not None
                                )
                                kz_stage = self._h2d_kz_buf[:n_rel]
                                vz_stage = self._h2d_vz_buf[:n_rel]
                                torch.index_select(self.cpu_k_zeros, 0, rel_cpu_slots, out=kz_stage)
                                torch.index_select(self.cpu_v_zeros, 0, rel_cpu_slots, out=vz_stage)
                                self.k_zeros[gpu_slots_t] = kz_stage.to(self.device, non_blocking=nb)
                                self.v_zeros[gpu_slots_t] = vz_stage.to(self.device, non_blocking=nb)

                            if self.device.type == "cuda":
                                if self._h2d_event is None:
                                    self._h2d_event = torch.cuda.Event()
                                self._h2d_event.record(torch.cuda.current_stream(self.device))

                            self.stats["reloads"] += n_rel
                            mapped = self.gpu_block_table[ret_id, b_idx, safe_req]

                # Evicted-to-landmark (-2) and sentinels stay -1 for attention kernel
                mapped = torch.where(valid_mask & (mapped >= 0), mapped, -1).to(torch.int32)
                slots[b_idx, h_idx] = mapped

        if did_offload_async and self.copy_stream is not None:
            self.copy_stream.synchronize()

        return slots

    def _run_paged_attn(
        self,
        q: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        slot_indices: torch.Tensor,
        logical_block_indices: torch.Tensor,
        cur_seq_len: int,
        k_scales: torch.Tensor | None,
        v_scales: torch.Tensor | None,
        causal: bool,
        q_offset: int,
        q_block_size: int | None,
        return_lse: bool,
        k_zeros: torch.Tensor | None = None,
        v_zeros: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.device.type == "cuda":
            return ssa_paged_attention_fwd_triton(
                q,
                k_pool,
                v_pool,
                slot_indices,
                logical_block_indices,
                seq_len=cur_seq_len,
                block_size=self.block_size,
                k_scales=k_scales,
                v_scales=v_scales,
                k_zeros=k_zeros,
                v_zeros=v_zeros,
                causal=causal,
                q_offset=q_offset,
                q_block_size=q_block_size,
                return_lse=return_lse,
            )
        return ssa_paged_attention_ref(
            q,
            k_pool,
            v_pool,
            slot_indices,
            logical_block_indices,
            seq_len=cur_seq_len,
            block_size=self.block_size,
            k_scales=k_scales,
            v_scales=v_scales,
            k_zeros=k_zeros,
            v_zeros=v_zeros,
            causal=causal,
            q_offset=q_offset,
            q_block_size=q_block_size,
            return_lse=return_lse,
        )

    def _map_bf16_slots(self, layer_idx: int, log_idx: torch.Tensor) -> torch.Tensor:
        assert self._bf16_base_gpu is not None
        base = self._bf16_base_gpu[layer_idx].view(self.batch_size, self.h_kv, 1, 1)
        s_cnt = self.bf16_sink_blocks
        r_cnt = self.bf16_recent_blocks
        safe = log_idx.clamp_min(0)
        slot = torch.where(safe < s_cnt, base + safe, base + s_cnt + (safe % r_cnt))
        return torch.where(log_idx >= 0, slot, -1).to(torch.int32)

    def attend(
        self,
        layer_idx: int,
        q: torch.Tensor,
        logical_block_indices: torch.Tensor,
        q_offset: int | None = None,
        causal: bool = True,
        return_lse: bool = False,
        q_block_size: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Resolve paged slots and execute sparse attention over the cached KV pool."""
        cur_seq_len = self._seq_lens[layer_idx]
        if q_offset is None:
            q_offset = max(0, cur_seq_len - q.shape[1])

        if (
            self.backend == "offload_lossless"
            and logical_block_indices.shape[2] > 1
            and self.num_ret_heads > 0
        ):
            m_q = int(logical_block_indices.shape[2])
            k_tot = int(logical_block_indices.shape[3])
            free_budget = max(1, self.c_ret - self.config.n_sink_blocks - self.config.n_window_blocks - 4)
            max_mq = max(1, free_budget // max(1, k_tot))
            if m_q > max_mq:
                qb = (1 if q.shape[1] == 1 else self.block_size) if q_block_size is None else q_block_size
                n_q = int(q.shape[1])
                out_chunks: list[torch.Tensor] = []
                lse_chunks: list[torch.Tensor] = []
                for m0 in range(0, m_q, max_mq):
                    m1 = min(m_q, m0 + max_mq)
                    t0 = m0 * qb
                    t1 = min(n_q, m1 * qb)
                    res = self.attend(
                        layer_idx,
                        q[:, t0:t1],
                        logical_block_indices[:, :, m0:m1, :],
                        q_offset=q_offset + t0,
                        causal=causal,
                        return_lse=return_lse,
                        q_block_size=qb,
                    )
                    if return_lse:
                        o_c, lse_c = res  # type: ignore[misc]
                        out_chunks.append(o_c)
                        lse_chunks.append(lse_c)
                    else:
                        out_chunks.append(res)  # type: ignore[arg-type]
                o_all = torch.cat(out_chunks, dim=1)
                if return_lse:
                    return o_all, torch.cat(lse_chunks, dim=2)
                return o_all

        if self.bf16_k_pool is not None:
            assert self.bf16_v_pool is not None
            m_cur = self.num_blocks(layer_idx)
            s_cnt = self.bf16_sink_blocks
            r_cnt = self.bf16_recent_blocks
            if m_cur <= s_cnt + r_cnt:
                rec_slots = self._map_bf16_slots(layer_idx, logical_block_indices)
                return self._run_paged_attn(
                    q,
                    self.bf16_k_pool,
                    self.bf16_v_pool,
                    rec_slots,
                    logical_block_indices,
                    cur_seq_len,
                    None,
                    None,
                    causal,
                    q_offset,
                    q_block_size,
                    return_lse,
                )

            recent_start = max(s_cnt, m_cur - r_cnt)
            is_bf16 = (logical_block_indices >= 0) & (
                (logical_block_indices < s_cnt) | (logical_block_indices >= recent_start)
            )
            is_far = (logical_block_indices >= 0) & (~is_bf16)

            inf_blk = 1 << 30
            far_sorted = torch.where(is_far, logical_block_indices, inf_blk).sort(dim=-1).values
            far_logical = torch.where(far_sorted < inf_blk, far_sorted, -1).to(torch.int32)
            k_rec = min(logical_block_indices.shape[-1], s_cnt + r_cnt)
            rec_vals = torch.where(is_bf16, logical_block_indices, inf_blk).topk(
                k_rec, dim=-1, largest=False
            ).values
            rec_logical = torch.where(rec_vals < inf_blk, rec_vals, -1).to(torch.int32)

            far_slots = self.resolve_slots(layer_idx, far_logical)
            rec_slots = self._map_bf16_slots(layer_idx, rec_logical)

            o_far, lse_far = self._run_paged_attn(
                q,
                self.k_pool,
                self.v_pool,
                far_slots,
                far_logical,
                cur_seq_len,
                self.k_scales,
                self.v_scales,
                causal,
                q_offset,
                q_block_size,
                True,
                k_zeros=self.k_zeros,
                v_zeros=self.v_zeros,
            )
            o_rec, lse_rec = self._run_paged_attn(
                q,
                self.bf16_k_pool,
                self.bf16_v_pool,
                rec_slots,
                rec_logical,
                cur_seq_len,
                None,
                None,
                causal,
                q_offset,
                q_block_size,
                True,
            )

            # Exact fp32 online-softmax merge across disjoint far & recent block sets
            lse_stack = torch.stack([lse_far, lse_rec], dim=0)  # [2, B, H_q, N_q]
            valid = torch.isfinite(lse_stack)
            any_valid = valid.any(dim=0, keepdim=True)
            max_lse = torch.where(valid, lse_stack, float("-inf")).amax(dim=0, keepdim=True)
            safe_max = torch.where(any_valid, max_lse, 0.0)
            weights = torch.where(valid, torch.exp(lse_stack - safe_max), 0.0)
            sum_w = weights.sum(dim=0, keepdim=True)
            safe_sum_w = torch.where(any_valid, sum_w, 1.0)
            w_far = (weights[0] / safe_sum_w[0]).permute(0, 2, 1).unsqueeze(-1)
            w_rec = (weights[1] / safe_sum_w[0]).permute(0, 2, 1).unsqueeze(-1)
            out = (o_far.float() * w_far + o_rec.float() * w_rec).to(q.dtype)
            lse = torch.where(
                any_valid[0], safe_max[0] + torch.log(safe_sum_w[0]), float("-inf")
            )
            return (out, lse) if return_lse else out

        slot_indices = self.resolve_slots(layer_idx, logical_block_indices)
        return self._run_paged_attn(
            q,
            self.k_pool,
            self.v_pool,
            slot_indices,
            logical_block_indices,
            cur_seq_len,
            self.k_scales,
            self.v_scales,
            causal,
            q_offset,
            q_block_size,
            return_lse,
            k_zeros=self.k_zeros,
            v_zeros=self.v_zeros,
        )

    def memory_stats(self) -> dict[str, int]:
        """Return exact allocated byte counts across GPU hot pool, index, metadata, and CPU."""
        def _nbytes(t: torch.Tensor | None) -> int:
            return 0 if t is None else int(t.numel() * t.element_size())

        hot_bytes = (
            _nbytes(self.k_pool)
            + _nbytes(self.v_pool)
            + _nbytes(self.k_scales)
            + _nbytes(self.v_scales)
            + _nbytes(self.k_zeros)
            + _nbytes(self.v_zeros)
            + _nbytes(self.tail_k_buf)
            + _nbytes(self.tail_v_buf)
            + _nbytes(self.bf16_k_pool)
            + _nbytes(self.bf16_v_pool)
        )
        index_bytes = (
            _nbytes(self.k_min)
            + _nbytes(self.k_max)
            + _nbytes(self.k_min_scale)
            + _nbytes(self.k_max_scale)
            + _nbytes(self.k_min_0)
            + _nbytes(self.k_max_0)
            + _nbytes(self.k_cmp)
            + _nbytes(self.v_cmp)
            + _nbytes(self.k_cmp_scale)
            + _nbytes(self.v_cmp_scale)
        )
        meta_bytes = _nbytes(self.gpu_block_table) + _nbytes(self.block_utility)
        cpu_bytes = (
            _nbytes(self.cpu_k_pool)
            + _nbytes(self.cpu_v_pool)
            + _nbytes(self.cpu_k_scales)
            + _nbytes(self.cpu_v_scales)
            + _nbytes(self.cpu_k_zeros)
            + _nbytes(self.cpu_v_zeros)
            + _nbytes(self.cpu_block_table)
        )
        return {
            "gpu_hot_pool_bytes": hot_bytes,
            "gpu_index_bytes": index_bytes,
            "gpu_metadata_bytes": meta_bytes,
            "gpu_total_bytes": hot_bytes + index_bytes + meta_bytes,
            "cpu_cold_pool_bytes": cpu_bytes,
        }

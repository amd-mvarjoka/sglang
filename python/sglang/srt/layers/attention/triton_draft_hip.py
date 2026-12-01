"""ROCm draft attention with BF16 dots and rank-local DCP sliding windows."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.mla_window_indices import mla_window_sparse_indices
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing

logger = logging.getLogger(__name__)


def init_draft_backend(backend: TritonAttnBackend, model_runner: ModelRunner) -> None:
    """Configure a ROCm draft worker's Triton backend once its DCP size is final."""
    from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

    algorithm = model_runner.spec_algorithm
    # DFLASH / DSPARK draft KV follows --kv-cache-dtype unless
    # --speculative-draft-kv-cache-dtype says otherwise; keep q and the attention
    # math in BF16 over it instead of casting q and the probabilities to FP8.
    backend.draft_bf16_dot = algorithm.is_dflash_family()
    # A DFLASH draft never runs forward_decode, so its graphs skip the split-KV
    # decode partials (all heads under DCP: ~14.5 GiB a rank for K3.1's MLA5 draft).
    backend.runs_decode = not algorithm.is_dflash()
    # The monokernel's DFLASH MLA draft verifies on its own tuning of the
    # grouped-head kernel (a sliding window, two heads a tile);
    # SGLANG_OPT_ROCM_DFLASH_MLA_DRAFT_VERIFY runs it without the monokernel.
    if (
        algorithm.is_dflash()
        and backend.use_mla
        and backend.topk == 1
        and is_gfx95_supported()
        and (
            get_exec().kernel.enable_amd_monokernel
            or envs.SGLANG_OPT_ROCM_DFLASH_MLA_DRAFT_VERIFY.get()
        )
        and parse_dflash_draft_config(
            draft_hf_config=model_runner.model_config.hf_config
        ).is_mla
    ):
        from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd

        backend.verify_mla_draft_fwd = torch.compiler.disable(verify_mla_draft_fwd)
    if algorithm.is_dflash() and backend.use_mla and backend.dcp_size > 1:
        backend.mla_dcp_window_verify = MlaDcpWindowVerify(backend)
        # Each layer applies its own window there, so the backend builds no
        # window rail.
        backend.sliding_window_size = None
    if (
        algorithm.is_dspark()
        and not backend.use_mla
        and backend.dcp_size == 1
        and backend.sliding_window_size is not None
        and backend.sliding_window_size > 0
        and envs.SGLANG_OPT_ROCM_DSPARK_DRAFT_UNIFIED_ATTN.get()
    ):
        backend.dspark_unified_attention = DsparkDraftUnifiedAttention.create(backend)


def check_dcp_mla_draft(draft_hf_config) -> None:
    """Refuse the DFLASH MLA drafts this backend cannot serve under DCP; a compact
    draft window is settled later, as for the MLA-only backends."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return
    # Only the ROCm MLA forward (SGLANG_USE_AITER) hands this backend a DCP verify
    # window with gathered heads and merges its rank-local partials.
    if not envs.SGLANG_USE_AITER.get():
        raise ValueError(
            "On ROCm, DFLASH mla drafts run on the triton draft attention backend "
            "under --dcp-size > 1 only with SGLANG_USE_AITER=1; otherwise serve "
            "them without DCP."
        )
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        raise ValueError(
            "The triton draft attention backend serves only sliding_attention "
            f"DFLASH mla drafts under --dcp-size > 1 (layer_types={layer_types}); "
            "serve full-attention drafts without DCP."
        )


@triton.jit
def _window_block_table_kernel(
    rail_indptr,
    rail_indices,
    qo_indptr,
    write_loc,
    block_table,
    block_table_stride,
    seqused_k,
    cu_seqlens_q,
    BLOCK: tl.constexpr,
):
    # Row i: the request's window rail (its last prefix tokens), then the cache
    # slots of its query tokens, so key j sits at position rail_start + j.
    i = tl.program_id(0)
    r0 = tl.load(rail_indptr + i)
    rail_len = tl.load(rail_indptr + i + 1) - r0
    q0 = tl.load(qo_indptr + i)
    q1 = tl.load(qo_indptr + i + 1)
    num_keys = rail_len + (q1 - q0)
    tl.store(cu_seqlens_q + i, q0.to(tl.int32))
    tl.store(cu_seqlens_q + i + 1, q1.to(tl.int32))
    tl.store(seqused_k + i, num_keys.to(tl.int32))
    row = block_table + i * block_table_stride
    for start in range(0, num_keys, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        in_rail = offs < rail_len
        in_query = (offs >= rail_len) & (offs < num_keys)
        ids = tl.load(rail_indices + r0 + offs, mask=in_rail, other=0)
        ids = tl.where(
            in_query,
            tl.load(write_loc + q0 + offs - rail_len, mask=in_query, other=0),
            ids,
        )
        tl.store(row + offs, ids.to(tl.int32), mask=offs < num_keys)


class DsparkDraftUnifiedAttention:
    """AITER unified_attention for the DSPARK draft's causal sliding-window GQA
    verify, in place of Triton extend_attention_fwd.

    The draft writes its query tokens' K/V before attending, so each request's
    keys are its window rail followed by those slots. They go to the kernel as a
    per-token block table (page size 1): the rail keeps the prefix positions
    contiguous, so the causal and window masks see the same relative positions.
    """

    def __init__(self, backend: TritonAttnBackend, unified_attention):
        self.backend = backend
        self._unified_attention = unified_attention
        self._block_table: Optional[torch.Tensor] = None
        self._seqused_k: Optional[torch.Tensor] = None
        self._cu_seqlens_q: Optional[torch.Tensor] = None
        self._max_q = 0
        # (forward_batch, layer_id, rail, write_loc) of the last table built; the
        # next consecutive layer of the same forward reuses it.
        self._table_key = None
        self._logged = False

    @classmethod
    def create(cls, backend: TritonAttnBackend) -> Optional[DsparkDraftUnifiedAttention]:
        try:
            from aiter.ops.triton.attention.unified_attention import unified_attention
        except ImportError:
            logger.warning("DSPARK draft: AITER unified_attention unavailable.")
            return None
        return cls(backend, torch.compiler.disable(unified_attention))

    def _ensure_buffers(self) -> None:
        if self._block_table is not None:
            return
        backend = self.backend
        rows = backend.kv_indptr.shape[0] - 1
        self._max_q = max(
            backend.num_draft_tokens or 0, backend.target_verify_num_tokens_per_req
        )
        width = max(backend.window_lengths.values()) + self._max_q
        device = backend.device
        self._block_table = torch.zeros(rows, width, dtype=torch.int32, device=device)
        self._seqused_k = torch.zeros(rows, dtype=torch.int32, device=device)
        self._cu_seqlens_q = torch.zeros(rows + 1, dtype=torch.int32, device=device)

    def _write_loc(self, layer: RadixAttention, forward_batch: ForwardBatch):
        backend = self.backend
        loc = forward_batch.out_cache_loc
        window_locs = backend._window_write_locs()
        sub_pool = backend.kv_layers.route(layer.layer_id).sub_pool
        if window_locs is not None and sub_pool in window_locs:
            loc = window_locs[sub_pool]
        return loc

    def forward(
        self,
        q: torch.Tensor,
        o: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sliding_window_size: int,
    ) -> bool:
        """Write ``o`` and return True, or False for a batch this path cannot serve."""
        backend = self.backend
        max_q = backend.forward_metadata.max_extend_len
        if not backend.window_lengths or layer.xai_temperature_len > 0:
            return False
        self._ensure_buffers()
        k_cache = backend.kv_layers.read(layer.layer_id).key()
        v_cache = backend.kv_layers.read(layer.layer_id).value()
        bs = forward_batch.batch_size
        if (
            not isinstance(max_q, int)
            or not 0 < max_q <= self._max_q
            or bs > self._block_table.shape[0]
            or q.dtype != torch.bfloat16
            or k_cache.dtype != torch.bfloat16
            or v_cache.dtype != torch.bfloat16
            or k_cache.ndim != 3
            or layer.qk_head_dim != layer.v_head_dim
        ):
            return False

        write_loc = self._write_loc(layer, forward_batch)
        key = self._table_key
        if not (
            key is not None
            and key[0] is forward_batch
            and key[1] == layer.layer_id - 1
            and key[2] is kv_indices
            and key[3] is write_loc
        ):
            _window_block_table_kernel[(bs,)](
                kv_indptr,
                kv_indices,
                backend.forward_metadata.qo_indptr,
                write_loc,
                self._block_table,
                self._block_table.stride(0),
                self._seqused_k,
                self._cu_seqlens_q,
                BLOCK=256,
            )
        self._table_key = (forward_batch, layer.layer_id, kv_indices, write_loc)

        num_kv_heads = k_cache.shape[1]
        self._unified_attention(
            q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k=k_cache.view(-1, 1, num_kv_heads, layer.qk_head_dim),
            v=v_cache.view(-1, 1, num_kv_heads, layer.v_head_dim),
            out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            cu_seqlens_q=self._cu_seqlens_q[: bs + 1],
            max_seqlen_q=max_q,
            seqused_k=self._seqused_k[:bs],
            max_seqlen_k=self._block_table.shape[1],
            softmax_scale=layer.scaling,
            causal=True,
            # Triton's sliding_window_size: keep q - k <= window (window + 1 keys).
            window_size=(sliding_window_size, 0),
            block_table=self._block_table[:bs],
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        if not self._logged:
            self._logged = True
            logger.info(
                "DSPARK draft attention on AITER unified_attention: %d query / %d KV "
                "heads, head dim %d, window %d, %d query rows a request.",
                layer.tp_q_head_num,
                num_kv_heads,
                layer.qk_head_dim,
                sliding_window_size,
                max_q,
            )
        return True


class MlaDcpWindowVerify:
    """Attend to this rank's keys in [p - window, p] and return partials for DCP.

    Read window rows from req_to_token or the draft ring, without a global prefix rail.
    """

    def __init__(self, backend: TritonAttnBackend):
        self.backend = backend
        # The DFLASH worker hands the ring over (set_draft_kv_ring) after the backends exist.
        self.draft_kv_ring: Optional[DFlashDraftKVRing] = None
        # Built at the first sliding layer of a forward and reused by the next ones:
        # (forward_batch, layer_id, window, indices, counts).
        self._index_cache = None

    def window_sparse_indices(
        self, layer: RadixAttention, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reuse rank-local window indices across consecutive matching draft layers."""
        cache = self._index_cache
        if (
            cache is not None
            and cache[0] is forward_batch
            and cache[1] == layer.layer_id - 1
            and cache[2] == layer.sliding_window_size
        ):
            indices, counts = cache[3], cache[4]
        else:
            backend = self.backend
            ring = self.draft_kv_ring
            indices, counts = mla_window_sparse_indices(
                req_to_token=backend.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                positions=forward_batch.positions,
                window_left=layer.sliding_window_size,
                dcp_size=backend.dcp_size,
                dcp_rank=backend.dcp_rank,
                page_size=backend.page_size,
                v2p=None if ring else backend.runner_ids.full_v2p_table,
                ring_rows_per_req=ring.rows_per_req if ring else 0,
                min_pos=ring.min_pos if ring else None,
            )
        self._index_cache = (
            forward_batch,
            layer.layer_id,
            layer.sliding_window_size,
            indices,
            counts,
        )
        return indices, counts

    def forward(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank-local (out, base-2 lse) of one layer; the window's own keys are
        read back from the cache, where the caller wrote them."""
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            triton_sparse_mla_fwd,
        )

        if not (causal and forward_batch.forward_mode.is_target_verify()):
            raise NotImplementedError(
                "DCP Triton extend applies a sliding window only to causal MLA "
                "target-verify forwards"
            )
        indices, _ = self.window_sparse_indices(layer, forward_batch)
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        out, lse = triton_sparse_mla_fwd(
            q_nope=q[..., : layer.v_head_dim],
            q_rope=q[..., layer.v_head_dim :],
            kv=self.backend.token_to_kv_pool.get_key_buffer(layer.layer_id),
            indices=indices.unsqueeze(1),
            sm_scale=layer.scaling,
            d_v=layer.v_head_dim,
            return_lse=True,
            # A raw FP8 cache is upcast; q stays BF16.
            bf16_dot=True,
        )
        # The kernel's LSE is natural log and the merge of Triton partials is base 2
        # (is_mla_dcp_lse_base_on_e); -inf rows (no owned key) stay -inf.
        return out.squeeze(0).flatten(1), lse * math.log2(math.e)

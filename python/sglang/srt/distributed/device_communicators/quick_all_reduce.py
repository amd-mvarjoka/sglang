# SPDX-License-Identifier: Apache-2.0

import logging
import os
from enum import Enum
from functools import cache
from typing import Any, Optional, Union

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import sglang.srt.distributed.device_communicators.custom_all_reduce_ops as ops
from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
    is_full_nvlink,
    is_weak_contiguous,
)
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.environ import envs
from sglang.srt.utils import is_cuda, is_hip

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_hip = is_hip()


@cache
def qr_rocm_arch_available():
    if not _is_hip:
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        gcn_arch = getattr(props, "gcnArchName", "")
        supported_archs = ["gfx94", "gfx95"]
        return any(gfx in gcn_arch for gfx in supported_archs)
    except Exception as e:
        logger.warning("Failed to determine ROCm for quick allreduce: %s", e)
        return False


@cache
def flydsl_int4_arch_available():
    """Whether AITER's FlyDSL INT4 QuickReduce supports this GPU.

    Narrower than ``qr_rocm_arch_available``: AITER's QuickAllReduceInt4 runs
    on gfx942 and gfx950 only.
    """
    if not _is_hip:
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        gcn_arch = getattr(props, "gcnArchName", "").split(":")[0]
        return gcn_arch in ("gfx942", "gfx950")
    except Exception as e:
        logger.warning("Failed to determine ROCm arch for FlyDSL quick reduce: %s", e)
        return False


class QuickReduceRegime(Enum):
    FP = 0
    INT8 = 1
    INT6 = 2
    INT4 = 3
    NONE = 4


MB = 1024 * 1024


class QuickAllReduce:
    # AITER FlyDSL INT4 communicator; None unless the INT4 codec is selected
    # and AITER can run it.
    _flydsl_int4: Any = None
    # Smallest payload (bytes) FlyDSL takes. Below it the custom all-reduce is
    # faster, so FlyDSL is only worth dispatching to from here up.
    _flydsl_min_size: int = 0
    # AITER's kernel addresses its payload through a 4 GiB buffer window.
    _FLYDSL_MAX_SIZE = 0xFFFFFFFF
    _SUPPORTED_WORLD_SIZES = [2, 4, 8]
    _SUPPORTED_DTYPES = [torch.float16, torch.bfloat16]
    # The following data is based on kernel tests.
    # In this order [FP, INT8, INT6, INT4].
    _QR_MIN_SIZE = {
        (torch.float16, 2): [1 * MB, 2 * MB, 2 * MB, 1 * MB],
        (torch.float16, 4): [1 * MB, 16 * MB, 4 * MB, 2 * MB],
        (torch.float16, 8): [16 * MB, 4 * MB, 4 * MB, 2 * MB],
        (torch.bfloat16, 2): [2 * MB, 8 * MB, 8 * MB, 8 * MB],
        (torch.bfloat16, 4): [8 * MB, 64 * MB, 64 * MB, 16 * MB],
        (torch.bfloat16, 8): [16 * MB, 2048 * MB, 2048 * MB, 2048 * MB],
    }

    def __init__(
        self, group: ProcessGroup, device: Union[int, str, torch.device]
    ) -> None:
        """
        Custom allreduce provides non-destructive acceleration and is
        available for CUDA and ROCm MI300 series.
        Custom quick allreduce leverages quantization for further
        acceleration on ROCm. It currently supports Q8, Q6, and Q4
        quantization formats and FP(float16, bfloat16).
        Quick allreduce is designed as a complement to custom allreduce.
        Its initialization requires even stricter conditions.
        Only the ROCm MI300 series is supported for quick allreduce at
        this time.
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bind to f"cuda:{local_rank}".
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        self.disabled = True
        if not qr_rocm_arch_available():
            logger.debug(
                "Custom quick allreduce is only supported on ROCm MI300 series."
            )
            return

        if not ops.IS_QUICK_AR_AVAILABLE:
            # disable because of missing quick reduce library
            # e.g. in a cuda environment
            logger.info(
                "Custom quick allreduce is disabled because "
                "of missing custom quick allreduce library"
            )
            return

        self.group = group
        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "Custom quick allreduce should be attached to a non-NCCL group."
        )
        if not all(in_the_same_node_as(group, source_rank=0)):
            # No need to initialize custom quick allreduce for
            # multi-node case.
            logger.warning(
                "Custom quick allreduce is disabled because this "
                "process group spans across nodes."
            )
            return
        rank = dist.get_rank(group=self.group)
        world_size = dist.get_world_size(group=self.group)
        self.rank = rank
        self.world_size = world_size
        if world_size == 1:
            # No need to initialize QuickReduce for single GPU case.
            return

        if world_size not in QuickAllReduce._SUPPORTED_WORLD_SIZES:
            logger.warning(
                "Custom quick allreduce is disabled due to an "
                "unsupported world size: %d. Supported world sizes: %s.",
                world_size,
                str(QuickAllReduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device

        cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", None)
        if cuda_visible_devices:
            device_ids = list(map(int, cuda_visible_devices.split(",")))
        else:
            device_ids = list(range(torch.cuda.device_count()))
        physical_device_id = device_ids[device.index]
        tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
        gather_list = [
            torch.tensor([0], dtype=torch.int, device="cpu")
            for _ in range(self.world_size)
        ]
        dist.all_gather(gather_list, tensor, group=self.group)
        physical_device_ids = [t.item() for t in gather_list]

        # test nvlink first, this will filter out most of the cases
        # where custom quick allreduce is not supported
        # this checks hardware and driver support for NVLink
        if _is_cuda or _is_hip:
            self.fully_connected = is_full_nvlink(physical_device_ids, self.world_size)
        if self.world_size > 2 and not self.fully_connected:
            logger.debug(
                "Custom quick allreduce is disabled because it's not supported "
                "on more than two PCIe-only GPUs. "
            )
            return

        self.init_quick_all_reduce()

    def init_quick_all_reduce(self):
        # On RocM, bfloat16 kernels are slower than fp16
        # due to slower match operations
        # If environment variable is set to 1, we convert input to fp16
        self.use_fp16_kernels = int(
            os.environ.get("ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16", 1)
        )
        regime_str = os.environ.get("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
        if regime_str not in QuickReduceRegime.__members__:
            logger.warning(
                "Custom quick allreduce:",
                f"Invalid quantization level: {regime_str}. "
                "Supported levels: "
                f"{list(QuickReduceRegime.__members__.keys())}",
            )
            return

        if regime_str == "NONE":
            logger.debug(
                "Custom quick allreduce is disabled based "
                "on env variable "
                "ROCM_QUICK_REDUCE_QUANTIZATION='NONE'"
            )
            return
        self.qr_quant_level = QuickReduceRegime[regime_str]

        # TODO: If the dtype is not bfloat16 or then float16,
        # quickallreduce should not be created.

        # ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB is specified in MB
        qr_max_size = int(os.environ.get("ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB", 0))
        if qr_max_size > 0:
            if qr_max_size < 1:
                logger.info(
                    "You should not set a max_size smaller than 1MB, which can "
                    "lead to error or degradation to custom allreduce or rccl."
                )
            qr_max_size = qr_max_size * MB
        # If qr_max_size is None, then 2GB is used by default.
        self._ptr = ops.init_custom_qr(self.rank, self.world_size, qr_max_size)
        self.qr_max_size = qr_max_size if qr_max_size > 0 else ops.qr_max_size()
        self.create_shared_buffer()
        self.disabled = False
        # After enabling: if this raises, the caller drops the communicator
        # and close() in __del__ releases the HIP buffers too.
        self._init_flydsl_int4()

    def _init_flydsl_int4(self):
        """Route INT4 BF16 payloads to AITER's FlyDSL INT4 QuickReduce.

        It is faster than the HIP INT4 kernels, and than the custom all-reduce
        from ``_flydsl_min_size`` up, so ``uses_flydsl_int4`` is a window of
        its own that the dispatcher asks ahead of the custom all-reduce.
        SGLANG_USE_AITER turns it off with the rest of AITER;
        SGLANG_ROCM_FLYDSL_QUICK_REDUCE turns off just this kernel.
        """
        if (
            self.qr_quant_level != QuickReduceRegime.INT4
            or not envs.SGLANG_USE_AITER.get()
            or not envs.SGLANG_ROCM_FLYDSL_QUICK_REDUCE.get()
            or not flydsl_int4_arch_available()
        ):
            return
        try:
            from aiter.ops.flydsl import QuickAllReduceInt4
        except ImportError as e:
            logger.warning(
                "AITER FlyDSL INT4 QuickReduce is unavailable (%s); using the "
                "HIP QuickReduce kernels.",
                e,
            )
            return
        self._flydsl_int4 = QuickAllReduceInt4(
            group=self.group,
            device=self.device,
            rank=self.rank,
            world_size=self.world_size,
        )
        # Every payload size quick_all_reduce can hand to FlyDSL, so that no
        # JIT compile or module load lands in the first prefill or in CUDA
        # graph capture. Local to this rank; nothing is launched.
        self._flydsl_int4.preload(
            payload_range=(
                self._flydsl_int4.min_bytes,
                min(self.qr_max_size, self._FLYDSL_MAX_SIZE),
            )
        )
        min_size_kb = envs.SGLANG_ROCM_FLYDSL_QUICK_REDUCE_MIN_SIZE_KB.get()
        if min_size_kb > 0:
            min_size = min_size_kb * 1024
        else:
            # The HIP INT4 window of the FP16 table: where INT4 quick-reduce
            # starts to beat the custom all-reduce, and FlyDSL is faster
            # than HIP from there up. The table is read as FP16 regardless
            # of ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16, which FlyDSL ignores.
            min_size = self._QR_MIN_SIZE[(torch.float16, self.world_size)][
                QuickReduceRegime.INT4.value
            ]
        # AITER refuses payloads under its own floor (128 KiB by default).
        self._flydsl_min_size = max(min_size, self._flydsl_int4.min_bytes)
        logger.info(
            "Using AITER FlyDSL INT4 QuickReduce for contiguous BF16 payloads "
            "of %d KiB and up, ahead of the custom all-reduce. With AITER "
            "all-reduce fusion on, those payloads run all-reduce plus a "
            "separate RMSNorm. Other payloads use the existing paths.",
            self._flydsl_min_size // 1024,
        )

    def create_shared_buffer(self):
        """
        Creates a shared buffer for quickreduce.
        Has to be called after init_custom_qr
        """
        handle = ops.qr_get_handle(self._ptr)
        world_size = dist.get_world_size(group=self.group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=self.group)
        ops.qr_open_handles(self._ptr, handles)

    def should_quick_allreduce(self, inp: torch.Tensor):
        """
        Check if quickreduce is available
        """
        if self.disabled:
            return False
        if inp.dtype not in self._SUPPORTED_DTYPES:
            return False
        # the JIT build behind SGLANG_ROCM_QUICK_ALL_REDUCE_JIT reduces bf16 only
        if not ops.qr_supports(self._ptr, inp.dtype):
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom quick allreduce requires input byte size to be
        # multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        dtype = inp.dtype
        if self.use_fp16_kernels:
            dtype = torch.float16
        return (
            inp_size <= self.qr_max_size
            and inp_size
            >= self._QR_MIN_SIZE[(dtype, self.world_size)][self.qr_quant_level.value]
        )

    def quick_all_reduce(self, inp: torch.Tensor, *, out: torch.Tensor = None):
        """Performs an out-of-place custom quick all reduce."""
        # quick allreduce doesn't require a separate graph mode,
        # as QR uses static IPC buffer.
        if out is None:
            out = torch.empty_like(inp)
        if self._flydsl_accepts(inp, out):
            self._flydsl_int4.allreduce(inp, out)
            return out
        ops.qr_all_reduce(
            self._ptr, inp, out, self.qr_quant_level.value, self.use_fp16_kernels
        )
        return out

    def _flydsl_accepts(
        self, inp: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> bool:
        """Whether AITER's kernel can take this payload, size window aside.

        It takes BF16 only (FP16 stays on HIP) and, unlike the HIP kernels,
        needs dense 16-byte-aligned buffers: is_weak_contiguous in
        should_quick_allreduce admits tensors it would reject. It also raises
        on payloads under its ``min_bytes``. ``out=None`` stands for the
        ``empty_like(inp)`` that ``quick_all_reduce`` allocates.
        """
        if self._flydsl_int4 is None:
            return False
        nbytes = inp.numel() * inp.element_size()
        if (
            inp.dtype != torch.bfloat16
            or not inp.is_contiguous()
            or inp.data_ptr() % 16 != 0
            or nbytes % 16 != 0
            or nbytes < self._flydsl_int4.min_bytes
            or nbytes > self._FLYDSL_MAX_SIZE
        ):
            return False
        return out is None or (
            out.dtype == torch.bfloat16
            and out.is_contiguous()
            and out.data_ptr() % 16 == 0
        )

    def uses_flydsl_int4(self, inp: torch.Tensor) -> bool:
        """Whether ``all_reduce`` should run ``inp`` through FlyDSL QuickReduce.

        A window of its own, wider than ``should_quick_allreduce``: the
        custom all-reduce wins below ``_flydsl_min_size``, FlyDSL above it,
        and the HIP window (which is what ``should_quick_allreduce`` checks)
        does not decide either. ``ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB`` still
        caps it.
        """
        if self.disabled or not self._flydsl_accepts(inp):
            return False
        inp_size = inp.numel() * inp.element_size()
        return self._flydsl_min_size <= inp_size <= self.qr_max_size

    def close(self):
        if self._flydsl_int4 is not None:
            self._flydsl_int4.close()
            self._flydsl_int4 = None
        if not self.disabled and getattr(self, "_ptr", None):
            if ops is not None:
                ops.qr_destroy(self._ptr)
            self._ptr = 0
            self.disabled = True

    def __del__(self):
        self.close()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lightweight NVTX + prep-timer instrumentation for elastic EP scale-up.

The scale-up stall investigation needs to attribute old-rank submission gaps to
specific preparation work (weight transfer, NIXL connect/import, EPLB build) and
to the atomic commit. These helpers emit both:

- an NVTX range (visible in nsys when ``--trace`` includes ``nvtx``), gated by
  ``VLLM_ELASTIC_EP_PREP_NVTX`` so it costs nothing in normal serving, and
- a ``[Elastic EP][prep-timer]`` log line matching the existing C++/Python prep
  markers, so text-log correlation keeps working without nsys.
"""
import time
from contextlib import contextmanager

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    import torch.cuda.nvtx as _nvtx
except Exception:  # pragma: no cover - torch always present in practice
    _nvtx = None


def _nvtx_push(name: str) -> None:
    if envs.VLLM_ELASTIC_EP_PREP_NVTX and _nvtx is not None:
        try:
            _nvtx.range_push(name)
        except Exception:
            pass


def _nvtx_pop() -> None:
    if envs.VLLM_ELASTIC_EP_PREP_NVTX and _nvtx is not None:
        try:
            _nvtx.range_pop()
        except Exception:
            pass


def prep_mark(stage: str, event: str, **fields) -> None:
    """Emit a single prep-timer marker line (no range)."""
    extra = "".join(f" {k}={v}" for k, v in fields.items())
    logger.info(
        "[Elastic EP][prep-timer] stage=%s event=%s t_wall=%.6f%s",
        stage,
        event,
        time.time(),
        extra,
    )


@contextmanager
def nvtx_range(stage: str):
    """NVTX-only range (no logging), safe for hot loops."""
    _nvtx_push(stage)
    try:
        yield
    finally:
        _nvtx_pop()


@contextmanager
def prep_range(stage: str, **fields):
    """NVTX range + start/end prep-timer markers around a prepare stage."""
    _nvtx_push(stage)
    t0 = time.time()
    prep_mark(stage, "start", **fields)
    try:
        yield
    finally:
        t1 = time.time()
        prep_mark(stage, "end", dt_ms=f"{(t1 - t0) * 1000.0:.1f}", **fields)
        _nvtx_pop()

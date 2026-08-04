# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elastic EP scale-up/down performance harness.

Extends the traffic + scale pattern from ``test_elastic_ep.py`` with richer
client-visible latency and reconfiguration statistics for A/B comparisons
(e.g. ``nixl_ep`` vs ``allgather_reducescatter``, or MT-safe NIXL EP builds).

Environment knobs
-----------------
VLLM_TEST_ELASTIC_EP_INITIAL_DP / VLLM_TEST_ELASTIC_EP_TARGET_DP
    Scale endpoints (default 2 -> 4).
VLLM_TEST_ELASTIC_EP_ALL2ALL_BACKEND
    ``--all2all-backend`` value (default ``nixl_ep``).
VLLM_TEST_ELASTIC_EP_PERF_LABEL
    Free-form label printed in reports (e.g. ``mt_nixl`` / ``baseline``).
VLLM_TEST_ELASTIC_EP_PERF_WARMUP_S
    Seconds of traffic before issuing scale (default 5).
VLLM_TEST_ELASTIC_EP_PERF_COOLDOWN_S
    Seconds of traffic after scale returns (default 5).
VLLM_TEST_ELASTIC_EP_PERF_RPS_WINDOW_S
    Bucket width in seconds for windowed throughput percentiles (default 0.5).
VLLM_TEST_ELASTIC_EP_PERF_JSON
    Path to append one JSON record per scale event. Metrics survive here even
    when pytest captures stdout (no ``-s``), so prefer setting this in harnesses.
VLLM_TEST_ELASTIC_EP_PERF_RUN_GSM8K
    If ``1``, also run a short GSM8K check (default off for speed).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pytest
import requests

from ..utils import RemoteOpenAIServer, multi_gpu_test

MODEL_NAME = "deepseek-ai/DeepSeek-V2-Lite-Chat"
MAX_NUM_SEQS = 32
NUM_GSM8K_QUESTIONS = 64
EXPECTED_ACCURACY = 0.50

# (start, end, status) from a single client request.
Sample = tuple[float, float, int | None]


@pytest.fixture(autouse=True)
def cleanup_ray_between_tests():
    """Force-stop any lingering Ray processes between tests."""
    subprocess.run(["ray", "stop", "--force"], timeout=30, capture_output=True)
    time.sleep(5)
    yield


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _send_scale_command(server: RemoteOpenAIServer, new_dp_size: int) -> bool:
    url = server.url_for("scale_elastic_ep")
    payload = {"new_data_parallel_size": new_dp_size}
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=300)
    except requests.exceptions.RequestException:
        return False
    return response.status_code == 200


def _traffic_loop(
    server: RemoteOpenAIServer,
    dp_rank: int | None,
    ready: threading.Barrier,
    stop: threading.Event,
    is_probe: bool = False,
) -> list[Sample]:
    """Issue requests until ``stop``; probe hits ``/is_scaling_elastic_ep``."""
    url = server.url_for("is_scaling_elastic_ep" if is_probe else "v1/completions")
    payload = {"model": MODEL_NAME, "prompt": "Hello", "max_tokens": 4}
    headers = None if dp_rank is None else {"X-data-parallel-rank": str(dp_rank)}
    request_payload = None if is_probe else payload
    responses: list[Sample] = []
    is_ready = False
    while not stop.is_set():
        request_start = time.perf_counter()
        try:
            response = requests.post(
                url, json=request_payload, headers=headers, timeout=120
            )
            status_code = response.status_code
        except requests.exceptions.RequestException:
            status_code = None
        responses.append((request_start, time.perf_counter(), status_code))
        if status_code == 200 and not is_ready:
            ready.wait(timeout=120)
            is_ready = True
        time.sleep(0.05)
    return responses


def _latencies_ms(samples: list[Sample], status: int | None = 200) -> list[float]:
    return [
        (end - start) * 1000.0
        for start, end, code in samples
        if status is None or code == status
    ]


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank percentile on a non-empty pre-sorted list."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    weight = rank - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


@dataclass
class DistStats:
    """Distribution over samples (latency ms or windowed throughput rps)."""

    count: int = 0
    min_v: float = float("nan")
    mean_v: float = float("nan")
    stdev_v: float = float("nan")
    p50_v: float = float("nan")
    p90_v: float = float("nan")
    p95_v: float = float("nan")
    p99_v: float = float("nan")
    max_v: float = float("nan")

    @classmethod
    def from_values(cls, values: list[float]) -> DistStats:
        if not values:
            return cls()
        ordered = sorted(values)
        return cls(
            count=len(ordered),
            min_v=ordered[0],
            mean_v=statistics.fmean(ordered),
            stdev_v=statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
            p50_v=_percentile(ordered, 50),
            p90_v=_percentile(ordered, 90),
            p95_v=_percentile(ordered, 95),
            p99_v=_percentile(ordered, 99),
            max_v=ordered[-1],
        )

    def format_line(self, name: str, unit: str) -> str:
        if self.count == 0:
            return f"  {name}: n=0"
        return (
            f"  {name}: n={self.count} "
            f"min={self.min_v:.1f} mean={self.mean_v:.1f} "
            f"stdev={self.stdev_v:.1f} "
            f"p50={self.p50_v:.1f} p90={self.p90_v:.1f} "
            f"p95={self.p95_v:.1f} p99={self.p99_v:.1f} "
            f"max={self.max_v:.1f} ({unit})"
        )


# Back-compat aliases used in report fields.
LatencyStats = DistStats


@dataclass
class PhaseStats:
    name: str
    duration_s: float
    ok: DistStats
    rejected_503: DistStats
    ok_throughput: DistStats
    errors: int
    success_rps: float

    def format_block(self) -> str:
        lines = [
            f"[{self.name}] duration={self.duration_s:.3f}s "
            f"success_rps={self.success_rps:.2f} errors={self.errors}",
            self.ok.format_line("ok_latency", "ms"),
            self.rejected_503.format_line("503_latency", "ms"),
            self.ok_throughput.format_line("ok_throughput", "rps"),
        ]
        return "\n".join(lines)


@dataclass
class ScalePerfReport:
    label: str
    backend: str
    traffic_mode: str
    enforce_eager: bool
    source_dp: int
    target_dp: int
    scale_seconds: float
    downtime_seconds: float
    prep_seconds: float
    ok_during_prep: int
    # Upper bound on how much commit time a prep sample can contain: the gap
    # between the last OK probe and the 503 that revealed the commit gate.
    prep_boundary_lag_s: float
    phases: list[PhaseStats] = field(default_factory=list)
    overall_ok: DistStats = field(default_factory=DistStats)
    overall_503: DistStats = field(default_factory=DistStats)
    # Serving while scale prep runs (before downtime / first 503).
    prep_ok_latency: DistStats = field(default_factory=DistStats)
    prep_ok_throughput: DistStats = field(default_factory=DistStats)
    # Pre-scale steady state, same measurement rules: reference for judging
    # whether prep latency/throughput actually regressed.
    base_ok_latency: DistStats = field(default_factory=DistStats)
    base_ok_throughput: DistStats = field(default_factory=DistStats)
    # Provenance of the worst OK prep sample (helps explain large max).
    prep_max_lat_ms: float = float("nan")
    prep_max_start_offset_s: float = float("nan")  # start - scale_start
    prep_max_end_before_gate_s: float = float("nan")  # prep_end - end
    base_max_lat_ms: float = float("nan")
    # Wall clock at scale_start for correlating with server prep-timer logs.
    scale_start_unix: float = float("nan")
    # Per-request timelines for plotting (times relative to scale_start).
    # Each point: {t_start_s, t_end_s, lat_ms, status}.
    prep_timeline: list[dict[str, float | int | None]] = field(default_factory=list)
    base_timeline: list[dict[str, float | int | None]] = field(default_factory=list)

    def format(self) -> str:
        direction = f"{self.source_dp}->{self.target_dp}"
        header = (
            f"[Elastic EP perf][{self.label}][{self.backend}]"
            f"[{direction}][traffic={self.traffic_mode}]"
            f"[eager={self.enforce_eager}]"
        )
        summary = (
            f"  scale_seconds={self.scale_seconds:.3f} "
            f"downtime_seconds={self.downtime_seconds:.3f} "
            f"prep_seconds={self.prep_seconds:.3f} "
            f"ok_during_prep={self.ok_during_prep} "
            f"prep_boundary_lag_s={self.prep_boundary_lag_s:.3f}"
        )
        max_note = (
            f"  prep_max_sample: lat={self.prep_max_lat_ms:.1f}ms "
            f"started={self.prep_max_start_offset_s:.3f}s_after_scale "
            f"finished={self.prep_max_end_before_gate_s:.3f}s_before_503_gate "
            f"(baseline_max={self.base_max_lat_ms:.1f}ms)"
        )
        blocks = [
            header,
            summary,
            max_note,
            # Explicit no-downtime scale window (prep).
            self.prep_ok_latency.format_line("scale_no_downtime_ok_latency", "ms"),
            self.prep_ok_throughput.format_line(
                "scale_no_downtime_ok_throughput", "rps"
            ),
            # Pre-scale reference for the same metrics.
            self.base_ok_latency.format_line("baseline_ok_latency", "ms"),
            self.base_ok_throughput.format_line("baseline_ok_throughput", "rps"),
            # All phases mixed (warmup + prep + downtime + recovery). Kept for
            # debugging only; never quote these as prep numbers.
            self.overall_ok.format_line("all_phases_ok_latency", "ms"),
            self.overall_503.format_line("all_phases_503_latency", "ms"),
        ]
        for phase in self.phases:
            blocks.append(phase.format_block())
        # One-line row for easy spreadsheet paste.
        # Latency/throughput columns are prepare-phase only (not overall).
        blocks.append(
            "  csv: "
            f"label={self.label},backend={self.backend},"
            f"dir={direction},traffic={self.traffic_mode},"
            f"eager={self.enforce_eager},"
            f"scale_s={self.scale_seconds:.3f},"
            f"downtime_s={self.downtime_seconds:.3f},"
            f"prep_s={self.prep_seconds:.3f},"
            f"ok_prep={self.ok_during_prep},"
            f"ok_n={self.prep_ok_latency.count},"
            f"rej_n={self.overall_503.count},"
            f"prep_lag_s={self.prep_boundary_lag_s:.3f},"
            f"base_lat_n={self.base_ok_latency.count},"
            f"base_lat_mean_ms={self.base_ok_latency.mean_v:.1f},"
            f"base_lat_p50_ms={self.base_ok_latency.p50_v:.1f},"
            f"base_lat_p90_ms={self.base_ok_latency.p90_v:.1f},"
            f"base_lat_p99_ms={self.base_ok_latency.p99_v:.1f},"
            f"base_lat_max_ms={self.base_ok_latency.max_v:.1f},"
            f"base_rps_n={self.base_ok_throughput.count},"
            f"base_rps_mean={self.base_ok_throughput.mean_v:.1f},"
            f"base_rps_p50={self.base_ok_throughput.p50_v:.1f},"
            f"prep_lat_min_ms={self.prep_ok_latency.min_v:.1f},"
            f"prep_lat_mean_ms={self.prep_ok_latency.mean_v:.1f},"
            f"prep_lat_p50_ms={self.prep_ok_latency.p50_v:.1f},"
            f"prep_lat_p90_ms={self.prep_ok_latency.p90_v:.1f},"
            f"prep_lat_p99_ms={self.prep_ok_latency.p99_v:.1f},"
            f"prep_lat_max_ms={self.prep_ok_latency.max_v:.1f},"
            f"prep_max_start_s={self.prep_max_start_offset_s:.3f},"
            f"prep_max_before_gate_s={self.prep_max_end_before_gate_s:.3f},"
            f"base_max_ms={self.base_max_lat_ms:.1f},"
            f"prep_rps_n={self.prep_ok_throughput.count},"
            f"prep_rps_min={self.prep_ok_throughput.min_v:.1f},"
            f"prep_rps_mean={self.prep_ok_throughput.mean_v:.1f},"
            f"prep_rps_stdev={self.prep_ok_throughput.stdev_v:.1f},"
            f"prep_rps_p50={self.prep_ok_throughput.p50_v:.1f},"
            f"prep_rps_p90={self.prep_ok_throughput.p90_v:.1f},"
            f"prep_rps_p95={self.prep_ok_throughput.p95_v:.1f},"
            f"prep_rps_p99={self.prep_ok_throughput.p99_v:.1f},"
            f"prep_rps_max={self.prep_ok_throughput.max_v:.1f}"
        )
        return "\n".join(blocks)

    def emit(self) -> None:
        """Print the report and, if configured, append it as JSON.

        The JSON sink matters because pytest discards captured stdout for
        passing tests unless ``-s`` is in effect.
        """
        print(self.format())
        sys.stdout.flush()

        path = os.getenv("VLLM_TEST_ELASTIC_EP_PERF_JSON")
        if not path:
            return
        record = asdict(self)
        record["direction"] = f"{self.source_dp}->{self.target_dp}"
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def _timeline(
    samples: list[Sample],
    *,
    t0: float,
) -> list[dict[str, float | int | None]]:
    """Per-request points with times relative to ``t0`` (usually scale_start)."""
    out: list[dict[str, float | int | None]] = []
    for start, end, code in samples:
        out.append(
            {
                "t_start_s": start - t0,
                "t_end_s": end - t0,
                "lat_ms": (end - start) * 1000.0,
                "status": code,
            }
        )
    out.sort(key=lambda p: float(p["t_end_s"] or 0.0))
    return out


def _downtime_bounds(
    probe: list[Sample],
) -> tuple[float, float, float]:
    """Return (downtime_s, first_503_start, last_503_end).

    Downtime matches ``test_elastic_ep``: first 503 end -> first 200 end after
    the last 503.
    """
    rejected = [(start, end) for start, end, status in probe if status == 503]
    if not rejected:
        return 0.0, float("nan"), float("nan")
    first_503_start = rejected[0][0]
    last_503_end = rejected[-1][1]
    recovered_end = next(
        end for _, end, status in probe if status == 200 and end > last_503_end
    )
    return recovered_end - rejected[0][1], first_503_start, last_503_end


def _slice_samples(
    samples: list[Sample], start: float, end: float
) -> list[Sample]:
    """Samples whose request midpoint falls in ``[start, end)``."""
    out: list[Sample] = []
    for s, e, code in samples:
        mid = 0.5 * (s + e)
        if start <= mid < end:
            out.append((s, e, code))
    return out


def _fully_contained_samples(
    samples: list[Sample], start: float, end: float
) -> list[Sample]:
    """Samples whose full lifetime is inside ``[start, end)``.

    Matches ``test_elastic_ep``'s "during preparation" definition: request
    starts at/after ``start`` and completes before ``end``. Use this for
    prepare-phase latency so warmup/commit-straddling requests cannot leak in.
    """
    return [
        (s, e, code) for s, e, code in samples if start <= s and e < end
    ]


def _windowed_throughput_rps(
    samples: list[Sample],
    window_start: float,
    window_end: float,
    *,
    status: int = 200,
    bucket_s: float = 0.5,
) -> list[float]:
    """Per-bucket success throughput (rps) over ``[window_start, window_end)``.

    Each bucket contributes one sample so percentiles describe throughput
    stability during the window (not a single average rps).

    Attribution uses the request completion time so only responses that
    finish inside the window are counted (no midpoint bleed across phases).
    """
    if window_end <= window_start or bucket_s <= 0:
        return []
    duration = window_end - window_start
    num_buckets = max(1, math.ceil(duration / bucket_s))
    counts = [0] * num_buckets
    for _start, end, code in samples:
        if code != status:
            continue
        if end < window_start or end >= window_end:
            continue
        idx = min(num_buckets - 1, int((end - window_start) / bucket_s))
        counts[idx] += 1
    rps: list[float] = []
    for i, count in enumerate(counts):
        bucket_start = window_start + i * bucket_s
        bucket_end = min(window_end, bucket_start + bucket_s)
        width = bucket_end - bucket_start
        if width <= 0:
            continue
        rps.append(count / width)
    return rps


def _phase_stats(
    name: str,
    samples: list[Sample],
    duration_s: float,
    *,
    window_start: float,
    window_end: float,
    rps_bucket_s: float,
) -> PhaseStats:
    ok = _latencies_ms(samples, 200)
    rej = _latencies_ms(samples, 503)
    errors = sum(1 for _, _, code in samples if code not in (200, 503))
    success_rps = (len(ok) / duration_s) if duration_s > 0 else float("nan")
    throughput = DistStats.from_values(
        _windowed_throughput_rps(
            samples,
            window_start,
            window_end,
            status=200,
            bucket_s=rps_bucket_s,
        )
    )
    return PhaseStats(
        name=name,
        duration_s=duration_s,
        ok=DistStats.from_values(ok),
        rejected_503=DistStats.from_values(rej),
        ok_throughput=throughput,
        errors=errors,
        success_rps=success_rps,
    )


def _scale_with_traffic_perf(
    server: RemoteOpenAIServer,
    source_dp_size: int,
    new_dp_size: int,
    traffic_mode: str,
    *,
    enforce_eager: bool,
    backend: str,
    label: str,
) -> ScalePerfReport:
    warmup_s = _env_float("VLLM_TEST_ELASTIC_EP_PERF_WARMUP_S", 5.0)
    cooldown_s = _env_float("VLLM_TEST_ELASTIC_EP_PERF_COOLDOWN_S", 5.0)
    rps_bucket_s = _env_float("VLLM_TEST_ELASTIC_EP_PERF_RPS_WINDOW_S", 0.5)

    traffic_clients: list[int | None] = []
    if traffic_mode == "light":
        traffic_clients = [0]
    elif traffic_mode == "heavy":
        traffic_clients = [None] * source_dp_size
    # "none": probe only

    clients = [(None, True)] + [(rank, False) for rank in traffic_clients]
    ready = threading.Barrier(len(clients) + 1)
    stop = threading.Event()

    with ThreadPoolExecutor(max_workers=max(1, len(clients))) as executor:
        futures = [
            executor.submit(_traffic_loop, server, rank, ready, stop, is_probe)
            for rank, is_probe in clients
        ]
        try:
            ready.wait(timeout=120)
            warmup_start = time.perf_counter()
            time.sleep(warmup_s)

            scale_start = time.perf_counter()
            scale_start_unix = time.time()
            assert _send_scale_command(server, new_dp_size)
            scale_end = time.perf_counter()
            scale_seconds = scale_end - scale_start

            time.sleep(cooldown_s)
            cooldown_end = time.perf_counter()
        finally:
            stop.set()
        probe_result, *traffic_results = [
            future.result(timeout=120) for future in futures
        ]

    all_traffic = [s for result in traffic_results for s in result]
    bad_statuses = {
        status
        for _, _, status in [*probe_result, *all_traffic]
        if status not in (200, 503)
    }
    assert not bad_statuses, f"traffic got unexpected statuses {bad_statuses}"

    downtime_s, first_503_start, last_503_end = _downtime_bounds(probe_result)
    probe_503 = [start for start, _, status in probe_result if status == 503]
    assert probe_503, "Scaling probe did not observe commit"
    if traffic_mode != "none":
        assert any(
            status == 200
            and scale_start <= request_start
            and request_end < probe_503[0]
            for request_start, request_end, status in all_traffic
        ), "No request completed successfully during preparation"

    prep_end = first_503_start if not math.isnan(first_503_start) else scale_end
    prep_seconds = max(prep_end - scale_start, 0.0)
    # Strict containment: exclude warmup/commit-straddling requests from prep
    # latency/throughput (same rule as the "ok during preparation" assert).
    prep_samples = _fully_contained_samples(all_traffic, scale_start, prep_end)
    ok_during_prep = sum(1 for _, _, status in prep_samples if status == 200)
    prep_ok_latency = DistStats.from_values(_latencies_ms(prep_samples, 200))
    prep_ok_throughput = DistStats.from_values(
        _windowed_throughput_rps(
            prep_samples,
            scale_start,
            prep_end,
            status=200,
            bucket_s=rps_bucket_s,
        )
    )

    # Locate the worst OK prep sample so a large max can be explained:
    # near the 503 gate? early in prep? or similar to baseline max?
    prep_ok = [(s, e) for s, e, code in prep_samples if code == 200]
    if prep_ok:
        worst_s, worst_e = max(prep_ok, key=lambda se: se[1] - se[0])
        prep_max_lat_ms = (worst_e - worst_s) * 1000.0
        prep_max_start_offset_s = worst_s - scale_start
        prep_max_end_before_gate_s = prep_end - worst_e
    else:
        prep_max_lat_ms = float("nan")
        prep_max_start_offset_s = float("nan")
        prep_max_end_before_gate_s = float("nan")

    # The probe only samples the commit gate every poll interval, so prep_end
    # can trail the real gate flip. This lag bounds how much commit time a
    # prep-attributed request can possibly include.
    ok_probe_ends = [
        end for _, end, status in probe_result if status == 200 and end <= prep_end
    ]
    prep_boundary_lag_s = (
        prep_end - max(ok_probe_ends) if ok_probe_ends else float("nan")
    )

    # Pre-scale steady state under identical rules, as the reference point for
    # prep latency/throughput.
    base_samples = _fully_contained_samples(all_traffic, warmup_start, scale_start)
    base_ok_latency = DistStats.from_values(_latencies_ms(base_samples, 200))
    base_ok_throughput = DistStats.from_values(
        _windowed_throughput_rps(
            base_samples,
            warmup_start,
            scale_start,
            status=200,
            bucket_s=rps_bucket_s,
        )
    )
    base_max_lat_ms = base_ok_latency.max_v

    # Phase windows (wall-clock).
    phases: list[PhaseStats] = []
    if traffic_mode != "none":
        phases.append(
            _phase_stats(
                "warmup",
                _slice_samples(all_traffic, warmup_start, scale_start),
                scale_start - warmup_start,
                window_start=warmup_start,
                window_end=scale_start,
                rps_bucket_s=rps_bucket_s,
            )
        )
        phases.append(
            _phase_stats(
                "during_prep",
                prep_samples,
                prep_seconds,
                window_start=scale_start,
                window_end=prep_end,
                rps_bucket_s=rps_bucket_s,
            )
        )
        if not math.isnan(first_503_start):
            recovery_end = scale_end
            # Prefer probe-derived recovery end when available.
            recovered = [
                end
                for _, end, status in probe_result
                if status == 200 and end > last_503_end
            ]
            if recovered:
                recovery_end = recovered[0]
            phases.append(
                _phase_stats(
                    "during_downtime",
                    _slice_samples(all_traffic, first_503_start, recovery_end),
                    max(recovery_end - first_503_start, 0.0),
                    window_start=first_503_start,
                    window_end=recovery_end,
                    rps_bucket_s=rps_bucket_s,
                )
            )
            phases.append(
                _phase_stats(
                    "after_recovery",
                    _slice_samples(all_traffic, recovery_end, cooldown_end),
                    max(cooldown_end - recovery_end, 0.0),
                    window_start=recovery_end,
                    window_end=cooldown_end,
                    rps_bucket_s=rps_bucket_s,
                )
            )
        else:
            phases.append(
                _phase_stats(
                    "after_scale",
                    _slice_samples(all_traffic, scale_end, cooldown_end),
                    max(cooldown_end - scale_end, 0.0),
                    window_start=scale_end,
                    window_end=cooldown_end,
                    rps_bucket_s=rps_bucket_s,
                )
            )

    report = ScalePerfReport(
        label=label,
        backend=backend,
        traffic_mode=traffic_mode,
        enforce_eager=enforce_eager,
        source_dp=source_dp_size,
        target_dp=new_dp_size,
        scale_seconds=scale_seconds,
        downtime_seconds=downtime_s,
        prep_seconds=prep_seconds,
        ok_during_prep=ok_during_prep,
        prep_boundary_lag_s=prep_boundary_lag_s,
        phases=phases,
        overall_ok=DistStats.from_values(_latencies_ms(all_traffic, 200)),
        overall_503=DistStats.from_values(_latencies_ms(all_traffic, 503)),
        prep_ok_latency=prep_ok_latency,
        prep_ok_throughput=prep_ok_throughput,
        base_ok_latency=base_ok_latency,
        base_ok_throughput=base_ok_throughput,
        prep_max_lat_ms=prep_max_lat_ms,
        prep_max_start_offset_s=prep_max_start_offset_s,
        prep_max_end_before_gate_s=prep_max_end_before_gate_s,
        base_max_lat_ms=base_max_lat_ms,
        scale_start_unix=scale_start_unix,
        # Times relative to scale_start so prep is [0, prep_seconds) and
        # baseline points sit at negative t.
        prep_timeline=_timeline(prep_samples, t0=scale_start),
        base_timeline=_timeline(base_samples, t0=scale_start),
    )
    report.emit()
    return report


def _base_serve_args(
    dp_size: int,
    enforce_eager: bool,
    all2all_backend: str,
) -> list[str]:
    args = [
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.8",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--enable-expert-parallel",
        "--all2all-backend",
        all2all_backend,
        "--enable-elastic-ep",
        "--enable-eplb",
        "--eplb-config.num_redundant_experts",
        "0",
        "--eplb-config.use_async",
        "true",
        "--eplb-config.step_interval",
        "300",
        "--eplb-config.window_size",
        "5",
        "--data-parallel-backend",
        "ray",
        "--data-parallel-size",
        str(dp_size),
        "--api-server-count",
        "1",
        "--disable-access-log-for-endpoints",
        "/is_scaling_elastic_ep",
    ]
    leader_address = os.environ.get("LEADER_ADDRESS")
    if leader_address:
        args.extend(["--data-parallel-address", leader_address])
    if enforce_eager:
        args.append("--enforce-eager")
    return args


def _maybe_run_gsm8k(server: RemoteOpenAIServer, stage: str) -> None:
    if not _env_bool("VLLM_TEST_ELASTIC_EP_PERF_RUN_GSM8K", False):
        return
    from ..evals.gsm8k.gsm8k_eval import evaluate_gsm8k

    assert server.port is not None
    result = evaluate_gsm8k(
        num_questions=NUM_GSM8K_QUESTIONS,
        host=f"http://{server.host}",
        port=server.port,
    )
    accuracy = result["accuracy"]
    print(
        f"[{stage}] GSM8K accuracy: {accuracy:.3f} "
        f"({result['num_questions']} questions)"
    )
    assert accuracy >= EXPECTED_ACCURACY, (
        f"[{stage}] GSM8K accuracy {accuracy:.3f} is below "
        f"expected threshold {EXPECTED_ACCURACY}"
    )


@pytest.mark.parametrize(
    ("enforce_eager", "traffic_mode"),
    [
        pytest.param(True, "none", id="enforce_eager_none"),
        pytest.param(True, "light", id="enforce_eager_light"),
        pytest.param(True, "heavy", id="enforce_eager_heavy"),
        pytest.param(False, "heavy", id="cuda_graphs_heavy"),
    ],
)
@multi_gpu_test(num_gpus=4)
def test_elastic_ep_scaling_perf(enforce_eager: bool, traffic_mode: str):
    from vllm.distributed.eplb.eplb_communicator import has_nixl

    if not has_nixl():
        pytest.skip("Async EPLB with elastic EP requires NIXL (not installed)")

    initial_dp_size = int(os.getenv("VLLM_TEST_ELASTIC_EP_INITIAL_DP", "2"))
    target_dp_size = int(os.getenv("VLLM_TEST_ELASTIC_EP_TARGET_DP", "4"))
    assert target_dp_size > initial_dp_size

    backend = os.getenv("VLLM_TEST_ELASTIC_EP_ALL2ALL_BACKEND", "nixl_ep")
    label = os.getenv("VLLM_TEST_ELASTIC_EP_PERF_LABEL", "unlabeled")
    vllm_serve_args = _base_serve_args(initial_dp_size, enforce_eager, backend)

    with RemoteOpenAIServer(
        MODEL_NAME, vllm_serve_args, env_dict={}, max_wait_seconds=1200
    ) as server:
        _maybe_run_gsm8k(server, "Initial")

        up = _scale_with_traffic_perf(
            server,
            initial_dp_size,
            target_dp_size,
            traffic_mode,
            enforce_eager=enforce_eager,
            backend=backend,
            label=label,
        )
        _maybe_run_gsm8k(server, "After scale up")

        down = _scale_with_traffic_perf(
            server,
            target_dp_size,
            initial_dp_size,
            traffic_mode,
            enforce_eager=enforce_eager,
            backend=backend,
            label=label,
        )
        _maybe_run_gsm8k(server, "After scale down")

        print("\nPerf Summary:")
        print(
            f"  label={label} backend={backend} "
            f"eager={enforce_eager} traffic={traffic_mode}"
        )
        for name, report in (("scale_up", up), ("scale_down", down)):
            print(
                f"  {name}:   scale={report.scale_seconds:.3f}s "
                f"downtime={report.downtime_seconds:.3f}s "
                f"prep={report.prep_seconds:.3f}s "
                f"prep_lag={report.prep_boundary_lag_s:.3f}s"
            )
            print(
                f"    prep     n={report.prep_ok_latency.count} "
                f"lat_p50={report.prep_ok_latency.p50_v:.1f}ms "
                f"lat_p99={report.prep_ok_latency.p99_v:.1f}ms "
                f"lat_max={report.prep_ok_latency.max_v:.1f}ms "
                f"rps_mean={report.prep_ok_throughput.mean_v:.1f}"
            )
            print(
                f"    prep_max @{report.prep_max_start_offset_s:.3f}s_after_scale "
                f"finished_{report.prep_max_end_before_gate_s:.3f}s_before_gate "
                f"(lag={report.prep_boundary_lag_s:.3f}s)"
            )
            print(
                f"    baseline n={report.base_ok_latency.count} "
                f"lat_p50={report.base_ok_latency.p50_v:.1f}ms "
                f"lat_p99={report.base_ok_latency.p99_v:.1f}ms "
                f"lat_max={report.base_ok_latency.max_v:.1f}ms "
                f"rps_mean={report.base_ok_throughput.mean_v:.1f}"
            )

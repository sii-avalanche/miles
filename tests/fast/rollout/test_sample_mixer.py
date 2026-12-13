from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-cpu", labels=[])

import asyncio
import random
from argparse import Namespace
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace

import pytest

import miles.rollout.fully_async_rollout as fully_async
from miles.rollout.base_types import RolloutFnConstructorInput, RolloutFnTrainInput
from miles.rollout.data_source import RolloutDataSourceWithBuffer
from miles.rollout.filter_hub.base_types import FilterOutput
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput, DefaultDataBuffer
from miles.rollout.sample_mixer import (
    SampleMixer,
    compute_target_concurrency_shares,
    extract_sample_domain,
    parse_sample_mixer_initial_latencies,
    parse_sample_mixer_max_in_flight,
    parse_sample_mixer_ratios,
    validate_sample_mixer_args,
)
from miles.utils.types import Sample, WeightVersionSpan, WeightVersionsPerCall


class _DomainFakeDataSource:
    """In-memory multi-domain DataSource implementing get_samples_for_domain for async E2E tests."""

    def __init__(self, domains: list[str], *, n_samples_per_prompt: int = 2) -> None:
        self.domains = list(domains)
        self.n_samples_per_prompt = n_samples_per_prompt
        self.next_group_index = 0
        self.next_sample_index = 0
        self.dispatched_by_domain: Counter[str] = Counter()
        self.recycled: dict[str, deque[list[Sample]]] = {d: deque() for d in domains}
        self._flat_idx = 0

    def _make_group(self, domain: str) -> list[Sample]:
        gid = self.next_group_index
        self.next_group_index += 1
        group = []
        for _ in range(self.n_samples_per_prompt):
            s = Sample(
                index=self.next_sample_index,
                group_index=gid,
                prompt=f"{domain}-{gid}",
                metadata={"task_domain": domain},
            )
            self.next_sample_index += 1
            group.append(s)
        self.dispatched_by_domain[domain] += 1
        return group

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        out = []
        for _ in range(num_samples):
            domain = self.domains[self._flat_idx % len(self.domains)]
            self._flat_idx += 1
            out.append(self._make_group(domain))
        return out

    def get_samples_for_domain(self, domain: str, num_samples: int = 1) -> list[list[Sample]]:
        out = []
        for _ in range(num_samples):
            if self.recycled[domain]:
                out.append(self.recycled[domain].popleft())
            else:
                out.append(self._make_group(domain))
        return out

    def add_samples(self, groups: list[list[Sample]]) -> None:
        for group in groups:
            d = group[0].metadata["task_domain"]
            self.recycled[d].append(group)


def _make_async_args(**overrides) -> Namespace:
    defaults = dict(
        fully_async=True,
        rollout_global_dataset=True,
        rollout_batch_size=16,
        n_samples_per_prompt=2,
        async_max_concurrent_samples=40,
        async_data_buffer_capacity_factor=2.0,
        async_data_buffer_sampling_mode="fifo",
        async_unused_samples_handler="drop",
        custom_async_data_buffer_path=None,
        custom_async_data_buffer_path_per_model=None,
        dynamic_sampling_filter_path="fake.keep_filter",
        reward_key=None,
        rollout_sample_filter_path=None,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
        sglang_router_request_timeout_secs=14400,
        eval_num_gpus=0,
        rollout_submission_granularity="group",
        max_weight_staleness=None,
        megatron_config=None,
        use_miles_dashboard=False,
        rollout_seed=42,
        sample_mixer_ratios=None,
        sample_mixer_domain_key="task_domain",
        sample_mixer_ema_alpha=0.2,
        sample_mixer_min_accept_rate=0.15,
        sample_mixer_concurrency_min_share=0.0,
        sample_mixer_concurrency_max_share=0.85,
        sample_mixer_latency_weight=0.5,
        sample_mixer_initial_latencies=None,
        sample_mixer_max_in_flight=None,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def test_parse_and_validate_ratios_for_n_domains() -> None:
    assert parse_sample_mixer_ratios(None) is None
    assert parse_sample_mixer_ratios("swe=2,terminal=2") == pytest.approx({"swe": 0.5, "terminal": 0.5})
    assert parse_sample_mixer_ratios('{"swe": 4, "terminal": 4, "cyber": 2}') == pytest.approx(
        {"swe": 0.4, "terminal": 0.4, "cyber": 0.2}
    )
    with pytest.raises(ValueError, match="Duplicate"):
        parse_sample_mixer_ratios("swe=1,swe=2")
    with pytest.raises(ValueError, match="> 0"):
        parse_sample_mixer_ratios({"swe": 0.0, "terminal": 1.0})
    with pytest.raises(ValueError, match="Infeasible concurrency upper bound"):
        validate_sample_mixer_args(
            _make_async_args(sample_mixer_ratios="a=1,b=1", sample_mixer_concurrency_max_share=0.4)
        )
    with pytest.raises(ValueError, match="Infeasible concurrency lower bound"):
        validate_sample_mixer_args(
            _make_async_args(sample_mixer_ratios="a=1,b=1,c=1", sample_mixer_concurrency_min_share=0.4)
        )


def test_extract_domain_supports_nested_keys_and_fails_on_missing() -> None:
    s = Sample(index=0, group_index=0, metadata={"routing": {"domain": "cyber"}})
    assert extract_sample_domain(s, "routing.domain") == "cyber"
    with pytest.raises(ValueError, match="missing domain key"):
        extract_sample_domain(Sample(index=1, group_index=1, metadata={}), "task_domain")


def test_littles_law_concurrency_shares_and_clamping() -> None:
    # Matches Round-2 empirical stats: swe 54% keep & 2x slower vs terminal 90% keep & 1x latency
    shares = compute_target_concurrency_shares(
        {"swe": 0.5, "terminal": 0.5},
        {"swe": 0.54, "terminal": 0.90},
        {"swe": 2.0, "terminal": 1.0},
        min_share=0.05,
        max_share=0.85,
    )
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares["swe"] == pytest.approx(0.7692, abs=1e-3)
    assert shares["terminal"] == pytest.approx(0.2308, abs=1e-3)

    # 3-domain extreme clamping still projects cleanly onto the clipped simplex
    clamped = compute_target_concurrency_shares(
        {"a": 0.5, "b": 0.3, "c": 0.2},
        {"a": 0.1, "b": 0.9, "c": 0.9},
        {"a": 10.0, "b": 1.0, "c": 1.0},
        min_share=0.10,
        max_share=0.75,
    )
    assert sum(clamped.values()) == pytest.approx(1.0)
    assert clamped["a"] == pytest.approx(0.75)
    assert all(0.10 - 1e-9 <= v <= 0.75 + 1e-9 for v in clamped.values())


def test_data_source_per_domain_queues_recycle_and_save_load(tmp_path: Path) -> None:
    samples = [
        Sample(prompt=f"swe-{i}", metadata={"task_domain": "swe"}) for i in range(3)
    ] + [
        Sample(prompt=f"term-{i}", metadata={"task_domain": "terminal"}) for i in range(2)
    ] + [
        Sample(prompt=f"cyb-{i}", metadata={"task_domain": "cyber"}) for i in range(2)
    ]

    def _build_source(save_dir=None, load_dir=None, ratios="swe=1,terminal=1,cyber=1"):
        src = RolloutDataSourceWithBuffer.__new__(RolloutDataSourceWithBuffer)
        src.args = SimpleNamespace(
            rollout_global_dataset=True,
            rollout_shuffle=False,
            rollout_seed=42,
            n_samples_per_prompt=2,
            buffer_filter_path=None,
            save=str(save_dir) if save_dir else None,
            load=str(load_dir) if load_dir else None,
            sample_mixer_ratios=ratios,
            sample_mixer_domain_key="task_domain",
            sample_mixer_ema_alpha=0.15,
            sample_mixer_min_accept_rate=0.15,
            sample_mixer_concurrency_min_share=0.0,
            sample_mixer_concurrency_max_share=0.85,
            sample_mixer_latency_weight=0.5,
        )
        src.epoch_id = 0
        src.sample_group_index = 0
        src.sample_index = 0
        src.sample_offset = 0
        src.seed = 42
        src.metadata = {}
        src.system_prompt = None
        src.tokenizer = None
        src.dataset = SimpleNamespace(samples=list(samples), shuffle=lambda e: None)
        src._domain_key = "task_domain"
        src._domain_samples = None
        src._domain_offsets = {}
        src._domain_epochs = {}
        src._init_domain_partitions()
        src.buffer = []
        src._domain_buffers = {d: [] for d in src._domain_samples}
        src.buffer_filter = lambda args, rid, buf, n: [buf.pop(0) for _ in range(min(n, len(buf)))]
        return src

    src = _build_source(save_dir=tmp_path)
    # Pull 4 swe prompts (wraps swe epoch 0 -> 1 independently of terminal/cyber)
    swe_prompts = [src.get_samples_for_domain("swe", 1)[0][0].prompt for _ in range(4)]
    assert swe_prompts == ["swe-0", "swe-1", "swe-2", "swe-0"]
    assert src._domain_epochs["swe"] == 1
    assert src._domain_epochs["terminal"] == 0

    # Recycled groups return to their own domain queue
    recycled_cyber = src.get_samples_for_domain("cyber", 1)
    assert recycled_cyber[0][0].prompt == "cyb-0"
    src.add_samples(recycled_cyber)
    assert src.get_buffer_length() == 1
    assert src.get_samples_for_domain("cyber", 1)[0][0].prompt == "cyb-0"
    assert src.get_samples_for_domain("terminal", 1)[0][0].prompt == "term-0"

    # Save & restore exact per-domain cursors
    src.save(rollout_id=5)
    restored = _build_source(load_dir=tmp_path)
    restored.load(rollout_id=5)
    assert restored.get_samples_for_domain("swe", 1)[0][0].prompt == "swe-1"
    assert restored.get_samples_for_domain("terminal", 1)[0][0].prompt == "term-1"
    assert restored.get_samples_for_domain("cyber", 1)[0][0].prompt == "cyb-1"

    # Unconfigured domain fails fast
    with pytest.raises(ValueError, match="unconfigured domains"):
        _build_source(ratios="swe=1,terminal=1")


def test_sample_mixer_accounting_and_state_roundtrip() -> None:
    mixer = SampleMixer({"swe": 0.5, "terminal": 0.5}, ema_alpha=0.25)
    t0 = mixer.on_dispatch("swe", now=10.0)
    mixer.on_complete("swe", outcome="aborted", latency_s=99.0)
    assert mixer._states["swe"].aborted == 1
    assert mixer._states["swe"].ewma_accept_rate == pytest.approx(0.5)
    assert mixer._states["swe"].ewma_latency_s is None

    mixer.on_dispatch("swe", now=t0)
    mixer.on_complete("swe", outcome="accepted", latency_s=4.0)
    mixer.on_stale("swe")
    assert mixer._states["swe"].buffered == 0
    assert mixer._states["swe"].stale == 1

    saved = mixer.state_dict()
    reloaded = SampleMixer({"swe": 0.5, "terminal": 0.5}, ema_alpha=0.25)
    reloaded.load_state_dict(saved)
    assert reloaded._states["swe"].ewma_latency_s == pytest.approx(4.0)
    assert reloaded._states["swe"].stale == 1
    assert reloaded._states["swe"].in_flight == 0


async def _run_async_simulation(
    monkeypatch,
    *,
    domain_specs: dict[str, tuple[float, float, float]],  # domain -> (target_ratio, accept_prob, latency_s)
    use_mixer: bool,
    num_steps: int,
    batch_size: int,
    max_concurrent_groups: int,
    seed: int = 42,
) -> tuple[Counter[str], SampleMixer | None, dict[str, float]]:
    rng = random.Random(seed)
    domains = list(domain_specs)
    ratios = {d: spec[0] for d, spec in domain_specs.items()}

    def _keep_filter(_args, samples: list[Sample]) -> FilterOutput:
        return FilterOutput(keep=bool(samples[0].reward and samples[0].reward > 0.5))

    args = _make_async_args(
        rollout_batch_size=batch_size,
        n_samples_per_prompt=2,
        async_max_concurrent_samples=max_concurrent_groups * 2,
        async_data_buffer_capacity_factor=2.0,
        dynamic_sampling_filter_path="fake.keep_filter",
        sample_mixer_ratios=ratios if use_mixer else None,
        sample_mixer_ema_alpha=0.2,
        sample_mixer_min_accept_rate=0.15,
        sample_mixer_concurrency_max_share=0.85,
        sample_mixer_latency_weight=0.5,
    )

    async def fake_generate(_state, prompt_group, **_kwargs):
        domain = prompt_group[0].metadata["task_domain"]
        _, accept_prob, lat_s = domain_specs[domain]
        jitter = rng.uniform(0.8, 1.2)
        await asyncio.sleep(lat_s * jitter)
        keep = rng.random() < accept_prob
        reward = 1.0 if keep else 0.0
        for s in prompt_group:
            s.status = Sample.Status.COMPLETED
            s.reward = reward
        return prompt_group

    monkeypatch.setattr(fully_async, "generate_and_rm_group", fake_generate)
    monkeypatch.setattr(fully_async, "GenerateState", lambda a: SimpleNamespace(args=a, sampling_params={}))
    monkeypatch.setattr("miles.rollout.fully_async_data_buffer.load_function", lambda _p: _keep_filter)

    ds = _DomainFakeDataSource(domains, n_samples_per_prompt=2)
    rollout = fully_async.FullyAsyncRolloutFn(RolloutFnConstructorInput(args=args, data_source=ds))
    consumed: Counter[str] = Counter()
    last_metrics: dict[str, float] = {}
    try:
        for step in range(num_steps):
            out = await rollout(RolloutFnTrainInput(rollout_id=step, weight_version=step))
            last_metrics = out.metrics or {}
            assert len(out.samples) == batch_size
            for grp in out.samples:
                consumed[grp[0].metadata["task_domain"]] += 1
    finally:
        await rollout.dispose()
    return consumed, rollout._sample_mixer, last_metrics


def test_2domain_round2_stress_mixer_eliminates_fast_domain_drift(monkeypatch) -> None:
    """Reproduces Round-2 conditions (SWE 54% keep & 2.5x slower vs Terminal 90% keep & 1x fast)."""
    specs = {
        "swe_synth": (0.5, 0.54, 0.015),
        "terminal": (0.5, 0.90, 0.006),
    }
    fifo_consumed, _, _ = asyncio.run(
        _run_async_simulation(monkeypatch, domain_specs=specs, use_mixer=False, num_steps=10, batch_size=16, max_concurrent_groups=20, seed=7)
    )
    fifo_term_share = fifo_consumed["terminal"] / sum(fifo_consumed.values())
    assert fifo_term_share > 0.60, f"Expected FIFO drift toward fast/high-keep terminal, got {fifo_term_share:.3f}"

    mixed_consumed, mixer, metrics = asyncio.run(
        _run_async_simulation(monkeypatch, domain_specs=specs, use_mixer=True, num_steps=10, batch_size=16, max_concurrent_groups=20, seed=7)
    )
    assert mixer is not None
    total = sum(mixed_consumed.values())
    swe_share = mixed_consumed["swe_synth"] / total
    term_share = mixed_consumed["terminal"] / total
    assert abs(swe_share - 0.5) <= 0.04, f"swe_synth share drifted: {swe_share:.3f} ({dict(mixed_consumed)})"
    assert abs(term_share - 0.5) <= 0.04, f"terminal share drifted: {term_share:.3f} ({dict(mixed_consumed)})"
    assert "rollout/sample_mixer/max_ratio_drift" in metrics
    assert "rollout/sample_mixer/swe_synth/accept_rate" in metrics
    # Conservation invariants across every domain
    for d, st in mixer._states.items():
        assert st.dispatched == st.in_flight + st.accepted + st.filtered + st.aborted, (d, st)
        assert st.accepted == st.buffered + st.consumed + st.stale, (d, st)


def test_3domain_heterogeneous_async_mixing_locks_target_ratios(monkeypatch) -> None:
    """Proves general K >= 3 domain support under 3x latency spread and 30%-90% keep-rate spread."""
    specs = {
        "swe_synth": (0.40, 0.50, 0.030),
        "terminal": (0.40, 0.90, 0.010),
        "cyber": (0.20, 0.30, 0.020),
    }
    consumed, mixer, metrics = asyncio.run(
        _run_async_simulation(monkeypatch, domain_specs=specs, use_mixer=True, num_steps=12, batch_size=20, max_concurrent_groups=28, seed=11)
    )
    assert mixer is not None
    total = sum(consumed.values())
    shares = {d: consumed[d] / total for d in specs}
    for d, (target, _, _) in specs.items():
        assert abs(shares[d] - target) <= 0.045, f"Domain {d} share={shares[d]:.3f} vs target={target:.2f} ({dict(consumed)})"
    assert metrics["rollout/sample_mixer/max_ratio_drift"] <= 0.045
    # Verify mixer automatically allocated higher concurrency share to hard/slow domains than fast terminal
    t_shares = mixer.target_concurrency_shares()
    assert t_shares["swe_synth"] > t_shares["terminal"]
    assert t_shares["cyber"] > 0.15


def test_sample_mixer_checkpoint_save_load_and_stale_accounting(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fully_async, "GenerateState", lambda a: SimpleNamespace(args=a, sampling_params={}))
    save_dir = tmp_path / "ckpt"
    args = _make_async_args(
        sample_mixer_ratios="swe_synth=1,terminal=1",
        save=str(save_dir),
        load=str(save_dir),
        max_weight_staleness=1,
    )
    ds = _DomainFakeDataSource(["swe_synth", "terminal"], n_samples_per_prompt=2)
    fn = fully_async.FullyAsyncRolloutFn(RolloutFnConstructorInput(args=args, data_source=ds))
    assert fn._sample_mixer is not None

    t0 = fn._sample_mixer.on_dispatch("swe_synth", now=10.0)
    fn._sample_mixer.on_complete("swe_synth", outcome="accepted", latency_s=20.0 - t0)
    fn._sample_mixer.on_stale("swe_synth")
    assert fn._sample_mixer._states["swe_synth"].buffered == 0
    assert fn._sample_mixer._states["swe_synth"].stale == 1

    fn.save(rollout_id=5)
    fn2 = fully_async.FullyAsyncRolloutFn(RolloutFnConstructorInput(args=args, data_source=ds))
    fn2.load(rollout_id=5)
    assert fn2._sample_mixer is not None
    assert fn2._sample_mixer._states["swe_synth"].ewma_latency_s == pytest.approx(10.0)
    assert fn2._sample_mixer._states["swe_synth"].stale == 1
    assert fn2._sample_mixer._states["swe_synth"].in_flight == 0
    assert fn2._sample_mixer._states["swe_synth"].buffered == 0


def test_initial_latencies_seed_cold_start_and_validate() -> None:
    # Mirrors N266 FC v1.1 (~2100s) vs TB4.1 (~6000s) asymmetry at t=0
    mixer = SampleMixer(
        {"fc_v1_1": 0.5, "terminal_bench_4_1": 0.5},
        ema_alpha=0.25,
        concurrency_min_share=0.15,
        concurrency_max_share=0.85,
        initial_latencies="fc_v1_1=2100,terminal_bench_4_1=6000",
    )
    shares = mixer.target_concurrency_shares()
    assert shares["terminal_bench_4_1"] == pytest.approx(6000.0 / 8100.0, abs=1e-4)
    assert shares["fc_v1_1"] == pytest.approx(2100.0 / 8100.0, abs=1e-4)

    # First 8 dispatches should allocate ~6 TB4.1 / ~2 FC v1.1 immediately (no 50/50 cold start)
    picked = Counter()
    for _ in range(8):
        d = mixer.select_domain_for_dispatch(group_budget=8)
        mixer.on_dispatch(d, now=0.0)
        picked[d] += 1
    assert picked["terminal_bench_4_1"] >= 5 and picked["fc_v1_1"] <= 3

    # Live completion adapts EWMA from prior
    mixer.on_complete("fc_v1_1", outcome="accepted", latency_s=1000.0)
    assert mixer._states["fc_v1_1"].ewma_latency_s == pytest.approx(0.75 * 2100.0 + 0.25 * 1000.0)

    # Checkpoint resume preserves live latency, and keeps prior if saved latency is None
    saved = mixer.state_dict()
    saved["domains"]["terminal_bench_4_1"]["ewma_latency_s"] = None
    reloaded = SampleMixer(
        {"fc_v1_1": 0.5, "terminal_bench_4_1": 0.5},
        initial_latencies={"fc_v1_1": 2100.0, "terminal_bench_4_1": 6000.0},
    )
    reloaded.load_state_dict(saved)
    assert reloaded._states["fc_v1_1"].ewma_latency_s == pytest.approx(mixer._states["fc_v1_1"].ewma_latency_s)
    assert reloaded._states["terminal_bench_4_1"].ewma_latency_s == pytest.approx(6000.0)

    with pytest.raises(ValueError, match="Unknown domain"):
        parse_sample_mixer_initial_latencies("other=100", domains=["fc_v1_1", "terminal_bench_4_1"])
    with pytest.raises(ValueError, match="> 0"):
        parse_sample_mixer_initial_latencies("fc_v1_1=0", domains=["fc_v1_1", "terminal_bench_4_1"])


def test_max_in_flight_per_domain_cap_and_work_conserving_fallback() -> None:
    mixer = SampleMixer(
        {"fc_v1_1": 0.5, "terminal_bench_4_1": 0.5},
        concurrency_min_share=0.10,
        concurrency_max_share=0.85,
        initial_latencies="fc_v1_1=1000,terminal_bench_4_1=5000",
        max_in_flight="terminal_bench_4_1=3",
    )
    # Even though Little's Law wants ~83% TB4.1 (8/10), absolute cap holds TB4.1 at 3 while FC fills the rest
    picked = Counter()
    for _ in range(6):
        d = mixer.select_domain_for_dispatch(group_budget=10)
        mixer.on_dispatch(d, now=0.0)
        picked[d] += 1
    assert picked["terminal_bench_4_1"] == 3
    assert picked["fc_v1_1"] == 3

    # Work-conserving fallback when every domain has reached its absolute cap
    capped_both = SampleMixer(
        {"fc_v1_1": 0.5, "terminal_bench_4_1": 0.5},
        max_in_flight={"fc_v1_1": 1, "terminal_bench_4_1": 1},
    )
    for _ in range(3):
        d = capped_both.select_domain_for_dispatch(group_budget=4)
        capped_both.on_dispatch(d, now=0.0)
    assert sum(s.in_flight for s in capped_both._states.values()) == 3

    with pytest.raises(ValueError, match="Unknown domain"):
        parse_sample_mixer_max_in_flight("unknown=5", domains=["fc_v1_1"])
    with pytest.raises(ValueError, match=">= 1"):
        parse_sample_mixer_max_in_flight("fc_v1_1=0", domains=["fc_v1_1"])
    with pytest.raises(ValueError, match="integer"):
        parse_sample_mixer_max_in_flight({"fc_v1_1": 2.5}, domains=["fc_v1_1"])  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="integer"):
        parse_sample_mixer_max_in_flight({"fc_v1_1": True}, domains=["fc_v1_1"])  # type: ignore[dict-item]


def test_n266_disk_cache_restore_monitor_and_stale_handling(tmp_path: Path, monkeypatch) -> None:
    import json

    def _keep_filter(_args, _samples: list[Sample]) -> FilterOutput:
        return FilterOutput(keep=True)

    monkeypatch.setattr("miles.rollout.fully_async_data_buffer.load_function", lambda _p: _keep_filter)
    cache_dir = tmp_path / "buf_cache"
    mon_dir = tmp_path / "monitor"

    def _make_group(domain: str, idx: int, version: int) -> DataBufferInput:
        prompts = [Sample(index=idx, group_index=idx, prompt=f"{domain}-{idx}", metadata={"source_split": domain})]
        done = [
            Sample(
                index=idx,
                group_index=idx,
                prompt=f"{domain}-{idx}",
                status=Sample.Status.COMPLETED,
                reward=1.0,
                weight_versions=[WeightVersionsPerCall(spans=[WeightVersionSpan(version=str(version), abs_start=0, abs_end=1)])],
                metadata={"source_split": domain},
            )
        ]
        return DataBufferInput(prompt_group=prompts, group=done, domain=domain, dispatch_time=10.0)

    args = _make_async_args(
        rollout_batch_size=4,
        n_samples_per_prompt=1,
        max_weight_staleness=1,
        async_data_buffer_cache_dir=str(cache_dir),
        rollout_monitor_dir=str(mon_dir),
        sample_mixer_ratios="fc_v1_1=0.5,terminal_bench_4_1=0.5",
        sample_mixer_domain_key="source_split",
        sample_mixer_max_in_flight="terminal_bench_4_1=56",
    )
    mixer1 = SampleMixer.from_args(args)
    assert mixer1 is not None
    buf1 = DefaultDataBuffer(
        DataBufferConstructorInput(args=args, unused_handler_fn=lambda _g: None, sample_mixer=mixer1)
    )
    mixer1.on_dispatch("fc_v1_1", now=10.0)
    mixer1.on_dispatch("terminal_bench_4_1", now=10.0)
    asyncio.run(buf1.put(_make_group("fc_v1_1", 0, version=0)))
    asyncio.run(buf1.put(_make_group("terminal_bench_4_1", 1, version=2)))
    assert len(list(cache_dir.glob("group_*.pt"))) == 2

    # Monitor JSONL carries non-mutating sample_mixer snapshot
    mon_lines = [json.loads(l) for l in (mon_dir / "data_buffer.jsonl").read_text().splitlines() if l.strip()]
    assert any("sample_mixer" in r and r["sample_mixer"]["terminal_bench_4_1"]["max_in_flight"] == 56 for r in mon_lines)

    # Restart restores cached .pt files, preserves domain, and syncs SampleMixer buffered counts
    mixer2 = SampleMixer.from_args(args)
    assert mixer2 is not None
    buf2 = DefaultDataBuffer(
        DataBufferConstructorInput(args=args, unused_handler_fn=lambda _g: None, sample_mixer=mixer2)
    )
    assert mixer2._states["fc_v1_1"].buffered == 1
    assert mixer2._states["terminal_bench_4_1"].buffered == 1

    # Consuming at current_version=2 drops stale fc_v1_1 (v0) via on_stale and returns terminal_bench_4_1 (v2)
    got = asyncio.run(buf2.get(current_version=2))
    assert got.domain == "terminal_bench_4_1"
    assert mixer2._states["fc_v1_1"].stale == 1
    assert mixer2._states["fc_v1_1"].buffered == 0
    assert mixer2._states["terminal_bench_4_1"].consumed == 1
    assert mixer2._states["terminal_bench_4_1"].buffered == 0

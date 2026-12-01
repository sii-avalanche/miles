import asyncio
from argparse import Namespace
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from ava_core import remote_service
from ava_core.core import ChatMessage, Trace
from ava_core.generate.core import GenerateFunction
from ava_core.generate.remote_generate import RemoteGenerate, RemoteService, remote_error
from ava_core.rewards.core import Reward
from ava_core.rewards.remote_reward import RemoteReward

from miles.rollout import avacore_rollout
from miles.rollout.avacore_rollout import AvaCoreRollout
from miles.rollout.filter_hub.common_filters import apply_aborted_filter
from miles.utils.types import Sample


def _error(*, retryable=True):
    return remote_error(
        "generate",
        dict(error_type="SandboxReadyTimeoutException", retryable=retryable, recoverable=True, message="not ready"),
        500,
    )


def _adapter(*, attempts=3, timeout=10.0):
    adapter = object.__new__(AvaCoreRollout)
    adapter.args = Namespace(use_rollout_routing_replay=False)
    adapter.grouped = False
    adapter.infra_attempts = attempts
    adapter.infra_timeout = timeout
    adapter.generate_fn = AsyncMock(
        return_value=(Trace.from_messages([ChatMessage(role="assistant", content="done")]),)
    )
    adapter.reward_fn = SimpleNamespace(evaluate=AsyncMock(return_value=SimpleNamespace(score=1.0)))

    async def finish(sample, row, traces, reward, params, **kwargs):
        sample.status = Sample.Status.COMPLETED
        sample.reward = reward.score
        return [sample]

    adapter.finish = AsyncMock(side_effect=finish)
    return adapter


def _sample(index=0):
    return Sample(index=index, prompt="prompt", metadata={})


def test_transient_member_failure_preserves_the_eight_member_group():
    async def scenario():
        adapter = _adapter()
        calls = Counter()
        traces = {i: (Trace.from_messages([ChatMessage(role="assistant", content=str(i))]),) for i in range(8)}

        async def generate(row, **kwargs):
            calls[row.key] += 1
            if row.key == 3 and calls[row.key] == 1:
                raise _error()
            return traces[row.key]

        adapter.generate_fn = generate
        inputs = [_sample(i) for i in range(8)]
        outputs = await asyncio.gather(*(adapter.generate(s, {}) for s in inputs))
        assert apply_aborted_filter(Namespace(), outputs).keep, "one transient failure discarded all eight members"
        assert calls == Counter({i: 2 if i == 3 else 1 for i in range(8)})
        assert adapter.reward_fn.evaluate.await_count == 8
        assert all(output == [sample] for output, sample in zip(outputs, inputs, strict=True))
        for call in adapter.finish.await_args_list:
            sample, _, result, *_ = call.args
            assert result is traces[sample.index]

    asyncio.run(scenario())


def test_confirmed_sandbox_restart_replays_the_member():
    async def scenario():
        adapter = _adapter()
        partial = Trace.from_messages([ChatMessage(role="assistant", content="partial")]).with_metadata(
            termination={"reason": "sandbox_restarted"}
        )
        complete = Trace.from_messages([ChatMessage(role="assistant", content="complete")])
        adapter.generate_fn.side_effect = [(partial,), (complete,)]
        result = await adapter.generate(_sample(), {})
        assert result[0].status == Sample.Status.COMPLETED
        assert adapter.generate_fn.await_count == 2
        adapter.reward_fn.evaluate.assert_awaited_once()
        assert adapter.reward_fn.evaluate.await_args.args[0] == (complete,)
        assert adapter.finish.await_args.args[2] == (complete,)

    asyncio.run(scenario())


def test_normal_timeout_trace_is_not_retried():
    async def scenario():
        adapter = _adapter()
        trace = Trace.from_messages([ChatMessage(role="assistant", content="partial")]).with_metadata(
            termination={"reason": "timeout"}
        )
        adapter.generate_fn.return_value = (trace,)
        await adapter.generate(_sample(), {})
        adapter.generate_fn.assert_awaited_once()

    asyncio.run(scenario())


def test_reward_retry_preserves_the_generated_trace():
    async def scenario():
        adapter = _adapter()
        adapter.reward_fn.evaluate.side_effect = [_error(), SimpleNamespace(score=1.0)]
        result = await adapter.generate(_sample(), {})
        assert result[0].status == Sample.Status.COMPLETED
        adapter.generate_fn.assert_awaited_once()
        assert adapter.reward_fn.evaluate.await_count == 2
        first, second = adapter.reward_fn.evaluate.await_args_list
        assert first.args[0] is second.args[0]
        assert first.args[1] is second.args[1]

    asyncio.run(scenario())


@pytest.mark.parametrize("retryable,attempts,expected", [(True, 3, 3), (False, 3, 1), (True, 1, 1)])
def test_terminal_failures_and_retry_limit(retryable, attempts, expected):
    async def scenario():
        adapter = _adapter(attempts=attempts)
        adapter.generate_fn.side_effect = _error(retryable=retryable)
        result = await adapter.generate(_sample(), {})
        assert result[0].status == Sample.Status.ABORTED
        assert adapter.generate_fn.await_count == expected
        adapter.reward_fn.evaluate.assert_not_awaited()
        adapter.finish.assert_not_awaited()

    asyncio.run(scenario())


def test_cancellation_is_not_retried():
    async def scenario():
        adapter = _adapter()
        started = asyncio.Event()

        async def generate(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        adapter.generate_fn.side_effect = generate
        task = asyncio.create_task(adapter.generate(_sample(), {}))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        adapter.generate_fn.assert_awaited_once()
        adapter.reward_fn.evaluate.assert_not_awaited()

    asyncio.run(scenario())


def test_finish_timeout_is_not_reported_as_infra_budget():
    async def scenario():
        adapter = _adapter()
        adapter.finish.side_effect = TimeoutError("finish failed")
        with pytest.raises(TimeoutError, match="finish failed"):
            await adapter.generate(_sample(), {})

    asyncio.run(scenario())


def test_generation_and_reward_share_one_deadline():
    async def scenario():
        adapter = _adapter(timeout=1.0)
        generating = adapter.generate_fn.return_value
        reward_started = asyncio.Event()
        reward_cancelled = asyncio.Event()

        async def generate(*args, **kwargs):
            await asyncio.sleep(0.4)
            return generating

        async def reward(*args):
            reward_started.set()
            try:
                await asyncio.sleep(0.8)
            except asyncio.CancelledError:
                reward_cancelled.set()
                raise
            return SimpleNamespace(score=1.0)

        adapter.generate_fn.side_effect = generate
        adapter.reward_fn.evaluate.side_effect = reward
        result = await adapter.generate(_sample(), {})
        assert reward_started.is_set()
        assert reward_cancelled.is_set(), "reward received a fresh deadline"
        assert result[0].status == Sample.Status.ABORTED
        adapter.generate_fn.assert_awaited_once()
        adapter.reward_fn.evaluate.assert_awaited_once()
        adapter.finish.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "retry",
    [
        {"attempts": 0},
        {"attempts": True},
        {"attempts": 2},
        {"timeout": 0},
        {"timeout": float("inf")},
        {"timeout": True},
        {"typo": 2},
    ],
)
def test_invalid_retry_configuration_is_rejected_at_startup(retry):
    with pytest.raises(ValueError, match="infra_retry"):
        AvaCoreRollout(
            Namespace(sglang_router_ip="localhost", sglang_router_port=1234, hf_checkpoint="/unused"),
            {"infra_retry": retry},
        )


def test_real_remote_stream_and_reward_retries_do_not_mix_attempts(monkeypatch):
    async def scenario():
        calls = Counter()

        async def stream(row, **kwargs):
            calls[("generate", row.key)] += 1
            if calls[("generate", row.key)] == 1:
                yield (Trace.from_messages([ChatMessage(role="assistant", content="partial")]),)
                raise TimeoutError("temporary runtime polling failure")
            yield (Trace.from_messages([ChatMessage(role="assistant", content="complete")]),)

        async def reward(traces, row):
            calls[("reward", row.key)] += 1
            assert traces[0].message.content == "complete"
            if calls[("reward", row.key)] == 1:
                raise TimeoutError("temporary scoring connection failure")
            return Reward(score=1.0)

        generator = SimpleNamespace(stream=stream)
        scorer = SimpleNamespace(evaluate=reward)
        converter = SimpleNamespace(
            structure=lambda config, family: generator if family is GenerateFunction else scorer
        )
        monkeypatch.setattr(remote_service, "launch_converter", lambda: converter)
        app = remote_service.create_app("test-only-token", concurrency=8)
        monkeypatch.setattr(
            RemoteService,
            "client",
            lambda self, **kwargs: httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
        )
        service = RemoteService(endpoint="http://test", api_key="test-only-token", timeout=10.0)
        adapter = _adapter()
        adapter.generate_fn = RemoteGenerate(service=service, generate={"kind": "test"})
        adapter.reward_fn = RemoteReward(service=service, reward={"kind": "test"})
        result = await adapter.generate(_sample(7), {})
        assert result[0].status == Sample.Status.COMPLETED
        assert result[0].reward == 1.0
        assert calls == Counter({("generate", 7): 2, ("reward", 7): 2})
        assert adapter.finish.await_args.args[2][0].message.content == "complete"

    asyncio.run(scenario())


def test_retry_configuration_reaches_the_adapter(monkeypatch):
    generator, scorer = object(), object()
    converter = SimpleNamespace(structure=lambda config, family: generator if family is GenerateFunction else scorer)
    monkeypatch.setattr(avacore_rollout, "launch_converter", lambda: converter)
    args = Namespace(sglang_router_ip="localhost", sglang_router_port=1234, hf_checkpoint="/unused")
    config = {"generate": {"kind": "test"}, "reward": {"kind": "test"}}
    default = AvaCoreRollout(args, config)
    assert default.infra_attempts == 1
    assert default.infra_timeout is None
    enabled = AvaCoreRollout(args, config | {"infra_retry": {"attempts": 3, "timeout": 10800}})
    assert enabled.infra_attempts == 3
    assert enabled.infra_timeout == 10800
    with pytest.raises(ValueError, match="individual reward"):
        AvaCoreRollout(
            args,
            config
            | {
                "reward": {"kind": "remote_group_reward"},
                "infra_retry": {"attempts": 3, "timeout": 10800},
            },
        )


def test_model_abort_is_not_retried():
    async def scenario():
        adapter = _adapter()
        adapter.generate_fn.return_value = (
            Trace.from_messages(
                [
                    ChatMessage(
                        role="assistant",
                        content="",
                        metadata={"finish_reason": {"type": "abort"}},
                    )
                ]
            ),
        )
        result = await adapter.generate(_sample(), {})
        assert result[0].status == Sample.Status.ABORTED
        adapter.generate_fn.assert_awaited_once()
        adapter.reward_fn.evaluate.assert_not_awaited()

    asyncio.run(scenario())


def test_total_deadline_includes_retry_backoff():
    async def scenario():
        adapter = _adapter(timeout=0.05)
        adapter.generate_fn.side_effect = _error()
        result = await adapter.generate(_sample(), {})
        assert result[0].status == Sample.Status.ABORTED
        adapter.generate_fn.assert_awaited_once()

    asyncio.run(scenario())

"""Asynchronous N-domain Sample Mixer for stable mixed-task RL (MiMo-V2.6 §6.3 style).

Keeps effective post-filter training ratios aligned across arbitrary K >= 1 domains when
domains differ in rollout latency and dynamic-sampling (zero-variance) keep rates:
  1. Deficit-corrected dispatch using realized effective supply (consumed + buffered + expected in-flight).
  2. Little's-Law predictive concurrency shares clipped to [min_share, max_share].
  3. Non-blocking deficit-balanced consumption from the finished-group buffer.
"""

from __future__ import annotations

import json
import math
import time
from argparse import Namespace
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from miles.utils.types import Sample

Outcome = Literal["accepted", "filtered", "aborted"]


def parse_sample_mixer_ratios(raw: str | Mapping[str, float] | None) -> dict[str, float] | None:
    """Parse target domain weights from a dict, JSON object, or 'dom=w,dom2=w2' string."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        items = dict(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("--sample-mixer-ratios JSON value must be an object mapping domain -> weight")
            items = parsed
        else:
            items = {}
            for entry in text.split(","):
                entry = entry.strip()
                if not entry:
                    continue
                domain, sep, weight_str = entry.partition("=")
                domain = domain.strip()
                if not sep or not domain:
                    raise ValueError(
                        f"Invalid --sample-mixer-ratios entry {entry!r}; expected 'domain=weight' or JSON object"
                    )
                if domain in items:
                    raise ValueError(f"Duplicate domain {domain!r} in --sample-mixer-ratios")
                items[domain] = float(weight_str.strip())
    else:
        raise ValueError(f"--sample-mixer-ratios must be str or dict, got {type(raw).__name__}")

    if not items:
        raise ValueError("--sample-mixer-ratios must specify at least one domain")

    validated: dict[str, float] = {}
    for domain, weight in items.items():
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"Sample mixer domain name must be a non-empty string, got {domain!r}")
        w = float(weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"Sample mixer weight for {domain!r} must be finite and > 0, got {weight!r}")
        validated[domain.strip()] = w

    total = sum(validated.values())
    return {domain: w / total for domain, w in validated.items()}


def _parse_domain_mapping(raw: str | Mapping[str, Any] | None, *, flag_name: str) -> dict[str, Any]:
    """Parse a JSON object or 'domain=value,...' mapping string into raw string/numeric values."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        items = dict(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        if text.startswith("{"):
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError(f"{flag_name} JSON value must be an object mapping domain -> value")
            items = parsed
        else:
            items = {}
            for entry in text.split(","):
                entry = entry.strip()
                if not entry:
                    continue
                domain, sep, val_str = entry.partition("=")
                domain = domain.strip()
                if not sep or not domain:
                    raise ValueError(
                        f"Invalid {flag_name} entry {entry!r}; expected 'domain=value' or JSON object"
                    )
                if domain in items:
                    raise ValueError(f"Duplicate domain {domain!r} in {flag_name}")
                items[domain] = val_str.strip()
    else:
        raise ValueError(f"{flag_name} must be str or dict, got {type(raw).__name__}")
    return items


def parse_sample_mixer_initial_latencies(
    raw: str | Mapping[str, float] | None,
    *,
    domains: Collection[str],
) -> dict[str, float]:
    """Parse optional per-domain initial latency priors (seconds > 0) for cold-start Little's-Law shares."""
    items = _parse_domain_mapping(raw, flag_name="--sample-mixer-initial-latencies")
    domain_set = set(domains)
    validated: dict[str, float] = {}
    for domain, value in items.items():
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"Initial latency domain name must be a non-empty string, got {domain!r}")
        d = domain.strip()
        if d not in domain_set:
            raise ValueError(
                f"Unknown domain {d!r} in --sample-mixer-initial-latencies (configured: {sorted(domain_set)})"
            )
        if isinstance(value, bool):
            raise ValueError(f"Initial latency for {d!r} must be a positive number, got {value!r}")
        v = float(value)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"Initial latency for {d!r} must be finite and > 0, got {value!r}")
        validated[d] = v
    return validated


def parse_sample_mixer_max_in_flight(
    raw: str | Mapping[str, int] | None,
    *,
    domains: Collection[str],
) -> dict[str, int]:
    """Parse optional per-domain absolute max in-flight group ceilings (int >= 1, work-conserving fallback)."""
    items = _parse_domain_mapping(raw, flag_name="--sample-mixer-max-in-flight")
    domain_set = set(domains)
    validated: dict[str, int] = {}
    for domain, value in items.items():
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"Max in-flight domain name must be a non-empty string, got {domain!r}")
        d = domain.strip()
        if d not in domain_set:
            raise ValueError(
                f"Unknown domain {d!r} in --sample-mixer-max-in-flight (configured: {sorted(domain_set)})"
            )
        if isinstance(value, bool):
            raise ValueError(f"Max in-flight for {d!r} must be an integer >= 1, got {value!r}")
        if isinstance(value, str):
            try:
                v = int(value)
            except ValueError as exc:
                raise ValueError(f"Max in-flight for {d!r} must be an integer >= 1, got {value!r}") from exc
        elif isinstance(value, int):
            v = value
        else:
            raise ValueError(f"Max in-flight for {d!r} must be an integer >= 1, got {value!r}")
        if v < 1:
            raise ValueError(f"Max in-flight for {d!r} must be >= 1, got {value!r}")
        validated[d] = v
    return validated


def extract_sample_domain(sample: Sample, domain_key: str) -> str:
    """Resolve a sample's domain string from sample.metadata along a dotted key path."""
    current: Any = sample.metadata
    for part in domain_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ValueError(
                f"Sample (index={sample.index}, group_index={sample.group_index}) is missing domain key "
                f"{domain_key!r} in metadata keys {sorted(sample.metadata) if isinstance(sample.metadata, Mapping) else None}"
            )
        current = current[part]
    if not isinstance(current, str) or not current.strip():
        raise ValueError(f"Domain value at {domain_key!r} must be a non-empty string, got {current!r}")
    return current.strip()


def validate_sample_mixer_args(args: Namespace) -> dict[str, float] | None:
    """Validate all --sample-mixer-* launch arguments once at startup."""
    ratios = parse_sample_mixer_ratios(getattr(args, "sample_mixer_ratios", None))
    if ratios is None:
        return None

    domain_key = getattr(args, "sample_mixer_domain_key", "task_domain")
    if not isinstance(domain_key, str) or not domain_key.strip():
        raise ValueError("--sample-mixer-domain-key must be a non-empty string")

    ema_alpha = float(getattr(args, "sample_mixer_ema_alpha", 0.15))
    if not math.isfinite(ema_alpha) or not (0.0 < ema_alpha <= 1.0):
        raise ValueError(f"--sample-mixer-ema-alpha must be in (0, 1], got {ema_alpha}")

    min_accept = float(getattr(args, "sample_mixer_min_accept_rate", 0.15))
    if not math.isfinite(min_accept) or not (0.0 < min_accept <= 1.0):
        raise ValueError(f"--sample-mixer-min-accept-rate must be in (0, 1], got {min_accept}")

    min_share = float(getattr(args, "sample_mixer_concurrency_min_share", 0.0))
    max_share = float(getattr(args, "sample_mixer_concurrency_max_share", 0.85))
    if not (0.0 <= min_share <= max_share <= 1.0):
        raise ValueError(
            f"Require 0 <= --sample-mixer-concurrency-min-share ({min_share}) "
            f"<= --sample-mixer-concurrency-max-share ({max_share}) <= 1"
        )
    num_domains = len(ratios)
    if num_domains * min_share > 1.0 + 1e-9:
        raise ValueError(
            f"Infeasible concurrency lower bound: {num_domains} domains * min_share={min_share} > 1.0"
        )
    if num_domains * max_share < 1.0 - 1e-9:
        raise ValueError(
            f"Infeasible concurrency upper bound: {num_domains} domains * max_share={max_share} < 1.0"
        )

    latency_weight = float(getattr(args, "sample_mixer_latency_weight", 0.5))
    if not math.isfinite(latency_weight) or latency_weight < 0.0:
        raise ValueError(f"--sample-mixer-latency-weight must be finite and >= 0, got {latency_weight}")

    parse_sample_mixer_initial_latencies(
        getattr(args, "sample_mixer_initial_latencies", None),
        domains=ratios.keys(),
    )
    parse_sample_mixer_max_in_flight(
        getattr(args, "sample_mixer_max_in_flight", None),
        domains=ratios.keys(),
    )

    return ratios


def compute_target_concurrency_shares(
    ratios: Mapping[str, float],
    accept_rates: Mapping[str, float],
    latencies: Mapping[str, float],
    *,
    min_share: float,
    max_share: float,
) -> dict[str, float]:
    """Little's-Law concurrency shares w_d = r_d * latency_d / accept_rate_d projected onto [min_share, max_share].

    Solves sum_d clip(lam * w_d, min_share, max_share) = 1 exactly by piecewise-linear breakpoint sweep.
    """
    num_domains = len(ratios)
    if num_domains == 1:
        return {next(iter(ratios)): 1.0}
    if num_domains * min_share >= 1.0 - 1e-12 or num_domains * max_share <= 1.0 + 1e-12:
        uniform = 1.0 / num_domains
        return {d: uniform for d in ratios}

    raw_weights = {d: ratios[d] * (latencies[d] / accept_rates[d]) for d in ratios}
    max_w = max(raw_weights.values())
    weights = {d: w / max_w for d, w in raw_weights.items()}

    breakpoints = sorted(
        {
            0.0,
            *(min_share / w for w in weights.values()),
            *(max_share / w for w in weights.values()),
        }
    )

    def _total(lam: float) -> float:
        return sum(min(max(lam * w, min_share), max_share) for w in weights.values())

    lam_star = breakpoints[-1]
    prev_lam = breakpoints[0]
    prev_val = _total(prev_lam)
    for curr_lam in breakpoints[1:]:
        curr_val = _total(curr_lam)
        if prev_val <= 1.0 <= curr_val:
            span = curr_val - prev_val
            if span <= 1e-15:
                lam_star = prev_lam
            else:
                lam_star = prev_lam + ((1.0 - prev_val) / span) * (curr_lam - prev_lam)
            break
        prev_lam, prev_val = curr_lam, curr_val

    return {d: min(max(lam_star * w, min_share), max_share) for d, w in weights.items()}


@dataclass
class DomainMixerState:
    target_ratio: float
    ewma_accept_rate: float = 0.5
    ewma_latency_s: float | None = None
    dispatched: int = 0
    in_flight: int = 0
    accepted: int = 0
    filtered: int = 0
    aborted: int = 0
    stale: int = 0
    buffered: int = 0
    consumed: int = 0
    win_dispatched: int = 0
    win_accepted: int = 0
    win_filtered: int = 0
    win_consumed: int = 0


class SampleMixer:
    """N-domain asynchronous rollout dispatcher & deficit-balanced buffer selector."""

    def __init__(
        self,
        ratios: Mapping[str, float],
        *,
        domain_key: str = "task_domain",
        ema_alpha: float = 0.15,
        min_accept_rate: float = 0.15,
        concurrency_min_share: float = 0.0,
        concurrency_max_share: float = 0.85,
        latency_weight: float = 0.5,
        initial_latencies: str | Mapping[str, float] | None = None,
        max_in_flight: str | Mapping[str, int] | None = None,
    ) -> None:
        normalized = parse_sample_mixer_ratios(ratios)
        assert normalized is not None
        self.ratios: dict[str, float] = normalized
        self.domains: tuple[str, ...] = tuple(normalized.keys())
        self.domain_key = domain_key
        self.ema_alpha = ema_alpha
        self.min_accept_rate = min_accept_rate
        self.concurrency_min_share = concurrency_min_share
        self.concurrency_max_share = concurrency_max_share
        self.latency_weight = latency_weight
        self.initial_latencies: dict[str, float] = parse_sample_mixer_initial_latencies(
            initial_latencies, domains=self.domains
        )
        self.max_in_flight: dict[str, int] = parse_sample_mixer_max_in_flight(
            max_in_flight, domains=self.domains
        )
        self._states: dict[str, DomainMixerState] = {
            d: DomainMixerState(
                target_ratio=r,
                ewma_accept_rate=max(0.5, min_accept_rate),
                ewma_latency_s=self.initial_latencies.get(d),
            )
            for d, r in self.ratios.items()
        }

    @classmethod
    def from_args(cls, args: Namespace) -> SampleMixer | None:
        ratios = validate_sample_mixer_args(args)
        if ratios is None:
            return None
        return cls(
            ratios,
            domain_key=getattr(args, "sample_mixer_domain_key", "task_domain"),
            ema_alpha=float(getattr(args, "sample_mixer_ema_alpha", 0.15)),
            min_accept_rate=float(getattr(args, "sample_mixer_min_accept_rate", 0.15)),
            concurrency_min_share=float(getattr(args, "sample_mixer_concurrency_min_share", 0.0)),
            concurrency_max_share=float(getattr(args, "sample_mixer_concurrency_max_share", 0.85)),
            latency_weight=float(getattr(args, "sample_mixer_latency_weight", 0.5)),
            initial_latencies=getattr(args, "sample_mixer_initial_latencies", None),
            max_in_flight=getattr(args, "sample_mixer_max_in_flight", None),
        )

    def domain_of(self, sample: Sample) -> str:
        domain = extract_sample_domain(sample, self.domain_key)
        if domain not in self._states:
            raise ValueError(f"Sample domain {domain!r} is not configured in sample_mixer_ratios ({self.domains})")
        return domain

    def _effective_latencies(self) -> dict[str, float]:
        observed = [s.ewma_latency_s for s in self._states.values() if s.ewma_latency_s is not None]
        default_lat = (sum(observed) / len(observed)) if observed else 1.0
        return {d: (s.ewma_latency_s if s.ewma_latency_s is not None else default_lat) for d, s in self._states.items()}

    def target_concurrency_shares(self) -> dict[str, float]:
        return compute_target_concurrency_shares(
            self.ratios,
            {d: s.ewma_accept_rate for d, s in self._states.items()},
            self._effective_latencies(),
            min_share=self.concurrency_min_share,
            max_share=self.concurrency_max_share,
        )

    def select_domain_for_dispatch(
        self,
        *,
        group_budget: int,
        available_domains: Collection[str] | None = None,
    ) -> str:
        """Choose the next domain to submit by combining effective deficit and Little's-Law pipeline lead time."""
        candidates = [d for d in self.domains if available_domains is None or d in available_domains]
        if not candidates:
            raise ValueError("No available domains for sample mixer dispatch")

        total_in_flight = sum(s.in_flight for s in self._states.values())
        eff_budget = max(1, group_budget, total_in_flight + 1)
        target_shares = self.target_concurrency_shares()
        share_cap = max(1, math.ceil(self.concurrency_max_share * eff_budget))
        under_cap = [
            d
            for d in candidates
            if self._states[d].in_flight
            < (min(share_cap, self.max_in_flight[d]) if d in self.max_in_flight else share_cap)
        ]
        pool = under_cap if under_cap else candidates  # work-conserving fallback

        if self.concurrency_min_share > 0.0:
            min_cap = math.floor(self.concurrency_min_share * eff_budget)
            under_min = [d for d in pool if self._states[d].in_flight < min_cap]
            if under_min:
                pool = under_min

        effective = {
            d: s.consumed + s.buffered + s.in_flight * s.ewma_accept_rate
            for d, s in self._states.items()
        }
        eff_total = sum(effective.values()) + 1.0

        def priority(domain: str) -> tuple[float, int]:
            st = self._states[domain]
            eff_deficit = (st.target_ratio * eff_total - effective[domain]) / st.target_ratio
            pipe_share = max(target_shares[domain], 1e-6)
            pipe_deficit = (pipe_share * eff_budget - st.in_flight) / pipe_share
            score = eff_deficit + self.latency_weight * pipe_deficit
            return (score, -self.domains.index(domain))

        return max(pool, key=priority)

    def on_dispatch(self, domain: str, *, now: float | None = None) -> float:
        st = self._states[domain]
        st.in_flight += 1
        st.dispatched += 1
        st.win_dispatched += 1
        return time.monotonic() if now is None else now

    def on_complete(
        self,
        domain: str,
        *,
        outcome: Outcome,
        latency_s: float | None = None,
    ) -> None:
        st = self._states[domain]
        st.in_flight = max(0, st.in_flight - 1)
        if outcome != "aborted" and latency_s is not None and math.isfinite(latency_s) and latency_s > 0.0:
            if st.ewma_latency_s is None:
                st.ewma_latency_s = latency_s
            else:
                st.ewma_latency_s = (1.0 - self.ema_alpha) * st.ewma_latency_s + self.ema_alpha * latency_s

        if outcome == "accepted":
            st.accepted += 1
            st.win_accepted += 1
            st.buffered += 1
            updated = (1.0 - self.ema_alpha) * st.ewma_accept_rate + self.ema_alpha * 1.0
            st.ewma_accept_rate = min(1.0, max(self.min_accept_rate, updated))
        elif outcome == "filtered":
            st.filtered += 1
            st.win_filtered += 1
            updated = (1.0 - self.ema_alpha) * st.ewma_accept_rate
            st.ewma_accept_rate = min(1.0, max(self.min_accept_rate, updated))
        elif outcome == "aborted":
            st.aborted += 1
        else:
            raise ValueError(f"Unknown sample mixer outcome: {outcome!r}")

    def select_buffered_index(self, buffer_domains: Sequence[str]) -> int:
        """Select the oldest ready buffer entry from the available domain with the largest consumed deficit."""
        if not buffer_domains:
            raise ValueError("Cannot select from an empty buffer")
        first_index: dict[str, int] = {}
        for idx, domain in enumerate(buffer_domains):
            if domain not in first_index:
                first_index[domain] = idx

        total_consumed = sum(s.consumed for s in self._states.values()) + 1.0

        def deficit(domain: str) -> tuple[float, int]:
            st = self._states[domain]
            score = (st.target_ratio * total_consumed - st.consumed) / st.target_ratio
            return (score, -first_index[domain])

        best_domain = max(first_index, key=deficit)
        return first_index[best_domain]

    def on_consume(self, domain: str) -> None:
        st = self._states[domain]
        st.buffered = max(0, st.buffered - 1)
        st.consumed += 1
        st.win_consumed += 1

    def on_stale(self, domain: str) -> None:
        st = self._states[domain]
        st.buffered = max(0, st.buffered - 1)
        st.stale += 1

    def on_restore_buffered(self, domain: str) -> None:
        self._states[domain].buffered += 1

    def on_put_cancelled(self, domain: str) -> None:
        st = self._states[domain]
        st.buffered = max(0, st.buffered - 1)

    def snapshot(self) -> dict[str, Any]:
        """Non-mutating per-domain summary for lightweight live monitoring."""
        target_shares = self.target_concurrency_shares()
        out: dict[str, Any] = {}
        for domain, st in self._states.items():
            item: dict[str, Any] = {
                "in_flight": st.in_flight,
                "buffered": st.buffered,
                "consumed": st.consumed,
                "target_ratio": round(st.target_ratio, 4),
                "target_share": round(target_shares[domain], 4),
                "accept_rate": round(st.ewma_accept_rate, 4),
            }
            if st.ewma_latency_s is not None:
                item["latency_s"] = round(st.ewma_latency_s, 1)
            if domain in self.max_in_flight:
                item["max_in_flight"] = self.max_in_flight[domain]
            out[domain] = item
        return out

    def get_metrics(self) -> dict[str, float]:
        """Collect per-domain mixer diagnostics and reset per-step window counters."""
        prefix = "rollout/sample_mixer/"
        metrics: dict[str, float] = {}
        target_shares = self.target_concurrency_shares()
        total_consumed = sum(s.consumed for s in self._states.values())
        win_total_consumed = sum(s.win_consumed for s in self._states.values())
        max_drift = 0.0

        for domain, st in self._states.items():
            dp = f"{prefix}{domain}/"
            metrics[f"{dp}dispatched"] = float(st.win_dispatched)
            metrics[f"{dp}accepted"] = float(st.win_accepted)
            metrics[f"{dp}filtered"] = float(st.win_filtered)
            metrics[f"{dp}consumed"] = float(st.win_consumed)
            metrics[f"{dp}in_flight"] = float(st.in_flight)
            metrics[f"{dp}buffered"] = float(st.buffered)
            metrics[f"{dp}accept_rate"] = float(st.ewma_accept_rate)
            metrics[f"{dp}target_ratio"] = float(st.target_ratio)
            metrics[f"{dp}target_concurrency_share"] = float(target_shares[domain])
            if st.ewma_latency_s is not None:
                metrics[f"{dp}latency_s"] = float(st.ewma_latency_s)
            if total_consumed > 0:
                cum_share = st.consumed / total_consumed
                metrics[f"{dp}cumulative_consumed_share"] = cum_share
                max_drift = max(max_drift, abs(cum_share - st.target_ratio))
            if win_total_consumed > 0:
                metrics[f"{dp}window_consumed_share"] = st.win_consumed / win_total_consumed
            st.win_dispatched = st.win_accepted = st.win_filtered = st.win_consumed = 0

        if total_consumed > 0:
            metrics[f"{prefix}max_ratio_drift"] = max_drift
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "ratios": dict(self.ratios),
            "domains": {
                d: {
                    "ewma_accept_rate": s.ewma_accept_rate,
                    "ewma_latency_s": s.ewma_latency_s,
                    "dispatched": s.dispatched,
                    "accepted": s.accepted,
                    "filtered": s.filtered,
                    "aborted": s.aborted,
                    "stale": s.stale,
                    "consumed": s.consumed,
                }
                for d, s in self._states.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        saved = state.get("domains") or {}
        for d, st in self._states.items():
            if d not in saved:
                continue
            item = saved[d]
            st.ewma_accept_rate = min(1.0, max(self.min_accept_rate, float(item.get("ewma_accept_rate", st.ewma_accept_rate))))
            lat = item.get("ewma_latency_s")
            st.ewma_latency_s = float(lat) if lat is not None else self.initial_latencies.get(d)
            st.dispatched = int(item.get("dispatched", 0))
            st.accepted = int(item.get("accepted", 0))
            st.filtered = int(item.get("filtered", 0))
            st.aborted = int(item.get("aborted", 0))
            st.stale = int(item.get("stale", 0))
            st.consumed = int(item.get("consumed", 0))
            st.in_flight = 0
            st.buffered = 0

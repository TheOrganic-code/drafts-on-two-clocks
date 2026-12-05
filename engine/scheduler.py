"""Two-Clock inference engine core.

Pure-Python scheduling logic (no torch) so it can be unit tested on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

PREFILL = "prefill"
DECODE = "decode"
DONE = "done"


@dataclass
class Seq:
    """Mutable per-request state held by the engine across ``step`` calls."""

    request_id: str
    prompt_ids: List[int]
    output_tokens: int
    arrival_ms: float
    # runtime state
    phase: str = PREFILL
    prefill_pos: int = 0            # how many prompt tokens already pushed through
    generated: List[int] = field(default_factory=list)
    cache: object = None            # opaque KV cache owned by the runner
    prefill_logits: object = None   # last-chunk logits kept until first emit
    # timing (all in ms on a monotonic clock; 0.0 means "unset")
    admit_ms: float = 0.0
    last_emit_ms: float = 0.0
    first_emit_ms: float = 0.0
    commit_ms: List[float] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.phase == DONE

    def needs_token(self) -> bool:
        return len(self.generated) < self.output_tokens


@dataclass
class ControllerConfig:
    """Dual-clock controller knobs.

    The controller spends GPU time on prefill only up to the point where
    already-decoding streams start to approach a gap target.  ``gap_factor``
    sets that target relative to a measured decode-step cost, so it adapts to
    whatever GPU it runs on.
    """

    enabled: bool = True
    gap_factor: float = 2.5        # gap target = gap_factor * decode-step ewma
    base_chunks: int = 1           # chunks per step at neutral headroom
    min_chunks: int = 1            # floor even when streams are hot (anti-starvation)
    max_chunks: int = 4            # ceiling when there is slack
    ewma_alpha: float = 0.2


class Controller:
    """Closed-loop budgeter.

    Inputs each step: the current monotonic time, the set of decoding
    sequences (with their last-emit timestamps), whether any prefill work is
    pending, and the measured duration of the previous decode phase.  Output:
    how many fixed-size prefill chunks to run in this step.
    """

    def __init__(self, config: Optional[ControllerConfig] = None) -> None:
        self.config = config or ControllerConfig()
        self.decode_step_ms = 0.0
        self._has_ewma = False

    def observe_decode(self, duration_ms: float) -> None:
        a = self.config.ewma_alpha
        if not self._has_ewma:
            self.decode_step_ms = max(0.001, duration_ms)
            self._has_ewma = True
        else:
            self.decode_step_ms = (1 - a) * self.decode_step_ms + a * max(0.001, duration_ms)

    def target_gap_ms(self) -> float:
        return self.config.gap_factor * max(0.001, self.decode_step_ms)

    def decide(self, now_ms: float, decoders: List[Seq], prefill_pending: bool) -> int:
        cfg = self.config
        if not prefill_pending:
            return 0
        if not cfg.enabled:
            # Ablation: fixed, workload-blind policy (one chunk every step).
            return cfg.base_chunks
        if not decoders:
            # No stream is waiting on us; pour everything into prefill.
            return cfg.max_chunks
        worst_gap = max(now_ms - s.last_emit_ms for s in decoders)
        headroom = self.target_gap_ms() - worst_gap
        if headroom <= 0:
            # A stream is at/over its gap budget: protect it, minimal prefill.
            return cfg.min_chunks
        if headroom >= self.target_gap_ms() * 0.5:
            return cfg.max_chunks
        return max(cfg.min_chunks, cfg.base_chunks)

    def burst_pressure(self, queued: int, active: int) -> bool:
        """True when newcomers are piling up (used to raise the prefill floor)."""
        return queued > 0 and active >= self.config.max_chunks


def admission_order(queue: List[Seq], policy: str) -> List[Seq]:
    """Return the queue in the order requests should be admitted.

    ``fifo`` (default) preserves the judge's tie-break and fairness;
    ``shortest`` prioritises short prompts (SJF) to trim p95 TTFT.
    """
    if policy == "shortest":
        # Stable sort: shortest prompt first, ties keep arrival order.
        return sorted(queue, key=lambda s: len(s.prompt_ids))
    return list(queue)

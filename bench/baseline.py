"""Reference baseline engine, implemented to the letter of the brief.

FIFO admission up to ``max_active``.  Each step: advance every decoding
request by one token in admission order (one forward per request), then run a
single 128-token prefill chunk for the oldest request still in prefill.  Every
forward contains exactly one request.
"""
from __future__ import annotations

import time
from typing import Callable, List

from engine.runner import Runner
from engine.scheduler import DECODE, DONE, PREFILL, Seq


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


class BaselineEngine:
    def __init__(self, context, prefill_chunk: int = 128) -> None:
        self.runner = Runner(
            context.target, context.device, context.eos_id, prefill_chunk=prefill_chunk
        )
        self.max_active = int(context.max_active)
        self.queue: List[Seq] = []
        self.active: List[Seq] = []

    def step(self, arrivals: List[dict], emit: Callable[[str, int], None]) -> None:
        now = _now_ms()
        for r in arrivals:
            self.queue.append(
                Seq(
                    request_id=str(r["request_id"]),
                    prompt_ids=list(r["prompt_ids"]),
                    output_tokens=int(r["output_tokens"]),
                    arrival_ms=float(r["arrival_ms"]),
                )
            )
        self._admit(now)

        # 1) one token for each decoding request, in admission order.
        for seq in [s for s in self.active if s.phase == DECODE and s.needs_token()]:
            token, _ = self.runner.decode_solo(seq)
            self._commit(seq, token, emit)

        # 2) one 128-token prefill chunk for the oldest prefill request.
        prefills = [s for s in self.active if s.phase == PREFILL]
        if prefills:
            first = self.runner.prefill_next_chunk(prefills[0])
            if first is not None:
                self._commit(prefills[0], first[0], emit)

        self.active = [s for s in self.active if s.phase != DONE]
        self._admit(_now_ms())

    def _admit(self, now: float) -> None:
        while self.queue and len(self.active) < self.max_active:
            seq = self.queue.pop(0)  # FIFO
            seq.admit_ms = now
            self.active.append(seq)

    def _commit(self, seq: Seq, token: int, emit: Callable[[str, int], None]) -> None:
        seq.generated.append(int(token))
        t = _now_ms()
        seq.commit_ms.append(t)
        if seq.first_emit_ms == 0.0:
            seq.first_emit_ms = t
        seq.last_emit_ms = t
        if seq.phase == PREFILL:
            seq.phase = DECODE
        emit(seq.request_id, int(token))
        if len(seq.generated) >= seq.output_tokens:
            seq.phase = DONE

    def has_work(self) -> bool:
        return bool(self.queue) or any(s.phase != DONE for s in self.active)

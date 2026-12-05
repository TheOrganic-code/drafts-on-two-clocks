"""The two-clock engine: continuous batching + chunked prefill + guard."""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional

from .runner import Runner
from .scheduler import (
    DECODE,
    DONE,
    PREFILL,
    Controller,
    ControllerConfig,
    Seq,
    admission_order,
)


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _controller_config(variant: str) -> ControllerConfig:
    enabled = variant == "optimized"
    return ControllerConfig(
        enabled=enabled,
        gap_factor=float(os.environ.get("DOTC_GAP_FACTOR", "2.5")),
        base_chunks=int(os.environ.get("DOTC_BASE_CHUNKS", "1")),
        min_chunks=int(os.environ.get("DOTC_MIN_CHUNKS", "1")),
        max_chunks=int(os.environ.get("DOTC_MAX_CHUNKS", "4")),
    )


class Engine:
    def __init__(
        self,
        context,
        variant: str,
        prefill_chunk: int = 128,
        policy: str = "fifo",
        batch: bool = True,
        guard: bool = True,
    ) -> None:
        self.runner = Runner(
            context.target,
            context.device,
            context.eos_id,
            prefill_chunk=prefill_chunk,
        )
        self.max_active = int(context.max_active)
        self.controller = Controller(_controller_config(variant))
        self.queue: List[Seq] = []
        self.active: List[Seq] = []
        self.policy = policy
        self.batch = batch
        self.guard = guard
        self.stats = {
            "steps": 0,
            "batched_decode_steps": 0,
            "solo_decode_steps": 0,
            "prefill_chunks": 0,
            "guard_triggers": 0,
            "batch_fallbacks": 0,
            "tokens": 0,
        }
        self._batch_ok = True

    # ------------------------------------------------------------------ step
    def step(self, arrivals: List[dict], emit: Callable[[str, int], None]) -> None:
        now = _now_ms()
        self.stats["steps"] += 1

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

        prefills = [s for s in self.active if s.phase == PREFILL]
        decoders = [s for s in self.active if s.phase == DECODE and s.needs_token()]
        n_chunks = self.controller.decide(now, decoders, prefill_pending=bool(prefills))

        # 1) Chunked prefill, injected up to the controller's budget.
        for _ in range(n_chunks):
            prefills = [s for s in self.active if s.phase == PREFILL]
            if not prefills:
                break
            seq = prefills[0]  # oldest prefill in active order
            first = self.runner.prefill_next_chunk(seq)
            self.stats["prefill_chunks"] += 1
            if first is not None:
                token, _ = first  # exact: solo reference path
                self._commit(seq, token, emit)

        # 2) One batched decode forward for every live stream.
        decoders = [s for s in self.active if s.phase == DECODE and s.needs_token()]
        if decoders:
            t0 = _now_ms()
            batched = self.batch and self._batch_ok and len(decoders) > 1
            if batched:
                try:
                    results = self.runner.decode_batch(decoders)
                    self.stats["batched_decode_steps"] += 1
                except Exception:
                    # Cache-API mismatch or similar: self-heal to the exact
                    # solo path and stop batching for the rest of this replay.
                    self._batch_ok = False
                    self.stats["batch_fallbacks"] += 1
                    results = [self.runner.solo_replay(s) for s in decoders]
                    self.stats["solo_decode_steps"] += 1
                    batched = False
            else:
                results = [self.runner.decode_solo(s) for s in decoders]
                self.stats["solo_decode_steps"] += 1
            for seq, (token, margin) in zip(decoders, results):
                if self.guard and margin < self.runner.guard_eps:
                    self.stats["guard_triggers"] += 1
                    token, _ = self.runner.solo_replay(seq)
                self._commit(seq, token, emit)
            if batched:
                self.controller.observe_decode(_now_ms() - t0)

        # 3) Retire finished requests so slots free up for the queue.
        self.active = [s for s in self.active if s.phase != DONE]
        self._admit(_now_ms())

    # --------------------------------------------------------------- helpers
    def _admit(self, now: float) -> None:
        if not self.queue:
            return
        order = admission_order(self.queue, self.policy)
        while order and len(self.active) < self.max_active:
            seq = order.pop(0)
            self.queue.remove(seq)
            seq.admit_ms = now
            self.active.append(seq)

    def _commit(self, seq: Seq, token: int, emit: Callable[[str, int], None]) -> None:
        seq.generated.append(int(token))
        self.stats["tokens"] += 1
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


def make_engine(context, variant: str = "optimized"):
    variant = variant if variant in ("optimized", "ablation") else "optimized"
    batch = os.environ.get("DOTC_BATCH", "1") != "0"
    guard = os.environ.get("DOTC_GUARD", "1") != "0"
    policy = os.environ.get("DOTC_POLICY", "fifo")
    chunk = int(os.environ.get("DOTC_PREFILL_CHUNK", "128"))
    return Engine(context, variant, prefill_chunk=chunk, policy=policy, batch=batch, guard=guard)

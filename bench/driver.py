"""Practice replay driver.

Simulates the judge's arrival schedule, timestamps each commit inside the
``emit`` callback, and computes the scored metrics.  Supports both benchmark
families:

* Burst  - all releases are absolute.
* Pressure - four steady streams at t=0; the first fourth-token commit among
  them triggers the remaining requests at ``trigger + offset``.

The driver knows the steady labels (it is the organizer side); it never passes
them inside the request dicts handed to the engine.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class RequestRecord:
    request_id: str
    prompt_ids: List[int]
    output_tokens: int
    scheduled_arrival_ms: float
    steady: bool = False
    token_ids: List[int] = field(default_factory=list)
    commit_ms: List[float] = field(default_factory=list)


def _nearest_rank(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = max(1, math.ceil(q * len(vals)))
    return vals[idx - 1]


def run_replay(
    engine,
    requests: List[dict],
    steady_ids: Optional[List[str]] = None,
    pressure: bool = False,
    release_wait: bool = True,
) -> Dict[str, RequestRecord]:
    """Drive ``engine`` over one trace and return per-request records."""
    steady_ids = set(steady_ids or [])
    records: Dict[str, RequestRecord] = {}
    # absolute release time (ms from replay start); None = held until trigger
    release: Dict[str, Optional[float]] = {}
    for r in requests:
        rid = str(r["request_id"])
        records[rid] = RequestRecord(
            request_id=rid,
            prompt_ids=list(r["prompt_ids"]),
            output_tokens=int(r["output_tokens"]),
            scheduled_arrival_ms=0.0,
            steady=rid in steady_ids,
        )
        if not pressure:
            release[rid] = float(r["arrival_ms"])
            records[rid].scheduled_arrival_ms = float(r["arrival_ms"])
        else:
            if rid in steady_ids:
                release[rid] = 0.0
                records[rid].scheduled_arrival_ms = 0.0
            else:
                release[rid] = None  # held

    delivered = {rid: False for rid in records}
    triggered = {"done": not pressure}
    t0 = time.perf_counter()

    def elapsed_ms() -> float:
        return (time.perf_counter() - t0) * 1000.0

    def new_emit(rid: str) -> Callable[[str, int], None]:
        def emit(request_id: str, token_id: int) -> None:
            rec = records[rid]
            rec.token_ids.append(int(token_id))
            rec.commit_ms.append(elapsed_ms())
            # Pressure trigger: first fourth token among the steady streams.
            if (
                pressure
                and not triggered["done"]
                and rid in steady_ids
                and len(rec.token_ids) >= 4
            ):
                trig = elapsed_ms()
                triggered["done"] = True
                for other in requests:
                    oid = str(other["request_id"])
                    if oid in steady_ids:
                        continue
                    release[oid] = trig + float(other["arrival_ms"])
                    records[oid].scheduled_arrival_ms = trig + float(other["arrival_ms"])
        return emit

    # one emit closure per request is simplest and cheap
    emitters = {rid: new_emit(rid) for rid in records}

    def emit_dispatch(request_id: str, token_id: int) -> None:
        emitters[request_id](request_id, token_id)

    def all_done() -> bool:
        return all(len(rec.token_ids) >= rec.output_tokens for rec in records.values())

    while not all_done():
        now = elapsed_ms()
        due_objs: List[dict] = []
        for r in requests:
            rid = str(r["request_id"])
            rel = release[rid]
            if (
                not delivered[rid]
                and rel is not None
                and rel <= now
            ):
                delivered[rid] = True
                due_objs.append(
                    dict(
                        request_id=rid,
                        arrival_ms=rel,
                        prompt_ids=list(r["prompt_ids"]),
                        output_tokens=int(r["output_tokens"]),
                    )
                )
        due_objs.sort(key=lambda d: d["arrival_ms"])

        if due_objs or engine.has_work():
            engine.step(due_objs, emit_dispatch)
        elif release_wait:
            upcoming = [rel for rid, rel in release.items() if not delivered[rid] and rel is not None]
            if not upcoming:
                break
            nxt = min(upcoming)
            time.sleep(max(0.0, (nxt - now) / 1000.0))
        else:
            break
    return records


def summarise(records: Dict[str, RequestRecord], oracle: Optional[Dict[str, List[int]]] = None) -> dict:
    """Compute the scored metrics for one replay."""
    recs = list(records.values())
    makespan = 0.0
    if recs:
        earliest = min(r.scheduled_arrival_ms for r in recs)
        latest = max(r.commit_ms[-1] for r in recs if r.commit_ms)
        makespan = latest - earliest

    ttfts = [r.commit_ms[0] - r.scheduled_arrival_ms for r in recs if r.commit_ms]
    p95_ttft = _nearest_rank(ttfts, 0.95)

    steady = [r for r in recs if r.steady]
    gaps: List[float] = []
    for r in steady:
        if len(r.commit_ms) >= 2:
            gaps.append(max(b - a for a, b in zip(r.commit_ms, r.commit_ms[1:])))

    exact = None
    if oracle is not None:
        hits = sum(1 for r in recs if oracle.get(r.request_id) == r.token_ids)
        exact = hits / len(recs) if recs else 0.0

    return dict(
        makespan_ms=makespan,
        p95_ttft_ms=p95_ttft,
        p95_worst_gap_ms=_nearest_rank(gaps, 0.95) if gaps else None,
        exact_fraction=exact,
        requests=len(recs),
    )

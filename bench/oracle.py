"""Independent oracle: greedy output for one request, run entirely alone.

This mirrors the judge's oracle (solo, reference chunk size, greedy argmax with
lowest-id tie-break).  A team engine is exact for a request iff its emitted
token list equals this.
"""
from __future__ import annotations

from typing import List

from engine.runner import Runner
from engine.scheduler import DONE, PREFILL, Seq


def oracle_tokens(runner: Runner, request: dict) -> List[int]:
    seq = Seq(
        request_id=str(request["request_id"]),
        prompt_ids=list(request["prompt_ids"]),
        output_tokens=int(request["output_tokens"]),
        arrival_ms=float(request.get("arrival_ms", 0.0)),
    )
    while seq.phase == PREFILL:
        first = runner.prefill_next_chunk(seq)
        if first is not None:
            seq.generated.append(int(first[0]))
            seq.phase = DONE if len(seq.generated) >= seq.output_tokens else "decode"
    while len(seq.generated) < seq.output_tokens:
        token, _ = runner.decode_solo(seq)
        seq.generated.append(int(token))
    return seq.generated


def oracle_for_trace(runner: Runner, requests: List[dict]) -> dict:
    return {str(r["request_id"]): oracle_tokens(runner, r) for r in requests}

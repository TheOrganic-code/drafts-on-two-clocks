"""CPU validation with a tiny random Qwen2 model.

Checks exactness of baseline / optimized / ablation against the independent
oracle, the canary tie-break, and controller bounds.  Runs in seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.baseline import BaselineEngine  # noqa: E402
from bench.driver import run_replay, summarise  # noqa: E402
from bench.oracle import oracle_for_trace  # noqa: E402
from engine import make_engine  # noqa: E402
from engine.runner import Runner, _lowest_argmax  # noqa: E402
from engine.scheduler import Controller, ControllerConfig  # noqa: E402


def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=2,
    )
    return Qwen2ForCausalLM(cfg).eval()


def ctx(model, max_active=8):
    return type("Ctx", (), dict(target=model, device="cpu", eos_id=2, max_active=max_active))()


def make_trace():
    torch.manual_seed(123)
    requests = []
    specs = [
        ("r0", 0.0, 8, 4),
        ("r1", 0.0, 21, 5),
        ("r2", 5.0, 13, 3),
        ("r3", 10.0, 5, 6),
        ("r4", 10.0, 30, 2),
    ]
    for rid, arr, plen, out in specs:
        requests.append(
            dict(
                request_id=rid,
                arrival_ms=arr,
                prompt_ids=torch.randint(0, 128, (plen,)).tolist(),
                output_tokens=out,
                steady=False,
            )
        )
    return requests


def test_canary_tiebreak():
    rows = [
        [0, 0, 0, 0, 0, 3, 0, 0],
        [0, 0, 4, 0, 0, 0, 4, 0],
        [5, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 6],
    ]
    got = [_lowest_argmax(torch.tensor(r, dtype=torch.float32))[0] for r in rows]
    assert got == [5, 2, 0, 7]


@pytest.mark.parametrize("variant", ["baseline", "optimized", "ablation"])
def test_exactness(variant):
    model = tiny_model()
    runner = Runner(model, "cpu", 2)
    requests = make_trace()
    oracle = oracle_for_trace(runner, requests)

    c = ctx(model, max_active=3)  # force queueing/admission churn
    engine = BaselineEngine(c) if variant == "baseline" else make_engine(c, variant)
    recs = run_replay(engine, requests, release_wait=False)

    for rid, rec in recs.items():
        assert len(rec.token_ids) == rec.output_tokens, f"{variant} {rid} wrong length"
        assert rec.token_ids == oracle[rid], f"{variant} {rid} not oracle-exact"
    metrics = summarise(recs, oracle)
    assert metrics["exact_fraction"] == 1.0


def test_pressure_trigger_exact():
    model = tiny_model(1)
    runner = Runner(model, "cpu", 2)
    torch.manual_seed(7)
    reqs = []
    for i in range(4):
        reqs.append(dict(request_id=f"s{i}", arrival_ms=0.0,
                         prompt_ids=torch.randint(0, 128, (6,)).tolist(),
                         output_tokens=12, steady=True))
    for i in range(4):
        reqs.append(dict(request_id=f"p{i}", arrival_ms=float(i * 3),
                         prompt_ids=torch.randint(0, 128, (24,)).tolist(),
                         output_tokens=3, steady=False))
    steady_ids = [r["request_id"] for r in reqs if r["steady"]]
    oracle = oracle_for_trace(runner, reqs)

    c = ctx(model, max_active=8)
    engine = make_engine(c, "optimized")
    recs = run_replay(engine, reqs, steady_ids=steady_ids, pressure=True)

    for rid, rec in recs.items():
        assert rec.token_ids == oracle[rid], f"pressure {rid} not exact"
        assert len(rec.token_ids) == rec.output_tokens
    # non-steady requests must have been released at/after the trigger
    trigger = min(r.commit_ms[3] for r in recs.values() if r.steady)
    for rid, rec in recs.items():
        if not rec.steady:
            assert rec.scheduled_arrival_ms >= trigger - 1e-6


def test_batch_fallback_exact():
    """If the batched path raises (e.g. a Cache-API mismatch on another
    transformers version), the engine must self-heal to the exact solo path."""
    model = tiny_model()
    runner = Runner(model, "cpu", 2)
    requests = make_trace()
    oracle = oracle_for_trace(runner, requests)

    engine = make_engine(ctx(model, max_active=8), "optimized")

    def boom(seqs):
        raise RuntimeError("simulated cache-api mismatch")

    engine.runner.decode_batch = boom
    recs = run_replay(engine, requests, release_wait=False)
    for rid, rec in recs.items():
        assert rec.token_ids == oracle[rid], f"fallback {rid} not exact"
    assert engine.stats["batch_fallbacks"] >= 1


def test_controller_bounds():
    ctrl = Controller(ControllerConfig(enabled=True, min_chunks=1, base_chunks=1, max_chunks=4))
    ctrl.observe_decode(10.0)
    # no decoders -> max
    assert ctrl.decide(1000.0, [], True) == 4
    # no prefill -> 0
    assert ctrl.decide(1000.0, [], False) == 0
    # disabled -> base
    ctrl_off = Controller(ControllerConfig(enabled=False, base_chunks=1))
    assert ctrl_off.decide(1000.0, [], True) == 1

"""Judge adapter.

The judge imports this module, calls ``make_engine(context, variant)`` and
drives the returned engine with ``step(arrivals, emit)``.  All implementation
lives in the ``engine`` package; this file only wires the contract.
"""
from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

# Make the ``engine`` package importable no matter what cwd the judge uses.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    from engine import make_engine as _make

    return _make(context, variant)

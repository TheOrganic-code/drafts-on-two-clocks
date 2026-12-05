"""Run the public practice experiment for baseline / optimized / ablation.

    python -m bench.run_practice --inputs public-inputs.json --out results/practice.json

Requires the pinned target model (Qwen2.5-1.5B) and a CUDA device, i.e. run it
in the Colab T4 runtime.  Each variant is warmed up once per workload and then
measured three times with fresh engine state; the median metric per variant is
reported, and every raw trial is written to the output JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import make_engine  # noqa: E402
from engine.runner import Runner  # noqa: E402
from bench.baseline import BaselineEngine  # noqa: E402
from bench.driver import run_replay, summarise  # noqa: E402
from bench.oracle import oracle_for_trace  # noqa: E402

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def _warmup_requests():
    return [
        dict(request_id="w0", arrival_ms=0.0, prompt_ids=[17] * 32, output_tokens=3),
        dict(request_id="w1", arrival_ms=0.0, prompt_ids=[21] * 160, output_tokens=3),
    ]


def _trial_payload(records, peak_mib, stats=None):
    return {
        "peak_allocated_mib": round(float(peak_mib), 2),
        "stats": stats or {},
        "requests": {
            rid: {
                "token_ids": rec.token_ids,
                "scheduled_arrival_ms": rec.scheduled_arrival_ms,
                "commit_ms": rec.commit_ms,
            }
            for rid, rec in records.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "public-inputs.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "practice.json")
    parser.add_argument("--model", default=TARGET)
    parser.add_argument("--revision", default=TARGET_REVISION)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))

    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=dtype
    ).to(args.device).eval()
    eos_id = int(getattr(model.config, "eos_token_id", 0))
    context = type("Ctx", (), dict(target=model, device=args.device, eos_id=eos_id, max_active=8))()

    runner = Runner(model, args.device, eos_id)

    def factory(variant: str):
        if variant == "baseline":
            return BaselineEngine(context)
        return make_engine(context, variant)

    out = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else args.device,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": args.revision,
        },
        "config": {
            "trials": args.trials,
            "gap_factor": os.environ.get("DOTC_GAP_FACTOR", "2.5"),
            "batch": os.environ.get("DOTC_BATCH", "1"),
            "guard": os.environ.get("DOTC_GUARD", "1"),
        },
        "workloads": {},
    }

    for workload in ("burst", "pressure"):
        requests = inputs[workload]
        steady_ids = [str(r["request_id"]) for r in requests if r.get("steady")]
        pressure = workload == "pressure"
        print(f"\n=== {workload} ===")
        oracle = oracle_for_trace(runner, requests)

        out["workloads"][workload] = {}
        for variant in ("baseline", "optimized", "ablation"):
            # warm up once for this variant/workload
            run_replay(factory(variant), _warmup_requests(), release_wait=True)

            trials = []
            trial_metrics = []
            for ti in range(args.trials):
                if args.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                engine = factory(variant)
                recs = run_replay(engine, requests, steady_ids=steady_ids, pressure=pressure)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() / 2 ** 20
                else:
                    peak = 0.0
                metrics = summarise(recs, oracle)
                trial_metrics.append(metrics)
                trials.append(_trial_payload(recs, peak, getattr(engine, "stats", None)))
                print(
                    f"  {variant:9s} trial {ti}: exact={metrics['exact_fraction']:.3f} "
                    f"makespan={metrics['makespan_ms']:.1f} p95_ttft={metrics['p95_ttft_ms']:.1f} "
                    f"p95_gap={metrics['p95_worst_gap_ms']}"
                )

            median = {
                k: statistics.median([m[k] for m in trial_metrics if m[k] is not None])
                for k in ("makespan_ms", "p95_ttft_ms")
            }
            if trial_metrics and trial_metrics[0]["p95_worst_gap_ms"] is not None:
                median["p95_worst_gap_ms"] = statistics.median(
                    [m["p95_worst_gap_ms"] for m in trial_metrics]
                )
            median["exact_fraction"] = min(m["exact_fraction"] for m in trial_metrics)
            out["workloads"][workload][variant] = {
                "median_metrics": median,
                "trials": trials,
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

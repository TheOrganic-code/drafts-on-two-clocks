"""End-to-end smoke test of bench.run_practice with a tiny on-disk model.

Not collected by pytest (no test_ prefix). Run directly:

    python tests/smoke_practice.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dotc_smoke_"))
    model_dir = tmp / "tiny"
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512, eos_token_id=2,
    )
    Qwen2ForCausalLM(cfg).eval().save_pretrained(model_dir)

    torch.manual_seed(5)
    def pids(n):
        return torch.randint(0, 128, (n,)).tolist()

    burst = [
        dict(request_id=f"b{i}", arrival_ms=float(i // 2 * 4), prompt_ids=pids(6 + i),
             output_tokens=3 + (i % 3), steady=False)
        for i in range(4)
    ]
    pressure = [
        dict(request_id=f"s{i}", arrival_ms=0.0, prompt_ids=pids(6), output_tokens=6, steady=True)
        for i in range(4)
    ] + [
        dict(request_id=f"p{i}", arrival_ms=float(i * 2), prompt_ids=pids(18 + i), output_tokens=2,
             steady=False)
        for i in range(4)
    ]
    inputs = tmp / "inputs.json"
    inputs.write_text(json.dumps({"burst": burst, "pressure": pressure}), encoding="utf-8")
    out = tmp / "practice.json"

    cmd = [
        sys.executable, "-m", "bench.run_practice",
        "--inputs", str(inputs), "--out", str(out),
        "--model", str(model_dir), "--device", "cpu", "--trials", "1",
    ]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)

    data = json.loads(out.read_text(encoding="utf-8"))
    assert "environment" in data and "workloads" in data
    for wl in ("burst", "pressure"):
        for variant in ("baseline", "optimized", "ablation"):
            v = data["workloads"][wl][variant]
            assert len(v["trials"]) == 1
            trial = v["trials"][0]
            assert "peak_allocated_mib" in trial and "requests" in trial
            for rid, rec in trial["requests"].items():
                assert set(("token_ids", "scheduled_arrival_ms", "commit_ms")) <= set(rec)
                assert len(rec["token_ids"]) == len(rec["commit_ms"])
            # optimized and baseline should be oracle-exact on this tiny model
            assert v["median_metrics"]["exact_fraction"] == 1.0, (wl, variant)
    print("SMOKE OK ->", out)


if __name__ == "__main__":
    main()

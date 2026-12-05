# Drafts on Two Clocks — submission

A local LLM inference engine for a single T4 that serves new requests fast
(**time-to-first-token**) without stalling streams that are already decoding
(**inter-token gap**), while emitting *exactly* the target model's greedy tokens.

## TL;DR design

The judge baseline advances decodes and prefills **one request per forward**.
Our engine keeps greedy output identical but changes *how GPU time is shared*:

1. **Continuous batching of decodes.** All live streams advance in a single
   batched forward instead of one forward each. This is the dominant win for
   the pressure metric (fewer serialized forwards between a stream's tokens)
   and it frees GPU time for prefill, which lowers burst TTFT.
2. **Dual-clock controller.** A closed loop decides how many fixed-size prefill
   chunks to inject per step from the *measured* gap headroom of live streams.
   Small headroom → protect streams; large headroom → pour into prefill. Target
   gap auto-scales with a measured decode-step EWMA, so it adapts to hardware.
3. **Exactness guard.** Batching changes fp16 reduction order, so a token that
   is a near tie could differ from the solo oracle. When the top1–top2 logit
   margin is below `DOTC_GUARD_EPS`, that token is recomputed on the exact solo
   path (reference chunking) and the sequence's cache is reset to reference
   state. Near ties are rare, so cost ≈ 0, but greedy output becomes
   oracle-identical instead of "usually identical".

`ablation` runs the same engine with the controller disabled (fixed one-chunk
policy), isolating the controller's contribution. `baseline` is the reference
engine implemented to the brief's letter for controlled comparison.

## Layout

```
submission.py          judge adapter: make_engine(context, variant)
engine/scheduler.py    pure-Python scheduling logic + dual-clock controller
engine/runner.py       torch: chunked solo prefill, batched decode, guard
engine/engine.py       the engine (continuous batching + controller)
bench/baseline.py      reference baseline (one forward per request)
bench/oracle.py        independent solo greedy oracle
bench/driver.py        replay driver, timestamps, metrics, pressure trigger
bench/run_practice.py  runs baseline/optimized/ablation on public traces
tests/test_logic.py    CPU validation (tiny random Qwen2) — exactness
```

## Reproduce the practice experiment (Colab T4)

```bash
# 1. tokenize the public workloads (CPU is fine)
python -m pip install -r benchmark/requirements.txt
python benchmark/prepare_inputs.py --out public-inputs.json

# 2. verify the pinned T4 environment
python benchmark/setup_t4.py

# 3. baseline vs optimized vs ablation on both public traces,
#    3 fresh-state trials each, writes results/practice.json
python -m bench.run_practice --inputs public-inputs.json --out results/practice.json
```

Each trial records `token_ids`, `scheduled_arrival_ms`, `commit_ms` per request
and `peak_allocated_mib`; variant-level median metrics are included too.

## Correctness tests (CPU, seconds)

```bash
python -m pytest tests/test_logic.py -q
```

Validates baseline/optimized/ablation against the independent oracle on a tiny
random Qwen2, including queueing churn and the pressure trigger, plus the
canary tie-break (`[5, 2, 0, 7]`).

## Tuning knobs (environment)

| Variable | Default | Meaning |
| --- | --- | --- |
| `DOTC_GAP_FACTOR` | `2.5` | gap target = factor × decode-step EWMA |
| `DOTC_MAX_CHUNKS` | `4` | prefill chunks/step with slack |
| `DOTC_MIN_CHUNKS` | `1` | prefill floor when streams are hot |
| `DOTC_BASE_CHUNKS` | `1` | prefill chunks/step when controller off |
| `DOTC_PREFILL_CHUNK` | `128` | prefill chunk size (keep 128 for oracle numerics) |
| `DOTC_BATCH` | `1` | `0` disables decode batching |
| `DOTC_GUARD` | `1` | `0` disables the near-tie guard |
| `DOTC_GUARD_EPS` | `0.05` | margin threshold for the guard |
| `DOTC_POLICY` | `fifo` | `fifo` or `shortest` admission |

## Notes on exactness

The oracle runs each request alone with reference chunking, so prefill stays
solo and 128-token-chunked to reproduce its numerics exactly. Only decodes are
batched; the guard covers the residual fp16 difference. Keep
`DOTC_PREFILL_CHUNK=128` unless you also raise the guard threshold.

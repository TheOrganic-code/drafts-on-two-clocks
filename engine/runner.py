"""Torch execution layer for the two-clock engine.

Responsibilities
----------------
* Solo, 128-token-chunked prefill that reproduces the reference numerics
  (the oracle runs each request alone with the same chunk size).
* Batched decode of many streams in a single forward (the main latency win),
  with left-padded KV caches and per-row position ids.
* A margin-guarded fallback: if a batched logit is close to a tie, the token
  is recomputed on the exact solo path so greedy output stays oracle-identical.
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import torch
from transformers import DynamicCache

Token = int


def _lowest_argmax(logits: torch.Tensor) -> Tuple[int, float]:
    """argmax with 'lowest token id wins a tie', plus the top1-top2 margin."""
    row = logits.float()
    mx = row.max()
    idx = torch.nonzero(row == mx).reshape(-1)[0]
    if row.numel() > 1:
        top2 = torch.topk(row, 2).values
        margin = float(top2[0] - top2[1])
    else:
        margin = float("inf")
    return int(idx), margin


class Runner:
    def __init__(
        self,
        target,
        device: str,
        eos_id: int,
        prefill_chunk: int = 128,
        guard_eps: Optional[float] = None,
    ) -> None:
        self.target = target
        self.device = device
        self.eos_id = eos_id
        self.prefill_chunk = max(1, int(prefill_chunk))
        if guard_eps is None:
            guard_eps = float(os.environ.get("DOTC_GUARD_EPS", "0.05"))
        self.guard_eps = guard_eps
        self.num_layers = int(target.config.num_hidden_layers)
        self._logits_to_keep = self._supports_logits_to_keep()

    # ------------------------------------------------------------------ utils
    def _supports_logits_to_keep(self) -> bool:
        try:
            import inspect

            params = inspect.signature(self.target.forward).parameters
            return "logits_to_keep" in params or any(
                p.kind == p.VAR_KEYWORD for p in params.values()
            )
        except Exception:
            return False

    @torch.no_grad()
    def _forward(self, input_ids, cache, attention_mask, position_ids, cache_position):
        if position_ids is not None and position_ids.dim() == 1:
            position_ids = position_ids.view(1, -1)
        kwargs = dict(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
        )
        if self._logits_to_keep:
            try:
                out = self.target(logits_to_keep=1, **kwargs)
            except TypeError:
                self._logits_to_keep = False
                out = self.target(**kwargs)
        else:
            out = self.target(**kwargs)
        logits = out.logits[:, -1]
        return logits, out.past_key_values

    # ---------------------------------------------------------------- prefill
    def prefill_next_chunk(self, seq, emit_first: bool = True) -> Optional[Tuple[Token, float]]:
        """Push the next prompt chunk (solo, reference chunk size).

        Returns ``(token, margin)`` for the first committed token when the
        prompt is fully consumed, else ``None``.
        """
        start = seq.prefill_pos
        end = min(start + self.prefill_chunk, len(seq.prompt_ids))
        chunk = seq.prompt_ids[start:end]
        ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        n = end - start
        pos = torch.arange(start, end, dtype=torch.long, device=self.device)
        mask = torch.ones((1, end), dtype=torch.long, device=self.device)
        logits, cache = self._forward(ids, seq.cache, mask, pos, pos)
        seq.cache = cache
        seq.prefill_pos = end
        if end < len(seq.prompt_ids):
            return None
        token, margin = _lowest_argmax(logits[0])
        return token, margin

    # ----------------------------------------------------------------- decode
    @staticmethod
    def cache_len(seq) -> int:
        # KV length = prompt tokens + already-generated tokens - 1 (the last
        # generated token is the *input* to the next decode and not yet cached).
        return int(seq.cache.layers[0].keys.shape[2])

    def decode_solo(self, seq) -> Tuple[Token, float]:
        last = seq.generated[-1]
        ids = torch.tensor([[last]], dtype=torch.long, device=self.device)
        pos = torch.tensor([self.cache_len(seq)], dtype=torch.long, device=self.device)
        mask = torch.ones((1, pos.item() + 1), dtype=torch.long, device=self.device)
        logits, cache = self._forward(ids, seq.cache, mask, pos, pos)
        seq.cache = cache
        return _lowest_argmax(logits[0])

    def decode_batch(self, seqs: List[SeqLike]) -> List[Tuple[Token, float]]:
        """One batched forward producing the next token for each sequence."""
        if len(seqs) == 1:
            return [self.decode_solo(seqs[0])]
        lengths = [self.cache_len(s) for s in seqs]
        L = max(lengths)
        pads = [L - r for r in lengths]

        # Build a left-padded batched cache from the per-sequence solo caches.
        batched = DynamicCache()
        for li in range(self.num_layers):
            ks, vs = [], []
            for s, pad in zip(seqs, pads):
                k = s.cache.layers[li].keys  # [1, H, len, D]
                v = s.cache.layers[li].values
                if pad:
                    zk = torch.zeros(1, k.shape[1], pad, k.shape[3], dtype=k.dtype, device=k.device)
                    zv = torch.zeros(1, v.shape[1], pad, v.shape[3], dtype=v.dtype, device=v.device)
                    k = torch.cat([zk, k], dim=2)
                    v = torch.cat([zv, v], dim=2)
                ks.append(k)
                vs.append(v)
            batched.update(torch.cat(ks, dim=0), torch.cat(vs, dim=0), li)

        input_ids = torch.tensor([[s.generated[-1]] for s in seqs], dtype=torch.long, device=self.device)
        position_ids = torch.tensor([[r] for r in lengths], dtype=torch.long, device=self.device)
        cache_position = torch.tensor([L], dtype=torch.long, device=self.device)
        mask = torch.ones((len(seqs), L + 1), dtype=torch.long, device=self.device)
        for i, pad in enumerate(pads):
            if pad:
                mask[i, :pad] = 0

        logits, out_cache = self._forward(input_ids, batched, mask, position_ids, cache_position)

        # Split the batched cache back into per-sequence caches (drop pads).
        results: List[Tuple[Token, float]] = []
        for i, (s, pad) in enumerate(zip(seqs, pads)):
            new_cache = DynamicCache()
            for li in range(self.num_layers):
                k = out_cache.layers[li].keys[i : i + 1, :, pad : L + 1, :]
                v = out_cache.layers[li].values[i : i + 1, :, pad : L + 1, :]
                new_cache.update(k, v, li)
            s.cache = new_cache
            results.append(_lowest_argmax(logits[i]))
        return results

    # ------------------------------------------------------- exactness guard
    @torch.no_grad()
    def solo_replay(self, seq) -> Tuple[Token, float]:
        """Rebuild this sequence's state on the exact solo/reference path.

        Used for low-margin tokens: drops the (possibly drifted) batched KV
        cache and recomputes from the prompt with reference chunking, so the
        emitted token is oracle-identical and the cache is reset to a clean
        reference-equivalent state.
        """
        cache = None
        prompt = seq.prompt_ids
        for start in range(0, len(prompt), self.prefill_chunk):
            end = min(start + self.prefill_chunk, len(prompt))
            ids = torch.tensor([prompt[start:end]], dtype=torch.long, device=self.device)
            pos = torch.arange(start, end, dtype=torch.long, device=self.device)
            mask = torch.ones((1, end), dtype=torch.long, device=self.device)
            logits, cache = self._forward(ids, cache, mask, pos, pos)
        # Replay committed tokens (all but the last is prefix; the last is input).
        generated = seq.generated
        if not generated:
            seq.cache = cache
            return _lowest_argmax(logits[0])
        # logits currently == logits after the prompt == prediction of generated[0].
        # Feed generated[:-1] to advance to the position that predicts generated[-1]->next?
        # We need the distribution after the full committed prefix (= generated),
        # i.e. predicting the *next* token. So feed every committed token.
        for i, tok in enumerate(generated):
            ids = torch.tensor([[tok]], dtype=torch.long, device=self.device)
            pos = torch.tensor([len(prompt) + i], dtype=torch.long, device=self.device)
            mask = torch.ones((1, pos.item() + 1), dtype=torch.long, device=self.device)
            step_logits, cache = self._forward(ids, cache, mask, pos, pos)
        seq.cache = cache
        return _lowest_argmax(step_logits[0])


class SeqLike:
    """Structural typing shim (avoids importing scheduler at runtime)."""

    generated: List[int]
    cache: object
    prompt_ids: List[int]

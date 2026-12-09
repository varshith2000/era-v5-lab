"""bench adapter over the production MixtureLoader (data.source=mixture).

perfkit.bench times one training step per region, and its data region has only ever timed
``dataio.loader.Loader`` (sampled windows: every position scored). This module gives bench the
production loader instead: ``MixtureBenchLoader`` wraps a ``dataio.mixture.loader.MixtureLoader``
in the interface bench's ``Setup`` expects (``B`` / ``T`` / ``vocab_size`` / ``prefetch`` /
``token_bytes`` / ``next_batch``), so ``train_step`` times ``MixtureLoader.next()`` — the packed
#890 rows, padding included — and the run reports that host time separately (``clean.data_ms``,
``layer.data_host_ms`` and the ``step_timing`` JSONL ``data_ms`` events).

Differences from the plain Loader, on purpose:

  * ``next_batch()`` returns the batch's ``input_ids`` / ``targets``; the other three #890 fields
    stay on the adapter, and ``loss_mask()`` hands ``doc_ids`` / ``pos_ids`` to
    ``models.gpt.document_mask``: packed rows attend only within their document, forward and
    backward (the reversible stack recomputes attention in backward).
  * ``last_scored_tokens`` / ``last_scored_bytes`` count the batch's unmasked target positions and
    their byte lengths on the host, before the copy to the device, so padded positions never
    inflate the scored-token rates or MFU / HFU (docs/METRICS.md sections 2 and 4).
  * ``prefetch_enabled`` is False: the MixtureLoader builds the next batch ahead inside ``next()``
    (``runtime.prefetch: 1`` in its own config), so the bench's separate ``prefetch()`` hook is not
    used.

The mixture config is bench's ``data.mixture_config`` (a YAML path or a dict), everything else
(stages, weights, packing, caps) comes from it. bench times one shape: every stage must give the
same ``rows`` and ``seq_len``. The model must cover the config's special ids (BOS / EOS / PAD) and
the shards' token ids, and ``model.block_size`` must equal the stage ``seq_len``.
"""
from __future__ import annotations

import contextlib

import torch

from dataio.loader import BrahmicTokenizer
from dataio.mixture.loader import IGNORE, MixtureLoader, fields
from models.gpt import document_mask


class MixtureBenchLoader:
    """A MixtureLoader behind the Loader interface bench builds against. See the module docstring."""

    def __init__(self, config, block_size: int, device, vocab_size=None, tokenizer_path=None):
        self._mixture = MixtureLoader(config, dp_rank=0, dp_world=1)
        stage = self._mixture.stages[0]
        self.B, self.T = stage.rows, stage.seq_len
        if self.T != block_size:
            raise ValueError(f"the mixture stages give seq_len={self.T}, but model.block_size={block_size}: "
                             "they must be equal for bench to time the production shape")
        for s in self._mixture.stages[1:]:
            if s.rows != self.B or s.seq_len != self.T:
                raise ValueError(f"a later stage (from batch {s.from_batch}) changes the shape to "
                                 f"rows={s.rows} seq_len={s.seq_len}: bench times one shape, {self.B} x {self.T}")
        self.device = torch.device(device)
        self.source = "mixture"
        self.vocab_size = len(self._mixture.byte_len)
        if vocab_size is not None and vocab_size != self.vocab_size:
            raise ValueError(f"model.vocab_size={vocab_size} differs from the mixture byte table's vocabulary "
                             f"{self.vocab_size}")
        self.prefetch_enabled = False              # MixtureLoader.next() builds ahead itself (runtime.prefetch)
        self.tokenizer_path = tokenizer_path
        self._tokenizer = None
        self._doc_ids, self._pos_ids = None, None
        self.last_scored_tokens, self.last_scored_bytes = None, None

    def prefetch(self):
        """No-op: with runtime.prefetch the next batch is built ahead inside next(), not here."""

    def next_batch(self):
        """(x, y) [B, T] on the device: this rank's rows of the next global batch, in #890 fields."""
        batch = self._mixture.next()               # int64 [rows, 5, seq_len] on the host; the timed production fetch
        scored = batch[:, 1] != IGNORE              # targets: -100 on padding (host, before the copy to the device)
        self.last_scored_tokens = int(scored.sum())
        self.last_scored_bytes = int(batch[:, 2][scored].sum())   # byte_lengths: 0 on padding
        b = fields(batch.to(self.device))          # input_ids / targets int64, doc_ids / pos_ids int32
        self._doc_ids, self._pos_ids = b["doc_ids"], b["pos_ids"]
        return b["input_ids"].contiguous(), b["targets"].contiguous()

    @contextlib.contextmanager
    def loss_mask(self):
        """Wrap forward and backward: each packed row attends only within its document (models.gpt.document_mask
        takes the #890 doc_ids / pos_ids as they come: one value per document, 0 on padding)."""
        if self._doc_ids is None:
            yield
        else:
            with document_mask(self._doc_ids, self._pos_ids):
                yield

    def token_bytes(self, max_pos: int):
        """The KE byte table, from the same pinned BrahmicTokenizer the plain Loader uses (data.tokenizer_path)."""
        if self._tokenizer is None:
            self._tokenizer = BrahmicTokenizer(self.tokenizer_path)
        return self._tokenizer.token_bytes(max_pos)

    def close(self):
        """Stop the MixtureLoader's prefetch thread (same batches and state; safe to call twice)."""
        self._mixture.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

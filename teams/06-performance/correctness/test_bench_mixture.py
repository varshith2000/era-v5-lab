"""bench with data.source=mixture: the production loader in the timed step, and padding out of MFU.

Builds the #890 shard fixture of test_mixture_loader.Corpus in tmp_path (no download), points
perfkit.bench at it with a tiny model whose vocabulary covers the fixture's ids (pad 130726, EOS
130822), and runs one bench end to end on CPU. Checks:

  * the data region times MixtureLoader.next() and its host time is reported separately
    (clean.data_ms, layer.data_host_ms, the JSONL step_timing data_ms), not hidden in the step;
  * packed rows train under their document mask (loss finite, run valid, no mask-shape warning);
  * the batch's padding never reaches the metrics: scored tokens / bytes come from the batch's
    targets mask, and MFU / HFU are the scored values while tokens_per_s stays positions-based.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

import models.gpt as gpt
from correctness.test_mixture_loader import Corpus, Fixed
from perfkit import bench
from perfkit.schema import validate_run

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "configs" / "tiny_cpu.yaml"
VOCAB = 131072          # the fixture's token space: ids below EOS 130822, pad 130726
ROWS, SEQ = 4, 32
DOC_TOKENS = 7          # every document is 6 ids + EOS: 4 per 32-wide row, 4 padding positions per row


def _mixture_config(tmp_path: Path, c: Corpus) -> Path:
    """The MixtureLoader's YAML for the fixture, with its own prefetch on (the production path)."""
    cfg = c.config(rows=ROWS, seq_len=SEQ)
    cfg["runtime"]["prefetch"] = 1
    path = tmp_path / "mixture.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture(scope="module")
def mixture_run(tmp_path_factory):
    """One bench run on the fixture's packed rows, shared by the tests below. (exit code, run dict)

    Every document is DOC_TOKENS tokens (Fixed doc lengths), so each 32-wide row packs four
    documents and ends in guaranteed padding: scored tokens are 28 of the 32 positions."""
    tmp = tmp_path_factory.mktemp("mixture_bench")
    c = Corpus(tmp / "corpus", rng=Fixed([DOC_TOKENS - 1]))
    overrides = [
        "data.source=mixture", f"data.mixture_config={_mixture_config(tmp, c)}",
        f"model.vocab_size={VOCAB}", "model.embedding=table", f"model.block_size={SEQ}",
        "model.n_layer=2", "model.n_head=4", "model.n_embd=32", "model.ffn=mlp",
        "model.attn_impl=eager", "model.ce_impl=chunked", "model.reversible=false",
        "optim.name=adamw", "run.dtype=fp32",
        f"bench.out_dir={tmp / 'runs'}", "bench.peak_tflops=100", "report.min_compare_steps=1",
    ]
    argv = ["--config", str(TINY), "--tag", "mix", "--modes", "clean,layer", "--level", "2",
            "--steps", "3", "--warmup", "1", *overrides]
    code = bench.main(argv)
    path = tmp / "runs" / "mix.json"
    return {"code": code, "run": json.loads(path.read_text()), "tmp": tmp}


def test_mixture_run_is_valid(mixture_run):
    assert mixture_run["code"] == 0, "exit code 0 means the run JSON is complete (validate_run found nothing)"
    run = mixture_run["run"]
    assert validate_run(run) == []
    me = run["meta"]
    assert me["data_source"] == "mixture"
    assert me["batch_size"] == ROWS and me["seq_len"] == SEQ      # the mixture stages give the shape
    assert me["tokens_per_step"] == ROWS * SEQ
    assert any("data.source=mixture" in n for n in me["notes"])
    assert me["loss_end"] is not None                            # _finite nulls a NaN loss: present = finite
    assert not any("loss is" in w for w in run["warnings"])


def test_mixture_loader_time_is_the_data_region_and_reported_separately(mixture_run):
    """The data region times MixtureLoader.next(); its host time is a separate number, not inside the step's
    other parts (clean.data_ms and layer.data_host_ms; the JSONL step_timing data_ms events say the same)."""
    run = mixture_run["run"]
    assert run["clean"]["data_ms"]["median"] > 0
    assert run["layer"]["data_host_ms"]["median"] > 0
    assert run["layer"]["regions"]["data"]["calls_per_step"] == 1
    events = [json.loads(line) for line in Path(run["meta"]["events_jsonl"]).read_text().splitlines()]
    steps = [e for e in events if e["event"] == "step_timing"]
    assert steps and all(e["data_ms"] >= 0 for e in steps)


def test_mixture_padding_is_counted_and_kept_out_of_mfu(mixture_run):
    """Packed rows carry padding: the run reports fewer scored tokens than positions, and MFU / HFU fall
    with the scored fraction while the positions-based values keep the old count (same run, same shape)."""
    run = mixture_run["run"]
    positions = ROWS * SEQ
    scored = run["clean"]["scored_tokens_per_step"]
    assert 0 < scored["median"] < positions
    m = run["metrics"]
    assert m["tokens_per_step"] == positions                     # positions-based, unchanged
    assert m["scored_tokens_per_step"] == pytest.approx(scored["mean"])
    assert 0 < m["scored_fraction"] < 1
    assert m["scored_tokens_per_s"] < m["tokens_per_s"]
    assert m["positions_mfu"] > m["mfu"] > 0                     # bench.peak_tflops=100 gives a real MFU
    assert m["mfu"] == pytest.approx(m["positions_mfu"] * m["scored_fraction"], rel=0.01)
    assert m["positions_hfu"] > m["hfu"]
    # the exact byte lengths of the scored targets come from the batch's byte_lengths field (#890)
    assert run["clean"]["scored_bytes_per_step"]["median"] > 0
    assert m["bytes_per_s"] > 0
    assert m["mfu_token_basis"] == "scored"


def test_mixture_batches_train_under_their_document_mask(mixture_run):
    """The adapter hands the batch's doc_ids / pos_ids to models.gpt.document_mask: a position attends only
    within its document. The run staying valid with a finite loss is the end-to-end contract; here the
    adapter's plumbing is checked directly on a fresh loader over the same fixture."""
    run = mixture_run["run"]
    assert not any("document_mask" in w for w in run["warnings"])
    from dataio.mixture.bench_adapter import MixtureBenchLoader
    loader = MixtureBenchLoader(run["config"]["data"]["mixture_config"], block_size=SEQ, device="cpu",
                                vocab_size=VOCAB)
    try:
        x, y = loader.next_batch()
        assert x.shape == y.shape == (ROWS, SEQ)
        assert loader.last_scored_tokens == int((y != -100).sum())
        assert 0 < loader.last_scored_tokens < ROWS * SEQ
        assert loader.last_scored_bytes > 0
        assert gpt._DOC_IDS is None                              # the mask context must not leak out of train_step
        with loader.loss_mask():
            assert gpt._DOC_IDS is not None and gpt._DOC_IDS.shape == (ROWS, SEQ)
            assert (gpt._DOC_IDS != 0).any()                     # real documents, not all padding
        assert gpt._DOC_IDS is None                              # restored on exit
    finally:
        loader.close()

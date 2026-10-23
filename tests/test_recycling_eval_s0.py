"""Eval-mode s0 is a fixed, seeded function of token position.

Before this, every eval forward drew s0 from the unseeded global RNG, so
repeated evals of one checkpoint disagreed, and the categorical-Jacobian
contact score subtracted logits computed under independent noise. Training
keeps its fresh draw per forward.
"""

import pytest
import torch

from nanoplm.pretraining.models.modern_bert.model import ProtModernBertMLMConfig
from nanoplm.pretraining.models.modern_bert.pure_model import PureProtModernBertMLM

V, H = 32, 64


def _model(**kw):
    base = dict(
        vocab_size=V, hidden_size=H, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, wo_init="kaiming", use_huginn_looping=True,
        recycling_loop_count=3, recycling_num_prelude_layers=1, recycling_num_coda_layers=1,
    )
    base.update(kw)
    torch.manual_seed(0)
    return PureProtModernBertMLM(ProtModernBertMLMConfig(**base))


def _ids(batch=2, seq=12, seed=5):
    return torch.randint(4, V, (batch, seq), generator=torch.Generator().manual_seed(seed))


def test_repeated_eval_forwards_agree_whatever_the_global_rng():
    model = _model().eval()
    ids = _ids()
    with torch.no_grad():
        torch.manual_seed(1)
        a = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        torch.manual_seed(2)
        b = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    assert torch.equal(a, b)


def test_eval_forward_leaves_the_global_rng_alone():
    model = _model().eval()
    ids = _ids()
    torch.manual_seed(7)
    before = torch.random.get_rng_state()
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
    assert torch.equal(torch.random.get_rng_state(), before)


def test_eval_s0_depends_on_position_only():
    """SDPA rows share s0, and the varlen layout gathers the same rows by position."""
    model = _model().eval()
    enc = model.model
    sigma = model.config.recycling_s0_noise_sigma
    e = torch.zeros(3, 7, H)
    s_sdpa = enc._initial_state(e, None)
    assert torch.equal(s_sdpa[0], s_sdpa[1]) and torch.equal(s_sdpa[0], s_sdpa[2])
    # Two packed sequences of lengths 7 and 4.
    pos = torch.cat([torch.arange(7), torch.arange(4)])
    s_var = enc._initial_state(torch.zeros(11, H), pos)
    assert torch.equal(s_var[:7], s_sdpa[0])
    assert torch.equal(s_var[7:], s_sdpa[0, :4])
    # Unit-variance table scaled by sigma, and distinct rows per position.
    table = enc._eval_s0_table(torch.device("cpu"), torch.float32)
    assert table.shape == (model.config.max_position_embeddings, H)
    assert torch.equal(s_sdpa[0], table[:7] * sigma)
    assert not torch.equal(s_sdpa[0, 0], s_sdpa[0, 1])


def test_a_sequence_scores_the_same_alone_and_in_a_batch():
    # The Jacobian scorer runs the WT alone and mutants in batches.
    model = _model().eval()
    ids = _ids(batch=3)
    with torch.no_grad():
        batched = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        alone = model(input_ids=ids[1:2], attention_mask=torch.ones_like(ids[1:2])).logits
    torch.testing.assert_close(alone[0], batched[1], rtol=1e-5, atol=1e-5)


def test_the_seed_selects_the_table():
    a = _model(recycling_eval_s0_seed=0).model
    b = _model(recycling_eval_s0_seed=1).model
    a.eval(), b.eval()
    e = torch.zeros(1, 5, H)
    assert not torch.equal(a._initial_state(e, None), b._initial_state(e, None))
    assert torch.equal(a._initial_state(e, None), _model().model.eval()._initial_state(e, None))


def test_changing_the_seed_on_a_live_model_redraws_eval_s0():
    """A tool that averages over eval s0 draws sets the seed between forwards."""
    model = _model(recycling_eval_s0_seed=0).eval()
    assert model.config is model.model.config  # the object the encoder reads
    ids = _ids()
    mask = torch.ones_like(ids)
    with torch.no_grad():
        first = model(input_ids=ids, attention_mask=mask).logits
        model.config.recycling_eval_s0_seed = 1
        reseeded = model(input_ids=ids, attention_mask=mask).logits
        fresh = _model(recycling_eval_s0_seed=1).eval()(input_ids=ids, attention_mask=mask).logits
        model.config.recycling_eval_s0_seed = 0
        back = model(input_ids=ids, attention_mask=mask).logits
    assert not torch.equal(first, reseeded)
    assert torch.equal(reseeded, fresh)
    assert torch.equal(back, first)
    # One table per (device, dtype), redrawn on a seed change rather than kept per seed.
    assert len(model.model.__dict__["_eval_s0_tables"]) == 1

def test_zero_sigma_gives_a_zero_state_in_eval():
    enc = _model(recycling_s0_noise_sigma=0.0).model.eval()
    assert torch.equal(enc._initial_state(torch.ones(2, 5, H), None), torch.zeros(2, 5, H))
    assert not enc.__dict__.get("_eval_s0_tables"), "sigma 0 should not build the table"


def test_training_still_draws_from_the_global_rng():
    enc = _model().model.train()
    sigma = enc.config.recycling_s0_noise_sigma
    e = torch.zeros(2, 5, H)
    torch.manual_seed(11)
    got = enc._initial_state(e, None)
    torch.manual_seed(11)
    assert torch.equal(got, torch.randn_like(e) * sigma)
    assert not torch.equal(enc._initial_state(e, None), got)


def test_eval_table_is_not_in_the_state_dict():
    model = _model().eval()
    ids = _ids()
    keys = set(model.state_dict())
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
    assert set(model.state_dict()) == keys


@pytest.mark.parametrize("bad", [True, 1.5, "0"])
def test_seed_must_be_an_int(bad):
    with pytest.raises(ValueError, match="recycling_eval_s0_seed"):
        _model(recycling_eval_s0_seed=bad)

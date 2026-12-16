"""Multiplication mod p is addition mod p − 1 with the tokens renamed.

Rename each unit token t of ``mul_units`` mod p to 1 + dlog(t), keeping token 0
(never an input, never correct) and '=' fixed. The relabelled dataset is
addition mod n = p − 1 on tokens 1..n, with the same split. The model treats
tokens symmetrically and AdamW acts elementwise, so training from the
correspondingly permuted initial weights must reproduce the multiplication
run exactly: the same losses at every step and the same weights up to the
renaming. This is what lets population v2 study multiplication through
addition.

"Exactly" is up to floating point. The renaming reorders the logit columns, so
the softmax and the unembedding sum in a different order; over 150 steps the
losses agree to ~1e-8 relative and the weights to ~1e-6.
"""

import copy

import pytest
import torch

from crypto_interp.data import TaskSpec
from crypto_interp.models import Transformer, TransformerConfig
from crypto_interp.training import TrainingData, make_optimizer, train_step

CONFIG = dict(lr=1e-3, weight_decay=1.0, beta1=0.9, beta2=0.98, warmup_steps=10)
STEPS = 150


def _renaming(ds) -> torch.Tensor:
    """π over the vocabulary: unit t → 1 + dlog(t); token 0 and '=' fixed."""
    s = ds.structure
    pi = torch.arange(ds.vocab_size)
    pi[torch.as_tensor(s.token_array)] = 1 + torch.as_tensor(s.x)
    return pi


def _relabelled(ds, pi) -> TrainingData:
    data = TrainingData.of(ds, "cpu")
    data.inputs, data.labels = pi[data.inputs], pi[data.labels]
    return data


def _permuted(model, pi):
    """The same model with its token-indexed weights moved to the renamed tokens."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for W, W_src in ((out.embed.W_E, model.embed.W_E), (out.unembed.W_U, model.unembed.W_U)):
            W[:, pi] = W_src
    return out


def _fit(model, data):
    optimizer, scheduler = make_optimizer(model, CONFIG)
    return [train_step(model, optimizer, scheduler, data) for _ in range(STEPS)]


@pytest.fixture(scope="module", params=[13, 17])
def runs(request):
    p = request.param
    ds = TaskSpec("mul_units", p, frac_train=0.5, seed=1).build()
    pi = _renaming(ds)
    torch.manual_seed(0)
    cfg = TransformerConfig(d_vocab=ds.vocab_size, d_model=16, d_mlp=32, num_heads=2, d_head=8)
    mul = Transformer(cfg)
    add, control = _permuted(mul, pi), copy.deepcopy(mul)
    relabelled = _relabelled(ds, pi)
    return dict(
        ds=ds,
        pi=pi,
        relabelled=relabelled,
        mul=mul,
        add=add,
        mul_losses=_fit(mul, TrainingData.of(ds, "cpu")),
        add_losses=_fit(add, relabelled),
        control_losses=_fit(control, relabelled),
    )


def test_the_relabelled_dataset_is_addition_mod_n(runs):
    ds, data = runs["ds"], runs["relabelled"]
    n = ds.structure.n
    a, b = data.inputs[:, 0] - 1, data.inputs[:, 1] - 1
    assert a.min() == 0 and a.max() == n - 1  # tokens 1..n are the elements 0..n-1
    assert torch.equal(data.labels - 1, (a + b) % n)
    assert torch.equal(data.train_mask, ds.train_mask)  # the same split, renamed


def test_training_on_addition_reproduces_multiplication_exactly(runs):
    for (mul_train, mul_test), (add_train, add_test) in zip(
        runs["mul_losses"], runs["add_losses"], strict=True
    ):
        assert add_train == pytest.approx(mul_train, rel=1e-6)
        assert add_test == pytest.approx(mul_test, rel=1e-6)
    expected = _permuted(runs["mul"], runs["pi"]).state_dict()
    for name, value in runs["add"].state_dict().items():
        assert torch.allclose(value, expected[name], rtol=1e-5, atol=1e-5), name


def test_without_the_permutation_the_runs_diverge(runs):
    """Negative control: the same relabelled data from the unpermuted initial
    weights is a different training run."""
    final_mul, final_control = runs["mul_losses"][-1][0], runs["control_losses"][-1][0]
    assert abs(final_control - final_mul) > 1e-3 * final_mul

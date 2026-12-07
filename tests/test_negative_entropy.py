# test_negative_entropy.py
# Tests of NegativeEntropyWrapper, whose torch.nn.LogSoftmax needs
# tangermeme's DeepLIFT rule. The rule's own tests are in tangermeme.

import pytest
import torch

from tangermeme.deep_lift_shap import deep_lift_shap as t_deep_lift_shap
from tangermeme.ersatz import dinucleotide_shuffle
from tangermeme.utils import random_one_hot

from bpnetlite import fast_attribute
from bpnetlite.attribute import deep_lift_shap
from bpnetlite.bpnet import BPNet
from bpnetlite.bpnet import ControlWrapper
from bpnetlite.fast_attribute import NegativeEntropyWrapper
from bpnetlite.fast_attribute import attribution_ops


needs_rule = pytest.mark.skipif(fast_attribute._log_softmax is None,
	reason="the installed tangermeme has no LogSoftmax rule")


def _linear(module, grad_input, grad_output):
	"""A rule that keeps the ordinary gradient, as for a linear module."""
	return grad_input


_linear._reads = ()


def _model():
	torch.manual_seed(0)
	model = BPNet(n_filters=16, n_layers=4, n_control_tracks=2,
		verbose=False).double()
	with torch.no_grad():
		for p in model.parameters():
			p.mul_(3)

	return model


def _data(model, n, k):
	L = 2 * model.trimming + 64
	X = random_one_hot((n, 4, L), random_state=0).double()
	references = dinucleotide_shuffle(X, n=k, random_state=1).double()
	return X, references


def _deltas(model, X, references, ops):
	"""Each pair's convergence delta, |dy - sum((x - r) * m)|, relative to
	|dy|, through tangermeme with the rules in `ops`."""

	wrapper = NegativeEntropyWrapper(ControlWrapper(model))
	m = t_deep_lift_shap(wrapper, X, references=references, raw_outputs=True,
		device="cpu", additional_nonlinear_ops=ops, warning_threshold=1e9)
	with torch.no_grad():
		y_x = wrapper(X)[:, 0]
		y_r = wrapper(references.flatten(0, 1))[:, 0].view(references.shape[:2])
	dy = y_x[:, None] - y_r
	return ((dy - ((X[:, None] - references) * m).sum((-2, -1))).abs()
		/ dy.abs())


@needs_rule
def test_negative_entropy_is_the_mean_log_probability():
	model = _model()
	X, _ = _data(model, 2, 1)
	logits = ControlWrapper(model)(X)[0].flatten(1)
	p = torch.softmax(logits, dim=-1)
	expected = (p * torch.log(p)).sum(dim=-1, keepdim=True)
	torch.testing.assert_close(NegativeEntropyWrapper(ControlWrapper(model))(X),
		expected)


@needs_rule
@pytest.mark.filterwarnings("ignore:Convergence deltas")
def test_negative_entropy_converges_with_the_rule():
	"""The wrapper's attributions sum to the change in its output with
	tangermeme's rule, and do not when the log-softmax is treated as
	linear."""

	model = _model()
	X, references = _data(model, 3, 4)

	assert float(_deltas(model, X, references, attribution_ops()).max()) < 1e-8
	without = {**attribution_ops(), torch.nn.LogSoftmax: _linear}
	assert float(_deltas(model, X, references, without).max()) > 1e-2


@needs_rule
def test_bpnetlite_deep_lift_shap_matches_tangermeme():
	model = _model()
	X, references = _data(model, 2, 3)
	wrapper = NegativeEntropyWrapper(ControlWrapper(model))

	ours = deep_lift_shap(wrapper, X, references=references, device="cpu",
		hypothetical=True, warning_threshold=1e9)
	expected = t_deep_lift_shap(wrapper, X, references=references,
		device="cpu", hypothetical=True,
		additional_nonlinear_ops=attribution_ops(), warning_threshold=1e9)
	assert torch.allclose(ours, expected, rtol=0, atol=1e-12)


def test_negative_entropy_raises_without_the_rule(monkeypatch):
	"""On a tangermeme without the rule, the negative entropy raises instead
	of returning attributions that do not sum to its change."""

	monkeypatch.setattr(fast_attribute, "_log_softmax", None)
	model = _model()
	X, references = _data(model, 1, 2)

	with pytest.raises(ImportError, match="LogSoftmax"):
		NegativeEntropyWrapper(ControlWrapper(model))
	with pytest.raises(ImportError, match="LogSoftmax"):
		fast_attribute.deep_lift_shap(model, X, output="negative_entropy",
			references=references, device="cpu")

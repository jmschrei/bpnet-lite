# test_fast_attribute.py
# Tests of the fast DeepLIFT/SHAP and PISA engines in bpnetlite.fast_attribute
# and of the paths through them in bpnetlite.attribute.

import warnings

import pytest
import torch

from tangermeme.deep_lift_shap import deep_lift_shap as t_deep_lift_shap
from tangermeme.ersatz import dinucleotide_shuffle
from tangermeme.pisa import pisa as t_pisa
from tangermeme.utils import random_one_hot

from bpnetlite import attribute as bpattr
from bpnetlite import fast_attribute
from bpnetlite.bpnet import BPNet
from bpnetlite.bpnet import ControlWrapper
from bpnetlite.bpnet import CountWrapper
from bpnetlite.bpnet import LegacyProfileRuleWarning
from bpnetlite.bpnet import ProfileWrapper


# The legacy rule warns wherever it is used; the tests that check that
# catch it themselves.
pytestmark = pytest.mark.filterwarnings(
	"ignore::bpnetlite.bpnet.LegacyProfileRuleWarning")


# Each target: the output, the profile rule, and the wrapper tangermeme
# attributes the same thing through.
TARGETS = {
	"counts": ("counts", "product", CountWrapper),
	"profile": ("profile", "product", ProfileWrapper),
	"profile_rescale": ("profile", "rescale",
		lambda m: ProfileWrapper(m, profile_rule="rescale")),
	"negative_entropy": ("negative_entropy", "product",
		fast_attribute.NegativeEntropyWrapper),
}

OUTPUTS = ["counts", "profile", "profile_rescale", "negative_entropy"]


def _ours(model, X, target, **kwargs):
	output, rule, _ = TARGETS[target]
	return fast_attribute.deep_lift_shap(model, X, output=output,
		profile_rule=rule, **kwargs)


def _theirs(model, X, target, **kwargs):
	return t_deep_lift_shap(TARGETS[target][2](ControlWrapper(model)), X,
		additional_nonlinear_ops=fast_attribute.attribution_ops(),
		warning_threshold=1e9, **kwargs)


def _model(n_control_tracks=0, n_outputs=2):
	torch.manual_seed(0)
	return BPNet(n_filters=8, n_layers=3, n_outputs=n_outputs,
		n_control_tracks=n_control_tracks, verbose=False).double().eval()


def _data(model, n=3, k=4):
	length = 2 * model.trimming + 24
	X = random_one_hot((n, 4, length), random_state=0).double()
	references = torch.cat([dinucleotide_shuffle(X, n=1, random_state=i)
		for i in range(k)], dim=1).double()
	return X, references


def _rel(a, b):
	return float((a - b).norm() / b.norm())


@pytest.fixture
def model():
	return _model()


###############################################################################
# The engines against tangermeme
###############################################################################


@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.parametrize("hypothetical", [True, False])
def test_deep_lift_shap_matches_tangermeme(model, output, hypothetical):
	X, references = _data(model)
	ours = _ours(model, X, output, references=references,
		hypothetical=hypothetical, device="cpu", warning_threshold=None)
	theirs = _theirs(model, X, output, references=references,
		hypothetical=hypothetical, device="cpu")

	assert ours.shape == X.shape and float(theirs.abs().max()) > 0
	assert _rel(ours, theirs) < 1e-12


@pytest.mark.parametrize("output", OUTPUTS)
def test_deep_lift_shap_seeds_references_as_tangermeme(model, output):
	"""With random_state set, reference k of every sequence is the shuffle
	with seed random_state + k on both."""

	X, _ = _data(model)
	ours = _ours(model, X, output, n_shuffles=3, random_state=5,
		hypothetical=True, device="cpu", warning_threshold=None)
	theirs = _theirs(model, X, output, n_shuffles=3, random_state=5,
		hypothetical=True, device="cpu")
	assert _rel(ours, theirs) < 1e-12


@pytest.mark.parametrize("output", OUTPUTS)
def test_deep_lift_shap_fallbacks_match_tangermeme(model, output):
	"""References one substitution away from each sequence leave most ReLU
	inputs and logits unchanged, so most secants fall back to derivatives."""

	X, _ = _data(model, n=2)
	references = X[:, None].repeat(1, 3, 1, 1)
	for k in range(3):
		pos = model.trimming + 4 * k
		references[:, k, :, pos] = torch.roll(references[:, k, :, pos], 1, -1)

	ours = _ours(model, X, output, references=references, hypothetical=True,
		device="cpu", warning_threshold=None)
	theirs = _theirs(model, X, output, references=references,
		hypothetical=True, device="cpu")
	assert _rel(ours, theirs) < 1e-12


@pytest.mark.parametrize("output", OUTPUTS)
def test_deep_lift_shap_sums_to_the_change_in_output(model, output):
	X, references = _data(model)
	_, deltas = _ours(model, X, output, references=references, device="cpu",
		warning_threshold=None, return_deltas=True)
	assert float(deltas.abs().max()) < 1e-8


def test_deep_lift_shap_does_not_depend_on_the_step_size(model):
	X, references = _data(model, n=5)
	a = fast_attribute.deep_lift_shap(model, X, output="profile",
		references=references, device="cpu", seqs_per_step=1,
		warning_threshold=None)
	b = fast_attribute.deep_lift_shap(model, X, output="profile",
		references=references, device="cpu", seqs_per_step=4,
		warning_threshold=None)
	assert _rel(a, b) < 1e-13


def test_deep_lift_shap_with_control_tracks():
	"""The control tracks are all zero, as ControlWrapper gives them."""

	model = _model(n_control_tracks=2)
	X, references = _data(model)
	ours = fast_attribute.deep_lift_shap(model, X, output="counts",
		references=references, device="cpu", warning_threshold=None)
	theirs = t_deep_lift_shap(CountWrapper(ControlWrapper(model)), X,
		references=references, device="cpu", warning_threshold=1e9)
	assert _rel(ours, theirs) < 1e-12


def test_deep_lift_shap_rejects_an_unknown_output(model):
	X, references = _data(model)
	with pytest.raises(ValueError, match="output"):
		fast_attribute.deep_lift_shap(model, X, output="logits",
			references=references, device="cpu")


def test_deep_lift_shap_rejects_an_unknown_profile_rule(model):
	X, references = _data(model)
	with pytest.raises(ValueError, match="profile_rule"):
		fast_attribute.deep_lift_shap(model, X, output="profile",
			profile_rule="midpoint", references=references, device="cpu")


def test_product_rule_stays_bounded_where_a_logit_barely_moves(model):
	"""A logit that moves by just over the rescale rule's 1e-6 cutoff while
	the softmax changes gives the rescale rule a multiplier of order
	1 / 1e-6; the product rule's stay of the order of the softmax."""

	M = 6
	torch.manual_seed(0)
	z = torch.randn(2, M, dtype=torch.float64)
	# _head_rule mean-centers each row, so put the near-tie in the centered
	# logits: the reference moves every position but the first by O(1).
	v = torch.randn(M, dtype=torch.float64)
	v[0] = (2e-6 + v[1:].sum() / M) / (1 - 1 / M)
	z[1] = z[0] + v
	c = z - z.mean(dim=-1, keepdim=True)
	assert 1e-6 < float((c[0, 0] - c[1, 0]).abs()) < 3e-6
	for rule in ("product", "rescale"):
		_, grad = fast_attribute._head_rule(z, 1, 1, "profile", rule)
		bound = float(grad.abs().max())
		if rule == "product":
			assert bound < 10
		else:
			assert bound > 1e3


@pytest.mark.parametrize("rule", ["product", "rescale"])
def test_profile_wrapper_output_does_not_depend_on_the_rule(model, rule):
	"""The rule changes the modules, not the output, sum(z * softmax(z))
	of the mean-centered, flattened logits."""

	X, _ = _data(model)
	with torch.no_grad():
		z = ControlWrapper(model)(X)[0].flatten(1)
		z = z - z.mean(dim=-1, keepdim=True)
		expected = (z * torch.softmax(z, dim=-1)).sum(dim=-1, keepdim=True)
		y = ProfileWrapper(ControlWrapper(model), profile_rule=rule)(X)
	torch.testing.assert_close(y, expected)


def test_profile_wrapper_rejects_an_unknown_profile_rule(model):
	with pytest.raises(ValueError, match="profile_rule"):
		ProfileWrapper(model, profile_rule="midpoint")


def test_the_legacy_rule_warns_wherever_it_is_used(model):
	X, references = _data(model, n=4)
	with pytest.warns(LegacyProfileRuleWarning, match="incorrect"):
		ProfileWrapper(model, profile_rule="rescale")
	with pytest.warns(LegacyProfileRuleWarning, match="incorrect"):
		fast_attribute.deep_lift_shap(model, X, output="profile",
			profile_rule="rescale", references=references, device="cpu",
			warning_threshold=None)
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		bpattr.attribute(model, X, output="profile", profile_rule="rescale",
			n_shuffles=3, device="cpu", warning_threshold=1e9)
	legacy = [w for w in caught if w.category is LegacyProfileRuleWarning]
	assert len(legacy) == 1


def test_the_product_rule_does_not_warn(model):
	X, references = _data(model, n=4)
	with warnings.catch_warnings():
		warnings.simplefilter("error", LegacyProfileRuleWarning)
		ProfileWrapper(model)
		fast_attribute.deep_lift_shap(model, X, output="profile",
			references=references, device="cpu", warning_threshold=None)
		bpattr.attribute(model, X, output="profile", n_shuffles=3,
			device="cpu", warning_threshold=1e9)
		# The rule is checked, not warned about, for other outputs.
		bpattr.attribute(model, X, output="counts", profile_rule="rescale",
			n_shuffles=3, device="cpu", warning_threshold=1e9)


def test_deep_lift_shap_rejects_other_models(model):
	X, references = _data(model)
	with pytest.raises(TypeError):
		fast_attribute.deep_lift_shap(CountWrapper(ControlWrapper(model)), X,
			references=references, device="cpu")


@pytest.mark.parametrize("channel", [0, 1])
def test_pisa_matches_tangermeme(model, channel):
	X, references = _data(model, n=2)
	ours = fast_attribute.pisa(model, X, channel=channel, references=references,
		hypothetical=True, device="cpu", warning_threshold=None)
	theirs = t_pisa(fast_attribute.ProfileChannelWrapper(ControlWrapper(model),
		channel), X, references=references, hypothetical=True, device="cpu",
		warning_threshold=1e9)

	assert ours.shape == theirs.shape and float(theirs.abs().max()) > 0
	assert _rel(ours, theirs) < 1e-12


def test_pisa_does_not_depend_on_the_chunk_size(model):
	X, references = _data(model, n=1)
	a = fast_attribute.pisa(model, X, references=references, device="cpu",
		outputs_per_chunk=3, warning_threshold=None)
	b = fast_attribute.pisa(model, X, references=references, device="cpu",
		outputs_per_chunk=24, warning_threshold=None)
	assert _rel(a, b) < 1e-13


def test_pisa_sums_to_the_change_in_output(model):
	X, references = _data(model, n=1)
	_, deltas = fast_attribute.pisa(model, X, references=references,
		device="cpu", warning_threshold=None, return_deltas=True)
	assert float(deltas.abs().max()) < 1e-8


###############################################################################
# bpnetlite.attribute's paths
###############################################################################


@pytest.mark.parametrize("output", OUTPUTS)
def test_attribute_fast_path_matches_the_default_path(model, output):
	X, _ = _data(model, n=4)
	output, rule, _ = TARGETS[output]
	with warnings.catch_warnings():
		warnings.simplefilter("error", RuntimeWarning)
		fast = bpattr.attribute(model, X, output=output, profile_rule=rule,
			dtype=torch.float64, n_shuffles=3, device="cpu",
			warning_threshold=1e9)
	default = bpattr.attribute(model, X, output=output, profile_rule=rule,
		fast=False, dtype=torch.float64, n_shuffles=3, device="cpu",
		warning_threshold=1e9)
	assert _rel(fast, default) < 1e-12


@pytest.mark.parametrize("output", OUTPUTS)
def test_attribute_non_hypothetical_matches_tangermeme(model, output):
	"""With hypothetical=False, both paths give tangermeme's attributions,
	averaged over the references."""

	X, _ = _data(model, n=4)
	target, rule, _ = TARGETS[output]
	kwargs = dict(output=target, profile_rule=rule, dtype=torch.float64,
		n_shuffles=3, device="cpu", warning_threshold=1e9, hypothetical=False)
	fast = bpattr.attribute(model, X, **kwargs)
	default = bpattr.attribute(model, X, fast=False, **kwargs)
	theirs = _theirs(model, X, output, n_shuffles=3, random_state=0,
		device="cpu")

	assert _rel(fast, theirs) < 1e-12
	assert _rel(default, theirs) < 1e-12


def test_bpnetlite_deep_lift_shap_on_profile_wrapper_is_the_product_rule(model):
	"""Calling deep_lift_shap on a ProfileWrapper directly, as the
	tutorials did, now gets the product rule, as the fast engine does."""

	X, references = _data(model)
	ours = fast_attribute.deep_lift_shap(model, X, output="profile",
		references=references, hypothetical=True, device="cpu",
		warning_threshold=None)
	direct = bpattr.deep_lift_shap(ProfileWrapper(ControlWrapper(model)), X,
		references=references, hypothetical=True, device="cpu",
		warning_threshold=1e9)
	assert _rel(direct, ours) < 1e-12


def test_attribute_falls_back_when_the_fast_path_raises(model, monkeypatch):
	def broken(*args, **kwargs):
		raise RuntimeError("broken")

	monkeypatch.setattr(fast_attribute, "deep_lift_shap", broken)
	X, _ = _data(model, n=4)
	with pytest.warns(RuntimeWarning, match="raised RuntimeError: broken"):
		ours = bpattr.attribute(model, X, dtype=torch.float64, n_shuffles=3,
			device="cpu", warning_threshold=1e9)
	default = bpattr.attribute(model, X, fast=False, dtype=torch.float64,
		n_shuffles=3, device="cpu", warning_threshold=1e9)
	assert torch.equal(ours, default)


def test_attribute_falls_back_when_the_paths_disagree(model, monkeypatch):
	real = fast_attribute.deep_lift_shap
	monkeypatch.setattr(fast_attribute, "deep_lift_shap",
		lambda *args, **kwargs: 2 * real(*args, **kwargs))
	X, _ = _data(model, n=4)
	with pytest.warns(RuntimeWarning, match="relative L2"):
		ours = bpattr.attribute(model, X, dtype=torch.float64, n_shuffles=3,
			device="cpu", warning_threshold=1e9)
	default = bpattr.attribute(model, X, fast=False, dtype=torch.float64,
		n_shuffles=3, device="cpu", warning_threshold=1e9)
	assert torch.equal(ours, default)


def test_attribute_rejects_an_unknown_output(model):
	X, _ = _data(model)
	with pytest.raises(ValueError, match="output"):
		bpattr.attribute(model, X, output="logits", device="cpu")


def test_attribute_rejects_an_unknown_profile_rule(model):
	X, _ = _data(model)
	with pytest.raises(ValueError, match="profile_rule"):
		bpattr.attribute(model, X, output="profile", profile_rule="midpoint",
			device="cpu")


@pytest.mark.parametrize("output,rule,dtype", [
	("counts", "product", torch.float32),
	("profile", "product", torch.float32),
	("negative_entropy", "product", torch.float32),
	("profile", "rescale", torch.float64)])
def test_attribute_default_dtype(model, output, rule, dtype):
	X, _ = _data(model, n=4)
	ours = bpattr.attribute(model, X, output=output, profile_rule=rule,
		n_shuffles=3, device="cpu", warning_threshold=1e9)
	assert ours.dtype == dtype


def test_attribute_and_pisa_leave_the_model_dtype(model):
	model = model.float()
	X, _ = _data(model, n=4)
	bpattr.attribute(model, X, output="profile", dtype=torch.float64,
		n_shuffles=2, device="cpu", warning_threshold=1e9)
	assert next(model.parameters()).dtype == torch.float32
	bpattr.pisa(model, X[:1], dtype=torch.float64, n_shuffles=2,
		device="cpu", warning_threshold=1e9)
	assert next(model.parameters()).dtype == torch.float32


def test_pisa_fast_path_matches_the_default_path(model):
	X, _ = _data(model, n=2)
	fast, path = bpattr.pisa(model, X, channel=1, dtype=torch.float64,
		n_shuffles=3, device="cpu", warning_threshold=1e9, return_path=True)
	default, default_path = bpattr.pisa(model, X, channel=1, fast=False,
		dtype=torch.float64, n_shuffles=3, device="cpu", warning_threshold=1e9,
		return_path=True)
	assert (path, default_path) == ("fast", "default")
	assert _rel(fast, default) < 1e-12


def test_pisa_falls_back_when_the_fast_path_raises(model, monkeypatch):
	def broken(*args, **kwargs):
		raise RuntimeError("broken")

	monkeypatch.setattr(fast_attribute, "pisa", broken)
	X, _ = _data(model, n=2)
	with pytest.warns(RuntimeWarning, match="raised RuntimeError: broken"):
		_, path = bpattr.pisa(model, X, dtype=torch.float64, n_shuffles=3,
			device="cpu", warning_threshold=1e9, return_path=True)
	assert path == "default"


def test_pisa_rejects_a_channel_out_of_range(model):
	X, _ = _data(model)
	with pytest.raises(ValueError, match="channel"):
		bpattr.pisa(model, X, channel=2, device="cpu")


def test_memory_planning_releases_and_ignores_the_allocator_cache(
		model, monkeypatch):
	# 10 GB cached but only 2 GB free: planning must release the cache and
	# size from what is free afterwards, not count the cache as available.
	state = {"free": 2e9, "reserved": 10e9}

	def empty_cache():
		state["free"] += state["reserved"] - 1e9
		state["reserved"] = 1e9

	monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
	monkeypatch.setattr(torch.cuda, "mem_get_info",
		lambda device=None: (int(state["free"]), int(16e9)))
	monkeypatch.setattr(torch.cuda, "memory_reserved",
		lambda device=None: int(state["reserved"]))
	monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)

	assert fast_attribute._plan(torch.device("cuda"), 1e9, 32, fraction=1) == 11
	state.update(free=2e9, reserved=10e9)
	per_pair = 2 * ((4 * (model.n_layers + 1) + 4) * model.n_filters) * 100 * 4
	assert bpattr._fitting_batch_size(model, 100, torch.float32, 10**9,
		"cuda", fraction=1) == int(11e9 // per_pair)

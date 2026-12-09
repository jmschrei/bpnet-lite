# test_marginalize.py
# Tests of the attributions bpnetlite.marginalize computes.

import pytest
import torch

pytest.importorskip("seaborn")

from tangermeme.deep_lift_shap import deep_lift_shap as t_deep_lift_shap
from tangermeme.marginalize import marginalize
from tangermeme.utils import random_one_hot

from bpnetlite.bpnet import BPNet
from bpnetlite.bpnet import ControlWrapper
from bpnetlite.bpnet import CountWrapper
from bpnetlite.bpnet import ProfileWrapper
from bpnetlite.marginalize import _attribute


def _model():
	torch.manual_seed(0)
	return BPNet(n_filters=8, n_layers=3, n_control_tracks=0,
		verbose=False).float().eval()


@pytest.mark.parametrize("output,wrapper", [("counts", CountWrapper),
	("profile", ProfileWrapper)])
def test_marginalize_attributions_match_tangermeme(output, wrapper):
	"""Before and after the substitution, the attributions are tangermeme's
	(averaged over the references, not hypothetical), with the product rule
	for the profile, and the model keeps its dtype."""

	model = _model()
	X = random_one_hot((4, 4, 2 * model.trimming + 24), random_state=0).float()
	before, after = marginalize(model, X, "ACGTACGT", func=_attribute,
		additional_func_kwargs={"output": output}, n_shuffles=2,
		device="cpu", random_state=0, dtype=torch.float64)
	assert next(model.parameters()).dtype == torch.float32

	model64 = _model().double()
	X_after = X.clone()
	mid = X.shape[-1] // 2 - 4
	X_after[:, :, mid:mid + 8] = 0
	for i, c in enumerate("ACGTACGT"):
		X_after[:, "ACGT".index(c), mid + i] = 1

	for X_, ours in ((X, before), (X_after, after)):
		theirs = t_deep_lift_shap(wrapper(ControlWrapper(model64)), X_.double(),
			n_shuffles=2, random_state=0, device="cpu", warning_threshold=1e9)
		assert float((ours - theirs).norm() / theirs.norm()) < 1e-12

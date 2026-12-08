# fast_attribute.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Fast DeepLIFT/SHAP and PISA engines for BPNet models.

tangermeme's `deep_lift_shap` and `pisa` attribute a model through backward
hooks on its modules, over batches that hold each sequence-reference pair as
two rows. For a BPNet model, whose only non-linearities are ReLUs, the
rescale rule makes each pair's DeepLIFT backward a fixed linear map: the
gradient through each ReLU is multiplied by the secant
``(relu(u_x) - relu(u_r)) / (u_x - u_r)`` of that pair, which depends only
on the activations. The engines here compute the same multipliers from a
forward and a backward written out by hand:

* The forward runs once over each sequence and its K references, K + 1 rows,
  where tangermeme forwards 2K rows (DeepLIFT/SHAP) or 2K * batch_size rows
  (PISA).
* The backward runs over the sequence half of each pair only. tangermeme's
  rule for a sequence row reads the reference row's activations, but never
  its gradient.
* The heads' rules are tangermeme's. For the profile, ``sum(z *
  softmax(z))`` of the mean-centered logits z, `profile_rule` picks either
  tangermeme's midpoint product (bilinear) and softmax rules ("product",
  the default: what `ProductProfileWrapper` gets) or the rescale rule over
  bpnet-lite's `_ProfileLogitScaling`, with its fallback through
  tangermeme's softmax rule ("rescale": what `ProfileWrapper` gets). For
  the negative entropy, tangermeme's bilinear, softmax and log-softmax
  rules.
* PISA. Every output position's gradient at the final residual stream is
  the profile convolution's taps around it, and it reaches only that
  position's receptive field. The backward for a chunk of B output
  positions and K pairs runs over K * B windowed rows that start at the
  profile convolution's 75 positions and grow by each layer's dilation,
  instead of over the full input length.

The functions are `deep_lift_shap`, for the counts, the profile, or the
profile's negative entropy, and `pisa`, for the profile logits of one
channel. `NegativeEntropyWrapper`, `ProfileChannelWrapper` and
`attribution_ops` give the models and rules that tangermeme's own functions
attribute the same outputs with, for checking.
"""

import math
import time
import types
import warnings

import numpy
import torch
import torch.nn.functional as F

from tangermeme._deep_lift_utils import _bilinear
from tangermeme._deep_lift_utils import _softmax
from tangermeme._deep_lift_utils import _nonlinear
from tangermeme.deep_lift_shap import BilinearOp
from tangermeme.ersatz import dinucleotide_shuffle
from tqdm import tqdm

try:
	from tangermeme._deep_lift_utils import _log_softmax
except ImportError:
	# tangermeme 1.6.0 and earlier have no rule for torch.nn.LogSoftmax.
	_log_softmax = None

from .bpnet import BPNet
from .bpnet import ControlWrapper
from .bpnet import _ProfileLogitScaling


OUTPUTS = ("counts", "profile", "negative_entropy")
PROFILE_RULES = ("product", "rescale")

_PISA_MAX_TENSOR_BYTES = 384e6


###############################################################################
# Wrappers and rules for running the same attributions through tangermeme
###############################################################################


def _require_log_softmax():
	"""Raise unless the installed tangermeme has its DeepLIFT rule for
	`torch.nn.LogSoftmax`, which the negative entropy needs. Without it
	tangermeme treats the log-softmax as linear, and the attributions do not
	sum to the change in the negative entropy."""

	if _log_softmax is None:
		raise ImportError("Attributing the negative entropy needs tangermeme's "
			"DeepLIFT rule for torch.nn.LogSoftmax, which tangermeme 1.6.0 and "
			"earlier do not have. Install a later tangermeme release, or "
			"tangermeme from its main branch.")


class _ProfileNegativeEntropy(torch.nn.Module):
	"""``softmax(logits) * log_softmax(logits)`` written as modules that
	tangermeme has rules for."""

	def __init__(self):
		super().__init__()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.log_softmax = torch.nn.LogSoftmax(dim=-1)
		self.product = BilinearOp("...,...->...")

	def forward(self, logits):
		return self.product(self.softmax(logits), self.log_softmax(logits))


class ProductProfileWrapper(torch.nn.Module):
	"""`ProfileWrapper`'s output, ``sum(z * softmax(z))`` over the
	mean-centered, flattened profile logits z, written with
	`torch.nn.Softmax` and `BilinearOp` so that tangermeme attributes it with
	its softmax and midpoint product rules (as cherimoya's and PersonalBPNet's
	profile wrappers are), instead of the rescale rule over
	`_ProfileLogitScaling` that `ProfileWrapper` gets.

	The rescale rule treats ``z * softmax(z)`` as elementwise, but the softmax
	couples every position: where one logit barely moves between a sequence
	and its reference while the softmax changes, its multiplier
	``(z_x p_x - z_r p_r) / (z_x - z_r)`` grows without bound. Those
	multipliers dominate the attributions of the sequences that have them,
	and amplify rounding: in float32 about 5% of 2,114 bp ChromBPNet
	attributions then differ from float64 (Pearson < 0.99). The product rule
	divides by no per-position difference and is exactly conservative.
	"""

	def __init__(self, model):
		super().__init__()
		self.model = model
		self.flatten = torch.nn.Flatten()
		self.softmax = torch.nn.Softmax(dim=-1)
		self.product = BilinearOp("...,...->...")

	def forward(self, X, X_ctl=None, **kwargs):
		logits = self.flatten(self.model(X, X_ctl, **kwargs)[0])
		logits = logits - torch.mean(logits, dim=-1, keepdims=True)
		return self.product(logits, self.softmax(logits)).sum(dim=-1,
			keepdims=True)


class NegativeEntropyWrapper(torch.nn.Module):
	"""The negative entropy of the predicted profile, ``sum(p * log(p))``.

	The profile logits of every strand are flattened together and
	softmaxed, as in `ProfileWrapper`. The negative entropy is highest, zero,
	for a profile with all of its mass at one position, so its attributions
	show what makes the predicted profile peaked rather than flat.
	"""

	def __init__(self, model):
		_require_log_softmax()
		super().__init__()
		self.model = model
		self.flatten = torch.nn.Flatten()
		self.entropy = _ProfileNegativeEntropy()

	def forward(self, X, X_ctl=None, **kwargs):
		logits = self.flatten(self.model(X, X_ctl, **kwargs)[0])
		return self.entropy(logits).sum(dim=-1, keepdims=True)


class ProfileChannelWrapper(torch.nn.Module):
	"""The profile logits of one channel, (batch, out_length): the
	per-position output that `tangermeme.pisa.pisa` attributes."""

	def __init__(self, model, channel=0):
		super().__init__()
		self.model = model
		self.channel = channel

	def forward(self, X, X_ctl=None):
		return self.model(X, X_ctl)[0][:, self.channel]


def attribution_ops():
	"""The rules tangermeme needs for bpnet-lite's wrappers, for passing as
	`additional_nonlinear_ops` to `tangermeme.deep_lift_shap.deep_lift_shap`
	or `tangermeme.pisa.pisa`. tangermeme registers its own rule for the
	`torch.nn.LogSoftmax` in `NegativeEntropyWrapper`."""

	return {_ProfileLogitScaling: _nonlinear}


###############################################################################
# The engine
###############################################################################


class _Weights:
	"""A BPNet model's tensors, detached and moved to `device`."""

	def __init__(self, model, device, dtype):
		if type(model) is not BPNet:
			raise TypeError("the fast engines support bpnetlite.bpnet.BPNet "
				"models only, got {}".format(type(model).__name__))

		def get(t):
			return None if t is None else t.detach().to(device, dtype)

		C = model.n_filters
		self.C = C
		self.T = int(model.trimming)
		self.W0, self.b0 = get(model.iconv.weight), get(model.iconv.bias)
		self.p0 = model.iconv.padding[0]
		self.convs = [(get(c.weight), get(c.bias), c.padding[0],
			c.dilation[0]) for c in model.rconvs]
		for W, _, p, d in self.convs:
			if W.shape[-1] != 3 or p != d:
				raise ValueError("the fast engines expect 3-tap residual "
					"convolutions padded by their dilation")

		# The control tracks ControlWrapper gives are zeros, so only the
		# profile convolution's taps on the stream and its bias matter, and
		# the control's count feature, log(0 + 1), is zero.
		self.Wf = get(model.fconv.weight[:, :C])
		self.bf = get(model.fconv.bias)
		self.pf = model.fconv.padding[0]
		self.Wl = get(model.linear.weight[0, :C])
		self.bl = (get(model.linear.bias[0]) if model.linear.bias is not None
			else None)

		self.reach = self.p0 + sum(d for _, _, _, d in self.convs)


def _forward(w, X):
	"""The model's trunk on X (R, 4, L): the pre-activations of the stem and
	of every residual layer, and the final residual stream."""

	z0 = F.conv1d(X, w.W0, w.b0, padding=w.p0)
	h, us = F.relu(z0), []
	for W, b, p, d in w.convs:
		u = F.conv1d(h, W, b, padding=p, dilation=d)
		h = torch.add(h, F.relu(u))
		us.append(u)

	return z0, us, h


def _relu_slope(ux, ur):
	"""The rescale rule's multiplier through a ReLU: the secant, or where the
	input moves by less than 1e-6, the ReLU's ordinary gradient at the
	sequence, as tangermeme's `_nonlinear` falls back to it."""

	delta = ux - ur
	return torch.where(delta.abs() < 1e-6, (ux > 0).to(ux.dtype),
		(F.relu(ux) - F.relu(ur)) / delta)


def _gate(G, ux, ur):
	"""G times each pair's ReLU multiplier, `_relu_slope(ux, ur)`."""

	return G * _relu_slope(ux, ur)


_compiled_gate = None


def _gate_fn(device):
	"""`_gate`, compiled on CUDA so that the multiplier is never
	materialized: one kernel reads G, ux and ur and writes the product. The
	shapes are left to automatic dynamic shapes, so that new step sizes,
	lengths and widths reuse one kernel, and `_gate` runs eagerly if the
	compiled function ever fails."""

	global _compiled_gate
	if device.type != "cuda" or _compiled_gate is False:
		return _gate

	if _compiled_gate is None:
		compiled = torch.compile(_gate, dynamic=None)

		def gate(*args):
			global _compiled_gate
			try:
				return compiled(*args)
			except Exception as exc:
				warnings.warn("the compiled ReLU gate failed ({}); running "
					"it eagerly".format(type(exc).__name__), RuntimeWarning)
				_compiled_gate = False
				return _gate(*args)

		_compiled_gate = gate

	return _compiled_gate


def _seq_half(rule, x, r, grad, dim=-1):
	"""The sequence half of a tangermeme rule `rule(module, grad_input,
	grad_output)` applied to pairs whose inputs are x and r, with the
	gradient `grad` at the sequence's output."""

	module = types.SimpleNamespace(input=torch.cat([x, r]), dim=dim)
	grad_in, = rule(module, None, (torch.cat([grad, grad]),))
	return grad_in[:len(x)]


def _seq_half_bilinear(left_x, left_r, right_x, right_r, grad):
	"""The sequence halves of tangermeme's midpoint product rule for the
	elementwise product ``left * right`` of pairs, with the gradient `grad` at
	the product: the gradients at left and at right."""

	module = types.SimpleNamespace(left=torch.cat([left_x, left_r]),
		right=torch.cat([right_x, right_r]), equation="...,...->...")
	g_left, g_right = _bilinear(module, None, (torch.cat([grad, grad]),))
	return g_left[:len(left_x)], g_right[:len(right_x)]


def _head_rule(flat, S, K, output, profile_rule="product"):
	"""The profile objective of every row and each pair's gradient at the
	flattened profile logits, (S * K, M), following tangermeme's rules for
	`ProductProfileWrapper` ("profile" with profile_rule="product"),
	`ProfileWrapper` ("profile" with "rescale") or `NegativeEntropyWrapper`
	("negative_entropy"). flat (S + S * K, M) holds the sequences' rows, then
	their references'."""

	M = flat.shape[-1]
	if output == "profile":
		flat = flat - flat.mean(dim=-1, keepdim=True)

	def pairs(t):
		x, r = t[:S].unsqueeze(1), t[S:].view(S, K, M)
		return x.expand(S, K, M).reshape(S * K, M), r.reshape(S * K, M)

	p = torch.softmax(flat, dim=-1)
	zx, zr = pairs(flat)
	px, pr = pairs(p)

	if output == "profile" and profile_rule == "product":
		# The midpoint product rule at z * softmax(z), with tangermeme's
		# softmax rule for the softmax operand; the sum's gradient is 1.
		y = (flat * p).sum(dim=-1)
		g_z, g_p = _seq_half_bilinear(zx, zr, px, pr, torch.ones_like(zx))
		grad = g_z + _seq_half(_softmax, zx, zr, g_p)
		grad = grad - grad.mean(dim=-1, keepdim=True)
	elif output == "profile":
		# The rescale rule over _ProfileLogitScaling, z * softmax(z), whose
		# fallback is autograd's gradient through the module: the softmax
		# itself, plus tangermeme's softmax rule on the gradient z.
		g = flat * p
		y = g.sum(dim=-1)
		gx, gr = pairs(g)
		delta = zx - zr
		fallback = px + _seq_half(_softmax, zx, zr, zx)
		grad = torch.where(delta.abs() < 1e-6, fallback, (gx - gr) / delta)
		grad = grad - grad.mean(dim=-1, keepdim=True)
	else:
		lp = torch.log_softmax(flat, dim=-1)
		lx, lr = pairs(lp)
		y = (p * lp).sum(dim=-1)
		grad = (_seq_half(_softmax, zx, zr, 0.5 * (lx + lr))
			+ _seq_half(_log_softmax, zx, zr, 0.5 * (px + pr)))

	return y, grad


def _stem_multipliers(G, z0x, z0r, w, S, K):
	"""Each pair's multipliers (S * K, 4, L) from its gradient G (S * K, C,
	L) at the stem ReLU's output."""

	C, L = G.shape[-2:]
	Gz = _gate_fn(G.device)(G.view(S, K, C, L), z0x.unsqueeze(1),
		z0r.view(S, K, C, L)).view(S * K, C, L)
	return F.conv_transpose1d(Gz, w.W0, padding=w.p0)


def _dls_step(w, rows, S, K, output, rule_dtype, profile_rule="product"):
	"""One step of `deep_lift_shap`: the joint rows (S + S * K, 4, L), each
	sequence then its K references, -> the averaged hypothetical
	attributions (S, 4, L), deltas (S, K) and outputs y_x (S,), y_r (S, K)."""

	R, _, L = rows.shape
	z0, us, h = _forward(w, rows)
	T, C = w.T, w.C

	if output == "counts":
		a, b = max(T - 37, 0), min(L - T + 37, L)
		y = h[:, :, a:b].mean(dim=-1) @ w.Wl
		if w.bl is not None:
			y = y + w.bl

		G = torch.zeros(C, L, dtype=h.dtype, device=h.device)
		G[:, a:b] = (w.Wl / (b - a))[:, None]
		G = G.expand(S * K, C, L)
	else:
		logits = F.conv1d(h, w.Wf, w.bf, padding=w.pf)[:, :, T:L - T]
		n = logits.shape[1]
		y, grad = _head_rule(logits.reshape(R, -1).to(rule_dtype), S, K, output,
			profile_rule)
		y, grad = y.to(h.dtype), grad.to(h.dtype)

		Gl = h.new_zeros(S * K, n, L)
		Gl[:, :, T:L - T] = grad.view(S * K, n, -1)
		G = F.conv_transpose1d(Gl, w.Wf, padding=w.pf)
		del Gl, grad, logits

	del h
	gate = _gate_fn(rows.device)
	for u, (W, _, p, d) in zip(reversed(us), reversed(w.convs)):
		Gu = gate(G.reshape(S, K, C, L), u[:S].unsqueeze(1),
			u[S:].view(S, K, C, L)).view(S * K, C, L)
		Y = F.conv_transpose1d(Gu, W, padding=p, dilation=d)
		del Gu
		Y += G
		G = Y
		del Y

	m = _stem_multipliers(G, z0[:S], z0[S:], w, S, K)
	del G, z0, us

	x = rows[:S].unsqueeze(1)
	r = rows[S:].view(S, K, 4, L)
	m = m.view(S, K, 4, L)
	y_x, y_r = y[:S], y[S:].view(S, K)

	delta = ((y_x[:, None] - y_r) - ((x - r) * m).sum(dim=(-2, -1))).abs()
	hyp = m - (r * m).sum(dim=-2, keepdim=True)
	return hyp.mean(dim=1), delta, y_x, y_r


def _check_inputs(X, references, K):
	if X.ndim != 3 or X.shape[1] != 4:
		raise ValueError("X must have shape (n, 4, length)")

	if references is not None and (references.ndim != 4
			or references.shape[0] != X.shape[0]
			or references.shape[2:] != X.shape[1:]):
		raise ValueError("references must have shape (n, n_shuffles, 4, "
			"length)")


def _plan(device, per_unit_bytes, max_units, fraction=0.35):
	"""How many units of `per_unit_bytes` each fit in `fraction` of the
	device memory available to this process."""

	if device.type != "cuda":
		return min(max_units, 8)

	free, _ = torch.cuda.mem_get_info(device)
	available = (free + torch.cuda.memory_reserved(device)
		- torch.cuda.memory_allocated(device))
	return max(1, min(max_units, int(fraction * available // per_unit_bytes)))


@torch.no_grad()
def deep_lift_shap(model, X, output="counts", references=dinucleotide_shuffle,
	n_shuffles=20, hypothetical=False, warning_threshold=0.001,
	device="cuda", random_state=None, seqs_per_step=None,
	rule_dtype=torch.float64, return_deltas=False, verbose=False,
	profile_rule="product"):
	"""DeepLIFT/SHAP attributions of a BPNet model's counts, profile or
	negative entropy.

	These are the attributions that
	``bpnetlite.attribute.deep_lift_shap(Wrapper(ControlWrapper(model)), X,
	...)`` computes with `CountWrapper`, `ProfileWrapper` or
	`NegativeEntropyWrapper` as the wrapper, up to floating-point rounding.

	Each step forwards S sequences and their K references once, as S + S * K
	rows, and runs the backward over the S * K pairs' sequence halves. With
	`random_state` set and `references` left as `dinucleotide_shuffle`,
	reference k of every sequence is drawn with the seed ``random_state +
	k``, as tangermeme's `deep_lift_shap` draws it.


	Parameters
	----------
	model: bpnetlite.bpnet.BPNet
		The model. It is not changed.

	X: torch.Tensor, shape=(n, 4, length)
		One-hot encoded sequences.

	output: "counts", "profile" or "negative_entropy", optional
		What to attribute. Default is "counts".

	references: callable or torch.Tensor, optional
		`dinucleotide_shuffle`, or a tensor (n, n_shuffles, 4, length) of
		one-hot references. Default is `dinucleotide_shuffle`.

	n_shuffles: int, optional
		The number of references drawn per sequence. Default is 20.

	hypothetical: bool, optional
		Whether to return the hypothetical attributions rather than them
		times X. Default is False.

	warning_threshold: float or None, optional
		Warn if a convergence delta exceeds this. Default is 0.001.

	device: str or torch.device, optional
		Where to run. Default is "cuda".

	random_state: int or None, optional
		The base seed of the references. Default is None.

	seqs_per_step: int or None, optional
		Sequences per step, or None to size steps from free memory.

	rule_dtype: torch.dtype, optional
		The dtype the profile and negative-entropy rules run in. Their
		secants divide small differences, so float64 is the default.

	return_deltas: bool, optional
		Also return the convergence deltas, (n, n_shuffles). Default False.

	verbose: bool, optional
		Show a progress bar. Default is False.

	profile_rule: "product" or "rescale", optional
		The rule for the profile's ``z * softmax(z)``: tangermeme's midpoint
		product and softmax rules ("product", as `ProductProfileWrapper`
		gets), or the rescale rule over `_ProfileLogitScaling` ("rescale",
		as `ProfileWrapper` gets). The rescale rule's multipliers grow
		without bound where a logit barely moves (see
		`ProductProfileWrapper`), so its attributions need float64; the
		product rule's are accurate in float32. Default is "product".


	Returns
	-------
	attributions: torch.Tensor, shape=(n, 4, length)
	"""

	if output not in OUTPUTS:
		raise ValueError("output must be one of {}".format(OUTPUTS))
	if profile_rule not in PROFILE_RULES:
		raise ValueError("profile_rule must be one of {}, got {!r}".format(
			PROFILE_RULES, profile_rule))
	if output == "negative_entropy":
		_require_log_softmax()

	device = torch.device(device)
	dtype = next(model.parameters()).dtype
	w = _Weights(model, device, dtype)

	given = isinstance(references, torch.Tensor)
	K = references.shape[1] if given else n_shuffles
	_check_inputs(X, references if given else None, K)
	N, _, L = X.shape
	X = X.to("cpu", torch.int8)
	if given:
		references = references.to("cpu", torch.int8)

	if random_state is None and not given:
		random_state = int(numpy.random.randint(2 ** 31 - K))

	per_seq = dtype.itemsize * L * (K + 1) * (w.C * (len(w.convs) + 2) + 8)
	per_seq += dtype.itemsize * L * K * w.C * 4
	S = seqs_per_step or _plan(device, per_seq, 32)
	S = min(S, N)

	attr = torch.empty(N, 4, L, dtype=dtype)
	deltas = torch.empty(N, K, dtype=dtype)
	cuda = device.type == "cuda"

	for a in tqdm(range(0, N, S), disable=not verbose):
		b = min(a + S, N)
		n = b - a
		if given:
			refs = references[a:b]
		else:
			seeds = random_state + numpy.tile(numpy.arange(K), n)
			refs = dinucleotide_shuffle(X[a:b].repeat_interleave(K, dim=0),
				n=1, random_state=seeds)[:, 0].view(n, K, 4, L)

		rows = torch.cat([X[a:b], refs.reshape(n * K, 4, L)])
		if cuda:
			rows = rows.pin_memory()

		rows = rows.to(device, non_blocking=True).to(dtype)
		hyp, delta, _, _ = _dls_step(w, rows, n, K, output, rule_dtype,
			profile_rule)
		attr[a:b] = hyp.cpu()
		deltas[a:b] = delta.cpu()

	if warning_threshold is not None and bool((deltas > warning_threshold
			).any()):
		warnings.warn("Convergence deltas too high: {} of {} pairs > {:g}, "
			"the largest {:.4g}".format(int((deltas > warning_threshold).sum()),
			deltas.numel(), warning_threshold, float(deltas.max())),
			RuntimeWarning)

	if not hypothetical:
		attr = attr * X.to(dtype)

	return (attr, deltas) if return_deltas else attr


@torch.no_grad()
def pisa(model, X, channel=0, references=dinucleotide_shuffle, n_shuffles=20,
	hypothetical=False, warning_threshold=0.001, device="cuda",
	random_state=None, outputs_per_chunk=None, return_deltas=False,
	verbose=False):
	"""PISA attributions of one channel of a BPNet model's profile logits.

	These are the attributions that ``tangermeme.pisa.pisa(
	ProfileChannelWrapper(ControlWrapper(model), channel), X, ...)``
	computes, up to floating-point rounding: for every output position, the
	DeepLIFT/SHAP attributions of the logit there to every input nucleotide.

	Each sequence is forwarded once with its K references and each pair's
	ReLU secants are computed once. The backward then runs over chunks of B
	output positions for all K pairs at once, each output over its own
	receptive field only. With `random_state` set and `references` left as
	`dinucleotide_shuffle`, the references are drawn as tangermeme's `pisa`
	draws them.


	Parameters
	----------
	model: bpnetlite.bpnet.BPNet
		The model. It is not changed.

	X: torch.Tensor, shape=(n, 4, length)
		One-hot encoded sequences.

	channel: int, optional
		The profile channel (strand) to attribute. Default is 0.

	references, n_shuffles, hypothetical, warning_threshold, device,
	random_state, return_deltas, verbose:
		As in `deep_lift_shap`.

	outputs_per_chunk: int or None, optional
		B, or None to size chunks from free memory.


	Returns
	-------
	attributions: torch.Tensor, shape=(n, out_length, 4, length)
	"""

	device = torch.device(device)
	dtype = next(model.parameters()).dtype
	w = _Weights(model, device, dtype)

	given = isinstance(references, torch.Tensor)
	K = references.shape[1] if given else n_shuffles
	_check_inputs(X, references if given else None, K)
	N, _, L = X.shape
	T, C = w.T, w.C
	n_out = L - 2 * T
	X = X.to("cpu", torch.int8)

	# The backward runs channels last, (K, B, W, C), the layout cuDNN's
	# kernels take natively: as conv_transpose2d over (K * B, C, 1, W) in the
	# channels_last memory format, whose weights are these.
	cl = torch.channels_last
	taps = w.Wf[channel].T
	width = taps.shape[0]
	convs = [(Wc[:, :, None].contiguous(memory_format=cl), d)
		for Wc, _, _, d in w.convs]
	W0 = w.W0[:, :, None].contiguous(memory_format=cl)
	dilations = [d for _, d in convs]
	Wmax = width + 2 * sum(dilations) + 2 * w.p0

	# A chunk holds about four (K, B, W, C) tensors at its widest layer. The
	# widths change at every layer, which fragments the caching allocator,
	# so each is also capped at `_PISA_MAX_TENSOR_BYTES`: wider chunks ran no
	# faster.
	per_output = dtype.itemsize * K * C * Wmax
	B = outputs_per_chunk or min(_plan(device, 4 * per_output, 128,
		fraction=0.4), max(1, int(_PISA_MAX_TENSOR_BYTES // per_output)))
	B = min(B, n_out)

	# Zero padding wide enough that every window lies inside it.
	P = w.reach + w.pf + B + 1

	attr = torch.empty(N, n_out, 4, L, dtype=dtype)
	deltas = torch.empty(N, K, n_out, dtype=dtype)

	for i in tqdm(range(N), disable=not verbose):
		x = X[i:i + 1]
		if given:
			refs = references[i].to(torch.int8)
		else:
			refs = dinucleotide_shuffle(x.float(), n=K,
				random_state=random_state)[0].to(torch.int8)

		rows = torch.cat([x, refs]).to(device).to(dtype)
		z0, us, h = _forward(w, rows)
		logits = F.conv1d(h, w.Wf[channel:channel + 1],
			None if w.bf is None else w.bf[channel:channel + 1],
			padding=w.pf)[:, 0, T:L - T]
		y_x, y_r = logits[0], logits[1:]
		del h

		# Each pair's multiplier through every ReLU, channels last, (K, L +
		# 2P, C), zero-padded so that a window reaching outside [0, L) reads
		# zeros there.
		def slope(u):
			return F.pad(_relu_slope(u[:1], u[1:]), (P, P)).transpose(1, 2
				).contiguous()

		slopes = [slope(u) for u in us]
		stem = slope(z0)
		del z0, us

		xp = F.pad(rows[:1], (P, P)).transpose(1, 2)
		rp = F.pad(rows[1:], (P, P)).transpose(1, 2)
		out = torch.zeros(B, 4, L + 2 * P, dtype=dtype, device=device)

		def windows(t, lo, b, W):
			"""Rows k < b of t (n, L + 2P, c) over [lo + k, lo + k + W),
			(n, b, W, c), as a view."""

			return t[:, lo:lo + b - 1 + W].unfold(1, W, 1).transpose(-1, -2)

		def conv_t(G, weight, d=1):
			"""The transposed convolution of each row of G (K, b, W, c)."""

			K_, b_, W_, c = G.shape
			x = G.reshape(K_ * b_, 1, W_, c).permute(0, 3, 1, 2)
			Y = F.conv_transpose2d(x, weight, dilation=(1, d))
			return Y.permute(0, 2, 3, 1).reshape(K_, b_, Y.shape[-1], -1)

		for j0 in range(0, n_out, B):
			b = min(B, n_out - j0)

			# The window of output j0 + k at the final residual stream starts
			# at sequence position T + j0 + k - pf, for k < b.
			lo, W = P + T + j0 - w.pf, width
			G = taps.expand(K, b, W, C)

			for (Wc, d), s in zip(reversed(convs), reversed(slopes)):
				Gu = torch.mul(G, windows(s, lo, b, W),
					out=G.new_empty(K, b, W, C))
				Y = conv_t(Gu, Wc, d)
				del Gu
				# The residual: G itself, shifted into the grown window.
				Y[:, :, d:d + W] += G
				G = Y
				del Y
				lo, W = lo - d, W + 2 * d

			Gz = G * windows(stem, lo, b, W)
			del G
			m = conv_t(Gz, W0)
			del Gz
			lo, W = lo - w.p0, W + 2 * w.p0

			xw, rw = windows(xp, lo, b, W), windows(rp, lo, b, W)
			deltas_ = ((y_x[j0:j0 + b] - y_r[:, j0:j0 + b])
				- ((xw - rw) * m).sum(dim=(-2, -1))).abs()
			hyp = (m - (rw * m).sum(dim=-1, keepdim=True)).mean(dim=0)
			del m

			# Each output's window back into place: row k of the chunk is
			# written at positions [lo + k, lo + k + W) of the padded row.
			out.zero_()
			out.as_strided((b, 4, W), (4 * (L + 2 * P) + 1, L + 2 * P, 1),
				lo).copy_(hyp.transpose(1, 2))
			attr[i, j0:j0 + b] = out[:b, :, P:P + L].cpu()
			deltas[i, :, j0:j0 + b] = deltas_.cpu()

	if warning_threshold is not None and bool((deltas > warning_threshold
			).any()):
		warnings.warn("Convergence deltas too high: {} of {} > {:g}, the "
			"largest {:.4g}".format(int((deltas > warning_threshold).sum()),
			deltas.numel(), warning_threshold, float(deltas.max())),
			RuntimeWarning)

	if not hypothetical:
		attr = attr * X.to(dtype).unsqueeze(1)

	return (attr, deltas) if return_deltas else attr

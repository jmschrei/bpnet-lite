# attribute.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>


import torch

from bpnetlite.bpnet import _ProfileLogitScaling
from bpnetlite.chrombpnet import _Log, _Exp

from tangermeme.ersatz import dinucleotide_shuffle
from tangermeme.deep_lift_shap import deep_lift_shap as t_deep_lift_shap
from tangermeme.deep_lift_shap import _nonlinear


def deep_lift_shap(model, X, args=None, target=0,  batch_size=32,
	references=dinucleotide_shuffle, n_shuffles=20, return_references=False, 
	hypothetical=False, warning_threshold=0.001, additional_nonlinear_ops=None,
	print_convergence_deltas=False, raw_outputs=False, device='cuda', 
	random_state=None, verbose=False):
	"""A wrapper that registers Chrom/BPNet's custom non-linearities.

	This function is just a wrapper for tangermeme's deep_lift_shap function
	except that it automatically registers the layers that are necessary for
	using BPNet models. Specifically, it registers a scaling that is necessary
	for calculating the profile attributions and also registers the logsumexp
	operation for counts when using the full ChromBPNet model.

	Other than automatically registering the non-linearities, this wrapper does
	not modify the tangermeme outputs or alter the inputs in any way. It is
	simply for convenience so you do not need to reach into bpnet-lite's
	internals each time you want to calculate attributions.


	Parameters
	----------
	model: torch.nn.Module
		A PyTorch model to use for making predictions. These models can take in
		any number of inputs and make any number of outputs. The additional
		inputs must be specified in the `args` parameter.

	X: torch.tensor, shape=(-1, len(alphabet), length)
		A set of one-hot encoded sequences to calculate attribution values
		for. 

	args: tuple or None, optional
		An optional set of additional arguments to pass into the model. If
		provided, each element in the tuple or list is one input to the model
		and the element must be formatted to be the same batch size as `X`. If
		None, no additional arguments are passed into the forward function.
		Default is None.

	target: int, optional
		The output of the model to calculate gradients/attributions for. This
		will index the last dimension of the predictions. Default is 0.

	batch_size: int, optional
		The number of sequence-reference pairs to pass through DeepLiftShap at
		a time. Importantly, this is not the number of elements in `X` that
		are processed simultaneously (alongside ALL their references) but the
		total number of `X`-`reference` pairs that are processed. This means
		that if you are in a memory-limited setting where you cannot process
		all references for even a single sequence simultaneously that the
		work is broken down into doing only a few references at a time. Default
		is 32.

	references: func or torch.Tensor, optional
		If a function is passed in, this function is applied to each sequence
		with the provided random state and number of shuffles. This function
		should serve to transform a sequence into some form of signal-null
		background, such as by shuffling it. If a torch.Tensor is passed in,
		that tensor must have shape `(len(X), n_shuffles, *X.shape[1:])`, in
		that for each sequence a number of shuffles are provided. Default is
		the function `dinucleotide_shuffle`. 

	n_shuffles: int, optional
		The number of shuffles to use if a function is given for `references`.
		If a torch.Tensor is provided, this number is ignored. Default is 20.

	return_references: bool, optional
		Whether to return the references that were generated during this
		process. Only use if `references` is not a torch.Tensor. Default is 
		False. 

	hypothetical: bool, optional
		Whether to return attributions for all possible characters at each
		position or only for the character that is actually at the sequence.
		Practically, whether to return the returned attributions from captum
		with the one-hot encoded sequence. Default is False.

	warning_threshold: float, optional
		A threshold on the convergence delta that will always raise a warning
		if the delta is larger than it. Normal deltas are in the range of
		1e-6 to 1e-8. Note that convergence deltas are calculated on the
		gradients prior to the aggr_func being applied to them. Default 
		is 0.001. 

	additional_nonlinear_ops: dict or None, optional
		If additional nonlinear ops need to be added to the dictionary of
		operations that can be handled by DeepLIFT/SHAP, pass a dictionary here
		where the keys are class types and the values are the name of the
		function that handle that sort of class. Make sure that the signature
		matches those of `_nonlinear` and `_maxpool` above. This can also be
		used to overwrite the hard-coded operations by passing in a dictionary
		with overlapping key names. If None, do not add any additional 
		operations. Default is None.

	print_convergence_deltas: bool, optional
		Whether to print the convergence deltas for each example when using
		DeepLiftShap. Default is False.

	raw_outputs: bool, optional
		Whether to return the raw outputs from the method -- in this case,
		the multipliers for each example-reference pair -- or the processed
		attribution values. Default is False.

	device: str or torch.device, optional
		The device to move the model and batches to when making predictions. If
		set to 'cuda' without a GPU, this function will crash and must be set
		to 'cpu'. Default is 'cuda'. 

	random_state: int or None or numpy.random.RandomState, optional
		The random seed to use to ensure determinism. If None, the
		process is not deterministic. Default is None. 

	verbose: bool, optional
		Whether to display a progress bar. Default is False.


	Returns
	-------
	attributions: torch.tensor
		If `raw_outputs=False` (default), the attribution values with shape
		equal to `X`. If `raw_outputs=True`, the multipliers for each example-
		reference pair with shape equal to `(X.shape[0], n_shuffles, X.shape[1],
		X.shape[2])`. 

	references: torch.tensor, optional
		The references used for each input sequence, with the shape
		(n_input_sequences, n_shuffles, 4, length). Only returned if
		`return_references = True`. 
	"""

	return t_deep_lift_shap(model=model, X=X, args=args, target=target, 
		batch_size=batch_size, references=references, n_shuffles=n_shuffles, 
		return_references=return_references, hypothetical=hypothetical, 
		warning_threshold=warning_threshold,
		additional_nonlinear_ops={
			_ProfileLogitScaling: _nonlinear,
			_Log: _nonlinear,
			_Exp: _nonlinear
		},
		print_convergence_deltas=print_convergence_deltas, 
		raw_outputs=raw_outputs, device=device, random_state=random_state, 
		verbose=verbose)


_CHECK_SEQUENCES = 2
"""`attribute` attributes the first this many sequences with tangermeme as
well as the fast engine, and uses the fast engine only if the two agree."""

_CHECK_PEARSON_MIN = 0.9999
_CHECK_REL_L2_MAX = 1e-2
"""The fast engine's attributions of a sequence agree with tangermeme's when
their Pearson correlation is at least `_CHECK_PEARSON_MIN` and their
relative L2 distance at most `_CHECK_REL_L2_MAX`, as in cherimoya."""


def _agreement(ours, stock):
	"""The lowest Pearson correlation and the highest relative L2 distance
	between the attributions of each sequence, (n, 4, length), in float64."""

	a, b = ours.double().flatten(1), stock.double().flatten(1)
	rel = (a - b).norm(dim=1) / b.norm(dim=1).clamp_min(1e-30)
	ac = a - a.mean(dim=1, keepdim=True)
	bc = b - b.mean(dim=1, keepdim=True)
	r = (ac * bc).sum(dim=1) / (ac.norm(dim=1) * bc.norm(dim=1)).clamp_min(
		1e-300)
	return float(r.min()), float(rel.max())


def _fitting_batch_size(model, length, dtype, batch_size, device,
	fraction=0.6):
	"""The largest batch size, at most `batch_size`, whose pairs tangermeme's
	`deep_lift_shap` holds in `fraction` of the memory available on `device`.

	tangermeme keeps the autograd graph and its rules' clones of every
	activation: about 38 tensors of shape (n_filters, length) per row for an
	8-layer BPNet, measured, so 4 * (n_layers + 1) + 4 per row, two rows a
	pair. The batch size does not change the attributions, since the
	references of each pair are seeded by its index.
	"""

	device = torch.device(device)
	if device.type != "cuda":
		return batch_size

	models = getattr(model, "bias", None), getattr(model, "accessibility", None)
	models = [m for m in models if m is not None] or [model]
	per_row = sum((4 * (m.n_layers + 1) + 4) * m.n_filters for m in models)
	per_pair = 2 * per_row * length * torch.tensor([], dtype=dtype).element_size()

	free, _ = torch.cuda.mem_get_info(device)
	available = (free + torch.cuda.memory_reserved(device)
		- torch.cuda.memory_allocated(device))
	return max(1, min(batch_size, int(fraction * available // per_pair)))


def attribute(model, X, output="counts", fast=True, dtype=None,
	n_shuffles=20, batch_size=32, device='cuda', random_state=0,
	warning_threshold=0.001, verbose=False, profile_rule="product",
	hypothetical=True):
	"""DeepLIFT/SHAP attributions of a model's counts, profile or profile
	negative entropy, through the fast engine where it applies.

	The model is given all-zero control tracks by `ControlWrapper` and
	wrapped in `CountWrapper`, `ProfileWrapper` or `NegativeEntropyWrapper`.
	There are two paths. The default path is `deep_lift_shap` above, which
	is tangermeme's. The fast path is `bpnetlite.fast_attribute.deep_lift_shap`,
	which computes the same attributions several times faster, and is used
	when `fast` is True, the model is a `BPNet`, and there are more than
	`_CHECK_SEQUENCES` sequences. The first `_CHECK_SEQUENCES` sequences are
	then also attributed with the default path, and when the two paths
	disagree beyond rounding, or the fast path raises, a RuntimeWarning
	gives the reason and the default path attributes the rest. Reference k
	of every sequence is the dinucleotide shuffle with seed ``random_state +
	k`` on both paths.


	Parameters
	----------
	model: bpnetlite.bpnet.BPNet or bpnetlite.chrombpnet.ChromBPNet
		The model. It is attributed in `dtype` and returned to its own
		dtype afterwards.

	X: torch.Tensor, shape=(n, 4, length)
		One-hot encoded sequences.

	output: "counts", "profile" or "negative_entropy", optional
		What to attribute. Default is "counts".

	fast: bool, optional
		Whether to use the fast path where it applies. Default is True.

	dtype: torch.dtype or None, optional
		The dtype to attribute in. None means float64 for the negative
		entropy, for the profile with profile_rule="rescale" (whose rules
		divide small differences of the logits), and for ChromBPNet models,
		and float32 otherwise.

	profile_rule: "product" or "rescale", optional
		The DeepLIFT rule for the profile's ``z * softmax(z)``, as in
		`bpnetlite.bpnet.ProfileWrapper`. "product" (default) is correct.
		"rescale" is the rule bpnet-lite 1.1.0 and earlier used, which is
		incorrect and kept only to reproduce those attributions; it raises
		a `bpnetlite.bpnet.LegacyProfileRuleWarning`. Ignored for other
		outputs.

	hypothetical: bool, optional
		Whether to return hypothetical attributions, which are multiplied by
		the one-hot sequence to give each observed nucleotide's attribution,
		or the attributions themselves, averaged over the references.
		Default is True.

	n_shuffles, batch_size, device, random_state, warning_threshold, verbose:
		As in `deep_lift_shap`. `batch_size` is used by the default path only,
		and lowered on a GPU to what fits in its memory
		(`_fitting_batch_size`), which does not change the attributions.


	Returns
	-------
	attributions: torch.Tensor, shape=(n, 4, length)
		The attributions.
	"""

	original = next(model.parameters()).dtype
	try:
		return _attribute(model, X, output, fast, dtype, n_shuffles,
			batch_size, device, random_state, warning_threshold, verbose,
			profile_rule, hypothetical)
	finally:
		model.type(original)


def _attribute(model, X, output, fast, dtype, n_shuffles, batch_size, device,
	random_state, warning_threshold, verbose, profile_rule, hypothetical):
	"""`attribute`, which leaves the model in `dtype`."""

	import warnings
	import numpy

	from bpnetlite.bpnet import BPNet
	from bpnetlite.bpnet import ControlWrapper
	from bpnetlite.bpnet import CountWrapper
	from bpnetlite.bpnet import LegacyProfileRuleWarning
	from bpnetlite.bpnet import ProfileWrapper
	from bpnetlite.bpnet import _check_profile_rule
	from bpnetlite.chrombpnet import ChromBPNet
	from bpnetlite import fast_attribute

	wrappers = {"counts": CountWrapper,
		"profile": lambda m: ProfileWrapper(m, profile_rule=profile_rule),
		"negative_entropy": fast_attribute.NegativeEntropyWrapper}
	if output not in wrappers:
		raise ValueError("output must be one of {}, got {!r}".format(
			tuple(wrappers), output))

	# Warn about the legacy rule once, here, rather than from the wrapper
	# and the fast engine as well.
	if output == "profile" or profile_rule not in fast_attribute.PROFILE_RULES:
		_check_profile_rule(profile_rule, stacklevel=4)

	if dtype is None:
		float64 = (output == "negative_entropy" or (output == "profile"
			and profile_rule == "rescale") or isinstance(model, ChromBPNet))
		dtype = torch.float64 if float64 else torch.float32

	model = model.type(dtype)
	with warnings.catch_warnings():
		warnings.simplefilter("ignore", LegacyProfileRuleWarning)
		wrapper = wrappers[output](ControlWrapper(model))
	X = X.type(dtype)

	# Both paths draw reference k of every sequence with the seed
	# random_state + k, so they draw the same references only with a seed.
	if random_state is None:
		random_state = int(numpy.random.randint(0, 9_999_999))

	batch_size = _fitting_batch_size(model, X.shape[-1], dtype, batch_size,
		device)

	def default(X_):
		return deep_lift_shap(wrapper, X_, hypothetical=hypothetical,
			n_shuffles=n_shuffles, batch_size=batch_size, device=device,
			random_state=random_state, verbose=verbose,
			warning_threshold=warning_threshold)

	n = _CHECK_SEQUENCES
	if not (fast and type(model) is BPNet and len(X) > n):
		return default(X)

	checked = default(X[:n])

	# The default path's cached blocks are released for the fast engine,
	# which sizes its steps from the memory free on the device.
	if torch.device(device).type == "cuda":
		import gc
		gc.collect()
		torch.cuda.empty_cache()

	try:
		with warnings.catch_warnings():
			warnings.simplefilter("ignore", LegacyProfileRuleWarning)
			attributions = fast_attribute.deep_lift_shap(model, X,
				output=output, n_shuffles=n_shuffles, hypothetical=hypothetical,
				warning_threshold=warning_threshold, device=device,
				random_state=random_state, verbose=verbose,
				profile_rule=profile_rule)

		pearson, rel_l2 = _agreement(attributions[:n], checked)
		if pearson >= _CHECK_PEARSON_MIN and rel_l2 <= _CHECK_REL_L2_MAX:
			return attributions

		reason = ("its attributions of the first {} sequences had a Pearson "
			"correlation as low as {:.6f} and a relative L2 distance as high "
			"as {:.3g} with the default path's".format(n, pearson, rel_l2))
	except Exception as exc:
		reason = "it raised {}: {}".format(type(exc).__name__,
			str(exc).strip().split("\n")[0])

	warnings.warn("attribute is using the default path because the fast path "
		"{}. Pass fast=False to skip the fast path.".format(reason),
		RuntimeWarning, stacklevel=3)
	return torch.cat([checked, default(X[n:])])


def pisa(model, X, channel=0, fast=True, check=True, dtype=torch.float32,
	n_shuffles=20, batch_size=32, device='cuda', random_state=0,
	warning_threshold=0.001, verbose=False, return_path=False):
	"""Hypothetical PISA attributions of one channel of a model's profile
	logits, through the fast engine where it applies.

	PISA runs DeepLIFT/SHAP once for every output position: the result
	holds, for each position, the attributions of the profile logit there to
	every input nucleotide. The model is given all-zero control tracks by
	`ControlWrapper`. There are two paths. The default path is
	`tangermeme.pisa.pisa`. The fast path is `bpnetlite.fast_attribute.pisa`,
	used when `fast` is True and the model is a `BPNet`. With `check`, the
	first sequence is also attributed with the default path, and when the
	two disagree beyond rounding, or the fast path raises, a RuntimeWarning
	gives the reason and the default path attributes every sequence. Both
	paths draw the references of every sequence with the seed
	`random_state`, as tangermeme's `pisa` draws them.


	Parameters
	----------
	model: bpnetlite.bpnet.BPNet or bpnetlite.chrombpnet.ChromBPNet
		The model. It is attributed in `dtype` and returned to its own
		dtype afterwards.

	X: torch.Tensor, shape=(n, 4, length)
		One-hot encoded sequences.

	channel: int, optional
		The profile channel (strand) to attribute. Default is 0.

	fast: bool, optional
		Whether to use the fast path where it applies. Default is True.

	check: bool, optional
		Whether to check the fast path against the default path on the first
		sequence. Default is True.

	dtype: torch.dtype, optional
		The dtype to attribute in. The profile logits are attributed without
		a softmax, so float32 is the default.

	n_shuffles, batch_size, device, random_state, warning_threshold, verbose:
		As in `attribute`. `batch_size` is the default path's number of
		output positions per backward pass, lowered on a GPU to what fits.

	return_path: bool, optional
		Also return "fast" or "default", the path that attributed the
		sequences. Default is False.


	Returns
	-------
	attributions: torch.Tensor, shape=(n, out_length, 4, length)
		The hypothetical attributions.
	"""

	original = next(model.parameters()).dtype
	try:
		return _pisa(model, X, channel, fast, check, dtype, n_shuffles,
			batch_size, device, random_state, warning_threshold, verbose,
			return_path)
	finally:
		model.type(original)


def _pisa(model, X, channel, fast, check, dtype, n_shuffles, batch_size,
	device, random_state, warning_threshold, verbose, return_path):
	"""`pisa`, which leaves the model in `dtype`."""

	import warnings

	from tangermeme.pisa import pisa as t_pisa

	from bpnetlite.bpnet import BPNet
	from bpnetlite.bpnet import ControlWrapper
	from bpnetlite import fast_attribute

	model = model.type(dtype)
	n_channels = model.fconv.out_channels if hasattr(model, "fconv") else None
	if n_channels is not None and not 0 <= channel < n_channels:
		raise ValueError("channel must be in [0, {}), got {}".format(n_channels,
			channel))

	X = X.type(dtype)
	wrapper = fast_attribute.ProfileChannelWrapper(ControlWrapper(model),
		channel)
	batch_size = _fitting_batch_size(model, X.shape[-1], dtype, batch_size,
		device)

	def default(X_):
		return t_pisa(wrapper, X_, hypothetical=True, n_shuffles=n_shuffles,
			batch_size=batch_size, device=device, random_state=random_state,
			verbose=verbose, warning_threshold=warning_threshold)

	def finish(attributions, path):
		return (attributions, path) if return_path else attributions

	if not (fast and type(model) is BPNet):
		return finish(default(X), "default")

	def run_fast(X_):
		return fast_attribute.pisa(model, X_, channel=channel,
			n_shuffles=n_shuffles, hypothetical=True,
			warning_threshold=warning_threshold, device=device,
			random_state=random_state, verbose=verbose)

	if not check:
		return finish(run_fast(X), "fast")

	checked = default(X[:1])
	if torch.device(device).type == "cuda":
		import gc
		gc.collect()
		torch.cuda.empty_cache()

	try:
		attributions = run_fast(X)
		pearson, rel_l2 = _agreement(attributions[:1].flatten(1, 2),
			checked.flatten(1, 2))
		if pearson >= _CHECK_PEARSON_MIN and rel_l2 <= _CHECK_REL_L2_MAX:
			return finish(attributions, "fast")

		reason = ("its attributions of the first sequence had a Pearson "
			"correlation of {:.6f} and a relative L2 distance of {:.3g} with "
			"the default path's".format(pearson, rel_l2))
	except Exception as exc:
		reason = "it raised {}: {}".format(type(exc).__name__,
			str(exc).strip().split("\n")[0])

	warnings.warn("pisa is using the default path because the fast path {}. "
		"Pass fast=False to skip the fast path.".format(reason),
		RuntimeWarning, stacklevel=3)
	if len(X) == 1:
		return finish(checked, "default")

	return finish(torch.cat([checked, default(X[1:])]), "default")

"""Batches of any rank, Boolean masks, `vmap`, and NumPy-style functions of
batches.

A `Batch[T]` holds Integers, Rationals, Floats, Complex numbers or balls with
value semantics: selections share values, and updates publish new storage, so
no batch sees another's later update. Long operations and mappings run on a
worker pool with the same results and errors as a sequential loop.

`from apn_mojo import batch` gives the NumPy-style namespace: `batch.exp(xs)`,
`batch.atan2(ys, xs)`, `batch.where(xs > 0, xs, zero)`, `batch.zeros[Float](n)`,
`batch.cumsum(xs)`. The package root also accepts batches for elementwise math.
Dense batches broadcast together. Sparse batches broadcast with each other
and scalars, preserving sparse storage. Predicates on sparse inputs produce
a SparseMask. Combining dense and sparse batches requires explicit conversion.
"""

from .value import Batch
from .sparse import SparseBatch, sparse_map
from .sparse_mask import SparseMask
from .mask import Mask
from .shape_errors import shape_size, broadcast_shape
from .mapping import vmap
from .functions import where

# Generated math exports from scripts/math_api/catalog.py
from .functions import (
    abs,
    acos,
    acosh,
    add,
    angle,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    beta,
    betainc,
    betaln,
    ceil,
    clip,
    comb,
    conjugate,
    cos,
    cosh,
    digamma,
    divide,
    entr,
    erf,
    erfc,
    erfi,
    erfinv,
    exp,
    exp2,
    expi,
    expit,
    expm1,
    floor,
    fresnel,
    gamma,
    gammainc,
    gammaincc,
    gammaln,
    hyp1f1,
    hyp2f1,
    imag,
    kl_div,
    lambertw,
    log,
    log10,
    log1p,
    log2,
    log_expit,
    log_ndtr,
    logaddexp,
    logit,
    maximum,
    minimum,
    multiply,
    ndtr,
    ndtri,
    poch,
    polygamma,
    pow,
    pow_int,
    real,
    reciprocal,
    rel_entr,
    rootn,
    round,
    shichi,
    sici,
    sin,
    sin_cos,
    sinh,
    softplus,
    sqrt,
    subtract,
    tan,
    tanh,
    trunc,
    xlog1py,
    xlogy,
    zeta,
)

from .creation import zeros, ones, full, arange, linspace
from .joining import concatenate, stack
from .reductions import sum, prod, min, max, argmin, argmax, dot, vdot, cumsum, cumprod
from .statistics import mean, variance, mean_variance, stddev, rms, norm, logsumexp

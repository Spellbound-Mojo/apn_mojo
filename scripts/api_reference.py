"""Render a package's API reference from docs/api.json; no MkDocs dependency.

Designed for human readers:
- Core types appear first, in logical order, with scannable method, field, and
  case tables instead of walls of per-method headings.
- Compiler-internal traits, disambiguation parameters, and private adapter types
  are stripped or translated to readable shorthand.
- Complex/flagship functions get dedicated entries; standard math and helper
  families are grouped by task into compact tables with stable `#name` anchors.
- Multi-overload methods and functions collapse extra signatures into a single
  optional `<details>` block rather than repeating boilerplate.
"""
import html
import re
import textwrap

from api_docs import balanced_end, split_items
from math_api.catalog import ADDITIONAL, ROUNDED_UNARY

WIDTH = 80
SECTIONS = ('Limitations', 'Notes', 'See also', 'Examples')
_SECTION_HEADERS = {s + ':': s for s in SECTIONS}
_MOJO_FENCE = re.compile(r'```mojo\s*\n(.*?)```', re.S)

_PRIVATE = re.compile(r'(?<![\w.])_[A-Za-z]\w*')
_DISAMBIGUATE = re.compile(r',\s*\*__disambiguate:\s*NoneType')
_BOUND = re.compile(
    r'\s*:\s*(?:'
    r'ImplicitlyCopyable\s*&\s*Deinitable\s*&\s*Defaultable|'
    r'ImplicitlyCopyable\s*&\s*Deinitable|'
    r'Movable\s*&\s*Deinitable|'
    r'Deinitable\s*&\s*Movable|'
    r'ImplicitlyCopyable|'
    r'Defaultable'
    r')(?=\s*[,\]])'
)
_INTERNAL_ALIASES = frozenset({'IteratorType', 'IteratorOwnedType', 'Element', 'FloatBatch', 'ComplexBatch'})

# Balanced-bracket generic helper types replaced cleanly regardless of nesting.
_BALANCED_SUBS = (
    ('_Result', 'BatchOrScalar'),
    ('_Mapped', 'Result'),
    ('_DotType', 'Scalar'),
    ('_Chosen', 'Element'),
    ('_Clipped', 'Element'),
    ('_Arithmetic', 'Element'),
    ('_WithContext', 'Element'),
    ('_Magnitude', 'Real'),
    ('_Pair', 'Element'),
    ('_Triple', 'Element'),
    ('_Quadruple', 'Element'),
    ('_ContextOf', 'Optional[Context]'),
    ('_MagnitudeContext', 'Optional[Context]'),
    ('_FormatContext', 'Optional[Context]'),
    ('_FoldContext', 'Optional[Context]'),
    ('_LiftContext', 'Optional[Context]'),
    ('_TupleArgumentResultMap', 'Mapped'),
    ('_TupleArgumentMap', 'Mapped'),
    ('_TupleResultMap2', 'Mapped'),
    ('_TupleResultMapC', 'Mapped'),
    ('_TupleResultMap', 'Mapped'),
    ('_Map2C', 'Mapped'),
    ('_Map3C', 'Mapped'),
    ('_Map4C', 'Mapped'),
    ('_Map2', 'Mapped'),
    ('_Map3', 'Mapped'),
    ('_Map4', 'Mapped'),
    ('_MapC', 'Mapped'),
    ('_Map', 'Mapped'),
    ('_LiftedUpdate', 'Lifted'),
    ('_Lifted', 'Lifted'),
)

# Simple non-nested replacements applied after balanced generic substitution.
_TYPE_SUBS = (
    (re.compile(r'_Stored\[[^,\]]+,\s*([^\]]+)\]'), r'Batch[\1]'),
    (re.compile(r'Optional\[Context\]\(\)'), 'None'),
    (re.compile(r'Scalar\.Value'), 'Scalar'),
    (re.compile(r'_ComplexContextArgument\(\)'), 'None'),
    (re.compile(r'_ComplexContextArgument'), 'Optional[ComplexContext | ArithmeticContext]'),
    (re.compile(r'_no_context\(\)'), 'None'),
    (re.compile(r'_FloatArgument|_FloatSource|_FloatComparison'), 'FloatLike'),
    (re.compile(r'_BallArgument'), 'BallLike'),
    (re.compile(r'_ComplexArgument|_ComplexSource|_ComplexComparison'), 'ComplexLike'),
    (re.compile(r'_IntegerOperand'), 'IntLike'),
    (re.compile(r'_UnaryBatch|_MathInput|_FloatBatchOperand|_ComplexBatchOperand|_ExactBatchComparison|_TensorSequence|_MapArgument'), 'BatchLike'),
    (re.compile(r'_ReduceAxes|_AxisLevels'), 'Axis'),
    (re.compile(r'_Dimensions|_BatchShape|_Shapes'), 'Shape'),
    (re.compile(r'_BatchElement'), 'Element'),
    (re.compile(r'_TupleArgument'), 'Tuple'),
    (re.compile(r'_MappingLeaf'), 'Leaf'),
    (re.compile(r'Batch\[Result\]'), 'BatchLike'),
    (re.compile(r'Batch\[Real\]'), 'BatchLike'),
)


def _replace_generic(text, name, replacement):
    """Replace `name[...]` (with arbitrary nested brackets) with `replacement`."""
    token = name + '['
    out = []
    i = 0
    while True:
        idx = text.find(token, i)
        if idx < 0:
            out.append(text[i:])
            return ''.join(out)
        if idx > 0 and (text[idx - 1].isalnum() or text[idx - 1] == '_'):
            out.append(text[i:idx + len(token)])
            i = idx + len(token)
            continue
        out.append(text[i:idx])
        end = balanced_end(text, idx + len(name))
        out.append(replacement)
        i = end


def _sub_private_types(text):
    for name, repl in _BALANCED_SUBS:
        if name + '[' in text:
            text = _replace_generic(text, name, repl)
    for pattern, repl in _TYPE_SUBS:
        text = pattern.sub(repl, text)
    return text

# Preferred display order for types in each package (unlisted types follow alphabetically).
TYPE_ORDER = {
    'integer': ['Integer', 'Factorization', 'FactorTerm', 'FactorBudget', 'TrialDivision'],
    'rational': ['Rational'],
    'float': ['Float', 'FloatFormat', 'ArithmeticContext', 'RoundingMode', 'ShortestDecimal'],
    'complex': ['Complex', 'ComplexContext'],
    'exact_complex': ['ExactComplex'],
    'ball': ['Ball', 'BallContext', 'BallOrder'],
    'complex_ball': ['ComplexBall'],
    'calculus': ['RootResult', 'RootEvidence', 'RootStop', 'IntegralResult', 'IntegralStop'],
    'batch': ['Batch', 'SparseBatch', 'Mask', 'SparseMask'],
    'common': [
        'ConversionLimits', 'ConversionError', 'ConversionLimitError',
        'ShapeError', 'ShapeErrorKind',
        'FloatKey', 'ComplexKey', 'BallKey',
    ],
}

# Functions given dedicated detailed entries (signature, prose, args, returns, raises).
DETAILED_FUNCTIONS = {
    'apn_mojo': ['lift', 'axpy', 'sum_sequential', 'sum_tree', 'dot_sequential', 'set_num_threads', 'get_num_threads'],
    'integer': ['factor', 'trial_division', 'div_rem_floor', 'div_rem_trunc', 'div_rem_euclid', 'pow_mod', 'inverse_mod', 'primes_below'],
    'rational': ['pow_rational', 'root_exact'],
    'float': ['shortest_decimal', 'fma', 'nextafter', 'ulp_distance'],
    'complex': ['norm_sqr', 'angle'],
    'exact_complex': ['sqrt_exact'],
    'ball': ['compare', 'to_float_if_certain', 'canonical', 'simplest_rational_in', 'propagation_bound'],
    'complex_ball': ['to_complex_if_certain'],
    'calculus': ['bracket_root', 'integrate'],
    'batch': ['vmap', 'sparse_map', 'where', 'sum', 'dot', 'vdot', 'arange', 'linspace', 'broadcast_shape', 'shape_size'],
}

# Clean conceptual signatures for heavily overloaded generic functions.
SIGNATURE_OVERRIDES = {
    'apn_mojo.lift': (
        'def lift[f](\n'
        '    *,\n'
        '    identity: Optional[T] = None,\n'
        '    associative: Bool = False,\n'
        '    exact: Bool = True,\n'
        ') -> Lifted'
    ),
    'apn_mojo.dot_sequential': (
        'def dot_sequential(\n'
        '    a: BatchLike,\n'
        '    b: BatchLike,\n'
        '    *,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> Scalar'
    ),
    'apn_mojo.axpy': 'def axpy(a: Integer, x: Batch[Integer], y: Batch[Integer]) raises -> Batch[Integer]',
    'batch.vmap': (
        'def vmap[f](\n'
        '    *,\n'
        '    in_axes = 0,\n'
        '    out_axes = 0,\n'
        '    axis_size: Optional[Int] = None,\n'
        '    out_shape: Optional[List[Int]] = None,\n'
        ') -> Mapped'
    ),
    'batch.where': 'def where(condition: Mask, a: BatchOrScalar, b: BatchOrScalar) raises -> Batch[T]',
    'batch.dot': 'def dot(a: BatchLike, b: BatchLike, *, context: Optional[Context] = None) raises -> Scalar',
    'batch.vdot': 'def vdot(a: BatchLike, b: BatchLike, *, context: Optional[Context] = None) raises -> Scalar',
    'batch.arange': (
        'def arange[T](\n'
        '    start: Rational,\n'
        '    stop: Rational,\n'
        '    step: Rational = Rational(1),\n'
        '    *,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> Batch[T]'
    ),
    'batch.linspace': (
        'def linspace[T](\n'
        '    start: Rational,\n'
        '    stop: Rational,\n'
        '    num: Int = 50,\n'
        '    *,\n'
        '    endpoint: Bool = True,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> Batch[T]'
    ),
}

# Match the generated dispatchers' operand order and keyword-only controls.
# Store both zeta arities, since q is a mapped operand with no default.
_MATH_CALLS = {op.name: [(('value',), ())] for op in ROUNDED_UNARY}
for op in ADDITIONAL:
    _MATH_CALLS.setdefault(op.name, []).append((op.operands, op.controls))


def _math_signatures(name, overloads):
    calls = []
    for operands, controls in _MATH_CALLS[name]:
        args = list(operands)
        args.extend(c.name for c in controls if c.default is None)
        keywords = [f'{c.name}={c.default}' for c in controls if c.default is not None]
        if any(a['name'] == 'context' for ov in overloads for a in ov['args']):
            keywords.append('context=...')
        if keywords:
            args.extend(['*', *keywords])
        calls.append(f"{name}({', '.join(args)})")
    return calls


TABLE_SIGNATURE_OVERRIDES = {
    'apn_mojo.stable_hash': 'stable_hash(x) -> UInt64',
    'batch.prod': 'prod(values, *, axis=None, keepdims=False)',
    'batch.min': 'min(values, *, axis=None, keepdims=False)',
    'batch.max': 'max(values, *, axis=None, keepdims=False)',
    'batch.argmin': 'argmin(values, *, axis=None, keepdims=False)',
    'batch.argmax': 'argmax(values, *, axis=None, keepdims=False)',
    'batch.zeros': 'zeros[T](shape, *, context=None) -> Batch[T]',
    'batch.ones': 'ones[T](shape, *, context=None) -> Batch[T]',
    'batch.full': 'full(shape, value) -> Batch[T]',
}

# Clear human summaries where overload #0's raw docstring is overly narrow or jargon-heavy.
SUMMARY_OVERRIDES = {
    'apn_mojo.abs': 'Absolute value (or complex magnitude) across integers, rationals, floats, complex numbers, balls, and batches.',
    'apn_mojo.ceil': 'Round upward to an `Integer` across scalars and batches (an `Integer` returns itself).',
    'apn_mojo.floor': 'Round downward to an `Integer` across scalars and batches (an `Integer` returns itself).',
    'apn_mojo.trunc': 'Round toward zero to an `Integer` across scalars and batches (an `Integer` returns itself).',
    'apn_mojo.round': 'Round to nearest `Integer` with ties to even across scalars and batches.',
    'apn_mojo.add': 'Add `left + right`, dispatching by operand family and batch storage.',
    'apn_mojo.subtract': 'Subtract `left - right`, dispatching by operand family and batch storage.',
    'apn_mojo.multiply': 'Multiply `left * right`, dispatching by operand family and batch storage.',
    'apn_mojo.divide': 'Divide `left / right` (exact `Rational` for integers; rounded or enclosed otherwise).',
    'apn_mojo.reciprocal': 'Compute `1 / value` across all supported scalar and batch families.',
    'apn_mojo.minimum': 'Elementwise smaller value (first wins on ties; Float NaN propagates).',
    'apn_mojo.maximum': 'Elementwise larger value (first wins on ties; Float NaN propagates).',
    'apn_mojo.clip': 'Clamp `value` to `[a_min, a_max]` with a single rounding.',
    'apn_mojo.zeta': 'Riemann zeta `zeta(x)` or Hurwitz zeta `zeta(x, q)` across floats, balls, and batches.',
    'apn_mojo.stable_hash': 'Reproducible 64-bit APNH-64 hash across any scalar number family.',
    'ball.propagation_bound': 'Compute the radius expansion term `P_f(m, r)` for a supported elementary function `f` at `[m +/- r]`.',
    'batch.vmap': 'Map a pure scalar or slice function across batch axes, returning batches, masks, or tuples.',
    'batch.sparse_map': 'Map a pure unary function over a `SparseBatch`, preserving sparse storage.',
    'apn_mojo.lift': 'Turn a binary function (or in-place updater) into `reduce`, `accumulate`, `outer`, and a broadcasting call.',
}

_INFORMATION = (
    'Probability and information',
    'Log-space addition, logistic transforms, entropy and divergence using natural logarithms.',
    ['logaddexp', 'softplus', 'expit', 'log_expit', 'logit',
     'xlogy', 'xlog1py', 'entr', 'rel_entr', 'kl_div'],
)

# Task groups for non-detailed functions in each package.
# Any public function not listed in DETAILED_FUNCTIONS or a group falls into "Other functions".
FUNCTION_GROUPS = {
    'apn_mojo': [
        ('Arithmetic & extremes',
         'Work on scalars, dense `Batch`, and `SparseBatch` inputs, broadcasting compatible trailing dimensions.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'minimum', 'maximum', 'clip']),
        ('Rounding, combinatorics & complex parts',
         'Exact integer rounding, binomial coefficients, and complex component extraction.',
         ['floor', 'ceil', 'trunc', 'round', 'comb', 'conjugate', 'real', 'imag', 'angle']),
        ('Powers & roots',
         'Correctly rounded for `Float`/`Complex`, enclosing for `Ball`/`ComplexBall`, and elementwise for batches.',
         ['sqrt', 'pow', 'pow_int', 'rootn']),
        ('Elementary functions',
         'Exponentials, logarithms, trigonometric, and hyperbolic functions across scalars and batches.',
         ['exp', 'expm1', 'exp2', 'log', 'log1p', 'log2', 'log10',
          'sin', 'cos', 'tan', 'sin_cos', 'asin', 'acos', 'atan', 'atan2',
          'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']),
        _INFORMATION,
        ('Special functions',
         'SciPy-named special functions for `Float`, `Ball`, and their dense/sparse batches.',
         ['gamma', 'gammaln', 'digamma', 'polygamma', 'beta', 'betaln', 'poch',
          'erf', 'erfc', 'erfi', 'erfinv', 'ndtr', 'log_ndtr', 'ndtri',
          'expi', 'sici', 'shichi', 'fresnel', 'lambertw', 'zeta',
          'gammainc', 'gammaincc', 'betainc', 'hyp1f1', 'hyp2f1']),
        ('Hashing', '', ['stable_hash']),
    ],
    'integer': [
        ('Exact division & roots',
         'Checked exact division and integer roots; use `div_rem_*` above when you need both quotient and remainder.',
         ['div_exact', 'isqrt', 'iroot', 'iroot_exact', 'perfect_power']),
        ('Primes, factors & number theory',
         'Primality testing, prime search, factor removal, and Jacobi symbols.',
         ['is_prime', 'next_prime', 'remove_factor', 'jacobi']),
        ('Combinatorics & divisors',
         'Exact factorials, binomial coefficients, GCD, and LCM without overflow.',
         ['gcd', 'lcm', 'factorial', 'factorial2', 'comb']),
        ('Named arithmetic & hashing',
         'Single-declaration functions suitable for passing to `vmap` and `lift`.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs',
          'minimum', 'maximum', 'clip', 'floor', 'ceil', 'trunc', 'round', 'stable_hash']),
    ],
    'rational': [
        ('Arithmetic & extremes',
         'Exact fractional operations suitable for passing directly to `vmap` and `lift`.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'minimum', 'maximum', 'clip']),
        ('Rounding, divisors & hashing',
         'Convert to exact integers, compute rational GCD/LCM, or get a stable hash.',
         ['floor', 'ceil', 'trunc', 'round', 'gcd', 'lcm', 'stable_hash']),
    ],
    'float': [
        ('Arithmetic, powers & rounding',
         'Single-declaration scalar kernels that round once to the requested `ArithmeticContext`.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'square', 'sqrt',
          'ldexp', 'pow', 'pow_int', 'rootn', 'minimum', 'maximum', 'clip',
          'floor', 'ceil', 'trunc', 'round']),
        ('Mathematical constants',
         'Correctly rounded to the requested context (128-bit nearest-even by default).',
         ['pi', 'euler_e', 'ln2', 'log2_10', 'euler_gamma', 'catalan']),
        ('Elementary functions',
         'Every call certifies its single rounding within `context.max_precision`.',
         ['exp', 'expm1', 'exp2', 'log', 'log1p', 'log2', 'log10',
          'sin', 'cos', 'tan', 'sin_cos', 'asin', 'acos', 'atan', 'atan2',
          'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']),
        _INFORMATION,
        ('Special functions',
         'Named after `scipy.special`; exact `Integer` and `Rational` inputs are evaluated before rounding.',
         ['gamma', 'gammaln', 'digamma', 'polygamma', 'beta', 'betaln', 'poch',
          'erf', 'erfc', 'erfi', 'erfinv', 'ndtr', 'log_ndtr', 'ndtri',
          'expi', 'sici', 'shichi', 'fresnel', 'lambertw', 'zeta',
          'gammainc', 'gammaincc', 'betainc', 'hyp1f1', 'hyp2f1']),
        ('Spacing & hashing',
         'Inspect ULP spacing, compare at a target precision, or compute a stable hash.',
         ['spacing', 'equal_at_precision', 'stable_hash']),
    ],
    'complex': [
        ('Arithmetic & components',
         'Single-declaration kernels that round each component once.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'conjugate',
          'real', 'imag', 'sqrt', 'pow', 'pow_int', 'stable_hash']),
        ('Elementary functions',
         'Complex exponentials, logarithms, trig, and hyperbolic functions with C99 Annex G branch cuts.',
         ['exp', 'log', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
          'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']),
    ],
    'exact_complex': [
        ('Exact arithmetic & components',
         'All operations stay exact over rational real and imaginary parts.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'pow_int',
          'conjugate', 'norm_sqr', 'real', 'imag', 'stable_hash']),
    ],
    'ball': [
        ('Set operations, enclosure checks & rounding',
         'Test containment, combine or split intervals, and round when the whole ball agrees.',
         ['contains', 'contains_ball', 'contains_integer', 'contains_zero', 'overlaps',
          'hull', 'intersection', 'split', 'floor_if_certain', 'ceil_if_certain',
          'round_half_even_if_certain', 'add_error', 'round_midpoint', 'trim']),
        ('Constant balls',
         'Canonical balls `[round_down(c, p), round_up(c, p)]` for standard constants.',
         ['pi_ball', 'euler_e_ball', 'ln2_ball', 'log2_10_ball', 'euler_gamma_ball', 'catalan_ball']),
        ('Significance helpers',
         'Convert between bit and decimal-digit precision and compute relative-precision radii.',
         ['radius_for_relative_digits', 'bits_to_digits', 'digits_to_bits']),
        ('Arithmetic & powers',
         'Enclosing arithmetic kernels taking an optional `BallContext`.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'square', 'sqrt',
          'fma', 'ldexp', 'pow', 'pow_int', 'rootn', 'minimum', 'maximum', 'clip', 'stable_hash']),
        ('Elementary functions',
         'Return an enclosure covering every point of the input ball.',
         ['exp', 'expm1', 'exp2', 'log', 'log1p', 'log2', 'log10',
          'sin', 'cos', 'tan', 'sin_cos', 'asin', 'acos', 'atan', 'atan2',
          'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']),
        _INFORMATION,
        ('Special functions',
         'Enclosing versions of the `scipy.special` real-valued functions.',
         ['gamma', 'gammaln', 'digamma', 'polygamma', 'beta', 'betaln', 'poch',
          'erf', 'erfc', 'erfi', 'erfinv', 'ndtr', 'log_ndtr', 'ndtri',
          'expi', 'sici', 'shichi', 'fresnel', 'lambertw', 'zeta',
          'gammainc', 'gammaincc', 'betainc', 'hyp1f1', 'hyp2f1']),
    ],
    'complex_ball': [
        ('Set operations',
         'Test containment, overlap, hulls, and intersections on complex rectangles.',
         ['contains', 'contains_zero', 'overlaps', 'hull', 'intersection']),
        ('Arithmetic & components',
         'Enclosing arithmetic and component extraction.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'angle',
          'conjugate', 'real', 'imag', 'sqrt', 'pow', 'pow_int', 'stable_hash']),
        ('Elementary functions',
         'Complex elementary functions accounting for branch cuts and singularities.',
         ['exp', 'log', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
          'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']),
    ],
    'batch': [
        ('Constructors & joining',
         'Create filled batches or combine existing batches along an axis.',
         ['zeros', 'ones', 'full', 'concatenate', 'stack']),
        ('Reductions & accumulations',
         'Reduce along axes or compute running totals and products (`sum`, `dot`, and `vdot` are detailed above).',
         ['mean', 'variance', 'mean_variance', 'stddev', 'rms', 'norm', 'logsumexp',
          'prod', 'min', 'max', 'argmin', 'argmax', 'cumsum', 'cumprod']),
        ('Elementwise arithmetic & extremes',
         'Broadcast compatible trailing dimensions across dense or sparse batches; also available from `apn_mojo`.',
         ['add', 'subtract', 'multiply', 'divide', 'reciprocal', 'abs', 'minimum', 'maximum', 'clip']),
        ('Elementwise powers, rounding & complex parts',
         'Powers, roots, exact integer rounding, combinatorics, and complex component views.',
         ['sqrt', 'pow', 'pow_int', 'rootn', 'floor', 'ceil', 'trunc', 'round', 'comb',
          'conjugate', 'real', 'imag', 'angle']),
        ('Elementwise elementary functions',
         'Apply elementary functions across dense or sparse batches.',
         ['exp', 'expm1', 'exp2', 'log', 'log1p', 'log2', 'log10',
          'sin', 'cos', 'tan', 'sin_cos', 'asin', 'acos', 'atan', 'atan2',
          'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']),
        _INFORMATION,
        ('Elementwise special functions',
         'Apply `scipy.special` functions across `Float` and `Ball` batches.',
         ['gamma', 'gammaln', 'digamma', 'polygamma', 'beta', 'betaln', 'poch',
          'erf', 'erfc', 'erfi', 'erfinv', 'ndtr', 'log_ndtr', 'ndtri',
          'expi', 'sici', 'shichi', 'fresnel', 'lambertw', 'zeta',
          'gammainc', 'gammaincc', 'betainc', 'hyp1f1', 'hyp2f1']),
    ],
}


def plain(text):
    """Source text as a reader sees it inside a type: `Self.T` is `T`."""
    return text.replace('Self.', '')


def type_name(text):
    text = plain('Movable & Deinitable' if text == 'Deinitable & Movable' else text)
    return _sub_private_types(text)


def public_type(text):
    """A type as documentation shows it: private helpers are translated or hidden."""
    text = type_name(text)
    if not _PRIVATE.search(text):
        return text
    head = text.split('[', 1)[0]
    return head + '[...]' if '[' in text and not _PRIVATE.search(head) else ''


def _clean_struct_signature(text):
    """Strip private traits and ubiquitous bounds from a struct/enum/trait header."""
    text = plain(_BOUND.sub('', text))
    head = re.match(r'(?:struct|enum|trait)\s+\w+', text)
    if not head:
        return text
    name, rest = text[:head.end()], text[head.end():]
    params = ''
    if rest.startswith('['):
        end = balanced_end(rest, 0)
        raw_params = [p for p in split_items(rest[1:end - 1]) if p != '//']
        cleaned_params = []
        for p in raw_params:
            p_clean = re.sub(r'\s*:\s*.*$', '', p).strip() if _PRIVATE.search(p) else p
            cleaned_params.append(p_clean)
        params = '[' + ', '.join(cleaned_params) + ']'
        rest = rest[end:]
    if rest.startswith('('):
        end = balanced_end(rest, 0)
        traits = [t for t in split_items(rest[1:end - 1])
                  if t and not t.startswith('_') and t not in ('AnyType', 'Deinitable', 'Movable', '__Enum')]
        rest = ('(' + ', '.join(traits) + ')') if traits else ''
    return name + params + rest


def _clean_callable_signature(text, compact=False):
    """Clean a function/method signature for human readers."""
    text = plain(_DISAMBIGUATE.sub('', text))
    text = _BOUND.sub('', text)
    text = re.sub(r',\s*\)', ')', text)
    # Strip internal `where` dispatch clauses while keeping user-facing `where T == ...` clauses.
    where_idx = text.find(' where ')
    if where_idx >= 0:
        clause = text[where_idx + 7:]
        if _PRIVATE.search(clause):
            text = text[:where_idx]
    text = _sub_private_types(text)
    text = re.sub(r'\s+', ' ', text).strip()
    head = re.match(r'def\s+(`?\w+`?)', text)
    if not head:
        return text
    fn_name, rest = head[1], text[head.end():]
    # Handle compile-time parameters: drop inferred-only blocks `[... //]` in compact mode,
    # and clean private trait bounds everywhere.
    params_str = ''
    if rest.startswith('['):
        end = balanced_end(rest, 0)
        raw_items = split_items(rest[1:end - 1])
        rest = rest[end:]
        if '//' in raw_items:
            explicit = raw_items[raw_items.index('//') + 1:]
        else:
            explicit = [] if compact and all(
                _PRIVATE.search(it) or it.split(':', 1)[0].strip() in ('T', 'U', 'A', 'B', 'C', 'D', 'V', 'X', 'Y', 'E', 'R')
                and 'StaticString' not in it and 'DType' not in it
                for it in raw_items
            ) else raw_items
        cleaned = []
        for it in explicit:
            it = _BOUND.sub('', it)
            if ':' in it:
                pname, _, ptype = it.partition(':')
                ptype = ptype.strip()
                if _PRIVATE.search(ptype) or ptype in ('ImplicitlyCopyable', 'Defaultable', 'AnyType'):
                    cleaned.append(pname.strip())
                else:
                    cleaned.append(f'{pname.strip()}: {ptype}')
            else:
                cleaned.append(it)
        if cleaned:
            params_str = '[' + ', '.join(cleaned) + ']'
    args_str = ''
    if rest.startswith('('):
        end = balanced_end(rest, 0)
        raw_args = split_items(rest[1:end - 1])
        rest = rest[end:]
        cleaned_args = []
        for a in raw_args:
            if a in ('/',) or a.lstrip('*').startswith('__'):
                continue
            if compact and re.match(r'^(?:(?:var|mut|deinit|out|ref(?:\[[^\]]*\])?)\s+)?self$', a):
                continue
            a = re.sub(r'^var\s+', '', a)
            a = re.sub(r'=\s*C\(\)', '= None', a)
            if _PRIVATE.search(a):
                a = re.sub(r':\s*_[A-Za-z]\w*(?:\[[^\]]*\])?', ': Any', a)
            cleaned_args.append(a)
        # Drop bare trailing `*` if no keyword-only args remain after it.
        if cleaned_args and cleaned_args[-1] == '*':
            cleaned_args.pop()
        args_str = '(' + ', '.join(cleaned_args) + ')'
    prefix = '' if compact else 'def '
    return f'{prefix}{fn_name}{params_str}{args_str}{rest}'


def _wrap(open_, items, close):
    return open_ + '\n' + ''.join(f'    {item},\n' for item in items) + close


def _fill(open_, items, close):
    return (open_ + '\n'
            + textwrap.fill(', '.join(items) + ',', WIDTH, initial_indent='    ',
                            subsequent_indent='    ', break_on_hyphens=False)
            + '\n' + close)


def display_signature(text):
    """A cleaned, nicely wrapped signature for code blocks."""
    if text.startswith(('struct ', 'enum ', 'trait ')):
        cleaned = _clean_struct_signature(text)
    elif text.startswith('def '):
        cleaned = _clean_callable_signature(text, compact=False)
    else:
        cleaned = plain(text)
    if len(cleaned) <= WIDTH:
        return cleaned
    head = re.match(r'(?:def|struct|enum|trait)\s+`?\w+`?', cleaned)
    if not head:
        return cleaned
    name, rest = cleaned[:head.end()], cleaned[head.end():]
    parameters = ''
    if rest.startswith('['):
        end = balanced_end(rest, 0)
        parameters, rest = rest[:end], rest[end:]
    if not rest.startswith('('):
        return cleaned if len(name + parameters) <= WIDTH else _fill(name + '[', split_items(parameters[1:-1]), ']') + rest
    end = balanced_end(rest, 0)
    arguments, tail = split_items(rest[1:end - 1]), rest[end:]
    if len(name + parameters) > WIDTH - 1:
        name, parameters = _fill(name + '[', split_items(parameters[1:-1]), ']'), ''
    return _wrap(name + parameters + '(', arguments, ')') + tail if arguments else name + parameters + '()' + tail


def compact_signature(text):
    """A clean single-line call signature for summary tables."""
    return _clean_callable_signature(text, compact=True)


def parse_description(text):
    """Split a docstring description into main body text and named sections.

    Recognizes `Limitations:`, `Notes:`, `See also:`, and `Examples:` headings
    outside fenced code blocks and dedents each section's content.
    """
    body = []
    sections = {name: [] for name in SECTIONS}
    current = None
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('```'):
            in_fence = not in_fence
            (sections[current] if current else body).append(line)
            continue
        if not in_fence and stripped in _SECTION_HEADERS:
            current = _SECTION_HEADERS[stripped]
            continue
        (sections[current] if current else body).append(line)
    cleaned = {
        name: textwrap.dedent('\n'.join(lines)).strip()
        for name, lines in sections.items()
        if any(l.strip() for l in lines)
    }
    return '\n'.join(body).strip(), cleaned


def split_description(text):
    """The free text and the indented `Limitations:` block of a docstring description."""
    body, sections = parse_description(text)
    return body, sections.get('Limitations', '')


def extract_examples(text):
    """Return all fenced ```mojo example blocks inside an `Examples:` section."""
    _, sections = parse_description(text)
    examples = sections.get('Examples', '')
    if not examples:
        return []
    return [textwrap.dedent(m.group(1)).strip() for m in _MOJO_FENCE.finditer(examples) if m.group(1).strip()]


def _has_examples(entry):
    if entry.get('kind') == 'function':
        return any(extract_examples(o.get('description', '')) for o in entry.get('overloads', []))
    return bool(extract_examples(entry.get('description', '')))


def _inline_html(text):
    """Escape text for HTML while turning inline `code` spans into <code>...</code>."""
    parts = text.split('`')
    if len(parts) % 2 == 0:
        return html.escape(text)
    out = []
    for idx, part in enumerate(parts):
        escaped = html.escape(part)
        out.append(f'<code>{escaped}</code>' if idx % 2 else escaped)
    return ''.join(out)


def _render_sections(sections, *, fallback_example=''):
    """Render Notes, Limitations, See also, and Examples blocks as Markdown lines."""
    out = []
    if sections.get('Notes'):
        out += ['**Notes**', '', sections['Notes'], '']
    if sections.get('Limitations'):
        out += ['!!! note "Limitations"', '', textwrap.indent(sections['Limitations'], '    '), '']
    if sections.get('See also'):
        out += ['**See also**', '', sections['See also'], '']
    if sections.get('Examples'):
        out += ['**Examples**', '', sections['Examples'], '']
    elif fallback_example:
        out += ['**Examples**', '', '```mojo', fallback_example, '```', '']
    return out


def documented(overload):
    return bool(overload['description'] or overload['raises_doc']
                or (overload['returns'] or {}).get('doc')
                or any(p['description'] for p in overload['parameters'])
                or any(a['description'] for a in overload['args']))


def primaries(overloads):
    """The overloads that carry full documentation, or the first."""
    chosen = [o for o in overloads if documented(o)]
    return chosen or overloads[:1]


def _escape_table(text):
    """Escape pipe characters outside inline code spans for Markdown tables."""
    text = ' '.join(text.split())
    parts = text.split('`')
    return '`'.join(part if i % 2 else part.replace('|', '\\|') for i, part in enumerate(parts))


def _signature_block(text):
    return ['<div class="api-signature" markdown="1">', '', '```mojo', text, '```', '', '</div>', '']


def _example_snippet(code):
    return ['```mojo', code, '```', '']


def _item(name, kind, description, note=''):
    label = ', '.join(part for part in (kind and f'`{kind}`', note) if part)
    return f'- **`{name}`**' + (f' ({label})' if label else '') + (f': {description}' if description else '')


def _parameter(p):
    return _item(('*' if p['variadic'] else '') + p['name'], public_type(p['type']), p['description'],
                 'inferred' if p['inferred'] else '')


def _argument(a):
    convention = a['convention'] if a['convention'] not in ('read', 'imm', 'var') else ''
    kind = public_type(a['type'])
    return _item(('*' if a['variadic'] else '') + a['name'], (convention + ' ' if convention else '') + kind,
                 a['description'])


def _typed(kind, description):
    kind = public_type(kind)
    return ': '.join(part for part in (kind and f'`{kind}`', description) if part)


def _list(title, items, describe):
    if not items:
        return []
    return [f'**{title}**', ''] + [describe(item) for item in items] + ['']


def _slug(text):
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def _clean_summary(full_name, raw_summary):
    if full_name in SUMMARY_OVERRIDES:
        return SUMMARY_OVERRIDES[full_name]
    # Remove redundant "choosing the family from the argument(s)" boilerplate in tables.
    s = raw_summary.strip()
    s = re.sub(r',?\s*choosing the family from the arguments?', '', s)
    return s


def _method_sort_key(name):
    if name == '__init__':
        return (0, '')
    if name in ('parse', 'from_json', 'from_bytes', 'from_native', 'from_dense', 'from_iterable', 'from_interval'):
        return (1, name)
    if name in ('to_string', 'to_json', 'to_bytes', 'to_native', 'to_native_exact', 'to_dense', 'to_list', 'write_to'):
        return (3, name)
    return (2, name)


_EXAMPLE_FALLBACK_ORDER = ('float', 'integer', 'complex', 'ball', 'rational')


def _inherited_example(api, package, name):
    """For root/batch math dispatchers without their own example, reuse the family docstring example."""
    if not api or package not in ('apn_mojo', 'batch'):
        return None, ''
    entries = api.get('entries', {})
    for owner in _EXAMPLE_FALLBACK_ORDER:
        candidate = entries.get(f'{owner}.{name}')
        if not candidate or candidate.get('kind') != 'function':
            continue
        for ov in candidate.get('overloads', []):
            _, sec = parse_description(ov.get('description', ''))
            if sec.get('Examples'):
                return owner, sec['Examples']
    return None, ''


def _row_detail_markdown(package, anchor_id, lead, overloads, *, sig_override=None, result_doc=None,
                         source='', inherited_example=None, page_of=None):
    """Build the expandable Markdown body for a table-row function or method."""
    body, sections = parse_description(lead.get('description', ''))
    if not sections.get('Examples') and inherited_example and inherited_example[1]:
        owner, ex_md = inherited_example
        sections = dict(sections)
        if page_of:
            ref_link = f'[`apn_mojo.{owner}.{anchor_id}`]({page_of(owner, anchor_id)})'
            sections['Examples'] = f'{ex_md}\n\n*Scalar example from {ref_link}; pass a `Batch` or `SparseBatch` to apply elementwise.*'
        else:
            sections['Examples'] = ex_md
    sig = sig_override or display_signature(lead['signature'])

    out = []
    out += _signature_block(sig)
    if body:
        out += [body, '']

    sig_params = set()
    m_head = re.match(r'def\s+`?\w+`?\[([^\]]+)\]', sig)
    if m_head:
        sig_params = {p.split(':', 1)[0].strip().lstrip('*') for p in m_head[1].split(',')}
    explicit_params = [
        p for p in lead.get('parameters', [])
        if not p['inferred'] and p['description'] and not _PRIVATE.search(p['name'])
        and (not sig_override or p['name'] in sig_params)
    ]
    out += _list('Parameters', explicit_params, _parameter)

    visible_args = [a for a in lead.get('args', []) if a['description'] and not a['name'].startswith('__')]
    out += _list('Arguments', visible_args, _argument)

    returns = lead.get('returns')
    if returns and returns['type'] not in ('', 'None') and (result_doc or returns.get('doc')):
        ret_type = '' if result_doc else public_type(returns['type'])
        out += ['**Returns**', '', _typed(ret_type, result_doc or returns['doc']), '']
    if lead.get('raises') and lead.get('raises_doc'):
        out += ['**Raises**', '', _typed(lead.get('error', ''), lead['raises_doc']), '']

    out += _render_sections(sections)

    if not sig_override and len(overloads) > 1:
        seen = {sig}
        rest = []
        for o in overloads:
            cs = display_signature(o['signature'])
            if cs not in seen:
                seen.add(cs)
                rest.append((cs, o['summary']))
        if rest:
            out += ['**Additional overloads**', '']
            for cs, sdoc in rest:
                out += [f'{sdoc}', '', '```mojo', cs, '```', '']

    meta = [f'[Permalink](#{anchor_id})']
    if source:
        meta.append(source)
    out += [f'<p class="api-row-meta" markdown="span">{" · ".join(meta)}</p>', '']
    return out


def _has_row_details(lead, overloads):
    body, sections = parse_description(lead.get('description', ''))
    if body or sections:
        return True
    if any(a['description'] for a in lead.get('args', [])):
        return True
    if lead.get('returns') and lead['returns'].get('doc'):
        return True
    if lead.get('raises') and lead.get('raises_doc'):
        return True
    return len(overloads) > 1


def _row_html(anchor_id, display_name, sig_cells, summary, *, has_example=False,
              extra_overloads=0, detail_lines=None, search_text=''):
    """Render one scannable 3-column API row (expandable `<details>` when details exist)."""
    badge = '<span class="api-badge" title="Includes usage example">example</span>' if has_example else ''
    ov_note = (f' <span class="api-ov-count">(+{extra_overloads} overload'
               f'{"s" if extra_overloads > 1 else ""})</span>') if extra_overloads else ''
    sig_html = ' <span class="api-or">or</span> '.join(f'<code>{html.escape(c)}</code>' for c in sig_cells)
    summary_html = _inline_html(' '.join(summary.split())) + ov_note
    search_attr = html.escape((search_text or f'{display_name} {summary}').lower())
    name_attr = html.escape(display_name.lower())

    if detail_lines:
        return [
            f'<details class="api-row" id="{html.escape(anchor_id)}" data-api-item data-api-name="{name_attr}" data-api-search="{search_attr}" markdown="1">',
            f'<summary class="api-row-summary">'
            f'<span class="api-col-name"><code>{html.escape(display_name)}</code>{badge}</span>'
            f'<span class="api-col-sig">{sig_html}</span>'
            f'<span class="api-col-desc">{summary_html}</span>'
            f'</summary>',
            '<div class="api-row-body" markdown="1">',
            '',
            *detail_lines,
            '</div>',
            '</details>',
        ]
    return [
        f'<div class="api-row api-row-flat" id="{html.escape(anchor_id)}" data-api-item data-api-name="{name_attr}" data-api-search="{search_attr}">',
        f'<div class="api-row-summary">'
        f'<span class="api-col-name"><code>{html.escape(display_name)}</code>{badge}</span>'
        f'<span class="api-col-sig">{sig_html}</span>'
        f'<span class="api-col-desc">{summary_html}</span>'
        f'</div>',
        '</div>',
    ]


def _type_markdown(package, name, entry, source=''):
    """Render a struct, enum, or trait with scannable tables and expandable method details."""
    full_name = f'{package}.{name}'
    body, sections = parse_description(entry['description'])
    search_terms = [name, entry['summary'], *entry.get('methods', {}).keys(),
                    *(c['name'] for c in entry.get('cases', [])),
                    *(f['name'] for f in entry.get('fields', []))]
    search_attr = html.escape(' '.join(search_terms).lower())

    out = [
        f'<section class="api-entry" data-api-section data-api-name="{html.escape(name.lower())}" data-api-search="{search_attr}" markdown="1">',
        '',
        f'### `{name}` {{ #{name} .api-name }}',
        '',
    ]
    if source:
        out += [f'<p class="api-source" markdown="span">{source}</p>', '']
    out += [entry['summary'], '']
    if body:
        out += [body, '']
    out += _render_sections(sections)

    # Show cleaned declaration only when it adds information (parameters or traits).
    public_traits = [t for t in entry.get('traits', []) if not t.startswith('_')]
    if entry.get('parameters') or entry['kind'] == 'trait':
        out += _signature_block(display_signature(entry['signature']))
    if entry.get('parameters'):
        out += _list('Type parameters', entry['parameters'], _parameter)

    # Enum cases table
    if entry.get('cases'):
        out += ['| Case | Meaning |', '|---|---|']
        for c in entry['cases']:
            out.append(f'| `{name}.{c["name"]}` | {_escape_table(c["description"])} |')
        out.append('')

    # Struct fields table
    if entry.get('fields'):
        out += ['| Field | Type | Description |', '|---|---|---|']
        for f in entry['fields']:
            ftype = public_type(f['type'])
            out.append(f'| `{f["name"]}` | {f"`{ftype}`" if ftype else "—"} | {_escape_table(f["description"])} |')
        out.append('')

    # Meaningful constants/aliases (excluding internal iterator/element plumbing)
    aliases = [a for a in entry.get('aliases', []) if a['name'] not in _INTERNAL_ALIASES]
    if aliases:
        title = 'Associated aliases' if entry['kind'] == 'trait' else 'Constants'
        out += [f'**{title}**', '', '| Name | Description |', '|---|---|']
        for a in aliases:
            out.append(f'| `{name}.{a["name"]}` | {_escape_table(a["description"])} |')
        out.append('')

    # Expandable methods table
    methods = entry.get('methods', {})
    if methods:
        out += [
            '<div class="api-table" data-api-table markdown="1">',
            '<div class="api-table-head">'
            '<span>Method</span><span>Signature</span><span>Description</span>'
            '</div>',
        ]
        for mname in sorted(methods, key=_method_sort_key):
            ovs = methods[mname]
            lead = primaries(ovs)[0]
            sig = compact_signature(lead['signature'])
            summary = lead['summary']
            extra = len(ovs) - 1
            anchor_id = f'{name}.{mname}'
            has_ex = any(extract_examples(o.get('description', '')) for o in ovs)
            detail = _row_detail_markdown(package, anchor_id, lead, ovs) if _has_row_details(lead, ovs) else None
            out += _row_html(
                anchor_id, mname, [sig], summary,
                has_example=has_ex,
                extra_overloads=extra,
                detail_lines=detail,
                search_text=f'{name} {name}.{mname} {mname} {summary}',
            )
        out += ['</div>', '']

    if public_traits:
        out += [f'<p class="api-traits">Implements: {", ".join(f"<code>{html.escape(t)}</code>" for t in public_traits)}</p>', '']
    out += ['</section>', '']
    return out


def _call_forms(full_name, name, overloads):
    """Keep distinct call forms when collapsing the type-specific overloads."""
    if full_name in ('batch.sum', 'apn_mojo.sum_sequential', 'apn_mojo.sum_tree'):
        # Keep distinct combinations of keywords. Only the flat form accepts a context.
        labels = {'context': 'context: Context', 'axis': 'axis: Axis', 'keepdims': 'keepdims: Bool = False'}
        forms = []
        for ov in overloads:
            keys = [arg['name'] for arg in ov['args'][1:]]
            args = ['values: BatchLike']
            if keys:
                args.extend(['*', *(labels[k] for k in keys)])
            result = 'BatchLike' if 'axis' in keys else 'Scalar'
            forms.append(f"def {name}({', '.join(args)}) raises -> {result}")
        return '\n'.join(dict.fromkeys(forms)), (
            'A scalar for the whole batch. With `axis`, the result is a dense or sparse batch '
            'matching the input storage, with one total per lane.'
        )
    if full_name == 'batch.sparse_map':
        kinds = dict.fromkeys(ov['returns']['type'] for ov in overloads)
        override = ('def sparse_map[f](source: SparseBatch[T], *, context=...) raises\n'
                    '    -> ' + ' | '.join(kinds))
        return override, ('A numeric callback gives one sparse batch, a pair gives two independently '
                          'compressed batches, and a Boolean callback gives a sparse mask.')
    return SIGNATURE_OVERRIDES.get(full_name), None


def _detailed_function_markdown(package, name, entry, source=''):
    """Explain each distinct way to call a featured function."""
    full_name = f'{package}.{name}'
    overloads = entry['overloads']
    lead = primaries(overloads)[0]
    override, result_doc = _call_forms(full_name, name, overloads)
    sig = override or display_signature(lead['signature'])
    summary = _clean_summary(full_name, lead['summary'])
    body, sections = parse_description(lead['description'])
    search_attr = html.escape(f'{name} {summary}'.lower())

    out = [
        f'<section class="api-entry" data-api-section data-api-name="{html.escape(name.lower())}" data-api-search="{search_attr}" markdown="1">',
        '',
        f'### `{name}` {{ #{name} .api-name }}',
        '',
    ]
    if source:
        out += [f'<p class="api-source" markdown="span">{source}</p>', '']
    out += _signature_block(sig)
    out += [summary, '']
    if body:
        out += [body, '']

    # Only list explicit (non-inferred) compile-time parameters that appear in the displayed signature.
    sig_params = set()
    m_head = re.match(r'def\s+`?\w+`?\[([^\]]+)\]', sig)
    if m_head:
        sig_params = {p.split(':', 1)[0].strip().lstrip('*') for p in m_head[1].split(',')}
    explicit_params = [
        p for p in lead['parameters']
        if not p['inferred'] and p['description'] and not _PRIVATE.search(p['name'])
        and (not override or p['name'] in sig_params or ('f' in sig_params and p['name'] == 'function'))
    ]
    out += _list('Parameters', explicit_params, _parameter)
    visible_args = [a for a in lead['args'] if a['description'] and not a['name'].startswith('__')]
    out += _list('Arguments', visible_args, _argument)

    returns = lead['returns']
    if returns and returns['type'] not in ('', 'None') and returns['doc']:
        if result_doc:
            ret_type = ''
        elif override and '->' in sig:
            ret_type = sig.rsplit('->', 1)[1].strip()
        else:
            ret_type = public_type(returns['type'])
        out += ['**Returns**', '', _typed(ret_type, result_doc or returns['doc']), '']
    if lead['raises'] and lead['raises_doc']:
        out += ['**Raises**', '', _typed(lead['error'], lead['raises_doc']), '']

    out += _render_sections(sections)

    # Show additional overloads only when there are distinct meaningful user forms (not 15 internal vmap dispatchers).
    if not override and len(overloads) > 1:
        seen = {sig}
        rest = []
        for o in overloads:
            cs = display_signature(o['signature'])
            if cs not in seen:
                seen.add(cs)
                rest.append((cs, o['summary']))
        if rest:
            out += [f'<details class="api-overloads"><summary>{len(rest)} additional overload{"s" if len(rest) > 1 else ""}</summary>']
            for cs, sdoc in rest:
                out.append(f'<p>{_inline_html(sdoc)}</p><pre><code>{html.escape(cs)}</code></pre>')
            out += ['</details>', '']
    out += ['</section>', '']
    return out


def _function_table_calls(package, name, entry):
    full_name = f'{package}.{name}'
    overloads = entry['overloads']
    lead = primaries(overloads)[0]
    if package in ('batch', 'apn_mojo') and name in _MATH_CALLS:
        return _math_signatures(name, overloads)
    if entry['provider'] == 'batch/statistics':
        options = dict(axis='axis', keepdims='keepdims=False', ddof='ddof=0', context='context=None')
        calls = []
        for ov in overloads:
            keywords = [options[arg['name']] for arg in ov['args'][1:]]
            calls.append(f"{name}(values, *, {', '.join(keywords)})")
        return calls
    if full_name in TABLE_SIGNATURE_OVERRIDES:
        return [TABLE_SIGNATURE_OVERRIDES[full_name]]
    sig = compact_signature(lead['signature'])
    if package == 'apn_mojo' and len(overloads) > 1:
        sig = re.sub(r':\s*[^,)=]+', '', sig)
        sig = re.sub(r'\s*raises\b.*$', '', sig)
        sig = re.sub(r'\s*->.*$', '', sig)
    return [sig]


def _function_table_row(package, name, entry, source='', *, api=None, page_of=None):
    full_name = f'{package}.{name}'
    overloads = entry['overloads']
    lead = primaries(overloads)[0]
    calls = _function_table_calls(package, name, entry)
    summary = _clean_summary(full_name, lead['summary'])
    own_ex = _has_examples(entry)
    inherited = (None, '') if own_ex else _inherited_example(api, package, name)
    has_ex = own_ex or bool(inherited[1])
    # For multi-family root/batch dispatchers, show the clean conceptual call form(s)
    # instead of dumping 8 nearly identical overloads inside the drawer.
    is_dispatcher = package in ('apn_mojo', 'batch') and (name in _MATH_CALLS or len(overloads) > 1)
    sig_override = '\n'.join(f'def {c}' for c in calls) if is_dispatcher else None
    detail = _row_detail_markdown(
        package, name, lead, overloads,
        sig_override=sig_override,
        source=source,
        inherited_example=inherited,
        page_of=page_of,
    ) if (_has_row_details(lead, overloads) or has_ex) else None
    return _row_html(
        name, name, calls, summary,
        has_example=has_ex,
        detail_lines=detail,
        search_text=f'{package} {name} {summary}',
    )


def build_symbol_index(api, reference_map):
    """Build a flat JSON-serializable lookup index of every public type, method, and function."""
    items = []
    for full, entry in sorted(api['entries'].items()):
        package, name = full.split('.', 1)
        page_url = reference_map[package].removesuffix('.md') + '/'
        if page_url == 'reference/index/':
            page_url = 'reference/'
        if entry['kind'] == 'function':
            overloads = entry['overloads']
            lead = primaries(overloads)[0]
            override, _ = _call_forms(full, name, overloads)
            if override:
                sig = ' '.join(override.splitlines()[0].removeprefix('def ').split())
            else:
                sig = _function_table_calls(package, name, entry)[0]
            items.append(dict(
                name=name,
                qualified=f'{package}.{name}',
                package=package,
                kind='function',
                signature=sig,
                summary=_clean_summary(full, lead['summary']),
                url=f'{page_url}#{name}',
                hasExample=_has_examples(entry) or bool(_inherited_example(api, package, name)[1]),
            ))
            continue
        items.append(dict(
            name=name,
            qualified=f'{package}.{name}',
            package=package,
            kind=entry['kind'],
            signature=display_signature(entry['signature']).splitlines()[0],
            summary=entry['summary'],
            url=f'{page_url}#{name}',
            hasExample=_has_examples(entry),
        ))
        for mname, movs in sorted(entry.get('methods', {}).items(), key=lambda kv: _method_sort_key(kv[0])):
            lead = primaries(movs)[0]
            items.append(dict(
                name=f'{name}.{mname}',
                qualified=f'{package}.{name}.{mname}',
                package=package,
                kind='method',
                signature=compact_signature(lead['signature']),
                summary=lead['summary'],
                url=f'{page_url}#{name}.{mname}',
                hasExample=any(extract_examples(o.get('description', '')) for o in movs),
            ))
    return items


def package_markdown(package, api, page_of, source_of=None):
    """Render a package's structured API reference: types first, then flagship functions, then task tables."""
    entries = {full.split('.', 1)[1]: entry for full, entry in api['entries'].items()
               if full.split('.', 1)[0] == package}

    pkg_label = 'apn_mojo' if package == 'apn_mojo' else f'apn_mojo.{package}'
    out = [
        '<div class="api-toolbar" data-api-toolbar>',
        f'<input type="search" class="api-filter" placeholder="Filter symbols in {html.escape(pkg_label)}…" '
        f'aria-label="Filter symbols in {html.escape(pkg_label)}" autocomplete="off">',
        '<span class="api-filter-count" aria-live="polite"></span>',
        '<button type="button" class="api-toggle-all" data-expanded="false">Expand all details</button>',
        '</div>',
        '',
    ]

    # 1. Core types (structs, enums, traits, aliases) in logical order.
    type_names = [n for n, e in entries.items() if e['kind'] != 'function']
    if type_names:
        order = TYPE_ORDER.get(package, [])
        ordered_types = [n for n in order if n in type_names] + sorted(n for n in type_names if n not in order)
        out += ['## Core types { #api-types }', '']
        for name in ordered_types:
            entry = entries[name]
            source = f'Source: [`apn_mojo/{entry["provider"]}.mojo`]({source_of(entry["provider"])})' if source_of else ''
            out += _type_markdown(package, name, entry, source)

    # 2. Flagship / detailed functions.
    func_names = {n for n, e in entries.items() if e['kind'] == 'function'}
    detailed = [n for n in DETAILED_FUNCTIONS.get(package, []) if n in func_names]
    if detailed:
        out += ['## Key functions { #api-key-functions }', '']
        for name in detailed:
            entry = entries[name]
            source = f'Source: [`apn_mojo/{entry["provider"]}.mojo`]({source_of(entry["provider"])})' if source_of else ''
            out += _detailed_function_markdown(package, name, entry, source)

    # 3. Task-grouped function tables.
    remaining = set(func_names) - set(detailed)
    if remaining:
        out += ['## Function reference { #api-functions }', '',
                'Click any function row to expand its full signature, arguments, and usage example.', '']
        groups = list(FUNCTION_GROUPS.get(package, []))
        covered = set()
        for title, intro, names in groups:
            present = [n for n in names if n in remaining]
            if not present:
                continue
            covered.update(present)
            out += [f'<section class="api-group" data-api-group markdown="1">', '',
                    f'### {title} {{ #api-{_slug(title)} }}', '']
            if intro:
                out += [intro, '']
            out += [
                '<div class="api-table" data-api-table markdown="1">',
                '<div class="api-table-head">'
                '<span>Function</span><span>Signature</span><span>What it does</span>'
                '</div>',
            ]
            for name in present:
                entry = entries[name]
                source = f'Source: [`apn_mojo/{entry["provider"]}.mojo`]({source_of(entry["provider"])})' if source_of else ''
                out += _function_table_row(package, name, entry, source, api=api, page_of=page_of)
            out += ['</div>', '', '</section>', '']

        leftover = sorted(remaining - covered)
        if leftover:
            out += ['<section class="api-group" data-api-group markdown="1">', '',
                    '### Other functions { #api-other-functions }', '',
                    '<div class="api-table" data-api-table markdown="1">',
                    '<div class="api-table-head">'
                    '<span>Function</span><span>Signature</span><span>What it does</span>'
                    '</div>']
            for name in leftover:
                entry = entries[name]
                source = f'Source: [`apn_mojo/{entry["provider"]}.mojo`]({source_of(entry["provider"])})' if source_of else ''
                out += _function_table_row(package, name, entry, source, api=api, page_of=page_of)
            out += ['</div>', '', '</section>', '']

    return '\n'.join(out)

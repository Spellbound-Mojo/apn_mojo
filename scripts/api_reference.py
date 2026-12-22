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

WIDTH = 80
SECTIONS = ('Limitations',)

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
    'apn_mojo.sum_sequential': (
        'def sum_sequential(\n'
        '    values: BatchLike,\n'
        '    *,\n'
        '    axis: Optional[Axis] = None,\n'
        '    keepdims: Bool = False,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> BatchOrScalar'
    ),
    'apn_mojo.sum_tree': (
        'def sum_tree(\n'
        '    values: BatchLike,\n'
        '    *,\n'
        '    axis: Optional[Axis] = None,\n'
        '    keepdims: Bool = False,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> BatchOrScalar'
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
    'batch.sparse_map': (
        'def sparse_map[f](\n'
        '    source: SparseBatch[T],\n'
        '    *,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> SparseBatch[R] | SparseMask'
    ),
    'batch.where': 'def where(condition: Mask, a: BatchOrScalar, b: BatchOrScalar) raises -> Batch[T]',
    'batch.sum': (
        'def sum(\n'
        '    values: BatchLike,\n'
        '    *,\n'
        '    axis: Optional[Axis] = None,\n'
        '    keepdims: Bool = False,\n'
        '    context: Optional[Context] = None,\n'
        ') raises -> BatchOrScalar'
    ),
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

# Compact call signatures for root/batch dispatch tables (avoiding 12-overload walls).
TABLE_SIGNATURE_OVERRIDES = {
    'apn_mojo.abs': 'abs(value, *, context=None)',
    'apn_mojo.add': 'add(left, right, *, context=None)',
    'apn_mojo.subtract': 'subtract(left, right, *, context=None)',
    'apn_mojo.multiply': 'multiply(left, right, *, context=None)',
    'apn_mojo.divide': 'divide(left, right, *, context=None)',
    'apn_mojo.reciprocal': 'reciprocal(value, *, context=None)',
    'apn_mojo.minimum': 'minimum(left, right, *, context=None)',
    'apn_mojo.maximum': 'maximum(left, right, *, context=None)',
    'apn_mojo.clip': 'clip(value, a_min, a_max, *, context=None)',
    'apn_mojo.floor': 'floor(value)',
    'apn_mojo.ceil': 'ceil(value)',
    'apn_mojo.trunc': 'trunc(value)',
    'apn_mojo.round': 'round(value)',
    'apn_mojo.comb': 'comb(N, k, *, repetition=False)',
    'apn_mojo.pow': 'pow(base, exponent, *, context=None)',
    'apn_mojo.pow_int': 'pow_int(value, exponent, *, context=None)',
    'apn_mojo.rootn': 'rootn(value, n, *, context=None)',
    'apn_mojo.atan2': 'atan2(y, x, *, context=None)',
    'apn_mojo.beta': 'beta(a, b, *, context=None)',
    'apn_mojo.betaln': 'betaln(a, b, *, context=None)',
    'apn_mojo.poch': 'poch(z, m, *, context=None)',
    'apn_mojo.polygamma': 'polygamma(n, x, *, context=None)',
    'apn_mojo.gammainc': 'gammainc(a, x, *, context=None)',
    'apn_mojo.gammaincc': 'gammaincc(a, x, *, context=None)',
    'apn_mojo.betainc': 'betainc(a, b, x, *, context=None)',
    'apn_mojo.hyp1f1': 'hyp1f1(a, b, x, *, context=None)',
    'apn_mojo.hyp2f1': 'hyp2f1(a, b, c, x, *, context=None)',
    'apn_mojo.lambertw': 'lambertw(value, k=0, *, context=None)',
    'apn_mojo.zeta': 'zeta(x, q=1, *, context=None)',
    'apn_mojo.stable_hash': 'stable_hash(x) -> UInt64',
    'apn_mojo.conjugate': 'conjugate(value)',
    'apn_mojo.real': 'real(value)',
    'apn_mojo.imag': 'imag(value)',
    'apn_mojo.angle': 'angle(value, *, context=None)',
    'batch.add': 'add(left, right, *, context=None)',
    'batch.subtract': 'subtract(left, right, *, context=None)',
    'batch.multiply': 'multiply(left, right, *, context=None)',
    'batch.divide': 'divide(left, right, *, context=None)',
    'batch.reciprocal': 'reciprocal(value, *, context=None)',
    'batch.minimum': 'minimum(left, right, *, context=None)',
    'batch.maximum': 'maximum(left, right, *, context=None)',
    'batch.clip': 'clip(value, a_min, a_max, *, context=None)',
    'batch.abs': 'abs(value, *, context=None)',
    'batch.pow': 'pow(base, exponent, *, context=None)',
    'batch.pow_int': 'pow_int(value, exponent, *, context=None)',
    'batch.rootn': 'rootn(value, n, *, context=None)',
    'batch.zeta': 'zeta(x, q=1, *, context=None)',
    'batch.lambertw': 'lambertw(value, k=0, *, context=None)',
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

# Short illustrative Mojo snippets for flagship types (rendered inside generated reference).
TYPE_EXAMPLES = {
    'integer.Integer': (
        'var big = Integer(2) ** 100\n'
        'var exact_fraction = Integer(7) / 3    # Rational 7/3\n'
        'var floor_quotient = Integer(7) // 3   # Integer 2'
    ),
    'rational.Rational': (
        'var tenth = Rational("0.1")            # Exact 1/10\n'
        'var total = tenth + Rational(2, 5)     # Exact 1/2'
    ),
    'float.Float': (
        'var ctx = ArithmeticContext(format=FloatFormat(256))\n'
        'var x = Float("0.1", context=ctx)\n'
        'var root = sqrt(x, context=ctx)'
    ),
    'float.FloatFormat': (
        'var f256 = FloatFormat(256)            # 256-bit significand\n'
        'var f64 = FloatFormat.binary64()       # 53-bit significand, IEEE binary64 range'
    ),
    'float.ArithmeticContext': (
        'var ctx = ArithmeticContext(\n'
        '    format=FloatFormat(128),\n'
        '    rounding=RoundingMode.toward_zero,\n'
        '    trap_divide_by_zero=True,\n'
        ')'
    ),
    'complex.Complex': (
        'var z = Complex("3-4j")\n'
        'var w = z * Complex(1, 2)              # Each component rounded once'
    ),
    'exact_complex.ExactComplex': (
        'var z = ExactComplex(Rational(1, 2), Rational(3, 4))\n'
        'var root = sqrt_exact(ExactComplex(3, 4))  # Optional(2 + i)'
    ),
    'ball.Ball': (
        'var width = Ball(3, Rational(1, 8))    # [3 +/- 0.125]\n'
        'var area = width * width               # Encloses every possible area'
    ),
    'complex_ball.ComplexBall': (
        'var rect = ComplexBall(Ball(3, Rational(1, 8)), Ball(4, Rational(1, 8)))\n'
        'var mag = complex_ball.abs(rect)       # Real Ball enclosing |rect|'
    ),
    'batch.Batch': (
        'var xs = Batch[Integer]([1, 4, 9, 16])\n'
        'var big = xs[xs > 5]                   # Select matching elements'
    ),
    'batch.SparseBatch': (
        'var sp = SparseBatch[Float].from_dense(xs, fill=Float(0))\n'
        'var shifted = exp(value=sp)            # Fill 0 becomes fill 1'
    ),
    'common.ConversionLimits': (
        'var limits = ConversionLimits(max_input_bytes=1024, max_digits=200)\n'
        'var n = Integer.parse(text, limits=limits)'
    ),
}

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
         ['prod', 'min', 'max', 'argmin', 'argmax', 'cumsum', 'cumprod']),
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


def split_description(text):
    """The free text and the indented `Limitations:` block of a docstring description."""
    body, limits, current = [], [], None
    for line in text.splitlines():
        if line.strip() in (s + ':' for s in SECTIONS):
            current = limits
            continue
        if current is limits and line and not line.startswith((' ', '\t')):
            current = None
        (limits if current is limits else body).append(line)
    return '\n'.join(body).strip(), textwrap.dedent('\n'.join(limits)).strip()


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


def _type_markdown(package, name, entry, source=''):
    """Render a struct, enum, or trait with scannable tables and collapsed overloads."""
    full_name = f'{package}.{name}'
    description, limits = split_description(entry['description'])
    out = [f'### `{name}` {{ #{name} .api-name }}', '']
    if source:
        out += [f'<p class="api-source" markdown="span">{source}</p>', '']
    out += [entry['summary'], '']
    if description:
        out += [description, '']
    if limits:
        out += ['!!! note "Limitations"', '', textwrap.indent(limits, '    '), '']

    if full_name in TYPE_EXAMPLES:
        out += _example_snippet(TYPE_EXAMPLES[full_name])

    # Show cleaned declaration only when it adds information (parameters or public traits).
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

    # Compact methods table
    methods = entry.get('methods', {})
    if methods:
        out += ['| Method | Signature | Description |', '|---|---|---|']
        overloaded_blocks = []
        for mname in sorted(methods, key=_method_sort_key):
            ovs = methods[mname]
            lead = primaries(ovs)[0]
            sig = compact_signature(lead['signature'])
            summary = _escape_table(lead['summary'])
            extra = len(ovs) - 1
            badge = f' *(+{extra} overload{"s" if extra > 1 else ""})*' if extra else ''
            anchor = f'<span id="{name}.{mname}" class="api-anchor"></span>'
            out.append(f'| {anchor}`{mname}` | `{_escape_table(sig)}` | {summary}{badge} |')
            if extra:
                # Deduplicate cleaned overload signatures for the collapsed details panel.
                seen = set()
                sigs = []
                for o in ovs:
                    cs = display_signature(o['signature'])
                    if cs not in seen:
                        seen.add(cs)
                        sigs.append((cs, o['summary']))
                if len(sigs) > 1:
                    overloaded_blocks.append((mname, sigs))
        out.append('')
        if overloaded_blocks:
            total = sum(len(sigs) for _, sigs in overloaded_blocks)
            out += [f'<details class="api-overloads"><summary>All overloaded signatures on <code>{html.escape(name)}</code> ({total} signatures)</summary>']
            for mname, sigs in overloaded_blocks:
                for cs, sdoc in sigs:
                    out.append(f'<p>{html.escape(sdoc)}</p><pre><code>{html.escape(cs)}</code></pre>')
            out += ['</details>', '']

    if public_traits:
        out += [f'<p class="api-traits">Implements: {", ".join(f"<code>{html.escape(t)}</code>" for t in public_traits)}</p>', '']
    return out


def _detailed_function_markdown(package, name, entry, source=''):
    """Render a flagship/complex function with a single clean signature and clear explanation."""
    full_name = f'{package}.{name}'
    overloads = entry['overloads']
    lead = primaries(overloads)[0]
    sig = SIGNATURE_OVERRIDES.get(full_name, display_signature(lead['signature']))
    summary = _clean_summary(full_name, lead['summary'])
    description, limits = split_description(lead['description'])

    out = [f'### `{name}` {{ #{name} .api-name }}', '']
    if source:
        out += [f'<p class="api-source" markdown="span">{source}</p>', '']
    out += _signature_block(sig)
    out += [summary, '']
    if description:
        out += [description, '']
    if limits:
        out += ['!!! note "Limitations"', '', textwrap.indent(limits, '    '), '']

    # Only list explicit (non-inferred) compile-time parameters that appear in the displayed signature.
    sig_params = set()
    m_head = re.match(r'def\s+`?\w+`?\[([^\]]+)\]', sig)
    if m_head:
        sig_params = {p.split(':', 1)[0].strip().lstrip('*') for p in m_head[1].split(',')}
    explicit_params = [
        p for p in lead['parameters']
        if not p['inferred'] and p['description'] and not _PRIVATE.search(p['name'])
        and (full_name not in SIGNATURE_OVERRIDES or p['name'] in sig_params or ('f' in sig_params and p['name'] == 'function'))
    ]
    out += _list('Parameters', explicit_params, _parameter)
    visible_args = [a for a in lead['args'] if a['description'] and not a['name'].startswith('__')]
    out += _list('Arguments', visible_args, _argument)

    returns = lead['returns']
    if returns and returns['type'] not in ('', 'None') and returns['doc']:
        if full_name in SIGNATURE_OVERRIDES and '->' in sig:
            ret_type = sig.rsplit('->', 1)[1].strip()
        else:
            ret_type = public_type(returns['type'])
        out += ['**Returns**', '', _typed(ret_type, returns['doc']), '']
    if lead['raises'] and lead['raises_doc']:
        out += ['**Raises**', '', _typed(lead['error'], lead['raises_doc']), '']

    # Show additional overloads only when there are distinct meaningful user forms (not 15 internal vmap dispatchers).
    if full_name not in SIGNATURE_OVERRIDES and len(overloads) > 1:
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
                out.append(f'<p>{html.escape(sdoc)}</p><pre><code>{html.escape(cs)}</code></pre>')
            out += ['</details>', '']
    return out


def _function_table_row(package, name, entry):
    full_name = f'{package}.{name}'
    overloads = entry['overloads']
    lead = primaries(overloads)[0]
    sig = TABLE_SIGNATURE_OVERRIDES.get(full_name)
    if not sig:
        sig = compact_signature(lead['signature'])
        if package == 'apn_mojo' and len(overloads) > 1:
            # Simplify root dispatchers like `sin(value: FloatLike, *, context: Optional[ArithmeticContext] = None) raises -> Float`
            # into clean family-agnostic call signatures `sin(value, *, context=None)`.
            sig = re.sub(r':\s*[^,)=]+', '', sig)
            sig = re.sub(r'\s*raises\b.*$', '', sig)
            sig = re.sub(r'\s*->.*$', '', sig)
    summary = _escape_table(_clean_summary(full_name, lead['summary']))
    anchor = f'<span id="{name}" class="api-anchor"></span>'
    return f'| {anchor}`{name}` | `{_escape_table(sig)}` | {summary} |'


def package_markdown(package, api, page_of, source_of=None):
    """Render a package's structured API reference: types first, then flagship functions, then task tables."""
    entries = {full.split('.', 1)[1]: entry for full, entry in api['entries'].items()
               if full.split('.', 1)[0] == package}

    out = []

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
        out += ['## Function reference { #api-functions }', '']
        groups = list(FUNCTION_GROUPS.get(package, []))
        covered = set()
        for title, intro, names in groups:
            present = [n for n in names if n in remaining]
            if not present:
                continue
            covered.update(present)
            out += [f'### {title} {{ #api-{_slug(title)} }}', '']
            if intro:
                out += [intro, '']
            out += ['| Function | Signature | What it does |', '|---|---|---|']
            for name in present:
                out.append(_function_table_row(package, name, entries[name]))
            out.append('')

        leftover = sorted(remaining - covered)
        if leftover:
            out += ['### Other functions { #api-other-functions }', '',
                    '| Function | Signature | What it does |', '|---|---|---|']
            for name in leftover:
                out.append(_function_table_row(package, name, entries[name]))
            out.append('')

    return '\n'.join(out)

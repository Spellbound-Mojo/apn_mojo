# Maintaining mathematical functions

The public Mojo wrappers are checked into `src/apn_mojo`. Consumers need
only the Mojo package. The generator owns the signatures, root forwarding
calls and family selection in the marked sections of `common/functions.mojo`
and `batch/functions.mojo`. It also updates both packages’ public imports.
The Mojo files own the docstrings and the typed family selection rules.
[arity.py](arity.py) emits the two-, three- and four-operand bindings to the
shared dense and sparse mappers. The generator does not read a previous
release or the API inventory.

For a rounded unary function such as `sin`, implement the family kernels and
import them under the usual private names in both modules. Add a record like
`Unary("sin", REAL_COMPLEX)` in [catalog.py](catalog.py). Use `REAL` for a
real-only function and provide two output labels for a pair. For multi-input
functions use `Function` with the mapped operands in scalar order. Record
non-broadcast controls separately. For example, `Control("n", "Int")` is
positional and `Control("k", "Int", "0")` specifies a keyword with a default.
A boolean control can select an alternate scalar kernel, as in `comb`.
The family and policy determine the context type.

1. Run `python3 scripts/math_api/generate.py` with Python 3.10 or later. New
   declarations receive draft docstrings in the generated Mojo sections.
   Replace each draft with the operation's public documentation. The
   `--check` mode rejects any drafts left over. Root batch summaries are
   automatic. When changing an existing signature, move its docstring to
   the new declaration before regeneration to preserve the original prose.
2. Exercise the operation in the dense and sparse tests. Add coverage for
   negative calls where relevant. The root test driver reuses the explicit
   batch suites, so their coverage must include each catalog name. Add a
   known result to [root_tests.py](root_tests.py) when introducing a new
   arity or promotion rule. It exercises each operand position separately.
3. Inspect the export changes from `python3 scripts/export_contract.py` before
   replacing `docs/public-exports.json` with its output. Regenerate
   `docs/api.json` with `pixi run --locked python3 scripts/api_docs.py`.
4. Run `pixi run --locked bash experiments/unified_math/check.sh` on Linux,
   `pixi run --locked test`, `pixi run --locked docs-test` and
   `pixi run --locked -e docs docs-check`. The focused script includes
   `generate.py --check`, the catalog tests and compile-failure diagnostics.

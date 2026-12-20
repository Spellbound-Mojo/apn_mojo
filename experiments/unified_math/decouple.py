"""Second trial. Move three scalar adapters below both public entry points.

Run immediately after stage.py. Only the disposable build/unified tree is edited.
"""

import re
from stage import PKG

scalar_file = PKG / "common/functions.mojo"
batch_file = PKG / "batch/functions.mojo"
scalar = scalar_file.read_text()
batch = batch_file.read_text()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(old)
    return source.replace(old, new)


# Reuse the existing function types required by the mapper. Move their
# arithmetic from the root overloads so both layers can call them directly.
adapters = ['''"""Scalar forms shared by root dispatch and elementwise mapping."""

from ..integer.value import Integer
from ..integer.math import comb as _integer_comb
from ..float.value import Float
from ..float._arithmetic import _FloatArgument
from ..float.context import ArithmeticContext
from ..float.special import zeta as _float_zeta
from ..ball.value import Ball
from ..ball.context import BallContext
from ..ball.special import zeta as _ball_zeta''']
for name, formula, replacement in (
    ("_float_riemann", "_float_zeta(x, Integer(1), context=context)", "_float_riemann(x, context=context)"),
    ("_ball_riemann", "_ball_zeta(x, Integer(1), context=context)", "_ball_riemann(x, context=context)"),
    ("_comb_repeated", "_integer_comb(N + k - 1, k)", "_comb_repeated(N, k)"),
):
    match = re.search(rf"^def {name}\(.*\n    return _root_.*\n\n\n", batch, re.M)
    if not match:
        raise ValueError(name)
    adapters.append(match[0].splitlines()[0] + "\n    return " + formula)
    batch = replace_once(batch, match[0], "")
    scalar = replace_once(scalar, formula, replacement)

imports = " import _float_riemann, _ball_riemann, _comb_repeated"
batch = replace_once(batch, "from ..common.functions import zeta as _root_zeta, comb as _root_comb",
                     "from ..common._adapters" + imports)
scalar = replace_once(scalar, "from std.math import", "from ._adapters" + imports + "\nfrom std.math import")
if "_root_" in batch or "common.functions import" in batch:
    raise ValueError("Unexpected dependency on root dispatch")
(PKG / "common/_adapters.mojo").write_text("\n\n\n".join(adapters) + "\n")
batch_file.write_text(batch)
scalar_file.write_text(scalar)

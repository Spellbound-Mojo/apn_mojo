"""Exercise existing dense suites through the package root as well."""

import re
from catalog import contracts
from generate import ROOT

OUT = ROOT / "build/unified"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted({op.name for op in contracts()})
    pattern = re.compile(r"\bbatch\.(" + "|".join(names) + r")\(")
    seen = set()
    for suite in ("batch_math", "batch_promotions", "batch_functions"):
        test = (ROOT / f"tests/test_{suite}.mojo").read_text()
        seen.update(pattern.findall(test))
        rewritten, count = pattern.subn(r"unified.\1(", test)
        (OUT / f"test_root_{suite}.mojo").write_text(
            rewritten.replace("from std.testing", "import apn_mojo as unified\nfrom std.testing", 1)
        )
        print(suite, count, "root call sites")
    if seen != set(names):
        raise ValueError(f"Missing call sites for {sorted(set(names) - seen)}")

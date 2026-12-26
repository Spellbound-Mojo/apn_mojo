# Writing and maintaining the docs

All documentation for APN Mojo lives inside this website so nothing gets lost in
loose notes. Follow the shared Spellbound Mojo organizational documentation
policy in [`Spellbound-Mojo/skills/documentation`](https://github.com/Spellbound-Mojo/skills/tree/main/documentation)
for site layout, API references, 3-tier docstrings, and plain-English prose.

## Build and verify

Run documentation checks from the directory containing `pixi.toml`:

```sh
pixi run --locked -e docs docs-serve
pixi run --locked -e docs docs-check
pixi run --locked docs-test
```

- **`docs-serve`** previews the site locally with live reload.
- **`docs-check`** audits content contracts, API docstrings, policy lint rules
  (no internal jargon, no private type leaks, end-user-first nav order), builds
  MkDocs in `--strict` mode, and checks every local link, `#anchor`, HTML `id`,
  and search index entry.
- **`docs-test`** compiles every program in `docs/examples/` in one `--Werror`
  build and compares its output against `docs/examples.json`.

## Where things live

| Path | Purpose |
|---|---|
| `docs/content/` | Handwritten Markdown pages |
| `docs/examples/`, `docs/examples.json` | Verified standalone Mojo programs and recorded `stdout` |
| `docs/api.json`, `docs/public-exports.json` | Extracted source docstrings and reviewed public symbol inventory |
| `mkdocs.yml` | Navigation (end-user pages first; Architecture and Contributing last) |
| `docs/theme/`, `docs/hooks.py` | Custom theme, CSS, directive hooks, and source downloads |
| `scripts/api_docs.py`, `scripts/api_reference.py` | `mojo doc` extractor and human-readable API renderer |
| `scripts/docs_contract.py`, `scripts/check_docs.py` | Content, docstring, policy, link, and search audits |
| `scripts/verify_docs_examples.py` | Single-driver example compiler and output verifier |
| `scripts/verify_docstring_examples.py` | Single-driver compiler and `# =>` output verifier for docstring `Examples:` blocks |

## Directives

Include verified examples and generated API references using HTML-comment
directives:

```text
<!-- api: integer -->
<!-- example: docs/examples/first_integer.mojo -->
<!-- source: docs/examples/<file>.mojo -->
```

- **`api`** inserts the package's rendered reference (Core types first, then
  flagship functions, then task-grouped function tables). Always put the
  package overview, Quick lookup table, conventions, and runnable examples
  **above** the `api` directive.
- **`example`** embeds a verified program with its run command and recorded
  output.
- **`source`** embeds a verified non-runnable helper module from
  `docs/examples/`.

Never copy-paste standalone `def main()` Mojo code directly into Markdown pages
where it can drift from the compiler.

## Writing docstrings (3-tier standard)

API reference pages are generated from Mojo source docstrings via `mojo doc`.
Match exposition depth to the symbol's tier:

1. **Tier 1 (Core types & flagship functions):** Clear 1-line summary,
   behavioral contract (rounding, exactness, domain, edge cases), explicit
   `Parameters:`, `Args:`, `Returns:`, `Raises:`, `Limitations:` when
   applicable, and a concise `Examples:` block with a fenced ```` ```mojo ````
   snippet and `# => ...` expected outputs.
2. **Tier 2 (Standard math & helper kernels):** Crisp 1-line summary plus any
   non-obvious mathematical conventions (branch cuts, normalizations, pole/NaN
   rules) and a short `Examples:` snippet for commonly used kernels and methods.
   Skip tautological filler like `value: The value.` or `Returns: The result.`.
3. **Tier 3 (Overloads & dispatchers):** Put the canonical user-facing summary
   on the primary overload; secondary overloads need only a brief 1-line
   summary.

Never put internal spec codes (`Appendix E.11`, gate tags, `TODO`/`FIXME`) or
private compiler adapter names (`_FloatArgument`, `_BatchElement`, `Self.`) in
public docstrings.

After updating public docstrings or exports:

```sh
python3 scripts/export_contract.py        # if public exports changed
pixi run --locked python3 scripts/api_docs.py
pixi run --locked python3 scripts/verify_docstring_examples.py
pixi run --locked -e docs docs-check
```

## Adding an example

1. Add a self-contained `.mojo` file with `def main() raises:` under
   `docs/examples/`.
2. Record its expected `stdout` in `docs/examples.json`.
3. Embed it with `<!-- example: docs/examples/<name>.mojo -->` and add it to the
   [Example gallery](../examples/index.md).
4. Run `pixi run --locked docs-test` and `pixi run --locked -e docs docs-check`.

## Mathematics

Use `$x^2$` for inline math and `$$` on its own lines (with blank lines around
it) for displayed equations. MathJax renders them in the browser while keeping
code spans and fences literal.

<!-- example: docs/examples/first_integer.mojo -->

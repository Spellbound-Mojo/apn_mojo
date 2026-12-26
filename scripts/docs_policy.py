"""Enforce the Spellbound Mojo documentation and docstring policy in docs-check.

Mirrors the rules in Spellbound-Mojo/skills/documentation:
  - D2/D3/D4/D5 on extracted public docstrings in docs/api.json
  - S2/S3/S5 on user-facing Markdown pages and mkdocs.yml navigation order
  - S6/S7 on rendered API reference HTML (no leaked private adapters, compact TOCs)
"""
from __future__ import annotations

import re
from html import unescape
from pathlib import Path

FENCE = re.compile(r'(^```[^\n]*\n.*?^```[ \t]*$)', re.M | re.S)
INTERNAL_DIRS = frozenset({'architecture', 'theory', 'format', 'contributing', 'downloads'})

JARGON_PATTERNS = (
    (re.compile(r'\bAppendix\s+[A-Z](?:\.\d+)+\b'), 'internal appendix citation'),
    (re.compile(r'\bDefinition\s+[A-Z]-\d+[a-z]?\b'), 'internal definition code'),
    (re.compile(r'\bProposition\s+[A-Z]-\d+[a-z]?\b'), 'internal proposition code'),
    (re.compile(r'\((?:XG\d+|G\d+(?:[–-]G\d+)?|H-\d+[–-]H-\d+|F-\d+|P-\d+)\)'), 'internal spec/gate tag'),
    (re.compile(r'\b(?:TODO|FIXME|XXX|TBD)\b'), 'unfinished placeholder'),
)

PRIVATE_PATTERNS = (
    (re.compile(r'\*__disambiguate\b'), 'compiler disambiguation parameter'),
    (
        re.compile(
            r'(?<![\w./-])_(?:Float|Ball|Complex|Integer|Unary|Math|Reduce|Batch|'
            r'Tuple|Map|Lifted|Context|Format|Fold|Magnitude|Dot|Chosen|Clipped|'
            r'Arithmetic|WithContext|Pair|Triple|Quadruple|Stored|Mapped|Result|'
            r'Tensor|Exact|Axis|Dimensions|Shapes|ContextOwner)[A-Za-z0-9_]*\b'
        ),
        'private adapter/helper type',
    ),
)

FILLER_RETURN = re.compile(r'^(?:the\s+)?(?:result|value|output|return\s+value|answer)\.?$', re.I)
FILLER_RAISES = re.compile(r'^(?:error|an?\s+error|on\s+(?:an?\s+)?error|raises\s+on\s+error)\.?$', re.I)


def _is_tautological_arg(name: str, desc: str) -> bool:
    clean = re.sub(r'[`"\'.,:;!?]+', '', desc).strip().lower()
    words = clean.split()
    norm = name.lstrip('*').replace('_', ' ').lower()
    if clean in (norm, f'the {norm}', f'a {norm}', f'an {norm}', 'the value', 'value', 'the input', 'input', 'the argument', 'argument'):
        return True
    return len(words) <= 2 and norm in clean and words[0] in ('the', 'a', 'an', norm)


def _strip_fences(text: str) -> str:
    return ''.join(part if i % 2 == 0 else '' for i, part in enumerate(FENCE.split(text)))


def audit_docstrings(api: dict) -> list[str]:
    """Validate public docstrings in docs/api.json against D2/D3/D4/D5."""
    errors: list[str] = []

    def check(symbol: str, summary: str, description: str, args=(), ret_doc='', raises_doc=''):
        first = summary.strip().splitlines()[0].strip() if summary.strip() else ''
        if len(first) > 160:
            errors.append(f'[D2] {symbol}: summary line is {len(first)} chars (max 160)')
        prose = '\n'.join(filter(None, [summary, description, '\n'.join(d for _, d in args), ret_doc, raises_doc]))
        for pat, label in JARGON_PATTERNS:
            for m in pat.finditer(prose):
                errors.append(f'[D3] {symbol}: forbidden {label} `{m.group(0)}`')
        for pat, label in PRIVATE_PATTERNS:
            for m in pat.finditer(prose):
                errors.append(f'[D4] {symbol}: leaked {label} `{m.group(0)}`')
        for aname, adesc in args:
            if adesc and _is_tautological_arg(aname, adesc):
                errors.append(f'[D5] {symbol}: tautological argument doc `{aname}: {adesc}`')
        if ret_doc and FILLER_RETURN.match(ret_doc.strip()):
            errors.append(f'[D5] {symbol}: filler return doc `{ret_doc.strip()}`')
        if raises_doc and FILLER_RAISES.match(raises_doc.strip()):
            errors.append(f'[D5] {symbol}: filler raises doc `{raises_doc.strip()}`')

    for pkg, info in sorted(api.get('packages', {}).items()):
        check(f'package {pkg}', info.get('summary', ''), info.get('description', ''))

    def check_overloads(symbol: str, overloads: list[dict]):
        for idx, ov in enumerate(overloads):
            label = symbol if len(overloads) == 1 else f'{symbol}[{idx}]'
            args = [(a['name'], a.get('description', '')) for a in ov.get('args', [])]
            ret = (ov.get('returns') or {}).get('doc', '')
            check(label, ov.get('summary', ''), ov.get('description', ''), args, ret, ov.get('raises_doc', ''))

    for full, entry in sorted(api.get('entries', {}).items()):
        if entry['kind'] == 'function':
            check_overloads(full, entry.get('overloads', []))
        else:
            check(full, entry.get('summary', ''), entry.get('description', ''))
            for mname, movs in sorted(entry.get('methods', {}).items()):
                check_overloads(f'{full}.{mname}', movs)

    return errors


def audit_prose_and_nav(root: Path, content_dir: Path) -> list[str]:
    """Validate user-facing Markdown (S2/S3) and mkdocs.yml nav order (S5)."""
    errors: list[str] = []
    files = [(root / 'README.md', Path('README.md'))] if (root / 'README.md').is_file() else []
    files += [(p, p.relative_to(content_dir)) for p in sorted(content_dir.rglob('*.md'))]
    for path, rel in files:
        if any(part in INTERNAL_DIRS for part in rel.parts):
            continue
        prose = _strip_fences(path.read_text(encoding='utf-8'))
        for pat, label in JARGON_PATTERNS:
            for m in pat.finditer(prose):
                errors.append(f'[S2] {rel}: forbidden {label} `{m.group(0)}`')
        if 'reference' in rel.parts and rel.name != 'index.md':
            api_m = re.search(r'<!--\s*api:\s*[^>]+-->', prose)
            if api_m and len(prose[:api_m.start()].splitlines()) < 10 and len(prose[api_m.end():].splitlines()) > 25:
                errors.append(f'[S3] {rel}: key information buried below `<!-- api: ... -->`')

    mkdocs = root / 'mkdocs.yml'
    if mkdocs.is_file():
        in_nav, sections = False, []
        for line in mkdocs.read_text(encoding='utf-8').splitlines():
            if re.match(r'^nav:\s*$', line):
                in_nav = True
                continue
            if in_nav:
                if line and not line.startswith((' ', '\t', '-')):
                    break
                m = re.match(r'^\s{0,2}-\s+([^:]+):', line)
                if m:
                    sections.append(m.group(1).strip().strip('"\'').lower())
        pos = lambda ks: next((i for i, s in enumerate(sections) if any(k in s for k in ks)), None)
        arch, api = pos(('architecture',)), pos(('api reference', 'reference'))
        if arch is not None and api is not None and arch < api:
            errors.append('[S5] mkdocs.yml: Architecture appears above API reference')
    return errors


def _check_batch_calls(package: str, page: str) -> list[str]:
    """Check the actual code readers see after overloads and tables are rendered."""
    if package not in ('apn_mojo', 'batch'):
        return []
    errors = []
    code = [unescape(re.sub(r'<[^>]*>', '', block)).strip()
            for block in re.findall(r'<code>(.*?)</code>', page, re.S)]
    if not any(call.startswith('lambertw(value, *, k=0') for call in code):
        errors.append(f'{package}.lambertw must show k as keyword-only with default 0')
    sums = ('sum',) if package == 'batch' else ('sum_tree', 'sum_sequential')
    for name in sums:
        forms = {('axis:' in line, 'context:' in line)
                 for block in code for line in block.splitlines() if line.startswith(f'def {name}(')}
        if forms != {(False, False), (False, True), (True, False)}:
            errors.append(f'{package}.{name} must separate flat, explicit-context and axis calls')
    if package == 'batch':
        if not any(s.startswith('def sparse_map[') and 'Tuple[SparseBatch[R], SparseBatch[R]]' in s
                   and 'SparseMask' in s for s in code):
            errors.append('batch.sparse_map must include pair and mask results')
        if 'vmap[float.hyp2f1]()(a, b, c, x)' not in code:
            errors.append('Show the four-input vmap example in the batch reference')
    return errors


RAW_MARKDOWN_PATTERNS = (
    (re.compile(r'\*\*(?:Parameters|Arguments|Returns|Raises|Notes|See also|Examples|Additional overloads)\*\*'),
     'unrendered Markdown heading'),
    (re.compile(r'\[Permalink\]\(#[^)]+\)'), 'unrendered permalink Markdown'),
    (re.compile(r'(?m)^\s*!!!\s+\w+'), 'unrendered Markdown admonition'),
    (re.compile(r'```[a-zA-Z0-9_-]*'), 'unrendered Markdown code fence'),
)


def audit_rendered_api(site_dir: Path, max_toc_items: int = 45) -> list[str]:
    """Validate rendered API HTML for leaked private types (S6), compact TOCs (S7), and raw Markdown (S8)."""
    errors: list[str] = []
    for html_file in sorted(site_dir.rglob('*.html')):
        rel = html_file.relative_to(site_dir)
        if 'reference' not in rel.parts:
            continue
        html = html_file.read_text(encoding='utf-8')
        m = re.search(r'<main\b[^>]*>(.*?)</main>', html, re.S)
        visible = re.sub(r'\s(?:href|src)="[^"]*"', '', m.group(1) if m else html)
        errors.extend(_check_batch_calls(rel.parent.name, visible))
        for pat, label in PRIVATE_PATTERNS:
            for token in sorted(set(pat.findall(visible))):
                errors.append(f'[S6] site/{rel}: leaked {label} `{token}`')
        prose_only = re.sub(r'<pre\b[^>]*>.*?</pre>', '', visible, flags=re.S)
        prose_only = re.sub(r'<code\b[^>]*>.*?</code>', '', prose_only, flags=re.S)
        prose_only = re.sub(r'<script\b[^>]*>.*?</script>', '', prose_only, flags=re.S)
        prose_only = re.sub(r'<[^>]+>', ' ', prose_only)
        for pat, label in RAW_MARKDOWN_PATTERNS:
            found = sorted(set(pat.findall(prose_only)))
            for token in found:
                errors.append(f'[S8] site/{rel}: {label} `{token}`')
        toc_m = re.search(r'<aside class="page-toc"[^>]*>(.*?)</aside>', html, re.S)
        if toc_m and len(re.findall(r'<li>', toc_m.group(1))) > max_toc_items:
            errors.append(f'[S7] site/{rel}: right-hand TOC exceeds {max_toc_items} items')
    return errors

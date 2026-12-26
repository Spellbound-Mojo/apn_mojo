(() => {
  const input = document.getElementById('search-query');
  const output = document.getElementById('search-results');
  let index, documents, symbols = [];

  function matchSymbols(query) {
    const q = query.toLowerCase();
    const ranked = [];
    for (const sym of symbols) {
      const name = sym.name.toLowerCase();
      const shortName = name.includes('.') ? name.split('.').pop() : name;
      const qual = sym.qualified.toLowerCase();
      const summary = sym.summary.toLowerCase();
      let score = -1;
      if (shortName === q || name === q) score = 0;
      else if (shortName.startsWith(q) || name.startsWith(q)) score = 1;
      else if (shortName.includes(q) || name.includes(q)) score = 2;
      else if (qual.includes(q)) score = 3;
      else if (summary.includes(q)) score = 4;
      if (score >= 0) ranked.push([score, sym]);
    }
    ranked.sort((a, b) => a[0] - b[0] || a[1].qualified.localeCompare(b[1].qualified));
    return ranked.slice(0, 12).map(r => r[1]);
  }

  function search() {
    output.replaceChildren();
    if (!index) { output.textContent = 'Loading search index…'; return; }
    const query = input.value.trim();
    if (query.length < 2) { output.textContent = 'Enter at least two characters.'; return; }

    const symMatches = matchSymbols(query);
    let pageMatches = [];
    try { pageMatches = index.search(query); }
    catch (_) {
      if (!symMatches.length) {
        output.textContent = 'Try a word or an API name, such as Integer, vmap, or lambertw.';
        return;
      }
    }

    if (!symMatches.length && !pageMatches.length) {
      output.textContent = 'No matching symbols or pages. Try a broader term.';
      return;
    }

    if (symMatches.length) {
      const label = document.createElement('div');
      label.className = 'search-section-label';
      label.textContent = 'API symbols';
      output.append(label);
      const list = document.createElement('div');
      list.className = 'api-finder-results';
      for (const sym of symMatches) {
        const row = document.createElement('a');
        row.className = 'api-finder-item';
        row.href = `${base_url}/${sym.url}`;
        const top = document.createElement('div');
        top.className = 'api-finder-top';
        const nameEl = document.createElement('code');
        nameEl.className = 'api-finder-name';
        nameEl.textContent = sym.qualified;
        const kindEl = document.createElement('span');
        kindEl.className = `api-kind api-kind-${sym.kind}`;
        kindEl.textContent = sym.kind;
        top.append(nameEl, kindEl);
        if (sym.hasExample) {
          const ex = document.createElement('span');
          ex.className = 'api-badge';
          ex.textContent = 'example';
          top.append(ex);
        }
        const sigEl = document.createElement('code');
        sigEl.className = 'api-finder-sig';
        sigEl.textContent = sym.signature;
        const sumEl = document.createElement('p');
        sumEl.className = 'api-finder-summary';
        sumEl.textContent = sym.summary;
        row.append(top, sigEl, sumEl);
        list.append(row);
      }
      output.append(list);
    }

    if (pageMatches.length) {
      const label = document.createElement('div');
      label.className = 'search-section-label';
      label.textContent = 'Documentation pages';
      output.append(label);
      for (const match of pageMatches.slice(0, 20)) {
        const doc = documents[match.ref];
        const article = document.createElement('article');
        const heading = document.createElement('h2');
        const link = document.createElement('a'); link.href = `${base_url}/${doc.location}`; link.textContent = doc.title;
        const text = document.createElement('p'); text.textContent = doc.text.slice(0, 240) + (doc.text.length > 240 ? '…' : '');
        heading.append(link); article.append(heading, text); output.append(article);
      }
    }
  }

  input.addEventListener('input', search);
  Promise.all([
    fetch(`${base_url}/search/search_index.json`).then(r => { if (!r.ok) throw new Error(); return r.json(); }),
    fetch(`${base_url}/assets/api-index.json`).then(r => (r.ok ? r.json() : [])).catch(() => []),
  ]).then(([data, apiIndex]) => {
    symbols = apiIndex || [];
    documents = Object.fromEntries(data.docs.map(doc => [doc.location, doc]));
    index = lunr(function () { this.ref('location'); this.field('title', {boost: 8}); this.field('text'); data.docs.forEach(doc => this.add(doc)); });
    input.value = new URLSearchParams(window.location.search).get('q') || '';
    search();
    input.focus();
  }).catch(() => { output.textContent = 'Search could not load. Serve the site over HTTP with pixi run -e docs docs-serve.'; });
})();

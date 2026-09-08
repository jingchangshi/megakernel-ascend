# Documentation Root Files

This directory contains files that are copied to the root of the built documentation site.

## Files

- **`index.html`**: Fallback redirect page for the root URL
- **`_redirects`**: Cloudflare Pages redirect rules (auto-generated)
- **`generate_redirects.py`**: Script to automatically generate redirects and fallback HTML files

## Automated Redirect Generation

Both `_redirects` and section-level `index.html` files are automatically generated when you run `make html`. The script:

1. Parses `en/index.rst` and `zh/index.rst`
2. Extracts the first document from each toctree section
3. Creates:
   - **`_redirects`**: Cloudflare Pages redirect rules
   - **Section `index.html`**: Fallback HTML redirects for servers that ignore `_redirects`

### Two-Layer Redirect System

#### Layer 1: `_redirects` (for Cloudflare Pages, Netlify, etc.)

Fast server-side redirects:

```text
/en/api/ → /en/api/triton_dist_semantics.html (302)
/en/developer-guide/ → /en/developer-guide/kernel_debugging.html (302)
```

#### Layer 2: `index.html` files (for static servers)

Fallback HTML meta-refresh redirects generated in each section directory:

- `_build/html/en/api/index.html` → redirects to `triton_dist_semantics.html`
- `_build/html/en/developer-guide/index.html` → redirects to `kernel_debugging.html`
- `_build/html/zh/api/index.html` → redirects to `triton_dist_language.html`
- etc.

This ensures redirects work on:

- ✅ Cloudflare Pages (uses `_redirects`)
- ✅ Netlify (uses `_redirects`)
- ✅ `python -m http.server` (uses `index.html`)
- ✅ GitHub Pages (uses `index.html`)
- ✅ Any static web server

### Manual Generation

To regenerate redirects without building the docs:

```bash
python3 generate_redirects.py
```

This generates:

- `_redirects` file in `_root/`
- `index.html` files in `_build/html/<lang>/<section>/` (if `_build/html/` exists)

### How It Works

The script looks for `.. toctree::` directives in each language's `index.rst` and:

- Identifies sections by the path prefix (e.g., `api/`, `developer-guide/`)
- Uses the first entry in each toctree as the default redirect target
- Generates both `_redirects` rules and `index.html` fallbacks
- Handles both with and without trailing slashes

### Adding New Sections

When you add a new section to `index.rst`:

1. Add a toctree with documents under a common directory (e.g., `tutorial/intro.rst`)
2. Run `make html` - redirects are generated automatically
3. The first document in the toctree becomes the default for that section

Both redirect systems are updated automatically:

```text
# _redirects
/en/tutorial /en/tutorial/intro.html 302
/en/tutorial/ /en/tutorial/intro.html 302

# _build/html/en/tutorial/index.html
<meta http-equiv="refresh" content="0; url=intro.html" />
```

No manual updates needed!

#!/usr/bin/env python3
"""
Generate _redirects file for Cloudflare Pages based on Sphinx documentation structure.

This script parses the index.rst files for each language and generates redirect rules
that map section directories to their first page.
"""

import os
import re
from pathlib import Path


def parse_toctree_first_entry(index_rst_path):
    """
    Parse an index.rst file and extract the first entry from each toctree section.

    Returns a dict mapping section names to their first document.
    """
    sections = {}

    with open(index_rst_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Find all toctree blocks with their captions
    # Match pattern: .. toctree:: ... entries
    toctree_blocks = re.split(r"\.\. toctree::", content)[
        1:
    ]  # Split by toctree, skip first empty part

    for block in toctree_blocks:
        lines = block.split("\n")
        entries = []

        # Find the first indented line that's not a directive option (starts with :)
        for line in lines:
            # Stop at the next directive or non-indented content
            if line and not line[0].isspace() and not line.strip().startswith(":"):
                break

            stripped = line.strip()
            # Skip empty lines, directive options, and hidden directive
            if stripped and not stripped.startswith(":"):
                entries.append(stripped)

        if entries:
            # The first entry in the toctree
            first_entry = entries[0]

            # Determine the section name from the path
            # e.g., "api/triton_dist_semantics" -> section is "api"
            if "/" in first_entry:
                section = first_entry.split("/")[0]
                # Only add if not already present (first occurrence wins)
                if section not in sections:
                    sections[section] = first_entry

    return sections


def generate_redirects():
    """Generate the _redirects file content."""
    script_dir = Path(__file__).parent
    docs_dir = script_dir.parent

    redirects = []

    # Root redirects
    redirects.append("# Root redirects")
    redirects.append("/ /en/ 302")
    redirects.append("/index.html /en/ 302")
    redirects.append("")

    # Process each language
    for lang in ["en", "zh"]:
        lang_dir = docs_dir / lang
        index_rst = lang_dir / "index.rst"

        if not index_rst.exists():
            print(f"Warning: {index_rst} does not exist, skipping {lang}")
            continue

        sections = parse_toctree_first_entry(index_rst)

        if sections:
            redirects.append(f"# {lang.upper()} section redirects")

            for section, first_doc in sorted(sections.items()):
                # Add .html extension if not present
                if not first_doc.endswith(".html"):
                    first_doc += ".html"

                # Generate redirects for both with and without trailing slash
                redirects.append(f"/{lang}/{section} /{lang}/{first_doc} 302")
                redirects.append(f"/{lang}/{section}/ /{lang}/{first_doc} 302")

            redirects.append("")

    return "\n".join(redirects)


def generate_index_html(target_url, title="Redirecting..."):
    """Generate an HTML redirect page."""
    return f"""<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>{title}</title>
    <meta http-equiv="refresh" content="0; url={target_url}" />
    <link rel="canonical" href="{target_url}" />
  </head>
  <body>
    <p><a href="{target_url}">Continue to the documentation</a></p>
  </body>
</html>
"""


def generate_section_redirects(build_dir):
    """
    Generate index.html files for each section directory as fallback
    for servers that don't support _redirects.
    """
    script_dir = Path(__file__).parent
    docs_dir = script_dir.parent

    generated_files = []

    # Process each language
    for lang in ["en", "zh"]:
        lang_dir = docs_dir / lang
        index_rst = lang_dir / "index.rst"

        if not index_rst.exists():
            continue

        sections = parse_toctree_first_entry(index_rst)

        for section, first_doc in sections.items():
            # Add .html extension if not present
            if not first_doc.endswith(".html"):
                first_doc += ".html"

            # Create the section directory in build
            section_dir = build_dir / lang / section
            section_dir.mkdir(parents=True, exist_ok=True)

            # Generate index.html that redirects to the first document
            # Use relative path from section/ to section/first_doc.html
            relative_target = first_doc.split("/")[-1]  # Just the filename

            index_html_path = section_dir / "index.html"
            html_content = generate_index_html(
                relative_target, f"Redirecting to {section}"
            )

            with open(index_html_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            generated_files.append(str(index_html_path.relative_to(build_dir)))

    return generated_files


def main():
    script_dir = Path(__file__).parent
    docs_dir = script_dir.parent
    build_dir = docs_dir / "_build" / "html"

    # Generate _redirects file
    output_file = script_dir / "_redirects"
    print(f"Generating {output_file}...")

    content = generate_redirects()

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"✓ Generated {output_file}")
    print("\nGenerated redirects:")
    print(content)

    # Generate section index.html files if build directory exists
    if build_dir.exists():
        print(f"\nGenerating section index.html fallbacks in {build_dir}...")
        generated = generate_section_redirects(build_dir)

        if generated:
            print(f"✓ Generated {len(generated)} fallback index.html files:")
            for file in generated:
                print(f"  - {file}")
        else:
            print("  (no sections found or build directory doesn't exist yet)")
    else:
        print(
            f"\nNote: {build_dir} doesn't exist yet. Section index.html files will be generated after first build."
        )


if __name__ == "__main__":
    main()

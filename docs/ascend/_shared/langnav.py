"""Shared helpers for the per-language Sphinx roots under docs/ascend."""

from pathlib import Path

LANGUAGES = [
    {"code": "en", "label": "English"},
    {"code": "zh", "label": "中文"},
]

SOURCE_SUFFIXES = (".rst", ".md")


def _docnames(root: Path) -> set:
    names = set()
    for suffix in SOURCE_SUFFIXES:
        for path in root.rglob(f"*{suffix}"):
            names.add(path.relative_to(root).with_suffix("").as_posix())
    return names


def html_context(current_code: str, conf_file: str) -> dict:
    """Build the html_context the sidebar language switcher expects.

    Records which pages exist in each other language so the switcher can fall
    back to that language's index instead of emitting a dead link.
    """
    ascend_root = Path(conf_file).resolve().parent.parent
    available = {
        lang["code"]: sorted(_docnames(ascend_root / lang["code"]))
        for lang in LANGUAGES
        if lang["code"] != current_code and (ascend_root / lang["code"]).is_dir()
    }
    return {
        "current_language": current_code,
        "languages": LANGUAGES,
        "language_pages": available,
    }

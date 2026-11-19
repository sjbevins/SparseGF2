"""The option machinery shared by the plot and analysis declarations: ``Opt``, the checks of one entry, and the tables
that document every key.

An option is ``Opt(default, meaning, allowed)``: ``allowed`` is a tuple of the values it may take, a check function
returning an error text (or ``None``), or ``None`` (any value of the default's type). A nested dict is a group of
options. :mod:`.plot_options` and :mod:`.analysis_options` declare the keys of the entries of ``"plots"``,
``"analyses"`` and ``"graph_analyses"`` of a study config; this module checks an entry against such a declaration
(an unknown key names the closest valid one) and renders the declaration as Markdown and as plain text.
"""

from __future__ import annotations

import copy
import difflib
import json
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class Opt:
    default: Any
    meaning: str
    allowed: tuple | Callable | None = None


REQUIRED = object()  # a default that must be given


# ---------------------------------------------------------------------------
# checks shared by the declarations
# ---------------------------------------------------------------------------


def _positive(v):
    return (
        None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
        else "a positive number"
    )


def _nonnegative(v):
    return (
        None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
        else "a number >= 0"
    )


def _formats(v):
    ok = isinstance(v, list) and v and set(v) <= {"png", "pdf", "svg"}
    return None if ok else 'a non-empty list drawn from ["png", "pdf", "svg"]'


def _rate_range(v):
    if v is None:
        return None
    try:
        ok = (
            isinstance(v, list)
            and len(v) == 2
            and all(isinstance(x, str) for x in v)
            and Fraction(v[0]) < Fraction(v[1])
        )
    except (ValueError, ZeroDivisionError):
        ok = False
    return (
        None
        if ok
        else 'null (every rate) or ["low", "high"] as decimal strings, such as ["0.05", "0.6"]'
    )


# ---------------------------------------------------------------------------
# defaults and checks of an entry
# ---------------------------------------------------------------------------


def _defaults(spec: dict) -> dict:
    out = {}
    for k, v in spec.items():
        out[k] = _defaults(v) if isinstance(v, dict) else copy.deepcopy(v.default)
    return out


def _check(value, spec: dict, where: str, errors: list) -> dict:
    """value merged over the defaults of spec, every key checked."""
    if not isinstance(value, dict):
        errors.append(f"{where} must be an object")
        return _defaults(spec)
    for k in value:
        if k not in spec:
            close = difflib.get_close_matches(k, list(spec), n=1, cutoff=0.6)
            errors.append(
                f'{where}: unknown key "{k}"'
                + (f'; did you mean "{close[0]}"?' if close else f"; valid keys: {sorted(spec)}")
            )
    out: dict[str, Any] = {}
    for k, s in spec.items():
        path = f'{where} "{k}"'
        if isinstance(s, dict):
            out[k] = _check(value.get(k, {}), s, path, errors)
            continue
        if k not in value:
            if s.default is REQUIRED:
                errors.append(f"{path} is required: {s.meaning}")
                out[k] = None
            else:
                out[k] = copy.deepcopy(s.default)
            continue
        v = value[k]
        if isinstance(s.allowed, tuple):
            if v not in s.allowed or (s.allowed == (True, False) and not isinstance(v, bool)):
                errors.append(
                    f"{path} must be one of {json.dumps(list(s.allowed))} (got {json.dumps(v)})"
                )
        elif callable(s.allowed):
            msg = s.allowed(v)
            if msg:
                errors.append(f"{path} must be {msg} (got {json.dumps(v)})")
        elif s.default is not REQUIRED and s.default is not None and type(v) is not type(s.default):
            errors.append(f"{path} must be a {type(s.default).__name__} (got {json.dumps(v)})")
        out[k] = v
    return out


# ---------------------------------------------------------------------------
# documentation
# ---------------------------------------------------------------------------


def _rows_of(spec: dict, prefix: str = "") -> list[tuple[str, str, str]]:
    out = []
    for k, s in spec.items():
        if isinstance(s, dict):
            out += _rows_of(s, f"{prefix}{k}.")
            continue
        default = "(required)" if s.default is REQUIRED else json.dumps(s.default)
        allowed = (
            f" One of: {', '.join(json.dumps(a) for a in s.allowed)}."
            if isinstance(s.allowed, tuple) and len(s.allowed) > 2
            else ""
        )
        out.append((f"{prefix}{k}", default, s.meaning + allowed))
    return out


def markdown(blocks: list[tuple[str, dict]]) -> str:
    """The option tables of ``blocks`` (a list of ``(title, spec)``) as Markdown, one table per block."""
    parts = []
    for title, spec in blocks:
        parts.append(f"#### {title}\n\n| key | default | meaning |\n|---|---|---|")
        for key, default, meaning in _rows_of(spec):
            parts.append(f"| `{key}` | `{default}` | {meaning.replace('|', '/')} |")
        parts.append("")
    return "\n".join(parts)


def text(blocks: list[tuple[str, dict]]) -> str:
    """The option tables of ``blocks`` (a list of ``(title, spec)``) as plain text."""
    lines = []
    for title, spec in blocks:
        lines.append(f"[{title}]")
        rows = _rows_of(spec)
        w = max(len(r[0]) for r in rows)
        for key, default, meaning in rows:
            lines.append(f"  {key:<{w}s}  = {default}")
            lines.append(f"  {'':<{w}s}    {meaning}")
        lines.append("")
    return "\n".join(lines)


def document(
    markdown_blocks: list[tuple[str, dict]], text_blocks: list[tuple[str, dict]] | None = None
) -> tuple[str, str]:
    """Every key of the declarations as ``(Markdown, plain text)``. The plain-text blocks default to the Markdown
    ones (a caller titles them differently, for example ``every plot`` against ``Every plot``)."""
    return markdown(markdown_blocks), text(markdown_blocks if text_blocks is None else text_blocks)


# ---------------------------------------------------------------------------
# docs/STUDY_OPTIONS.md: the option tables, generated from the declarations
# ---------------------------------------------------------------------------

DOCS_HEADER = """# Study options: plots, analyses and graph analyses

Generated from the declarations in `src/sparsegf2/study/plot_options.py` and `analysis_options.py`, which are also
what checks a config, so the tables are always current. Do not edit this file: run
`python -m sparsegf2.study.options` to rewrite it (`tests/test_docs.py` fails while it is out of date). The
other keys of a config are in [STUDIES.md](STUDIES.md); `sparsegf2 study options [KIND]` prints the same tables as
plain text.

Every plot entry is an object of `"plots"`, every analysis one of `"analyses"`, every graph analysis one of
`"graph_analyses"`. The plotting and analysis layer that draws and runs them is not part of this SparseGF2 yet
(`plot`, `analyze` and `all` say so); the entries are still checked by `check` and `plan`, and a graph analysis of
kind `graph_measures` runs from Python (see STUDIES.md).

## Plots

"""


def render_docs() -> str:
    """The text of docs/STUDY_OPTIONS.md."""
    from sparsegf2.study import analysis_options, plot_options

    text = (
        DOCS_HEADER
        + plot_options.markdown().rstrip("\n")
        + "\n\n## Analyses\n\n"
        + analysis_options.markdown().rstrip("\n")
        + "\n"
    )
    return text.replace("\n#### ", "\n### ")  # under the two "##" headings


def write_docs(path=None) -> bool:
    """Rewrite docs/STUDY_OPTIONS.md (or ``path``) from the declarations; True if the file changed."""
    from pathlib import Path

    p = Path(path) if path else Path(__file__).resolve().parents[3] / "docs" / "STUDY_OPTIONS.md"
    new = render_docs()
    old = p.read_text(encoding="utf-8") if p.exists() else None
    if new != old:
        p.write_text(new, encoding="utf-8", newline="\n")
    return new != old


if __name__ == "__main__":  # python -m sparsegf2.study.options: refresh docs/STUDY_OPTIONS.md
    print(
        "docs/STUDY_OPTIONS.md updated" if write_docs() else "docs/STUDY_OPTIONS.md already current"
    )

#!/usr/bin/env python3
"""The rules of CLAUDE.md that a machine can hold, as Claude Code hooks.

    guard.py pretool    PreToolUse (Edit|Write|MultiEdit|NotebookEdit|Bash|PowerShell): asks the
                        user before any `.md` is written inside the repo, `dali-rl/outputs/` excepted
    guard.py comments   PostToolUse (Edit|Write|MultiEdit): reports to Claude the comments it just
                        added that read like history, dates or run names

Stdlib only; every failure of the guard itself lets the action through.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUTPUTS = ("dali-rl", "outputs")
CODE_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".sh", ".ps1"}

HISTORY = re.compile(
    r"\b(previously|formerly|used to (?:be|read|use)|no longer|anymore|until recently|legacy"
    r"|was (?:removed|renamed|replaced|added|changed|moved|dropped)"
    r"|(?:removed|renamed|replaced|dropped|deleted|reverted) (?:in|since|on|after|because)"
    r"|before (?:the|this) (?:change|fix|refactor|cleanup)"
    r"|old (?:code|version|behaviou?r|layout|name)|back-?compat\w*)\b",
    re.IGNORECASE,
)
# ISO dates and the MM-DD-YYYY of the run folders
DATE = re.compile(r"\b20\d\d-(?:0[1-9]|1[0-2])(?:-\d\d)?\b|\b(?:0[1-9]|1[0-2])-\d\d-20\d\d\b")
# run names such as unified-v22 or painter-v2
RUN_NAME = re.compile(r"\b[a-z]+-v\d+\b")
# a shell command that writes, moves, copies or deletes a markdown file
MD_WRITE = re.compile(
    r"(?:>>?|\btee\b|\bsed\s+-i|\bperl\s+-[a-z]*i|\bmv\b|\bcp\b|\brm\b|\btouch\b"
    r"|\bSet-Content\b|\bAdd-Content\b|\bOut-File\b|\bNew-Item\b|\bCopy-Item\b|\bMove-Item\b"
    r"|\bRemove-Item\b|\bRename-Item\b|\bWriteAllText\b)[^|;&]*?([^\s'\"(),]+\.md)\b",
    re.IGNORECASE,
)


def _inside_repo(path: str) -> Path | None:
    """The path relative to the repo root, or None outside it."""
    try:
        p = Path(path)
        p = (p if p.is_absolute() else REPO / p).resolve()
        return p.relative_to(REPO)
    except (ValueError, OSError):
        return None


def _in_outputs(rel: Path) -> bool:
    return rel.parts[:2] == OUTPUTS


def _markdown_targets(tool: str, inp: dict) -> list[str]:
    if tool in ("Bash", "PowerShell"):
        return list(MD_WRITE.findall(inp.get("command", "")))
    path = inp.get("file_path") or inp.get("notebook_path") or ""
    return [path] if path.lower().endswith(".md") else []


def pretool(event: dict) -> None:
    hits = []
    for target in _markdown_targets(event.get("tool_name", ""), event.get("tool_input") or {}):
        rel = _inside_repo(target.strip("'\""))
        if rel is not None and not _in_outputs(rel):
            hits.append(rel.as_posix())
    if hits:
        out = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": f"Markdown write in the repo ({', '.join(hits)}): "
            "CLAUDE.md asks for the user's consent.",
        }
        print(json.dumps({"hookSpecificOutput": out}))


def _added_text(tool: str, inp: dict) -> str:
    """The lines a Write or an Edit adds."""
    if tool == "Write":
        return inp.get("content", "")
    edits = inp.get("edits") or [inp]
    out = []
    for e in edits:
        old = set((e.get("old_string") or "").splitlines())
        out += [line for line in (e.get("new_string") or "").splitlines() if line not in old]
    return "\n".join(out)


def _comment_lines(text: str, suffix: str) -> list[str]:
    """The comment parts of `text`: after `#`, and for Python the lines inside a docstring."""
    out, in_doc = [], False
    for line in text.splitlines():
        if suffix == ".py":
            quotes = line.count('"""') + line.count("'''")
            if in_doc or quotes:
                out.append(line.strip())
            if quotes % 2:
                in_doc = not in_doc
            if in_doc or quotes:
                continue
        if "#" in line:
            out.append(line[line.index("#") :].strip())
    return out


def comments(event: dict) -> None:
    inp = event.get("tool_input") or {}
    rel = _inside_repo(inp.get("file_path", ""))
    if rel is None or _in_outputs(rel) or rel.suffix not in CODE_SUFFIXES:
        return
    flagged = [
        c
        for c in _comment_lines(_added_text(event.get("tool_name", ""), inp), rel.suffix)
        if HISTORY.search(c) or DATE.search(c) or RUN_NAME.search(c)
    ]
    if flagged:
        lines = "\n".join(f"  {c[:160]}" for c in flagged[:8])
        sys.stderr.write(
            f"{rel.as_posix()}: these new comments read like history, dates or run names (CLAUDE.md). "
            f"Rewrite them as what the code is, or drop them; ignore if they describe the present "
            f"behaviour:\n{lines}\n"
        )
        sys.exit(2)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
    except (json.JSONDecodeError, ValueError):
        return
    handler = {"pretool": pretool, "comments": comments}.get(mode)
    if handler:
        handler(event)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # the guard never blocks on its own failure
        sys.stderr.write(f"guard.py: {exc!r}\n")

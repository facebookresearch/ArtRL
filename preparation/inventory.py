# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Construct the file view and candidate inventory used by the CalibForge judge."""

import re
import shlex
import sys
from pathlib import PurePosixPath

from tmax.prepare_rts_data import _COPY_FLAG, _COPY_HEREDOC, _LOCAL_COPY

PATH_RE = re.compile(
    r"(?<![\w./-])(/(?:app|home|opt|tmp|workspace|srv|var|root|usr/local|data|mnt)(?:/[A-Za-z0-9_.+-]+)+)"
)
TOOLCHAIN_BASENAMES = {
    "python",
    "python3",
    "bash",
    "sh",
    "gcc",
    "g++",
    "cc",
    "make",
    "cargo",
    "rustc",
    "go",
    "node",
    "npm",
    "pip",
    "pip3",
    "java",
    "javac",
    "perl",
    "ruby",
    "sqlite3",
    "ffmpeg",
    "curl",
    "wget",
    "git",
    "tar",
    "gzip",
}
DIR_HINTS = (
    "/app",
    "/home/user",
    "/workspace",
    "/tmp",
    "/opt",
    "/root",
    "/var/log",
    "/srv",
    "/data",
)
FAIL_RE = [
    ("def test_", re.compile(r"^\s*def test_")),
    ("assert", re.compile(r"^\s*assert\b")),
    ("pytest.fail", re.compile(r"pytest\.fail")),
    ("sys.exit(1)", re.compile(r"sys\.exit\(\s*1\s*\)")),
    ("exit 1", re.compile(r"\bexit\s+1\b")),
    ("raise", re.compile(r"^\s*raise\b")),
]
IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([A-Za-z_][\w]*)|import\s+([A-Za-z_][\w]*(?:\s*,\s*[A-Za-z_][\w]*)*))"
)
STDLIB = sys.stdlib_module_names | {"pytest", "typing_extensions"}
WITH_RE = re.compile(r"(?:--with|-w)[ =]+('[^']*'|\"[^\"]*\"|[^\s\\]+)")


def with_packages(bootstrap_text):
    """The package names of the bootstrap's --with / -w specs, quoted or not (`name==1.2`, `'name @ file:///x'`)."""
    joined = re.sub(r"\\\n", " ", bootstrap_text)
    return [
        re.split(r"[=<>!~@ \[]", s.strip("'\""), 1)[0] for s in WITH_RE.findall(joined)
    ]


def _logical_lines(text):
    """(first physical line number, joined text) per Dockerfile instruction, folding backslash continuations as the
    harness's `_join_continuations` does (`\\\\\\n\\s*` -> one space)."""
    out, buf, start = [], None, 0
    for n, line in enumerate(text.split("\n"), 1):
        if buf is None:
            buf, start = line, n
        else:
            buf += " " + line.lstrip()
        if buf.endswith("\\"):
            buf = buf[:-1]
            continue
        out.append((start, buf))
        buf = None
    if buf is not None:
        out.append((start, buf))
    return out


def judge_files(files, context):
    """Only inspect in-memory task files that the harness actually stages."""
    image = "environment/Dockerfile"
    bootstrap = "tests/test.sh"
    verifier = "tests/test_outputs.py"
    texts = {k: files[k] for k in ("instruction.md", image, bootstrap, verifier)}
    for k in sorted(files):
        if k.startswith("tests/") and k not in texts:
            texts[k] = files[k]
    copied = {}
    for n, line in _logical_lines(files[image]):
        match = _LOCAL_COPY.match(line)
        if not match or _COPY_HEREDOC.match(match[1]):
            continue
        parts = [p for p in shlex.split(match[1]) if not _COPY_FLAG.match(p)]
        for src in parts[:-1]:
            for rel in sorted(context):
                if (
                    rel == "Dockerfile"
                    or rel in copied
                    or not PurePosixPath(rel).is_relative_to(src)
                ):
                    continue
                path = "environment/" + rel
                content = files[path]
                readable = isinstance(content, str)
                copied[rel] = dict(
                    rel=path,
                    copy_line=n,
                    text=readable,
                    bytes=len(content.encode()) if readable else content,
                )
                if readable:
                    texts[path] = content
    if context.keys() - copied.keys() - {"Dockerfile"}:
        raise ValueError("unresolved build input")
    return texts, inventory(texts, verifier, bootstrap, list(copied.values()))


def inventory(texts, vname, bootstrap, copied):
    programs = {}
    for name, text in texts.items():
        for i, line in enumerate(text.splitlines(), 1):
            for m in PATH_RE.finditer(line):
                if line[m.end() : m.end() + 1] in ("{", "$", "*", "%"):
                    continue  # a format-string or glob prefix, not a path
                p = m.group(1).rstrip(".,;:)\"'")
                if (
                    p not in DIR_HINTS
                    and p.rsplit("/", 1)[-1] not in TOOLCHAIN_BASENAMES
                ):
                    programs.setdefault(p, []).append(f"{name}:{i}")
    keys = sorted(programs)
    drop = {
        p
        for p in keys
        if "." not in p.split("/")[-1]
        and any(q != p and q.startswith(p + "/") for q in keys)
    }
    programs = {p: v for p, v in programs.items() if p not in drop}

    verifier = texts[vname].splitlines()
    fails = []
    for i, line in enumerate(verifier, 1):
        for kind, rx in FAIL_RE:
            if rx.search(line):
                fails.append({"line": i, "kind": kind})
                break
    bootstrap_packages = {
        w.lower().replace("_", "-") for w in with_packages(texts[bootstrap])
    }
    imports, seen = [], set()
    for i, line in enumerate(verifier, 1):
        m = IMPORT_RE.match(line)
        if not m:
            continue
        for mod in (
            [m.group(1)] if m.group(1) else [x.strip() for x in m.group(2).split(",")]
        ):
            root = mod.split(".")[0]
            if not root or root in STDLIB or root in seen:
                continue
            seen.add(root)
            imports.append(
                {
                    "module": root,
                    "line": i,
                    "in_bootstrap_with": root.lower().replace("_", "-")
                    in bootstrap_packages,
                }
            )
    return {
        "programs": [{"path": p, "seen_in": v} for p, v in sorted(programs.items())],
        "failing_statements": fails,
        "verifier": vname,
        "verifier_lines": len(verifier),
        "copied_files": copied,
        "imports": imports,
    }

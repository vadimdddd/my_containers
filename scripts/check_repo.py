"""Check that collection Dockerfiles and READMEs stay readable."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA_RE = re.compile(r"fetch --depth 1 origin ([0-9a-f]{40})")
CLONE_RE = re.compile(r"\bgit(?:\s+-C\s+\S+)?\s+clone\b")
MANUAL_PYTHON_RE = re.compile(
    r"(?m)^[ \t]*[A-Za-z0-9._-]+[ \t]+python[ \t]+/workspace/"
)


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def dockerfiles() -> list[Path]:
    files = sorted(path for path in ROOT.glob("*/*_docker") if path.is_file())
    if len(files) != 57:
        fail(f"expected 57 Dockerfiles, found {len(files)}")
    return files


def heredoc_tag(line: str) -> str | None:
    if not line.startswith("COPY <<"):
        return None
    rest = line.split("<<", 1)[1].lstrip()
    if not rest or rest[0] not in "'\"":
        fail(f"heredoc tag must be quoted: {line}")
    quote = rest[0]
    end = rest.find(quote, 1)
    if end < 0:
        fail(f"unclosed heredoc quote: {line}")
    return rest[1:end]


def run_blocks(lines: list[str]) -> list[tuple[int, str]]:
    blocks = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("RUN "):
            start = index + 1
            chunk = [line]
            while chunk[-1].rstrip().endswith("\\") and index + 1 < len(lines):
                index += 1
                chunk.append(lines[index])
            blocks.append((start, "\n".join(chunk)))
        index += 1
    return blocks


def check_clones(path: Path, lines: list[str]) -> None:
    rel = path.relative_to(ROOT)
    for start, block in run_blocks(lines):
        if not CLONE_RE.search(block):
            continue
        if not SHA_RE.search(block):
            fail(f"{rel}:{start}: git clone is not pinned to a commit SHA")
        if "checkout --detach FETCH_HEAD" not in block:
            fail(f"{rel}:{start}: git clone does not checkout the pinned commit")


def check_entrypoint(path: Path, lines: list[str]) -> None:
    rel = path.relative_to(ROOT)
    entries = [line for line in lines if line.startswith("ENTRYPOINT ")]
    if not entries:
        fail(f"{rel}: missing ENTRYPOINT")
    entry = entries[-1]
    if "/bin/bash" in entry or entry.strip() in {'ENTRYPOINT ["bash"]', "ENTRYPOINT bash"}:
        fail(f"{rel}: ENTRYPOINT is a bare shell")


def check_dockerfile(path: Path) -> int:
    raw = path.read_bytes()
    if b"\x00" in raw:
        fail(f"{path.relative_to(ROOT)}: contains NUL")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        fail(f"{path.relative_to(ROOT)}: not UTF-8 ({exc})")
    lines = text.splitlines()
    if not any(line.startswith("FROM ") for line in lines):
        fail(f"{path.relative_to(ROOT)}: missing FROM")
    check_clones(path, lines)
    check_entrypoint(path, lines)
    python_blocks = 0
    index = 0
    while index < len(lines):
        tag = heredoc_tag(lines[index])
        if tag is None:
            index += 1
            continue
        body: list[str] = []
        index += 1
        while index < len(lines) and lines[index] != tag:
            body.append(lines[index])
            index += 1
        if index >= len(lines):
            fail(f"{path.relative_to(ROOT)}: unclosed heredoc {tag}")
        if tag == "PYTHON":
            source = "\n".join(body) + "\n"
            try:
                ast.parse(source)
            except SyntaxError as exc:
                fail(f"{path.relative_to(ROOT)}: embedded Python syntax error: {exc}")
            python_blocks += 1
        index += 1
    return python_blocks


def collection_readmes() -> list[Path]:
    files = [ROOT / "README.md"]
    files.extend(sorted(path for path in ROOT.glob("*/README.md") if path.is_file()))
    return files


def check_readme(path: Path) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        fail(f"{path.relative_to(ROOT)}: not UTF-8 ({exc})")
    rel = path.relative_to(ROOT)
    if "train_dual.py" in text:
        fail(f"{rel}: mentions train_dual.py")
    if "git clone -b" in text:
        fail(f"{rel}: mentions floating git clone -b")
    if MANUAL_PYTHON_RE.search(text):
        fail(f"{rel}: docker run asks to append python /workspace/...")


def main() -> None:
    files = dockerfiles()
    blocks = sum(check_dockerfile(path) for path in files)
    readmes = collection_readmes()
    for path in readmes:
        check_readme(path)
    print(f"OK: {len(files)} Dockerfiles, {blocks} Python blocks, {len(readmes)} READMEs")


if __name__ == "__main__":
    main()

"""Check that collection Dockerfiles and READMEs stay readable."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
    if "train_dual.py" in text:
        fail(f"{path.relative_to(ROOT)}: mentions train_dual.py")
    if "git clone -b" in text:
        fail(f"{path.relative_to(ROOT)}: mentions floating git clone -b")


def main() -> None:
    files = dockerfiles()
    blocks = sum(check_dockerfile(path) for path in files)
    readmes = collection_readmes()
    for path in readmes:
        check_readme(path)
    print(f"OK: {len(files)} Dockerfiles, {blocks} Python blocks, {len(readmes)} READMEs")


if __name__ == "__main__":
    main()

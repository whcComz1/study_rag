from __future__ import annotations

from pathlib import Path

from backend.parsers.md_parser import MarkdownParser


class ParserRouter:
    def __init__(self) -> None:
        self.md_parser = MarkdownParser()

    def parse(self, file_path: str) -> dict:
        suffix = Path(file_path).suffix.lower()

        if suffix == ".md":
            return self.md_parser.parse(file_path)

        raise ValueError(f"Unsupported file type: {suffix}")
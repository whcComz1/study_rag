from __future__ import annotations

from pathlib import Path

# Markdown 解析器
class MarkdownParser:
    def parse(self, file_path: str) -> dict:
        path = Path(file_path)
        text = path.read_text(encoding="utf-8")

        return {
            "title": path.stem,
            "source_type": "md",
            "pages": [
                {
                    "page_no": 1,
                    "text": text,
                }
            ],
        }
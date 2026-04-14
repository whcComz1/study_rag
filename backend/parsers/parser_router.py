from __future__ import annotations

from pathlib import Path

from backend.parsers.md_parser import MarkdownParser


class ParserRouter:
    def __init__(self) -> None:
        self.md_parser = MarkdownParser()

    def parse(self, file_path: str) -> dict:
        # .suffix 获取文件后缀名
        suffix = Path(file_path).suffix.lower()

        # 如果文件后缀名是 .md，则使用 MarkdownParser 解析
        if suffix == ".md":
            # 调用 MarkdownParser 的 parse 方法解析文件
            return self.md_parser.parse(file_path)
        # 无法处理 → 主动抛出错误
        raise ValueError(f"Unsupported file type: {suffix}")
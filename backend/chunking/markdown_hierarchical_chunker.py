"""
Markdown 分层分块器
实现 SuperMew Lite 风格的分层分块策略
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class HierarchicalChunk:
    """
    分层分块数据类
    存储每个分块的元数据和层级关系
    """
    chunk_index: int  # 分块索引（全局唯一）
    level: int  # 层级：1=章节级，2=段落级，3=检索级
    text: str  # 分块文本内容
    section_title: str  # 所属章节标题
    parent_chunk_index: int | None  # 父分块的索引
    is_leaf: bool  # 是否为叶子节点（只有 L3 用于检索）
    page_no: int = 1  # 页码


class MarkdownHierarchicalChunker:
    """
    SuperMew Lite 风格的分层分块器
    
    三层结构：
    L1: section-level parent chunks（章节级父块）
    L2: paragraph/block-level child chunks（段落/块级子块）
    L3: sliding-window leaf chunks for retrieval（滑动窗口叶子块，用于检索）
    
    优势：
    - 检索时使用小的 L3 块，提高精确度
    - 返回时使用大的 L2/L1 块，提供完整上下文
    """

    def __init__(
        self,
        l2_max_size: int = 1200,  # L2 块最大字符数
        l3_max_size: int = 400,   # L3 块最大字符数
        l3_overlap: int = 80,     # L3 块重叠字符数
    ) -> None:
        self.l2_max_size = l2_max_size
        self.l3_max_size = l3_max_size
        self.l3_overlap = l3_overlap

    def split(self, text: str) -> List[HierarchicalChunk]:
        """
        将 Markdown 文本分层分块
        
        Args:
            text: 完整的 Markdown 文本
            
        Returns:
            分层分块列表（包含 L1、L2、L3 所有层级）
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            return []

        # 第一步：按标题分割为章节
        sections = self._split_into_sections(text)

        results: List[HierarchicalChunk] = []
        chunk_index = 0

        for section_title, section_text in sections:
            # 创建 L1 父块（整个章节）
            l1_chunk_index = chunk_index
            results.append(
                HierarchicalChunk(
                    chunk_index=l1_chunk_index,
                    level=1,
                    text=section_text.strip(),
                    section_title=section_title,
                    parent_chunk_index=None,
                    is_leaf=False,
                    page_no=1,
                )
            )
            chunk_index += 1

            # 第二步：将章节分割为 L2 块
            l2_blocks = self._split_section_into_blocks(section_text)

            for l2_text in l2_blocks:
                if not l2_text.strip():
                    continue

                # 创建 L2 块
                l2_chunk_index = chunk_index
                results.append(
                    HierarchicalChunk(
                        chunk_index=l2_chunk_index,
                        level=2,
                        text=l2_text.strip(),
                        section_title=section_title,
                        parent_chunk_index=l1_chunk_index,  # 父节点是 L1
                        is_leaf=False,
                        page_no=1,
                    )
                )
                chunk_index += 1

                # 第三步：将 L2 块分割为 L3 叶子块（滑动窗口）
                l3_chunks = self._split_to_leaf_chunks(l2_text)

                # 如果 L2 已经足够小，仍然创建一个 L3 块
                if not l3_chunks:
                    l3_chunks = [l2_text.strip()]

                for l3_text in l3_chunks:
                    if not l3_text.strip():
                        continue

                    results.append(
                        HierarchicalChunk(
                            chunk_index=chunk_index,
                            level=3,
                            text=l3_text.strip(),
                            section_title=section_title,
                            parent_chunk_index=l2_chunk_index,  # 父节点是 L2
                            is_leaf=True,  # 叶子节点，用于检索
                            page_no=1,
                        )
                    )
                    chunk_index += 1

        return results

    def _split_into_sections(self, text: str) -> List[tuple[str, str]]:
        """
        按 Markdown 标题（#、##、###...）分割文本为章节
        保留标题与内容在一起
        
        Args:
            text: Markdown 文本
            
        Returns:
            [(标题, 内容), ...] 列表
        """
        lines = text.split("\n")
        sections: List[tuple[str, str]] = []

        heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$")

        current_title = "Document"
        current_lines: List[str] = []

        for line in lines:
            m = heading_pattern.match(line.strip())
            if m:
                # 遇到新标题，保存上一个章节
                if current_lines:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                    current_lines = []

                current_title = m.group(2).strip()
                current_lines.append(line)
            else:
                current_lines.append(line)

        # 保存最后一个章节
        if current_lines:
            sections.append((current_title, "\n".join(current_lines).strip()))

        return sections

    def _split_section_into_blocks(self, section_text: str) -> List[str]:
        """
        将章节分割为块，保留结构：
        - 代码块（fenced code）
        - 表格块（markdown tables）
        - 段落块（paragraphs）
        
        Args:
            section_text: 章节文本
            
        Returns:
            L2 块列表
        """
        blocks = self._parse_markdown_blocks(section_text)

        merged_blocks: List[str] = []
        current = ""

        for block in blocks:
            candidate = block if not current else current + "\n\n" + block

            # 如果合并后不超过限制，则合并
            if len(candidate) <= self.l2_max_size:
                current = candidate
            else:
                # 超过限制，保存当前块
                if current:
                    merged_blocks.append(current.strip())
                if len(block) <= self.l2_max_size:
                    current = block
                else:
                    # 超大块，单独保存，后续由 L3 分割
                    merged_blocks.append(block.strip())
                    current = ""

        if current:
            merged_blocks.append(current.strip())

        return merged_blocks

    def _parse_markdown_blocks(self, text: str) -> List[str]:
        """
        解析 Markdown 为粗粒度块：
        - fenced code block（```...```）
        - table block（表格）
        - paragraph block（段落）
        """
        lines = text.split("\n")
        blocks: List[str] = []

        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]

            # 跳过空行
            if not line.strip():
                i += 1
                continue

            # 代码块（```开头）
            if line.strip().startswith("```"):
                code_lines = [line]
                i += 1
                while i < n:
                    code_lines.append(lines[i])
                    if lines[i].strip().startswith("```"):
                        i += 1
                        break
                    i += 1
                blocks.append("\n".join(code_lines).strip())
                continue

            # 表格块（包含 | 符号）
            if "|" in line:
                table_lines = [line]
                j = i + 1
                while j < n and lines[j].strip():
                    if "|" in lines[j]:
                        table_lines.append(lines[j])
                        j += 1
                    else:
                        break

                if len(table_lines) >= 2:
                    blocks.append("\n".join(table_lines).strip())
                    i = j
                    continue

            # 段落块
            para_lines = [line]
            i += 1
            while i < n and lines[i].strip():
                # 新标题开始新块
                if re.match(r"^(#{1,6})\s+(.*)$", lines[i].strip()):
                    break
                # 代码块开始新块
                if lines[i].strip().startswith("```"):
                    break
                para_lines.append(lines[i])
                i += 1

            blocks.append("\n".join(para_lines).strip())

        return blocks

    def _split_to_leaf_chunks(self, text: str) -> List[str]:
        """
        生成 L3 检索块
        如果文本足够短，返回一个块；否则使用滑动窗口分割
        
        Args:
            text: L2 块文本
            
        Returns:
            L3 叶子块列表
        """
        text = text.strip()
        if not text:
            return []

        # 如果文本小于 L3 最大尺寸，直接返回
        if len(text) <= self.l3_max_size:
            return [text]

        # 滑动窗口分割
        results = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.l3_max_size, text_len)
            piece = text[start:end].strip()
            if piece:
                results.append(piece)

            if end == text_len:
                break

            # 滑动窗口：后退重叠部分
            start = max(end - self.l3_overlap, 0)

        return results
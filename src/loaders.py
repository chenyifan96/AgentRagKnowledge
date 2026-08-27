# -*- coding: utf-8 -*-
"""文档解析器 — 将各格式文件解析为纯文本"""

import subprocess
from docx import Document as DocxDocument
from pypdf import PdfReader
from pptx import Presentation


def parse_docx(file_path: str) -> str:
    """解析 .docx，含表格→markdown"""
    doc = DocxDocument(file_path)
    all_text = []
    for element in doc.element.body:
        tag = str(element.tag)  # lxml on Python 3.14 returns Cython type
        if tag.endswith("p"):
            text = ""
            for run in element.findall(
                ".//w:t",
                {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"},
            ):
                text += run.text if run.text else ""
            if text.strip():
                all_text.append(text.strip())
        elif tag.endswith("tbl"):
            table = [t for t in doc.tables if t._element is element][0]
            if table.rows:
                header = [cell.text.strip() for cell in table.rows[0].cells]
                rows = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                for row in table.rows[1:]:
                    row_data = [cell.text.strip() for cell in row.cells]
                    rows.append("| " + " | ".join(row_data) + " |")
                all_text.append("\n".join(rows))
    return "\n".join(all_text)


def parse_doc(file_path: str) -> str:
    """解析旧 .doc，通过 macOS textutil 转换"""
    result = subprocess.run(
        ["textutil", "-convert", "txt", "-stdout", file_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise Exception(f"textutil 转换失败: {result.stderr}")
    return result.stdout.strip()


def parse_pdf(file_path: str) -> str:
    """解析 PDF，逐页提取文本"""
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            pages.append(text.strip())
    return "\n".join(pages)


def parse_pptx(file_path: str) -> str:
    """解析 .pptx，遍历 slide 提取文本"""
    prs = Presentation(file_path)
    all_text = []
    for slide in prs.slides:
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = para.text.strip()
                    if t:
                        texts.append(t)
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = [cell.text.strip() for cell in row.cells]
                    texts.append(" | ".join(row_text))
        if texts:
            all_text.append("\n".join(texts))
    return "\n\n".join(all_text)


def parse_md(file_path: str) -> str:
    """解析 .md（MinerU 云端解析产物，直接读文本）"""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def parse_file(file_path: str, ext: str) -> str:
    """根据扩展名分发解析器"""
    parsers = {
        ".docx": parse_docx,
        ".doc": parse_doc,
        ".pdf": parse_pdf,
        ".pptx": parse_pptx,
        ".md": parse_md,
    }
    if ext in parsers:
        return parsers[ext](file_path)
    raise ValueError(f"不支持的文件格式: {ext}")

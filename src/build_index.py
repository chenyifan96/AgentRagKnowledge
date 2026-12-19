# -*- coding: utf-8 -*-
"""
迪士尼RAG助手 — 知识库构建（LangChain版）

使用 LangChain 进行文本切分和 FAISS 向量存储管理。
多模态 embedding 和文档解析由自定义模块处理。
"""
import os
import sys
import hashlib
from uuid import uuid4
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DOCS_DIR,
    INDEX_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    IMAGE_EXTENSIONS,
    VIDEO_KNOWLEDGE,
    BM25_INDEX_PATH,
    KB_EXCLUDE_FILES,
)
from embeddings import DashScopeMultiModalEmbeddings
from loaders import parse_file
from retriever import BM25Retriever, save_bm25


def build_and_save():
    # 知识库目录缺失（如源文件已外置归档）时立刻拒绝：
    # 否则 os.walk 空转 → 建出空索引覆盖现有 disney_index/，毁掉可直接使用的检索。
    if not os.path.isdir(DOCS_DIR):
        raise SystemExit(
            f"知识库目录不存在: {DOCS_DIR}\n"
            "查询运行不依赖源文件，仅重建索引时需要；"
            "若已外置，请用环境变量指定，如: DOCS_DIR=/path/to/迪士尼RAG知识库（完整） python src/build_index.py"
        )
    print("\n--- 构建多模态知识库（LangChain版） ---")
    print(f"知识库目录: {DOCS_DIR}")
    print(f"切分: chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")

    embeddings = DashScopeMultiModalEmbeddings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    text_docs = []
    image_docs = []
    ppt_skipped = []
    pdf_empty = []
    excluded = []
    # 内容去重：知识库里每份文件几乎都带一个 "(1)" 重复副本，
    # 重复 chunk 会占 Top-K 名额、双倍嵌入费用。按内容哈希判重，
    # 先入库者保留，后到者跳过（不删文件，只影响索引）。
    seen_text_hashes = set()
    seen_image_hashes = set()
    dup_docs = []
    dup_images = []

    for root, dirs, files in os.walk(DOCS_DIR):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for filename in files:
            if filename.startswith("."):
                continue
            file_path = os.path.join(root, filename)
            ext = os.path.splitext(filename)[1].lower()
            rel_path = os.path.relpath(file_path, DOCS_DIR)

            # --- 显式排除（已被 MinerU .md 替换等）---
            if rel_path in KB_EXCLUDE_FILES:
                excluded.append(rel_path)
                continue

            # --- 图片 ---
            if ext in IMAGE_EXTENSIONS:
                with open(file_path, "rb") as f:
                    img_hash = hashlib.md5(f.read()).hexdigest()
                if img_hash in seen_image_hashes:
                    dup_images.append(rel_path)
                    continue
                seen_image_hashes.add(img_hash)
                print(f"  [图片] {rel_path}")
                doc = Document(
                    page_content=f"[图片] {filename}",
                    metadata={
                        "source": rel_path,
                        "type": "image",
                        "path": file_path,
                    },
                )
                image_docs.append(doc)
                continue

            # --- 旧 .ppt（跳过） ---
            if ext == ".ppt":
                ppt_skipped.append(rel_path)
                continue

            # --- 文档类 ---
            if ext not in (".docx", ".doc", ".pdf", ".pptx", ".md"):
                continue

            print(f"  [文档] {rel_path}")
            try:
                full_text = parse_file(file_path, ext)
            except Exception as e:
                print(f"    解析失败: {e}")
                continue

            if not full_text or not full_text.strip():
                if ext == ".pdf":
                    pdf_empty.append(rel_path)
                    print("    警告: PDF 文本为空（可能是扫描件）")
                else:
                    print("    警告: 未提取到文本")
                continue

            # 全文哈希去重（不同文件名但内容相同 → 只留第一份）
            text_hash = hashlib.md5(full_text.encode("utf-8")).hexdigest()
            if text_hash in seen_text_hashes:
                dup_docs.append(rel_path)
                print("    跳过: 与已入库文件内容完全相同（重复副本）")
                continue
            seen_text_hashes.add(text_hash)

            doc = Document(
                page_content=full_text,
                metadata={"source": rel_path, "type": "text"},
            )
            text_docs.append(doc)

            if ext == ".pdf":
                from pypdf import PdfReader
                page_count = len(PdfReader(file_path).pages)
                print(f"    文本: {len(full_text)}字符, {page_count}页")
            else:
                print(f"    文本: {len(full_text)}字符")

    # --- 切分文本 ---
    print(f"\n切分 {len(text_docs)} 篇文档...")
    split_docs = splitter.split_documents(text_docs)
    print(f"  得到 {len(split_docs)} 个文本 chunk")

    # --- 构建 FAISS（文本部分）---
    print("\n生成文本 embedding 并创建 FAISS 索引...")
    if split_docs:
        vectorstore = FAISS.from_documents(split_docs, embeddings)
    else:
        # 空索引，后续手动添加
        dim = 1152  # tongyi-embedding-vision-plus 的输出维度
        import faiss
        empty_index = faiss.IndexFlatL2(dim)
        vectorstore = FAISS(embeddings, empty_index, {}, {})

    # --- 图片入库（手动 embed + add）---
    if image_docs:
        print(f"\n处理 {len(image_docs)} 张图片...")
        for doc in image_docs:
            try:
                vec = embeddings.embed_image(doc.metadata["path"])
            except Exception as e:
                print(f"  图片 embedding 失败: {doc.metadata['source']} - {e}")
                continue
            vectorstore.index.add(np.array([vec]).astype("float32"))
            _add_doc_to_store(vectorstore, doc)

    # --- 视频入库（手动 embed + add）---
    if VIDEO_KNOWLEDGE:
        print(f"\n处理 {len(VIDEO_KNOWLEDGE)} 个视频...")
        for v in VIDEO_KNOWLEDGE:
            print(f"  - {v['description']}")
            doc = Document(
                page_content=f"[视频] {v['description']}",
                metadata={
                    "source": f"视频: {v['description']}",
                    "type": "video",
                    "url": v["url"],
                    "description": v["description"],
                },
            )
            try:
                vec = embeddings.embed_video(v["url"])
            except Exception as e:
                print(f"  视频 embedding 失败: {e}")
                continue
            vectorstore.index.add(np.array([vec]).astype("float32"))
            _add_doc_to_store(vectorstore, doc)

    # --- 构建 BM25 索引（仅文本 chunk）---
    if split_docs:
        print(f"\n构建 BM25 索引（{len(split_docs)} 个文本 chunk）...")
        bm25_retriever = BM25Retriever.from_documents(split_docs)
        save_bm25(bm25_retriever)
        print(f"BM25 索引已保存: {BM25_INDEX_PATH}")
    else:
        print("\n无文本 chunk，跳过 BM25 索引构建")

    # --- 保存 ---
    vectorstore.save_local(INDEX_PATH)
    print(f"\nFAISS 索引已保存: {INDEX_PATH}/")

    # --- 统计 ---
    total = vectorstore.index.ntotal
    all_docs = _get_all_docs(vectorstore)
    text_count = sum(1 for d in all_docs if d.metadata.get("type") == "text")
    image_count = sum(1 for d in all_docs if d.metadata.get("type") == "image")
    video_count = sum(1 for d in all_docs if d.metadata.get("type") == "video")
    print(f"完成! 文本:{text_count}, 图片:{image_count}, 视频:{video_count}, 总条目:{total}")

    if ppt_skipped:
        print(f"\n跳过的 .ppt 文件 ({len(ppt_skipped)}个):")
        for f in ppt_skipped:
            print(f"  - {f}")
        print("  (旧 .ppt 格式需安装 LibreOffice 才能解析)")

    if excluded:
        print(f"\n显式排除的文件 ({len(excluded)}个，config.KB_EXCLUDE_FILES):")
        for f in excluded:
            print(f"  - {f}")

    if dup_docs:
        print(f"\n内容重复跳过的文档 ({len(dup_docs)}个，全文哈希相同):")
        for f in dup_docs:
            print(f"  - {f}")

    if dup_images:
        print(f"\n内容重复跳过的图片 ({len(dup_images)}个，文件字节相同):")
        for f in dup_images:
            print(f"  - {f}")

    if pdf_empty:
        print(f"\n文本为空的 PDF ({len(pdf_empty)}个):")
        for f in pdf_empty:
            print(f"  - {f}")


def _add_doc_to_store(vectorstore: FAISS, doc: Document):
    """手动向 FAISS 添加 Document（绕过 embed_documents，直接更新 docstore）"""
    doc_id = str(uuid4())
    vectorstore.docstore.add({doc_id: doc})
    # 最新添加的向量在 index.ntotal - 1 位置
    vectorstore.index_to_docstore_id[vectorstore.index.ntotal - 1] = doc_id


def _get_all_docs(vectorstore: FAISS) -> list:
    """获取 vectorstore 中所有 Document"""
    return list(vectorstore.docstore._dict.values())


if __name__ == "__main__":
    build_and_save()

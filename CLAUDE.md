# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

迪士尼RAG助手 (Disney RAG Assistant) — a multi-modal Retrieval-Augmented Generation system built with **LangChain**. It ingests Disney-themed documents, images, and videos into a FAISS vector index plus a BM25 keyword index, then answers user queries via hybrid retrieval (RRF fusion) and a DashScope LLM. Embeddings use Alibaba DashScope's `tongyi-embedding-vision-plus` multi-modal model (output dim 1152).

## Commands

```bash
source .venv/bin/activate

# 必需环境变量（config.py 在 import 时检查，缺失直接抛错）
export DASHSCOPE_API_KEY=sk-xxx

# Build the FAISS + BM25 indexes from the knowledge base
.venv/bin/python src/build_index.py

# Run interactive query/RAG pipeline (输入 quit 退出)
.venv/bin/python src/query.py

# Install dependencies
.venv/bin/pip install -r requirements.txt
```

No test suite or linter exists. Scripts can run from any cwd — paths resolve via `__file__` in `config.py`.

## Architecture

Pipeline: `build_index.py` (ingest → indexes) then `query.py` (interactive RAG loop). `config.py` is the single source of truth for paths, models, chunk params, media keywords, thresholds, and hybrid-retrieval tuning (`HYBRID_TOP_K`, `RRF_K`).

```
src/
├── config.py              # 统一配置（路径、模型、chunk参数、关键词、混合检索参数）
├── embeddings.py           # DashScopeMultiModalEmbeddings（LangChain Embeddings + 图片/视频扩展）
├── loaders.py              # 文档解析器（.docx/.doc/.pdf/.pptx → 纯文本）
├── retriever.py            # BM25 检索器 + RRF 融合（FAISS + BM25 混合检索）
├── build_index.py          # 构建索引（FAISS + BM25，双索引同目录保存）
├── query.py                # 交互查询（加载双索引 → 混合检索 → LCEL 链）
└── 1/2/3-*.py              # 教学示例（对应根目录同名 .ipynb）

迪士尼RAG知识库（完整）/      # 知识库（5子目录，config.DOCS_DIR 指向这里）
disney_index/                # FAISS (index.faiss/index.pkl) + BM25 (bm25_index.pkl)
```

### Hybrid retrieval (retriever.py)

- **FAISS** dense retrieval over multi-modal embeddings (text chunks + images + videos in one index).
- **BM25** keyword retrieval — custom `BM25Retriever` using jieba tokenization + `BM25Okapi`; persisted as a pickle of `(docs, tokenized_corpus)`; rebuilt on load. Built from text chunks only.
- **RRF fusion** (`rrf_merge`) merges both ranked lists by `1/(RRF_K + rank)`; `hybrid_search` is the unified entry point. If the BM25 pickle is missing, `query.py` degrades gracefully to FAISS-only.
- **Quirk:** RRF dedup keys on `metadata["source"]` (the file's rel_path), so all chunks from the same document collapse into one entry — scores accumulate and only the first-seen chunk is kept.

### Query flow (query.py)

1. Embed query → `hybrid_search` → `print_retrieval_log` (shows which results came from FAISS-only / BM25-only / both).
2. Top-`TOP_K` text chunks become LLM context; media handled separately:
   - Keyword detection (`IMAGE_KEYWORDS`/`VIDEO_KEYWORDS` in config) flags image/video intent.
   - Media match requires **raw FAISS L2 distance < `MEDIA_DISTANCE_THRESHOLD` (3.0)** — not the RRF score. Matched media is appended to the answer as file path / video URL.
3. LCEL chain: `ChatPromptTemplate | ChatOpenAI | StrOutputParser`. `ChatOpenAI` uses DashScope's OpenAI-compatible endpoint (`qwen-flash`).

### Multi-modal ingestion (build_index.py)

- Text docs → `RecursiveCharacterTextSplitter` (Chinese-aware separators) → `FAISS.from_documents`.
- Images/videos are embedded via the custom `embed_image`/`embed_video` methods and **added manually** to the FAISS index + docstore (`_add_doc_to_store`), bypassing `embed_documents`. Their `page_content` is just a placeholder like `[图片] filename` — retrieval is purely by embedding vector.
- Scanned PDFs extract empty text and are reported; `.ppt` files are skipped (would need LibreOffice).

### Custom components (LangChain doesn't cover these)

- `DashScopeMultiModalEmbeddings` — pydantic `BaseModel` + `Embeddings`; batches text at 40/call, retries with `3^attempt` backoff up to `MAX_RETRIES`; `embed_image` sends base64 data URIs, `embed_video` sends a URL and averages frame vectors.
- `loaders.py` — `.docx` tables converted to markdown; `.doc` parsed via macOS `textutil` subprocess (**darwin-only**); `.pdf` via pypdf; `.pptx` via python-pptx.

## Dependencies

- `dashscope` — multi-modal embedding API
- `faiss-cpu` — vector similarity search
- `langchain` + `langchain-community` + `langchain-openai` + `langchain-text-splitters` — RAG framework
- `rank-bm25` + `jieba` — BM25 keyword retrieval with Chinese tokenization
- `python-docx` + `python-pptx` + `pypdf` — document parsing

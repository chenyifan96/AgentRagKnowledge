# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

迪士尼RAG助手 (Disney RAG Assistant) — a multi-modal Retrieval-Augmented Generation system built with **LangChain**. It ingests Disney-themed documents, images, and videos into a FAISS vector index plus a BM25 keyword index, then answers user queries via hybrid retrieval (RRF fusion) and a DashScope LLM. Embeddings use Alibaba DashScope's `tongyi-embedding-vision-plus` multi-modal model (output dim 1152).

## Commands

```bash
source .venv/bin/activate

# 必需环境变量（config.py 在 import 时检查，缺失直接抛错）。两套密钥分工：
# Token Plan 与普通百炼的 Key/端点互不相通（误用会 401 Invalid API-key）
export DASHSCOPE_TOKEN_PLAN_API_KEY=sk-sp-xxx   # Token Plan 专属：意图识别+回答生成（chat，专属网关）
export DASHSCOPE_API_KEY=sk-xxx                 # 普通百炼：embedding+rerank（通用端点；Token Plan 网关没有这两类模型）

# 可选环境变量：MinerU 云端 PDF 深度解析（仅 src/mineru_parse.py 使用）
export MINERU_API_KEY=xxx

# Deep-parse problem PDFs (scanned / broken layout) via MinerU cloud → same-name .md in the KB
.venv/bin/python src/mineru_parse.py

# Serverless 部署（火山云等；本地亦可使用）：build.sh 装依赖（venv 优先、失败退回系统 pip，
# 并校验 disney_index 是否随包），start.sh 启动 Web（HOST/PORT 环境变量可覆盖，默认 0.0.0.0:8081；
# 项目目录只读时自动把会话历史 SQLite 指到 /tmp）。API Key 由平台环境变量注入。
./build.sh
./start.sh

# Build the FAISS + BM25 indexes from the knowledge base
.venv/bin/python src/build_index.py

# Run interactive query/RAG pipeline (输入 quit 退出；export ANSWER_COT=1 开启回答段两段式 COT)
.venv/bin/python src/query.py

# Run evaluation (intent accuracy + hit@k / MRR + composite/multi-turn/media hits + OOD gating;
# intent & media sections call the intent LLM (config.INTENT_MODEL); --live adds a "真实链路" column that retrieves with the
# intent-rewritten query for each text case, measuring the production path's MRR)
.venv/bin/python src/evaluate.py
.venv/bin/python src/evaluate.py --live

# Install dependencies
.venv/bin/pip install -r requirements.txt
```

No test suite or linter exists. Scripts can run from any cwd — paths resolve via `__file__` in `config.py`.

## Architecture

Pipeline: `build_index.py` (ingest → indexes) then `query.py` (intent recognition → interactive RAG loop). `config.py` is the single source of truth for paths, models, chunk params, intent/media keywords, thresholds, and hybrid-retrieval tuning (`HYBRID_TOP_K`, `RRF_K`).

```
src/
├── config.py              # 统一配置（路径、模型、chunk参数、关键词、混合检索/多轮参数）
├── prompts/               # 提示词集中管理（YAML，prompt_loader 加载，进程内缓存需重启生效）
│   ├── intent.yaml         # 意图识别：system + few-shot + 多轮 history 模板
│   ├── answer.yaml         # 回答生成：system + user 模板 + 两段式 COT 变体（with_analysis）
│   └── analyze.yaml        # 两段式 COT pass 1：内部核对（证据对号/缺口/矛盾，不写最终回答）
├── embeddings.py           # DashScopeMultiModalEmbeddings（LangChain Embeddings + 图片/视频扩展）
├── loaders.py              # 文档解析器（.docx/.doc/.pdf/.pptx/.md → 纯文本）
├── retriever.py            # BM25 检索器 + RRF 融合 + rerank 重排 + 媒体类型过滤召回
├── reranker.py             # gte-rerank-v2 精排（cross-encoder，失败降级回 RRF 顺序）
├── intent.py               # 意图识别（config.INTENT_MODEL 四分类 + 查询规范化 + 复合问题拆分；失败降级关键词表；提示词在 prompts/intent.yaml）
├── history_store.py        # Web 会话历史持久化（SQLite，服务端存多轮，防客户端伪造）
├── prompt_loader.py        # 提示词加载器（yaml.safe_load + 进程内缓存）
├── mineru_parse.py         # MinerU 云端 PDF 深度解析（一次性，扫描件/版面错乱 → 同名 .md）
├── build_index.py          # 构建索引（FAISS + BM25，双索引同目录保存）
├── query.py                # 交互查询（加载双索引 → 混合检索 → LCEL 链）
├── web_app.py              # FastAPI Web 端（/api/chat、流式 /api/chat/stream、/api/history 恢复、/api/session/reset 新对话 + 静态页 src/static/；会话走 httpOnly cookie + SQLite）
├── evaluate.py             # 评测（意图准确率 + hit@k/MRR 四路对比 + 复合/多轮/媒体命中 + 兜底检查）
└── 1/2/3-*.py              # 教学示例（对应根目录同名 .ipynb）

迪士尼RAG知识库（完整）/      # 知识库（5子目录，config.DOCS_DIR 指向这里）
disney_index/                # FAISS (index.faiss/index.pkl) + BM25 (bm25_index.pkl)
```

### Hybrid retrieval (retriever.py)

- **FAISS** dense retrieval over multi-modal embeddings (text chunks + images + videos in one index).
- **BM25** keyword retrieval — custom `BM25Retriever` using jieba tokenization + `BM25Okapi`; persisted as a pickle of `(docs, tokenized_corpus)`; rebuilt on load. Built from text chunks only.
- **RRF fusion** (`rrf_merge`) merges both ranked lists by `1/(RRF_K + rank)`; `hybrid_search` is the unified entry point. If the BM25 pickle is missing, `query.py` degrades gracefully to FAISS-only.
- RRF dedup keys on a chunk-level identity (`_chunk_key`, MD5 of source + page_content): the same chunk recalled by both routes fuses, but different chunks from the same file rank separately.

### Query flow (query.py)

0. **Intent recognition** (`intent.classify_intent`, `INTENT_MODEL` with `enable_thinking=False`, ~0.6s): decomposes the query into 1..`MAX_SUB_QUERIES` sub-questions, each labeled `knowledge` / `image` / `video`; pure chitchat short-circuits (the intent call's `reply`, or `CHITCHAT_FALLBACK_REPLY`, is returned without retrieval or the main LLM); a greeting mixed with a real question is dropped by normalization. **Multi-turn**: the classifier receives `history` (last `HISTORY_MAX_MESSAGES` = 6 messages) and resolves coreference/omission into complete standalone sub-questions ("儿童票呢？" + ticket history → "迪士尼儿童票价格") via `prompts/intent.yaml`'s `history_template` + a multi-turn few-shot example. When history is present, the answer stage's `question` is the rewritten query instead of the raw one. **History is server-side for the web app** — CLI keeps an in-memory list, but the web frontend sends only the current query; `web_app.py` identifies the session by an httpOnly `disney_session` cookie (uuid4) and replays the last 6 messages from a SQLite store (`history_store.py`), so clients cannot forge assistant history into the intent context. Sessions persist to `disney_history.db` (root), TTL `HISTORY_TTL_HOURS` (48h, cleaned at startup), capped at `HISTORY_STORE_PER_SESSION` (100) messages; `GET /api/history` restores a conversation after refresh and `POST /api/session/reset` starts a new one. API failure/timeout/bad JSON degrades to the legacy keyword lists (`detect_media_intent`, `IMAGE_KEYWORDS`/`VIDEO_KEYWORDS` — single sub-query, no decomposition); `INTENT_ENABLED=False` forces keyword behavior. Note: the project uses **two isolated key/endpoint pairs** (Token Plan vs regular Bailian are mutually incompatible — a `sk-sp-` key on `dashscope.aliyuncs.com` 401s, and the Token Plan gateway has no embedding/rerank models at all per its `/models` list): both LLM calls (intent + answer) go to the Token Plan dedicated gateway via `DASHSCOPE_TOKEN_PLAN_API_KEY` + `LLM_BASE_URL`; embeddings and rerank stay on the regular endpoint via `DASHSCOPE_API_KEY` (the old account in arrears returns `Arrearage` until topped up). Intent model is `qwen3.6-flash` (`qwen3.7-flash` doesn't exist on the Token Plan gateway).
1. **Per-sub-query retrieval** in `_retrieve`: each sub-question runs embed → `hybrid_search` → `rerank_results` independently. Single sub-query = exact legacy behavior (`TOP_K` seats, whole-query gate). Multiple sub-queries = `SUBQUERY_TOP_K` (3) seats each, per-sub relevance floor (chunks below `RERANK_RELEVANCE_THRESHOLD` don't take seats, so an off-domain sub-question like 天气 can't pollute context), round-robin merge (`1a,2a,1b,2b,...`) with chunk-level dedup capped at `MAX_CONTEXT_CHUNKS` (6) so no sub-question is starved. Gate for multi = merged context empty; a compound with one in-domain + one OOD part still answers the in-domain half. `rerank_results` re-orders the top `RERANK_CANDIDATES` text candidates with DashScope `gte-rerank-v2` (cross-encoder; the account has no access to legacy `gte-rerank` — 403). Rerank failure degrades gracefully to RRF order. Single-query gate: best rerank score below `RERANK_RELEVANCE_THRESHOLD` (0.15; calibrated on this KB — 30 in-domain queries scored [0.20, 0.92], 8 out-of-domain [0.006, 0.12]) or no text candidates → short-circuits to `NO_CONTEXT_ANSWER` **without calling the LLM** (media matches still appended; result carries `gated: True`; no gating when rerank is unavailable). → `print_retrieval_log`.
2. Top text chunks become LLM context (each tagged `关于: <sub-question>` when multi; system prompt rule 4 tells the LLM to answer each sub-question separately and admit missing knowledge per sub-question); media handled separately:
   - Media match runs a separate type-filtered FAISS search (`search_media`) over the whole index, **embedded from the media sub-question's own query** (not the blended original), gated by **raw FAISS L2 distance < `MEDIA_DISTANCE_THRESHOLD` (3.0)** — cross-modal distances (~1.5) are systematically larger than text-text (~0.55), so media can never appear in the text-dominated hybrid Top-K and must not be filtered out of `hybrid_search` results. Matched media is appended to the answer as file path / video URL.
3. LCEL chain: `ChatPromptTemplate | ChatOpenAI | StrOutputParser`. `ChatOpenAI` uses the Token Plan dedicated OpenAI-compatible gateway (`LLM_BASE_URL`, `token-plan.cn-beijing.maas.aliyuncs.com`) with `LLM_MODEL` = `qwen3.8-flash` and `enable_thinking=False` — qwen3.x thinking mode adds 4~13s of reasoning tokens; both LLM calls in the pipeline (intent + answer) have it disabled. `rag_pipeline` is the blocking path (CLI, `/api/chat`); `rag_pipeline_stream` is a generator yielding `meta`/`delta`/`done` events for the NDJSON stream endpoint `/api/chat/stream` (web frontend types the answer progressively). Both share `_retrieve`/`_build_chain`/`_append_media`. **Optional two-pass COT** (default off; `config.ANSWER_COT_ENABLED`, env `ANSWER_COT=1`): the answer stage first runs an explicit 内部核对 pass (`analyze.yaml`, `_run_analysis`) over the same context (evidence per sub-question / gaps / contradictions — not customer-facing), then answers with the analysis embedded via `answer.yaml`'s `user_template_with_analysis`; no vendor native-thinking channel is used. The result carries `analysis` (CLI prints it indented; the web retrieval panel shows it in a collapsible `🧠 内部核对` block). It never enters the answer bubble or history.

### Multi-modal ingestion (build_index.py)

- Text docs → `RecursiveCharacterTextSplitter` (Chinese-aware separators) → `FAISS.from_documents`.
- **Content dedup at build time**: the KB ships nearly every file with a `(1)` duplicate copy. Parsed docs are deduped by `MD5(full_text)` and images by file-byte MD5 — first one in wins, later duplicates are skipped and reported. This cut the index from 707 to 471 entries and measurably improved retrieval (duplicate chunks were occupying Top-K slots).
- Images/videos are embedded via the custom `embed_image`/`embed_video` methods and **added manually** to the FAISS index + docstore (`_add_doc_to_store`), bypassing `embed_documents`. Their `page_content` is just a placeholder like `[图片] filename` — retrieval is purely by embedding vector.
- Scanned PDFs that remain un-parsed extract empty text and are reported; raw `.ppt` files are skipped by the main pipeline (would need LibreOffice).
- PDFs that pypdf can't handle well (scanned, broken layout) **and all `.ppt` decks** are pre-converted to same-name `.md` by `src/mineru_parse.py` (MinerU cloud v4 API, OCR + layout reconstruction; token in `MINERU_API_KEY`; pass file paths as args — no default batch remains). The replaced problem PDFs are listed in `config.KB_EXCLUDE_FILES` so the build doesn't ingest the same content twice. MinerU's md keeps `![](images/...)` refs to images that are not extracted; they are inert text noise for embedding/LLM.

### Custom components (LangChain doesn't cover these)

- `DashScopeMultiModalEmbeddings` — pydantic `BaseModel` + `Embeddings`; batches text at 40/call, retries with `3^attempt` backoff up to `MAX_RETRIES`; `embed_image` sends base64 data URIs, `embed_video` sends a URL and averages frame vectors.
- `loaders.py` — `.docx` tables converted to markdown; `.doc` parsed via macOS `textutil` subprocess (**darwin-only**); `.pdf` via pypdf; `.pptx` via python-pptx; `.md` read as-is (MinerU output).

## Dependencies

- `dashscope` — multi-modal embedding API + gte-rerank-v2 rerank API
- `faiss-cpu` — vector similarity search
- `langchain` + `langchain-community` + `langchain-openai` + `langchain-text-splitters` — RAG framework
- `rank-bm25` + `jieba` — BM25 keyword retrieval with Chinese tokenization
- `python-docx` + `python-pptx` + `pypdf` — document parsing

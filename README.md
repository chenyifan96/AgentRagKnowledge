# 迪士尼 RAG 助手 🏰

基于 **LangChain** 的多模态检索增强生成（RAG）系统：将迪士尼主题的文档、图片、视频 ingest 到 FAISS 向量索引 + BM25 关键词索引，通过混合检索（RRF 融合）+ DashScope LLM 回答用户提问。

## 功能特性

- **多模态摄入**：文档（.docx/.doc/.pdf/.pptx）、图片、视频统一嵌入同一 FAISS 索引
- **多模态 Embedding**：阿里 DashScope `tongyi-embedding-vision-plus`（1152 维），文本/图片/视频共用一个向量空间
- **混合检索**：FAISS 语义检索 + BM25 关键词检索（jieba 分词），RRF 倒数排名融合
- **媒体意图识别**：检测图片/视频类关键词后，按 FAISS 距离阈值匹配媒体文件，在回答后附上图片路径 / 视频 URL
- **优雅降级**：BM25 索引缺失时自动退化为纯 FAISS 检索

## 项目结构

```
src/
├── config.py          # 统一配置（路径、模型、chunk 参数、关键词、混合检索参数）
├── embeddings.py      # DashScopeMultiModalEmbeddings（文本/图片/视频向量化）
├── loaders.py         # 文档解析器（.docx/.doc/.pdf/.pptx → 纯文本）
├── retriever.py       # BM25 检索器 + RRF 融合（混合检索）
├── build_index.py     # 构建索引（FAISS + BM25）
├── query.py           # 交互查询（混合检索 → LCEL 链 → 回答）
├── web_app.py         # Web 端（FastAPI：/api/chat + 静态页面托管）
├── static/            # Web 前端（原生 HTML/CSS/JS，零构建）
└── 1/2/3-*.py         # 教学示例（对应根目录同名 .ipynb）

迪士尼RAG知识库（完整）/   # 知识库（文档 + 图片 + 视频）
disney_index/             # 生成的索引（gitignore，运行 build_index.py 重建）
```

## 快速开始

```bash
# 1. 安装依赖
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 配置 API Key（必需，config.py 在 import 时检查。两套密钥分工，互不相通）
export DASHSCOPE_TOKEN_PLAN_API_KEY=sk-sp-xxx  # Token Plan 专属：意图识别+回答生成（chat）
export DASHSCOPE_API_KEY=sk-xxx                # 普通百炼：embedding+rerank（Token Plan 网关无这两类模型）

# 3. 构建索引（首次运行）
python src/build_index.py

# 4. 启动交互查询（输入 quit 退出）
python src/query.py

# 或者启动 Web 界面（浏览器打开 http://127.0.0.1:8081）
python src/web_app.py
```

## 部署（火山云 Serverless 等）

```bash
# 构建阶段：安装依赖（自动校验 disney_index/ 是否随包上传）
./build.sh

# 运行阶段：启动 Web（监听 0.0.0.0，端口取平台注入的 PORT，默认 8081）
./start.sh
```

部署包需包含：`src/`、`disney_index/`（FAISS+BM25 索引，本地 `src/build_index.py` 生成）、
`requirements.txt`、`build.sh`、`start.sh`；知识库原始文档目录运行时不需要。
环境变量在平台侧配置：`DASHSCOPE_TOKEN_PLAN_API_KEY`（chat）、`DASHSCOPE_API_KEY`（embedding/rerank）。
只读文件系统场景，会话历史 SQLite 自动落到 `/tmp`（可用 `HISTORY_DB_PATH` 覆盖）。

## Web 界面

`web_app.py` 提供 FastAPI 后端 + `static/` 原生前端（无构建步骤）：

- 聊天问答，每条回答下方可展开**检索详情面板**——展示每条知识的来源（FAISS 向量命中 / BM25 关键词命中 / 双路命中）、RRF 分数、FAISS 距离、来源文件
- `GET /api/health` 启动自检；`POST /api/chat` 为问答接口，可独立于页面调用
- 媒体命中（图片路径/视频链接）以文字形式附在回答末尾

## 依赖

- `langchain` + `langchain-community` + `langchain-openai` + `langchain-text-splitters` — RAG 框架
- `faiss-cpu` — 向量检索
- `rank-bm25` + `jieba` — BM25 关键词检索（中文分词）
- `dashscope` — 多模态 embedding API
- `python-docx` / `python-pptx` / `pypdf` — 文档解析

> 注：`.doc` 解析依赖 macOS 的 `textutil`，仅支持 darwin；`.ppt` 不支持（需 LibreOffice）。

## 查询流程

1. 用户输入 → embedding → FAISS + BM25 并行检索 → RRF 融合排序
2. Top-K 文本块作为 LLM 上下文；关键词命中图片/视频意图时，按距离阈值匹配媒体
3. LCEL 链（`ChatPromptTemplate | ChatOpenAI(qwen-flash) | StrOutputParser`）生成回答

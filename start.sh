#!/usr/bin/env bash
# start.sh — 启动 Web 服务（火山云 Serverless 运行阶段执行；本地亦可使用）
#
# 前置：依赖已由 build.sh 装到 .pylibs/（PYTHONPATH 挂载，见 build.sh 头注释）。
# 环境变量注入两把 API Key（互不相通，见 config.py）：
#   DASHSCOPE_TOKEN_PLAN_API_KEY  Token Plan 专属密钥 —— 意图识别 + 回答生成（chat）
#   DASHSCOPE_API_KEY             普通百炼密钥     —— embedding + rerank
# 平台注入的 PORT 自动生效（默认 8081）；服务监听 0.0.0.0 供网关转发。
set -euo pipefail
cd "$(dirname "$0")"

# 依赖解析：.pylibs（build.sh 产物）优先；无则兼容旧 .venv / 系统 Python
LIBDIR="${PYLIBS_DIR:-.pylibs}"
if [ -d "$LIBDIR" ]; then
  export PYTHONPATH="$PWD/$LIBDIR${PYTHONPATH:+:$PYTHONPATH}"
  PY="${PYTHON:-python3}"
elif [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
else
  PY="${PYTHON:-python3}"
fi

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8081}"

# 只读文件系统（典型 Serverless 场景）：会话历史 SQLite 落到可写目录
if [ ! -w . ]; then
  export HISTORY_DB_PATH="${HISTORY_DB_PATH:-/tmp/disney_history.db}"
  echo "[start] 项目目录只读，会话历史改用 $HISTORY_DB_PATH"
fi

# 逐项提醒缺失项（不阻断启动，日志里一眼看清部署包/环境变量是否齐）
[ -f disney_index/index.faiss ] || echo "[start] ⚠️ 缺少 disney_index/index.faiss —— 检索不可用（本地 src/build_index.py 生成后随包上传）"
[ -n "${DASHSCOPE_TOKEN_PLAN_API_KEY:-}" ] || echo "[start] ⚠️ 未设置 DASHSCOPE_TOKEN_PLAN_API_KEY（chat 将失败）"
[ -n "${DASHSCOPE_API_KEY:-}" ] || echo "[start] ⚠️ 未设置 DASHSCOPE_API_KEY（embedding/rerank 将失败）"

echo "[start] Web 启动: http://$HOST:$PORT (Python $($PY -V 2>&1), 依赖: ${LIBDIR})"
exec "$PY" src/web_app.py

#!/usr/bin/env bash
# build.sh — 依赖安装（火山云 Serverless 构建阶段执行；本地亦可使用）
#
# 统一用 pip --target 装到代码目录下的 .pylibs/，不建 venv、不碰系统/用户目录——
# Serverless 平台（如 vefaas）以 nobody 用户在受限环境构建，venv 与 user site
# 都可能出现"pip 装完、解释器看不见"的错位。校验与 start.sh 运行时通过
# PYTHONPATH 挂载同一目录，保证所见即所装。
# 索引不在此构建（嵌入调用花钱且慢），disney_index/ 需随代码包上传。
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY=python
LIBDIR="${PYLIBS_DIR:-.pylibs}"

echo "[build] 安装依赖到 $LIBDIR/（解释器: $($PY -V 2>&1)）"
# PyPI 直连慢/卡时可在控制台配环境变量换镜像（pip 原生识别）：
#   PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
"$PY" -m pip install --target "$LIBDIR" -r requirements.txt

echo "[build] 校验（与运行时同方式: PYTHONPATH=$LIBDIR）"
PYTHONPATH="$LIBDIR" "$PY" - <<'EOF'
import fastapi, uvicorn, faiss, numpy, jieba, rank_bm25, langchain, dashscope  # noqa: F401
print("[build] 依赖校验通过 ✓")
EOF

if [ -f disney_index/index.faiss ]; then
  echo "[build] 索引已携带: disney_index/index.faiss"
else
  echo "[build] ⚠️ 未发现 disney_index/index.faiss —— 请在本地先执行 src/build_index.py 生成，再随代码包上传"
fi

echo "[build] 完成"

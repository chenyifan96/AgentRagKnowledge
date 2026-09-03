# -*- coding: utf-8 -*-
"""提示词加载器 — 从 src/prompts/*.yaml 读取提示词（进程内缓存）

提示词集中在 src/prompts/ 目录用 YAML 管理，代码只引用不内嵌，
方便单独审阅/调优提示词而无需翻代码：
    intent.yaml   意图识别（system + few-shot + 多轮 history 模板）
    answer.yaml   回答生成（system + user 模板）

注意：加载结果有进程内缓存，修改 yaml 后需重启程序生效。
"""
import os

import yaml

_PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
_cache = {}


def load_prompt(name: str) -> dict:
    """按名字加载提示词（name 可带可不带 .yaml 后缀），重复加载走缓存"""
    key = name[:-5] if name.endswith(".yaml") else name
    if key not in _cache:
        path = os.path.join(_PROMPTS_DIR, key + ".yaml")
        with open(path, "r", encoding="utf-8") as f:
            _cache[key] = yaml.safe_load(f)
    return _cache[key]

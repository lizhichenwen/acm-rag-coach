# -*- coding: utf-8 -*-
"""回答引用核验：把「可溯源」从提示词要求变成可检查的输出契约。

生成模型被要求在回答中用 [1]、[2] 标注资料编号，但仅靠提示词无法保证它
真的做到了：它可能一个引用都不写，也可能写出超过资料条数的编号。这里在
生成结束后做零额外模型调用的确定性核验，并把结果放进 SSE done 事件和
历史消息里，供前端提示与后续评测统计。

边界：
- 只识别代码块、行内代码、数学公式之外的 ``[n]``；
- ``dp[1]`` 这类标识符下标不算引用（引用组左侧不能紧邻标识符字符）；
- 这是「引用编号是否有效」的检查，不是「引用内容是否被资料蕴含」的语义
  蕴含判断；后者需要人工或独立 LLM 裁判，不能由本模块声称完成。
"""
from __future__ import annotations

import re

_FENCED = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE = re.compile(r"`[^`\n]*`")
_MATH_BLOCK = re.compile(r"\$\$[\s\S]*?\$\$")
_MATH_INLINE = re.compile(r"\$[^$\n]+\$")
# 一串 [1][2] / [1, 2] 算一个引用组；左侧不能紧邻标识符或已经处于下标链中。
_CITATION_GROUP = re.compile(
    r"(?<![A-Za-z0-9_\]])(?:\[\s*\d{1,2}(?:\s*[,，、]\s*\d{1,2})*\s*\]\s*)+"
)
_NUMBER = re.compile(r"\d{1,2}")


def _mask_non_prose(text: str) -> str:
    """把代码/数学片段替换为空格，避免把数组下标误判成引用编号。"""
    out = _FENCED.sub(" ", text or "")
    out = _MATH_BLOCK.sub(" ", out)
    out = _INLINE.sub(" ", out)
    return _MATH_INLINE.sub(" ", out)


def extract_citation_markers(answer: str) -> list[int]:
    """按出现顺序返回正文中的引用编号（重复保留）。"""
    prose = _mask_non_prose(answer)
    found: list[int] = []
    for group in _CITATION_GROUP.findall(prose):
        found.extend(int(value) for value in _NUMBER.findall(group))
    return found


def check_citations(answer: str, sources: list[dict] | None) -> dict:
    """核对回答中的 [n] 是否落在本轮实际提供的资料编号范围内。"""
    available = len(sources or [])
    markers = extract_citation_markers(answer or "")
    unique = sorted(set(markers))
    valid = [m for m in unique if 1 <= m <= available]
    invalid = [m for m in unique if m < 1 or m > available]

    if available == 0:
        status = "not_applicable" if not markers else "invalid"
    elif not markers:
        status = "missing"
    elif invalid:
        status = "invalid"
    else:
        status = "ok"

    return {
        "status": status,
        "markers_total": len(markers),
        "unique_markers": len(unique),
        "valid_markers": valid,
        "invalid_markers": invalid,
        "cited_sources": len(valid),
        "available_sources": available,
        "source_coverage": round(len(valid) / available, 4) if available else 0.0,
        "needs_attention": status in ("missing", "invalid"),
    }

# -*- coding: utf-8 -*-
"""知识点掌握度更新：可解释的贝叶斯知识追踪（BKT）。

原有实现是“AC +0.12 / 错 -0.06”的固定步长，存在两个问题：
1. AC 分支的 diagnose() 返回空 points，导致做对时从未真正更新过掌握度；
2. 固定步长不考虑猜测/失误：蒙对与真会、笔误与不会的观测强度应当不同。

这里采用 Corbett & Anderson (1995) 的经典四参数 BKT 作为轻量替代：
    p_init=0.30（初始已掌握概率）
    p_learn=0.15（每次练习后从未掌握变为掌握的概率）
    p_slip=0.10（已掌握却答错的概率）
    p_guess=0.20（未掌握却蒙对的概率）
每次观测先做贝叶斯后验更新，再做学习转移，结果仍在 [0,1]。
不是深度学习知识追踪，也不声称预测准确率；无额外依赖、可离线单测。
"""
from __future__ import annotations

P_INIT = 0.30
P_LEARN = 0.15
P_SLIP = 0.10
P_GUESS = 0.20


def update_mastery(p_known: float, correct: bool) -> float:
    """由一次判题结果更新「已掌握」概率（BKT 后验 + 学习转移）。"""
    p = max(1e-4, min(1 - 1e-4, float(p_known)))
    if correct:
        numerator = p * (1 - P_SLIP)
        denominator = numerator + (1 - p) * P_GUESS
    else:
        numerator = p * P_SLIP
        denominator = numerator + (1 - p) * (1 - P_GUESS)
    posterior = numerator / denominator if denominator > 0 else p
    updated = posterior + (1 - posterior) * P_LEARN
    return round(max(0.0, min(1.0, updated)), 4)


def mastery_level(value: float) -> str:
    """给前端/接口的统一分档文案（与 frontend 的阈值保持一致）。"""
    if value < 0.35:
        return "薄弱"
    if value < 0.80:
        return "巩固中"
    return "已掌握"

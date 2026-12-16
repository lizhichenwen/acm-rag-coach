# -*- coding: utf-8 -*-
"""薄弱点驱动的自适应练习推荐（服务层，不再由前端拼装）。

流程：读取 BKT 掌握度 → 取最低的 N 个知识点 → 用知识点到题库标签的映射
检索可见条目 → 按「未练过 > 难度匹配 > 精讲优先」选出一组「1 条精讲 +
若干练习题」，返回推荐理由。目标难度由掌握度决定（＜0.35 简单 / ＜0.8 中等 /
≥0.8 困难），从而做到有依据的难度自适应，而不是随机抽题。

这是可解释的规则策略，不声称与某种强化学习/知识追踪推荐算法等价。
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from acm_coach.db.repositories import (
    DiagnosisRepository, KnowledgeRepository, PracticeRepository,
)

# 数据集标签是「学生口语/题库标签」，与 30 个知识点编号的确定性映射。
KP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "KP01": ("输入输出",), "KP02": ("模拟",), "KP03": ("数组",),
    "KP04": ("字符串", "KMP"), "KP05": ("排序",), "KP06": ("二分查找", "二分"),
    "KP07": ("二分答案",), "KP08": ("排序",), "KP09": ("双指针",),
    "KP10": ("滑动窗口",), "KP11": ("前缀和",), "KP12": ("差分",),
    "KP13": ("栈",), "KP14": ("队列",), "KP15": ("堆", "优先队列"),
    "KP16": ("链表",), "KP17": ("哈希",), "KP18": ("BFS", "DFS", "搜索"),
    "KP19": ("并查集",), "KP20": ("拓扑排序",), "KP21": ("最短路",),
    "KP22": ("最小生成树",), "KP23": ("动态规划",), "KP24": ("背包",),
    "KP25": ("区间 DP", "区间动态规划"), "KP26": ("树形 DP", "树形动态规划"),
    "KP27": ("贪心",), "KP28": ("数论",), "KP29": ("位运算", "状压"),
    "KP30": ("复杂度", "时间复杂度"),
}

_DIFFICULTY_ORDER = {"简单": 0, "中等": 1, "困难": 2}
_GUIDE_SOURCES = ("curated", "manual")


def target_difficulty(mastery: float) -> str:
    if mastery < 0.35:
        return "简单"
    if mastery < 0.80:
        return "中等"
    return "困难"


def _rows_to_items(rows, target: str) -> list[dict]:
    target_order = _DIFFICULTY_ORDER[target]
    items = []
    for row in rows:
        d = _DIFFICULTY_ORDER.get(row.difficulty)
        # 未知难度排在最后；同难度下 newer 不作为推荐依据（SQL 顺序已无意义）。
        distance = abs(d - target_order) if d is not None else 9
        items.append({
            "id": row.id, "title": row.title, "difficulty": row.difficulty,
            "tags": row.tags or "", "source": row.source, "url": row.url or "",
            "kind": "guide" if row.source in _GUIDE_SOURCES else "exercise",
            "difficulty_distance": distance,
        })
    return items


def recommend_for_user(db: Session, user_id: int, top_n_points: int = 3,
                       per_point: int = 4) -> list[dict]:
    skills = DiagnosisRepository(db).skills(user_id)
    if not skills:
        return []
    top_n_points = max(1, min(int(top_n_points), 8))
    per_point = max(1, min(int(per_point), 12))
    practiced = {x["knowledge_id"] for x in PracticeRepository(db).list(user_id)}
    repo = KnowledgeRepository(db)
    out: list[dict] = []
    seen: set[str] = set()

    for skill in skills[:top_n_points]:
        pid = skill["point_id"]
        name = skill["point_name"]
        mastery = float(skill["mastery"])
        target = target_difficulty(mastery)
        pool: list[dict] = []
        for keyword in KP_KEYWORDS.get(pid, (name,)):
            rows, _ = repo.search(keyword=keyword, page=1, size=80,
                                  include_restricted=False)
            pool.extend(_rows_to_items(rows, target))
        # 去重（多个关键词可能命中同一题）
        unique: dict[str, dict] = {}
        for item in pool:
            if item["id"] not in seen:
                unique.setdefault(item["id"], item)
        ordered = sorted(unique.values(), key=lambda x: (
            bool(x["id"] in practiced),         # 已练过的排后
            x["kind"] == "exercise",             # 同条件下精讲先（先学后练）
            x["difficulty_distance"],            # 难度更匹配优先
            x["id"],                             # 稳定排序
        ))
        guides = [x for x in ordered if x["kind"] == "guide"]
        exercises = [x for x in ordered if x["kind"] == "exercise"]
        chosen: list[dict] = []
        if per_point >= 2 and guides:
            chosen.append(guides[0])
        chosen.extend(exercises[: max(0, per_point - len(chosen))])
        if len(chosen) < per_point:
            chosen.extend([g for g in guides if g not in chosen][:per_point - len(chosen)])

        basis = f"掌握度 {mastery:.2f}（{skill.get('level', '')}）"
        for item in chosen[:per_point]:
            seen.add(item["id"])
            kind_label = "精讲" if item["kind"] == "guide" else "练习题"
            reason = (
                f"{basis}，目标难度「{target}」；推荐{kind_label}"
                + ("，已练过可复刷" if item["id"] in practiced else "，尚未练习")
            )
            out.append({
                **{k: v for k, v in item.items() if k != "difficulty_distance"},
                "point_id": pid, "point_name": name, "mastery": mastery,
                "target_difficulty": target, "reason": reason,
                "practiced": item["id"] in practiced,
            })
    return out

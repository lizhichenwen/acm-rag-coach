# -*- coding: utf-8 -*-
"""知识点与错因体系（诊断模块的标签约束）。

大模型只能从这里的编号里选，避免它自由发挥、自造分类；
规则引擎也复用同一套编号，保证"规则判"与"模型判"可比。
"""
from __future__ import annotations

import re

KNOWLEDGE_POINTS = [
    ("KP01", "输入输出与格式", "A 基础与模拟"), ("KP02", "循环与模拟", "A 基础与模拟"),
    ("KP03", "数组与下标", "A 基础与模拟"), ("KP04", "字符串处理", "A 基础与模拟"),
    ("KP05", "排序", "B 排序与查找"), ("KP06", "二分查找", "B 排序与查找"),
    ("KP07", "二分答案", "B 排序与查找"), ("KP08", "结构体排序", "B 排序与查找"),
    ("KP09", "双指针", "C 双指针与区间"), ("KP10", "滑动窗口", "C 双指针与区间"),
    ("KP11", "前缀和", "C 双指针与区间"), ("KP12", "差分", "C 双指针与区间"),
    ("KP13", "栈", "D 数据结构"), ("KP14", "队列与双端队列", "D 数据结构"),
    ("KP15", "堆与优先队列", "D 数据结构"), ("KP16", "链表", "D 数据结构"),
    ("KP17", "哈希表", "D 数据结构"), ("KP18", "DFS 与 BFS", "E 图论"),
    ("KP19", "并查集", "E 图论"), ("KP20", "拓扑排序", "E 图论"),
    ("KP21", "最短路", "E 图论"), ("KP22", "最小生成树", "E 图论"),
    ("KP23", "线性 DP", "F 动态规划"), ("KP24", "背包 DP", "F 动态规划"),
    ("KP25", "区间 DP", "F 动态规划"), ("KP26", "树形 DP", "F 动态规划"),
    ("KP27", "贪心", "G 贪心与数学"), ("KP28", "数论", "G 贪心与数学"),
    ("KP29", "位运算", "G 贪心与数学"), ("KP30", "复杂度分析", "G 贪心与数学"),
]

ERROR_TYPES = [
    ("ET01", "语法错误", "A 编译与语法"), ("ET02", "头文件/类型不匹配", "A 编译与语法"),
    ("ET03", "数组越界", "B 运行错误"), ("ET04", "空指针/未初始化", "B 运行错误"),
    ("ET05", "除零/取模", "B 运行错误"), ("ET06", "递归栈溢出", "B 运行错误"),
    ("ET07", "复杂度不达标", "C 运行超时"), ("ET08", "死循环", "C 运行超时"),
    ("ET09", "常数过大/IO 慢", "C 运行超时"), ("ET10", "边界条件遗漏", "D 答案错误"),
    ("ET11", "题意理解偏差", "D 答案错误"), ("ET12", "算法/贪心策略错误", "D 答案错误"),
    ("ET13", "DP 状态或转移错误", "D 答案错误"), ("ET14", "整数溢出/精度问题", "E 实现细节"),
    ("ET15", "输出格式错误", "E 实现细节"),
]

KP_BY_ID = {k[0]: {"id": k[0], "name": k[1], "category": k[2]} for k in KNOWLEDGE_POINTS}
ET_BY_ID = {e[0]: {"id": e[0], "name": e[1], "category": e[2]} for e in ERROR_TYPES}


def kp_prompt_list() -> str:
    return " / ".join(f"{k[0]} {k[1]}" for k in KNOWLEDGE_POINTS)


def et_prompt_list() -> str:
    return " / ".join(f"{e[0]} {e[1]}" for e in ERROR_TYPES)


def kp_name(kp_id: str) -> str:
    return KP_BY_ID.get(kp_id, {}).get("name", kp_id)


def et_name(et_id: str) -> str:
    return ET_BY_ID.get(et_id, {}).get("name", et_id)


# AC 时没有错因可用于定位知识点；从题目标题 / 代码里的算法信号做保守归档，
# 仅用于把「做对了」记到对应的掌握度上，不当作错因结论。
_TITLE_RULES = (
    ("KP24", ("01背包", "完全背包", "多重背包", "背包")),
    ("KP25", ("区间 dp", "区间dp", "石子合并", "区间动态规划")),
    ("KP26", ("树形 dp", "树形dp", "树上dp", "没有上司的舞会")),
    ("KP07", ("二分答案",)),
    ("KP06", ("二分查找", "旋转排序数组", "lower_bound", "upper_bound", "二分")),
    ("KP21", ("最短路", "dijkstra", "spfa", "bellman-ford", "floyd")),
    ("KP22", ("最小生成树", "kruskal", "prim")),
    ("KP19", ("并查集",)),
    ("KP20", ("拓扑排序",)),
    ("KP18", ("bfs", "dfs", "迷宫", "岛屿", "强连通", "tarjan", "搜索", "回溯", "八数码")),
    ("KP10", ("滑动窗口",)),
    ("KP11", ("前缀和",)),
    ("KP12", ("差分",)),
    ("KP09", ("双指针", "三数之和", "接雨水")),
    ("KP14", ("单调队列", "队列")),
    ("KP15", ("优先队列", "堆", "合并果子")),
    ("KP16", ("链表",)),
    ("KP17", ("哈希表", "两数之和", "哈希")),
    ("KP13", ("单调栈", "栈", "表达式求值")),
    ("KP04", ("字符串", "kmp", "manacher", "回文", "trie", "字典树", "后缀数组")),
    ("KP05", ("排序",)),
    ("KP08", ("结构体排序",)),
    ("KP01", ("输入输出", "快速读入", "输入优化", "输出格式")),
    ("KP02", ("模拟", "循环")),
    ("KP03", ("数组", "下标")),
    ("KP29", ("位运算", "lowbit", "异或", "状压", "状态压缩")),
    ("KP28", ("数论", "素数", "筛", "gcd", "最大公约数", "快速幂", "逆元",
              "组合数", "欧拉", "扩展欧几里得", "质因数", "费马")),
    ("KP30", ("复杂度", "时间复杂度", "tle")),
    ("KP27", ("贪心", "区间调度", "活动选择", "跳跃游戏")),
    ("KP23", ("动态规划", "dp", "最长递增子序列", "最长公共子序列", "最长回文子串",
              "最大子数组和", "记忆化搜索", "数位", "概率", "期望")),
)

_CODE_KP_RULES = (
    ("KP23", r"dp\s*\["),
    ("KP15", r"priority_queue|make_heap|heapq"),
    ("KP06", r"lower_bound|upper_bound|binary_search"),
    ("KP17", r"unordered_map|unordered_set|map\s*<|dict\s*\("),
    ("KP18", r"vector\s*<\s*vector|vector\s*<\s*pair|queue\s*<|deque|dfs\s*\(|\bvis\s*\["),
    ("KP19", r"parent\s*\[|\bfa\s*\[|find\s*\("),
    ("KP21", r"0x3f3f3f3f|\bINF\b|dist\s*\["),
    ("KP28", r"\bgcd\b|\blcm\b|1e9\s*\+\s*7|\bmod\b"),
    ("KP05", r"sort\s*\("),
    ("KP13", r"stack\s*<"),
    ("KP11", r"\bpre\s*\[|\bprefix\b"),
    ("KP04", r"\bnxt\s*\[|\bfail\s*\[|\bkmp\b|trie|son\s*\["),
    ("KP07", r"while\s*\(\s*l\s*<\s*r"),
)


def infer_knowledge_points(code: str = "", problem_title: str = "",
                           limit: int = 3) -> list[str]:
    """从标题（优先）与 C++ 风格代码信号推断知识点；最多 ``limit`` 个。

    这是确定性关键词归档，不是语义理解，所以只用于 AC 的正向画像更新；
    非 AC 的错因仍由规则/LLM 诊断给出。
    """
    title = (problem_title or "").lower()
    found: list[str] = []

    def add(pid: str) -> None:
        if pid in KP_BY_ID and pid not in found and len(found) < limit:
            found.append(pid)

    for pid, keywords in _TITLE_RULES:
        if any(keyword in title for keyword in keywords):
            add(pid)
    if not found:
        for pid, pattern in _CODE_KP_RULES:
            if re.search(pattern, code or "", re.I):
                add(pid)
    return found

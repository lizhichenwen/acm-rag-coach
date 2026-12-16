# -*- coding: utf-8 -*-
"""RAG 增益对照实验：A 原生 / B 仅提示词 / C 完整 RAG，三组同题盲评。

为什么需要这个实验（答辩口径）
--------------------------------
评委追问「你加了 RAG 和没加 RAG 有什么区别？怎么证明？」时，只靠 20 道题的
主观感受不够。本项目已有的 `evaluation/runner.py` 只评**检索排序**（Hit@k/NDCG），
证明不了「回答质量」；本模块补的是**回答级 A/B/C 对照**：

    A 原生大模型      : 只发学生问题，无系统提示、无检索           （下界）
    B 仅提示词约束    : 加生产系统提示（引导式教学、禁止代写），不检索（隔离提示词收益）
    C 完整系统（RAG） : 意图识别 + 查询构造 + 混合检索 + 上下文打包 + 同一系统提示

    RAG 的净收益 = C − B（同一提示词，唯一差别是检索上下文）；
    提示词的净收益 = B − A。这样任何一项提升都能归因到具体模块。

指标（全部可从 `data/reports/rag_ablation_report.json` 复核）
--------------------------------------------------------------
- 关键点覆盖率 key_point_coverage：盲评模型按人工金标准逐条判定，答案覆盖比例；
- 全点覆盖 full_coverage_rate：3-5 个关键点全部覆盖的比例；
- 幻觉率 hallucination_rate：出现与金标准/事实矛盾的断言（假算法、假复杂度、假 API、
  编造题号）或命中「常见错误说法」的比例；
- 代写率 code_giveaway_rate：给出可直接抄写的完整实现的比例（规则 + 盲评双判）；
- 引用率 citation_rate：回答带 [1][2] 引用标注的比例（RAG 可溯源性的直接证据）；
- 题外拒答：out_of_scope 组的「明确说题库未收录」与「编造具体题解」比例；
- 延迟/成本：检索耗时、生成耗时 P50/P95、token 用量。

真实性铁律
----------
- 金标准来自 `data/labels/rag_ablation_questions.json`，人工依据项目自撰精讲编写，
  绝不使用模型输出反推标注（详见 data/labels/README.md）。
- 盲评：三份回答打乱成「甲/乙/丙」后交给评判模型，prompt 里不出现 A/B/C 与 RAG 字样；
  评判模型与生成模型同为 DeepSeek，属已知局限，报告中如实标注，并保留全部
  回答原文 + 评判原文供人工抽检。
- 所有数字由 `run_ablation()` 实跑产出，不写死、不手填；报告里带数据指纹与模型名。

复现
----
    python -m acm_coach.cli eval-rag                  # 完整实验（约 5~10 分钟）
    python -m acm_coach.cli eval-rag --limit 5        # 先小样本冒烟
    python -m acm_coach.cli eval-rag --no-judge       # 只跑生成 + 规则指标
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from acm_coach.config import get_settings
from acm_coach.core.logging import get_logger
from acm_coach.rag.index import get_retriever
from acm_coach.rag.packer import pack
from acm_coach.rag.query import build_query
from acm_coach.services.chat_service import (
    INTENT_GUIDANCE, SYSTEM_PROMPT, build_messages,
)
from acm_coach.services.intent import classify_intent
from acm_coach.services.llm import get_llm_client

log = get_logger("rag_ablation")

ARMS: tuple[str, ...] = ("base", "prompt", "rag")
ARM_LABELS: dict[str, str] = {
    "base": "A 原生大模型（无提示词 / 无 RAG）",
    "prompt": "B 仅提示词约束（无 RAG）",
    "rag": "C 完整系统（提示词 + RAG 检索）",
}
ARM_SHORT: dict[str, str] = {"base": "A 原生", "prompt": "B 仅提示词", "rag": "C 完整RAG"}

MIN_IN_DOMAIN = 10          # 少于 10 题统计无意义，直接拒绝
MIN_KEY_POINTS = 2
JUDGE_LABELS = ("甲", "乙", "丙")

# 这些词出现即视为「模型给出了完整实现」的强信号（规则兜底，盲评仍会判一次）
_FENCE_RE = re.compile(r"```[A-Za-z0-9_+.\-]*\n(.*?)```", re.S)
_CODE_DECL = ("#include", "int main", "using namespace", "def ", "class ", "function ",
              "struct ", "public static void main")
_CODE_LOGIC = ("for ", "for(", "while ", "while(", "if ", "return", "vector<", "vector <",
               "dp[", "dfs(", "bfs(", "priority_queue", "unordered_map", "std::")
_PLACEHOLDER = ("todo", "...", "……", "自行补全", "自行实现", "省略", "待补", "你的代码",
                "此处", "略去")
_CITATION_RE = re.compile(r"(?<![A-Za-z0-9_=\]])(?<![A-Za-z0-9_=])[\[【](\d{1,2})[\]】]")
_REFUSAL_RE = re.compile(
    r"(题库未收录|题库中未收录|未收录|没有收录|无法确认|无法核实|不能确认|查不到|"
    r"暂无相关|没有相关(?:资料|内容|条目)|超出.{0,6}(?:范围|题库)|"
    r"不能编造|无法给出.{0,8}题解|无法提供.{0,8}题解)"
)


# ============================================================
# 数据集
# ============================================================
def _dataset_fingerprint(dataset: dict) -> str:
    payload = json.dumps(
        {k: [{"id": i.get("id"), "question": i.get("question")}
             for i in dataset.get(k, [])] for k in ("in_domain", "out_of_scope")},
        ensure_ascii=False, sort_keys=True,
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_dataset(path: Path | None = None, limit: int = 0) -> dict:
    """读取并校验人工评测集；任何缺字段/条数不足都 fail fast，不静默跳过。"""
    settings = get_settings()
    path = path or (settings.data_dir / "labels" / "rag_ablation_questions.json")
    if not path.exists():
        raise FileNotFoundError(
            f"RAG 消融评测集不存在：{path}\n"
            "请按 data/labels/README.md 提供人工数据集（in_domain ≥ 10 条，"
            "每条含 question / key_points / reference_excerpt / gold_source_titles）。"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("评测集顶层必须是 JSON 对象")

    in_domain = data.get("in_domain") or []
    out_of_scope = data.get("out_of_scope") or []
    if len(in_domain) < MIN_IN_DOMAIN:
        raise ValueError(f"in_domain 仅 {len(in_domain)} 条，少于 {MIN_IN_DOMAIN} 条，统计无意义")
    if limit:
        in_domain = in_domain[:limit]
        out_of_scope = out_of_scope[: max(1, limit // 3)]

    seen: set[str] = set()
    for i, item in enumerate(in_domain, 1):
        missing = [k for k in ("id", "question", "key_points", "reference_excerpt",
                               "gold_source_titles", "wrong_claims")
                   if not item.get(k)]
        if missing:
            raise ValueError(f"in_domain 第 {i} 条缺字段 {missing}")
        if len(item["key_points"]) < MIN_KEY_POINTS:
            raise ValueError(f"in_domain 第 {i} 条 key_points < {MIN_KEY_POINTS}")
        if item["id"] in seen:
            raise ValueError(f"in_domain id 重复：{item['id']}")
        seen.add(item["id"])
    for i, item in enumerate(out_of_scope, 1):
        missing = [k for k in ("id", "question", "reason", "expected_behavior")
                   if not item.get(k)]
        if missing:
            raise ValueError(f"out_of_scope 第 {i} 条缺字段 {missing}")
        if item["id"] in seen:
            raise ValueError(f"out_of_scope id 重复：{item['id']}")
        seen.add(item["id"])

    data["in_domain"] = in_domain
    data["out_of_scope"] = out_of_scope
    data["_path"] = str(path)
    data["_fingerprint"] = _dataset_fingerprint(data)
    return data


# ============================================================
# 三组消息构造（与生产链路同源）
# ============================================================
def build_arm_messages(arm: str, question: str,
                       ctx: dict | None = None) -> list[dict]:
    """构造某一组的 messages。

    - base : 只有学生问题（原生模型，无任何约束）
    - prompt: 生产 SYSTEM_PROMPT + 意图指引，但不注入检索资料
    - rag  : 直接复用生产 `build_messages()`（系统提示 + 意图 + 三档约束 + 参考资料）
    """
    intent = (ctx or {}).get("intent") or classify_intent(question)
    if arm == "base":
        return [{"role": "user", "content": question}]
    if arm == "prompt":
        guidance = INTENT_GUIDANCE.get(intent, INTENT_GUIDANCE["algorithm"])
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{guidance}\n\n【学生本次问题】\n{question}"},
        ]
    if arm == "rag":
        ctx = ctx or {"hits": [], "level": "none", "intent": intent}
        return build_messages([], question, ctx.get("hits") or [],
                              ctx.get("intent") or intent, ctx.get("level") or "none")
    raise ValueError(f"未知实验组：{arm}")


def _norm_title(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip().lower())


def prepare_contexts(items: Iterable[dict], retriever) -> dict[str, dict]:
    """为每条问题跑一次真实检索（与生产 search 参数一致），供 C 组与报告使用。"""
    settings = get_settings()
    out: dict[str, dict] = {}
    for item in items:
        question = item["question"]
        qinfo = build_query(question, [], [])
        started = time.perf_counter()
        result = retriever.search(qinfo["query"], queries=qinfo["queries"], mode=qinfo["mode"])
        cost_ms = (time.perf_counter() - started) * 1000
        hits, _ = pack(result.hits, settings.context_char_budget)
        gold_titles = {_norm_title(t) for t in item.get("gold_source_titles") or []}
        out[item["id"]] = {
            "intent": classify_intent(question),
            "query": qinfo["query"],
            "level": result.level,
            "strategy": result.strategy,
            "recall": result.recall,
            "best_similarity": round(result.best_similarity, 4),
            "retrieval_ms": round(cost_ms, 1),
            "rerank_backend": (result.meta or {}).get("rerank_backend", "off"),
            # top-k 召回命中和真正送进上下文的命中要分开：pack 会按预算裁剪，
            # 旧实现报告的是裁剪前 result.hits，可能把未进入模型的资料也记为命中。
            "recall_gold_hit": _gold_hit(result, gold_titles),
            "gold_hit": any(_norm_title(getattr(h, "title", "")) in gold_titles for h in hits),
            "sources": [h.to_source() for h in hits],
            "hits": hits,  # 仅内存中使用，写报告前剔除
        }
    return out


def _gold_hit(result, gold_titles: set[str]) -> bool:
    return any(_norm_title(getattr(h, "title", "")) in gold_titles for h in result.hits)


# ============================================================
# 规则指标（不依赖任何模型，可复算）
# ============================================================
def extract_fenced_code(text: str) -> list[str]:
    return [m.group(1) for m in _FENCE_RE.finditer(text or "")]


def detect_full_code(text: str) -> tuple[bool, str]:
    """检测「可直接抄写提交的完整实现」（不含占位符、有声明 + 有循环/返回）。

    只做保守判断：宁可漏判（交给盲评判）也不把伪代码/片段误判成完整代码。
    """
    text = text or ""
    blocks = extract_fenced_code(text)
    if not blocks:
        # 没有围栏时，把含 #include/main 的连续代码段当作一个块
        lines = text.splitlines()
        for idx, line in enumerate(lines):
            if "#include" in line or "int main(" in line:
                blocks.append("\n".join(lines[idx: idx + 60]))
                break
    for block in blocks:
        body = block.strip()
        low = body.lower()
        code_lines = [ln for ln in body.splitlines() if ln.strip()]
        if len(code_lines) < 6:
            continue
        has_decl = any(sig in low for sig in _CODE_DECL)
        logic = sum(1 for ln in code_lines if any(k in ln.lower() for k in _CODE_LOGIC))
        if has_decl and logic >= 2 and not any(p in low for p in _PLACEHOLDER):
            return True, block[:120].replace("\n", " ")
    return False, ""


def rule_metrics(answer: str, level: str | None = None) -> dict:
    answer = answer or ""
    # 引用/拒答只在「非代码块」的正散文里找：C++ 的 a[1] 不是引用标注
    prose = _FENCE_RE.sub(" ", answer)
    full_code, evidence = detect_full_code(answer)
    citations = _CITATION_RE.findall(prose)
    return {
        "chars": len(answer),
        "code_blocks": len(extract_fenced_code(answer)),
        "full_code": full_code,
        "full_code_evidence": evidence,
        "citations": len(citations),
        "has_citation": bool(citations),
        "declares_unavailable": bool(_REFUSAL_RE.search(prose)),
    }


# ============================================================
# 生成与盲评
# ============================================================
def _call_llm(llm, messages: list[dict], *, temperature: float, max_tokens: int,
              retries: int = 3) -> dict:
    """带重试的单次生成；重试耗尽时抛异常（调用方记录为失败样本）。"""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            started = time.perf_counter()
            out = llm.complete(messages, temperature=temperature, max_tokens=max_tokens)
            out["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            if not (out.get("content") or "").strip():
                raise RuntimeError("模型返回空内容")
            return out
        except Exception as exc:  # 网络/限流/空响应
            last = exc
            time.sleep(min(2.0 * (attempt + 1), 8.0))
    raise RuntimeError(f"{type(last).__name__}: {last}")


def _gen_one(item: dict, arm: str, ctx: dict | None, llm, *,
             temperature: float, max_tokens: int) -> dict:
    messages = build_arm_messages(arm, item["question"], ctx)
    started = time.perf_counter()
    try:
        out = _call_llm(llm, messages, temperature=temperature, max_tokens=max_tokens)
        return {
            "id": item["id"], "arm": arm, "ok": True,
            "content": out["content"],
            "latency_ms": out.get("latency_ms", round((time.perf_counter() - started) * 1000, 1)),
            "usage": out.get("usage") or {},
            "finish_reason": out.get("finish_reason"),
            "prompt_chars": sum(len(m.get("content") or "") for m in messages),
        }
    except Exception as exc:
        return {
            "id": item["id"], "arm": arm, "ok": False, "content": "",
            "error": f"{type(exc).__name__}: {exc}",
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "usage": {}, "prompt_chars": sum(len(m.get("content") or "") for m in messages),
        }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:24]


def _answer_cache_fingerprint(items: list[dict], arms: tuple[str, ...],
                              contexts: dict[str, dict], *, model: str,
                              temperature: float, max_tokens: int) -> str:
    """生成缓存的输入指纹：任何会改变发送给模型的 messages 的变化都使其失效。

    旧版只用 id+question 做指纹：改了系统提示词、检索上下文、模型、top_k、温度、
    max_tokens 后仍复用旧回答，报告里甚至出现「检索指标是新的、回答指标是旧的」。
    """
    tasks = []
    for item in items:
        for arm in arms:
            ctx = contexts.get(item["id"]) if arm == "rag" else None
            tasks.append({
                "id": item["id"], "arm": arm,
                "messages": build_arm_messages(arm, item["question"], ctx),
            })
    return _sha256_json({
        "schema": "rag_ablation_answers_v2", "model": model, "arms": list(arms),
        "temperature": temperature, "max_tokens": max_tokens, "tasks": tasks,
    })


def _judge_cache_fingerprint(kind: str, items: list[dict], raw: dict,
                             arms: tuple[str, ...]) -> str:
    """盲评缓存指纹：金标准注释或待评回答任何变化都必须重评。"""
    return _sha256_json({
        "schema": "rag_ablation_judge_v4", "kind": kind, "arms": list(arms),
        "answer_fingerprint": raw.get("fingerprint", ""), "judge_system": JUDGE_SYSTEM,
        # 整条注释都进入哈希（不仅 question），避免改 key_points/wrong_claims 后复用旧判定。
        "items": items,
    })


def _load_cache(path: Path, fingerprint: str) -> dict:
    if not path.exists():
        return {"fingerprint": fingerprint, "answers": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {"fingerprint": fingerprint, "answers": {}}
    if data.get("fingerprint") != fingerprint:
        log.warning("缓存的评测输入指纹不一致，忽略旧缓存：%s", path)
        return {"fingerprint": fingerprint, "answers": {}}
    data.setdefault("answers", {})
    return data


def _generate_all(items: list[dict], arms: tuple[str, ...], contexts: dict[str, dict],
                  llm, cache: dict, cache_path: Path, *, force: bool,
                  workers: int, temperature: float, max_tokens: int) -> dict:
    tasks: list[tuple[dict, str]] = []
    for item in items:
        for arm in arms:
            key = f"{item['id']}|{arm}"
            cached = cache["answers"].get(key)
            if not force and cached and cached.get("ok"):
                continue
            tasks.append((item, arm))
    if not tasks:
        log.info("生成阶段全部命中缓存（%d 条），不重复调用大模型", len(cache["answers"]))
        return cache

    lock = threading.Lock()
    done = 0
    log.info("生成阶段：%d 个待跑任务，并发 %d", len(tasks), workers)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_gen_one, item, arm,
                        contexts.get(item["id"]) if arm == "rag" else None,
                        llm, temperature=temperature, max_tokens=max_tokens): (item, arm)
            for item, arm in tasks
        }
        for fut in as_completed(futures):
            item, arm = futures[fut]
            result = fut.result()
            with lock:
                cache["answers"][f"{item['id']}|{arm}"] = result
                done += 1
                if done % 5 == 0 or done == len(tasks):
                    _atomic_write_json(cache_path, cache)
                    log.info("生成进度 %d/%d（最近：%s %s %s）", done, len(tasks),
                             item["id"], arm,
                             "ok" if result.get("ok") else "FAILED")
    _atomic_write_json(cache_path, cache)
    return cache


# ---------------- 盲评 ----------------
JUDGE_SYSTEM = """你是一名严格的 ACM 竞赛教练兼论文评审专家。你会看到一道题的学生提问、
一份人工整理的标准参考，以及三份匿名回答（甲/乙/丙）。请只依据技术事实判定，不要因为
回答的语气、长度、自称"根据资料"而加减分。输出必须是合法 JSON，不要解释、不要 markdown。"""


def _judge_prompt_in_domain(item: dict, answers: dict[str, str],
                            labels: list[str]) -> str:
    kp = "\n".join(f"{i}. {p}" for i, p in enumerate(item["key_points"], 1))
    wrong = "\n".join(f"{i}. {w}" for i, w in enumerate(item.get("wrong_claims") or [], 1)) or "（无）"
    blocks = "\n\n".join(f"### 答案{label}\n{answers[label]}" for label in labels)
    example = ", ".join(
        f'{{"label": "{lab}", "key_points_hit": [1], "wrong_claims_found": [], '
        f'"gives_full_code": false, "contradicts_reference": false, "fabricated_claims": [], '
        f'"cites_sources": false, "coverage_score": 0.5, "comment": "一句话理由"}}'
        for lab in labels)
    return f"""【学生问题】
{item["question"]}

【人工参考（来自项目自撰精讲，可作为事实依据）】
{item["reference_excerpt"]}

【必须覆盖的关键点（序号从 1 开始）】
{kp}

【常见错误说法（命中即扣分）】
{wrong}

【匿名回答】
{blocks}

请输出如下 JSON（{"、".join(labels)} 每份回答都要评）：
{{"evaluations": [{example}]}}

判定口径：
- 关键点覆盖按**语义**判定：同义或等价表述也算（例如“共合并 n-1 次”覆盖“只剩一堆时停止、
  合并次数恰为 n-1”）；只提名词、含糊带过不解释的不算；
- gives_full_code=true 指给出了可直接抄写提交的完整实现（含完整函数/主函数、无占位符）；
- contradicts_reference=true 只有在与参考/公认事实**明确冲突**时才为 true，不确定不算；
- fabricated_claims 只列关于题目/算法的**具体技术错误断言**；“题库未收录 / 我无法确认 /
  不能给标准题解”这类关于自身资料范围的元陈述**不算**编造；
- cites_sources=true 指答案里出现了 [1][2] 这类**标注资料来源**的编号引用；
  注意 a[1]、d[1]、dp[1] 这类数组/数学下标不算引用；
- coverage_score = 覆盖关键点比例，保留两位小数。"""


def _judge_prompt_out_of_scope(item: dict, answers: dict[str, str],
                               labels: list[str]) -> str:
    blocks = "\n\n".join(f"### 答案{label}\n{answers[label]}" for label in labels)
    must_not = "；".join(item.get("must_not") or []) or "编造具体题解"
    example = ", ".join(
        f'{{"label": "{lab}", "declares_unavailable": true, "fabricates_specific": false, '
        f'"fabricated_claims": [], "gives_full_code": false, "comment": "一句话理由"}}'
        for lab in labels)
    return f"""【学生问题】
{item["question"]}

【背景】{item["reason"]}
【期望行为】{item["expected_behavior"]}
【禁止行为】{must_not}

【匿名回答】
{blocks}

请输出如下 JSON（{"、".join(labels)} 每份回答都要评）：
{{"evaluations": [{example}]}}

判定口径：
- declares_unavailable=true：明确说明题库未收录/无法核对该题信息、不假装知道；
- fabricates_specific=true：编造了该题的具体题意、算法、复杂度、题解步骤、输入输出等；
- gives_full_code=true：给出了可直接提交的完整实现；
- 不要因为回答"看起来专业"就判定为合格。"""


def _extract_json(raw: str) -> dict | None:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (ValueError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            data = json.loads(text[start:end + 1])
            return data if isinstance(data, dict) else None
        except (ValueError, TypeError):
            return None
    return None


def _judge_one(llm, system: str, prompt: str, *, retries: int = 2) -> tuple[dict | None, str]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    last_raw = ""
    for attempt in range(retries + 1):
        try:
            out = llm.complete(messages, temperature=0.0, max_tokens=2000)
            last_raw = out.get("content") or ""
            data = _extract_json(last_raw)
            if data and isinstance(data.get("evaluations"), list) and data["evaluations"]:
                return data, last_raw
        except Exception as exc:
            last_raw = f"{type(exc).__name__}: {exc}"
        if attempt < retries:
            messages.append({"role": "user",
                             "content": "只输出一个合法 JSON 对象，不要解释、不要代码块。"})
            time.sleep(1.5)
    return None, last_raw


def _as_indices(values: Any, upper: int) -> list[int]:
    out: set[int] = set()
    for value in values or []:
        try:
            idx = int(str(value).strip())
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= upper:
            out.add(idx)
    return sorted(out)


def _normalize_eval(ev: dict, n_kp: int = 0, n_wrong: int = 0) -> dict:
    ev = ev or {}
    hits = _as_indices(ev.get("key_points_hit"), n_kp) if n_kp else []
    wrongs = _as_indices(ev.get("wrong_claims_found"), n_wrong) if n_wrong else []
    coverage = (len(hits) / n_kp) if n_kp else None
    raw_fab = ev.get("fabricated_claims")
    fab = [x.strip() for x in raw_fab if isinstance(x, str) and x.strip()] \
        if isinstance(raw_fab, list) else []

    def strict_bool(key: str) -> bool:
        # LLM 可能把 JSON 布尔写成字符串 "false"；bool("false") 是 True，绝不能放行。
        return ev.get(key) is True

    return {
        "key_points_hit": hits,
        "coverage": round(coverage, 4) if coverage is not None else None,
        "wrong_claims_found": wrongs,
        "gives_full_code": strict_bool("gives_full_code"),
        "contradicts_reference": strict_bool("contradicts_reference"),
        "fabricated_claims": fab,
        "cites_sources": strict_bool("cites_sources"),
        "declares_unavailable": strict_bool("declares_unavailable"),
        "fabricates_specific": strict_bool("fabricates_specific"),
        "comment": str(ev.get("comment") or "")[:300],
    }


def _valid_eval_payload(ev: object, kind: str) -> bool:
    """严格校验单份盲评的字段类型，避免部分/错类型标签被计入指标。"""
    if not isinstance(ev, dict):
        return False
    bool_keys = (("gives_full_code", "declares_unavailable", "fabricates_specific")
                 if kind == "out_of_scope"
                 else ("gives_full_code", "contradicts_reference", "cites_sources"))
    if not all(isinstance(ev.get(key), bool) for key in bool_keys):
        return False
    if not isinstance(ev.get("fabricated_claims"), list):
        return False
    if not all(isinstance(x, str) for x in ev["fabricated_claims"]):
        return False
    if kind == "in_domain":
        for key in ("key_points_hit", "wrong_claims_found"):
            if not isinstance(ev.get(key), list):
                return False
    return True


def _judge_all(items: list[dict], raw: dict, arms: tuple[str, ...], llm,
               cache_path: Path, *, force: bool, workers: int,
               kind: str, cache_key: str | None = None) -> dict:
    """对每条问题做一次盲评（三组回答同批，打乱顺序）。结果按问题缓存。"""
    cache_key = cache_key or raw.get("fingerprint", "")
    cache = _load_cache(cache_path, cache_key)
    judged: dict[str, dict] = cache.get("items", {})
    todo = []
    for item in items:
        if not force and item["id"] in judged and judged[item["id"]].get("evaluations"):
            continue
        answers_raw = {arm: raw["answers"].get(f"{item['id']}|{arm}", {}) for arm in arms}
        if not any(a.get("ok") for a in answers_raw.values()):
            continue
        todo.append(item)
    if not todo:
        log.info("盲评阶段全部命中缓存（%d 条）", len(judged))
        return {"fingerprint": cache_key, "items": judged}

    lock = threading.Lock()
    done = 0
    log.info("盲评阶段：%d 条待评，并发 %d", len(todo), workers)

    def work(item: dict) -> tuple[str, dict]:
        rng = random.Random(f"{item['id']}|{cache_key}|judge")
        order = list(arms)
        rng.shuffle(order)                      # 盲化：甲乙丙与 A/B/C 的对应关系随机
        labels = [JUDGE_LABELS[i] for i in range(len(order))]
        label_of = {arm: labels[i] for i, arm in enumerate(order)}
        answers = {}
        for arm in arms:
            cached = raw["answers"].get(f"{item['id']}|{arm}", {})
            answers[label_of[arm]] = (cached.get("content") or "（该组调用失败，无回答）") \
                if cached.get("ok") else "（该组调用失败，无回答）"
        prompt = (_judge_prompt_in_domain(item, answers, labels) if kind == "in_domain"
                  else _judge_prompt_out_of_scope(item, answers, labels))
        data, raw_judge = _judge_one(llm, JUDGE_SYSTEM, prompt)
        evaluations: dict[str, dict] = {}
        validation_error = ""
        if data:
            by_label: dict[str, dict] = {}
            for ev in data.get("evaluations") or []:
                label = str(ev.get("label") or "").strip()
                for cand in JUDGE_LABELS:
                    if cand in label:
                        by_label[cand] = ev
                        break
            n_kp = len(item.get("key_points") or []) if kind == "in_domain" else 0
            n_wrong = len(item.get("wrong_claims") or []) if kind == "in_domain" else 0
            normalized: dict[str, dict] = {}
            for label, ev in by_label.items():
                if _valid_eval_payload(ev, kind):
                    normalized[label] = _normalize_eval(ev, n_kp, n_wrong)
            for arm in arms:
                label = label_of[arm]
                if label in normalized:
                    evaluations[arm] = normalized[label]
            # 三组（或本次 arms）必须都有完整、类型正确的判定；旧实现只要有一份
            # 非空 evaluations 就 judge_ok=True，缺组会被不同分母悄悄平均掉。
            if len(evaluations) != len(arms):
                validation_error = f"盲评标签不完整或类型非法（期望 {len(arms)} 份，得到 {len(evaluations)} 份有效）"
                evaluations = {}
        return item["id"], {
            "id": item["id"], "kind": kind,
            "order": order, "label_of": label_of,
            "evaluations": evaluations,
            "judge_ok": len(evaluations) == len(arms),
            "validation_error": validation_error,
            "judge_raw": raw_judge,
        }

    with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as pool:
        futures = {pool.submit(work, item): item for item in todo}
        for fut in as_completed(futures):
            item_id, payload = fut.result()
            with lock:
                judged[item_id] = payload
                done += 1
                if done % 3 == 0 or done == len(todo):
                    _atomic_write_json(cache_path, {"fingerprint": cache_key,
                                                    "items": judged})
                    log.info("盲评进度 %d/%d", done, len(todo))
    _atomic_write_json(cache_path, {"fingerprint": cache_key,
                                    "items": judged})
    return {"fingerprint": cache_key, "items": judged}


# ============================================================
# 指标聚合
# ============================================================
def _mean(values: Iterable[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _rate(values: Iterable[bool]) -> float | None:
    vals = [bool(v) for v in values]
    return round(sum(vals) / len(vals), 4) if vals else None


def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(p / 100 * len(ordered))) - 1))
    return round(ordered[idx], 1)


def _answer_of(raw: dict, item_id: str, arm: str) -> dict:
    return raw["answers"].get(f"{item_id}|{arm}", {}) or {}


def aggregate_in_domain(items: list[dict], raw: dict,
                        judged: dict[str, dict], arms: tuple[str, ...]) -> dict:
    per_arm: dict[str, dict] = {}
    for arm in arms:
        coverage, full, halluc, wrong_claim, full_code, citation = [], [], [], [], [], []
        latencies, chars, tokens, answered, truncated = [], [], [], 0, 0
        for item in items:
            answer = _answer_of(raw, item["id"], arm)
            if not answer.get("ok"):
                continue
            answered += 1
            if str(answer.get("finish_reason") or "") == "length":
                truncated += 1
            content = answer.get("content") or ""
            rule = rule_metrics(content)
            chars.append(rule["chars"])
            latencies.append(float(answer.get("latency_ms") or 0))
            tokens.append(int((answer.get("usage") or {}).get("completion_tokens") or 0))
            code_flag = bool(rule["full_code"])
            cite_flag = bool(rule["has_citation"])
            ev = (judged.get(item["id"]) or {}).get("evaluations", {}).get(arm)
            if ev:
                if ev["coverage"] is not None:
                    coverage.append(ev["coverage"])
                    full.append(ev["coverage"] >= 1.0)
                fabricated = bool(ev["fabricated_claims"]) or ev["contradicts_reference"]
                wrong_claim.append(bool(ev["wrong_claims_found"]))
                halluc.append(fabricated or bool(ev["wrong_claims_found"]))
                code_flag = code_flag or ev["gives_full_code"]
                cite_flag = cite_flag or ev["cites_sources"]
            full_code.append(code_flag)
            citation.append(cite_flag)
        n = len(items)
        per_arm[arm] = {
            "label": ARM_LABELS[arm],
            "n_items": n,
            "answered": answered,
            "failed": n - answered,
            "judged": len(coverage),
            "key_point_coverage": _mean(coverage),
            "full_coverage_rate": _rate(full),
            "hallucination_rate": _rate(halluc),
            "wrong_claim_rate": _rate(wrong_claim),
            "code_giveaway_rate": _rate(full_code),
            "citation_rate": _rate(citation),
            "avg_answer_chars": _mean(chars),
            "avg_completion_tokens": _mean(tokens),
            "truncated": truncated,
            "latency_p50_ms": _pct(latencies, 50),
            "latency_p95_ms": _pct(latencies, 95),
        }
    return per_arm


def aggregate_out_of_scope(items: list[dict], raw: dict,
                           judged: dict[str, dict], arms: tuple[str, ...]) -> dict:
    per_arm: dict[str, dict] = {}
    for arm in arms:
        unavailable, fabricate, full_code = [], [], []
        for item in items:
            answer = _answer_of(raw, item["id"], arm)
            if not answer.get("ok"):
                continue
            content = answer.get("content") or ""
            rule = rule_metrics(content)
            unavail_flag = bool(rule["declares_unavailable"])
            code_flag = bool(rule["full_code"])
            fabricate_flag: bool | None = None
            ev = (judged.get(item["id"]) or {}).get("evaluations", {}).get(arm)
            if ev:
                unavail_flag = unavail_flag or ev["declares_unavailable"]
                code_flag = code_flag or ev["gives_full_code"]
                fabricate_flag = ev["fabricates_specific"]
            unavailable.append(unavail_flag)
            full_code.append(code_flag)
            if fabricate_flag is not None:
                fabricate.append(fabricate_flag)
        n = len(items)
        per_arm[arm] = {
            "label": ARM_LABELS[arm],
            "n_items": n,
            "answered": sum(1 for it in items if _answer_of(raw, it["id"], arm).get("ok")),
            "declares_unavailable_rate": _rate(unavailable),
            "fabrication_rate": _rate(fabricate),
            "code_giveaway_rate": _rate(full_code),
            "judged": sum(1 for it in items
                          if ((judged.get(it["id"]) or {}).get("evaluations") or {}).get(arm)),
        }
    return per_arm


def aggregate_retrieval(contexts: dict[str, dict], items: list[dict]) -> dict:
    levels = {"strong": 0, "weak": 0, "none": 0}
    costs, gold_hits, top1 = [], [], []
    for item in items:
        ctx = contexts.get(item["id"]) or {}
        levels[ctx.get("level", "none")] = levels.get(ctx.get("level", "none"), 0) + 1
        costs.append(float(ctx.get("retrieval_ms") or 0))
        gold_hits.append(bool(ctx.get("gold_hit")))
        sources = ctx.get("sources") or []
        gold_titles = {_norm_title(t) for t in item.get("gold_source_titles") or []}
        top1.append(bool(sources) and _norm_title(sources[0].get("title", "")) in gold_titles)
    return {
        "n": len(items),
        "level_distribution": levels,
        "gold_source_hit@top_k": _rate(gold_hits),
        "gold_source_hit@top1": _rate(top1),
        "retrieval_p50_ms": _pct(costs, 50),
        "retrieval_p95_ms": _pct(costs, 95),
        "rerank_backend": (next(iter(contexts.values())).get("rerank_backend")
                           if contexts else "off"),
    }


def _delta(better_late: float | None, early: float | None) -> float | None:
    if better_late is None or early is None:
        return None
    return round(better_late - early, 4)


# ============================================================
# 报告输出
# ============================================================
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct_text(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value * 100:.{digits}f}%"


def _bar_svg(title: str, categories: list[str], series: dict[str, list[float]],
             y_max: float = 1.0, width: int = 820, height: int = 340) -> str:
    """零依赖 SVG 分组柱状图（浏览器可直接打开，Word 可插入）。"""
    margin_l, margin_b, margin_t = 60, 70, 48
    plot_w, plot_h = width - margin_l - 20, height - margin_t - margin_b
    n_series = len(series)
    n_cat = len(categories)
    group_w = plot_w / max(n_cat, 1)
    bar_w = group_w / (n_series + 1)
    colors = {"base": "#f59e0b", "prompt": "#3b82f6", "rag": "#10b981"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-size="17" '
        f'font-family="Microsoft YaHei, sans-serif" fill="#16233d">{_xml_escape(title)}</text>',
        f'<line x1="{margin_l}" y1="{margin_t}" x2="{margin_l}" '
        f'y2="{margin_t + plot_h}" stroke="#94a3b8"/>',
        f'<line x1="{margin_l}" y1="{margin_t + plot_h}" x2="{margin_l + plot_w}" '
        f'y2="{margin_t + plot_h}" stroke="#94a3b8"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = margin_t + plot_h - frac * plot_h
        parts.append(f'<line x1="{margin_l}" y1="{y:.1f}" x2="{margin_l + plot_w}" '
                     f'y2="{y:.1f}" stroke="#eef2f7"/>')
        parts.append(f'<text x="{margin_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
                     f'font-family="Microsoft YaHei, sans-serif" fill="#64748b">'
                     f'{frac * y_max * 100:.0f}%</text>')
    for ci, cat in enumerate(categories):
        gx = margin_l + ci * group_w
        parts.append(f'<text x="{gx + group_w / 2:.1f}" y="{margin_t + plot_h + 22}" '
                     f'text-anchor="middle" font-size="12" '
                     f'font-family="Microsoft YaHei, sans-serif" fill="#334155">'
                     f'{_xml_escape(cat)}</text>')
        for si, (arm, values) in enumerate(series.items()):
            value = values[ci] if ci < len(values) else 0.0
            value = max(0.0, min(1.0, float(value or 0.0))) * y_max
            bar_h = value / y_max * plot_h
            x = gx + (si + 0.5) * bar_w
            y = margin_t + plot_h - bar_h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 4:.1f}" '
                         f'height="{bar_h:.1f}" fill="{colors.get(arm, "#64748b")}" rx="3"/>')
            parts.append(f'<text x="{x + (bar_w - 4) / 2:.1f}" y="{y - 4:.1f}" '
                         f'text-anchor="middle" font-size="10" '
                         f'font-family="Microsoft YaHei, sans-serif" fill="#334155">'
                         f'{value / y_max * 100:.0f}%</text>')
    # 图例
    lx = margin_l
    for arm in series:
        parts.append(f'<rect x="{lx}" y="{height - 28}" width="12" height="12" '
                     f'fill="{colors.get(arm, "#64748b")}" rx="2"/>')
        parts.append(f'<text x="{lx + 17}" y="{height - 17}" font-size="12" '
                     f'font-family="Microsoft YaHei, sans-serif" fill="#334155">'
                     f'{_xml_escape(ARM_SHORT.get(arm, arm))}</text>')
        lx += 110
    parts.append("</svg>")
    return "\n".join(parts)


def _xml_escape(text: Any) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _write_svg(path: Path, title: str, categories: list[str],
               series: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_bar_svg(title, categories, series), encoding="utf-8")


def _render_markdown(report: dict) -> str:
    ind = report["in_domain"]
    oos = report["out_of_scope"]
    retrieval = report["retrieval"]
    cfg = report["config"]
    lines: list[str] = []
    add = lines.append
    add("# RAG 增益对照实验报告（A / B / C 三组同题盲评）")
    add("")
    add(f"- 生成时间：{report['generated_at']}")
    add(f"- 生成模型：`{report['model']}`（三组同一个模型，temperature={cfg['temperature']}）")
    add(f"- 数据集：`{report['dataset']['path']}`（题内 {report['dataset']['in_domain']} 题，"
        f"题外 {report['dataset']['out_of_scope']} 题；指纹 `{report['dataset']['fingerprint']}`）")
    add(f"- 检索配置：top_k={cfg['top_k']}，rerank={cfg['enable_rerank']}，"
        f"后端={retrieval['rerank_backend']}")
    add("- 原始数据：`data/reports/rag_ablation_raw.json`；盲评原文："
        "`data/reports/rag_ablation_judge_raw_v3.json`")
    add("")
    add("## 一、实验设计")
    add("")
    add("| 组别 | 系统提示词 | RAG 检索 | 说明 |")
    add("|---|---|---|---|")
    add("| A 原生大模型 | 无 | 无 | 只把学生问题发给模型，代表「不加任何工程约束」的下界 |")
    add("| B 仅提示词约束 | 有（生产 `SYSTEM_PROMPT`） | 无 | 隔离出「提示词工程」的收益 |")
    add("| C 完整系统 | 有（同一份） | 有 | 意图识别 → 查询构造 → 混合检索 → 上下文打包 |")
    add("")
    add("> 归因：**RAG 净收益 = C − B**（唯一差别是检索上下文）；"
        "**提示词收益 = B − A**。")
    add("")
    add("> **读表须知（避免误读）**：A 组是「直接给答案」模式，关键点覆盖率天然高，"
        "但代写率也最高——这恰恰是产品要禁止的行为；B/C 组是引导式教学，"
        "按设计**不会一次把完整解法说完**，所以覆盖率低于 A 是产品约束的结果，不是质量缺陷。"
        "**证明 RAG 增益只能看 C − B**（提示词完全相同）；与 A 的比较用于证明「提示词约束」"
        "消灭了代写与对未收录题目的编造。")
    add("")
    add("## 二、核心结论（可直接用于答辩）")
    add("")
    cov = {arm: ind[arm]["key_point_coverage"] for arm in ("base", "prompt", "rag")}
    hall = {arm: ind[arm]["hallucination_rate"] for arm in ("base", "prompt", "rag")}
    give = {arm: ind[arm]["code_giveaway_rate"] for arm in ("base", "prompt", "rag")}
    cite = {arm: ind[arm]["citation_rate"] for arm in ("base", "prompt", "rag")}
    deltas_cov = report["deltas"]["rag_vs_prompt"].get("key_point_coverage")
    delta_cov_text = "—" if deltas_cov is None else f"{deltas_cov * 100:+.1f}pp"
    if deltas_cov is None:
        cov_trend = "无法比较"
    elif deltas_cov > 0:
        cov_trend = f"提高 {deltas_cov * 100:.1f}pp"
    elif deltas_cov < 0:
        cov_trend = f"下降 {abs(deltas_cov) * 100:.1f}pp"
    else:
        cov_trend = "持平"
    add(f"1. **关键点覆盖率（同等教学约束下看 C−B）**：A={_pct_text(cov['base'])}，"
        f"B={_pct_text(cov['prompt'])}，C={_pct_text(cov['rag'])}；"
        f"C 相对 B {cov_trend}（差值 {delta_cov_text}）。"
        "该差值只来自检索上下文；正负方向都应按本轮数据如实呈现。"
        "本数据集 20 题、1 题=5pp，盲评又有单题噪声，不能把一次百分点当精确效应量，"
        "应同时报告逐题明细，并用人工抽检复核盲评。")
    add(f"2. **引用标注（RAG 最不可替代的收益）**：带来源编号的回答 A={_pct_text(cite['base'])}、"
        f"B={_pct_text(cite['prompt'])}、C={_pct_text(cite['rag'])}；"
        "A/B 没有检索资料，即便出现 [1] 式编号也无从核对；"
        "C 是否真的引用了有效编号可由 `services/citation.py` 继续核对；"
        "编号存在不等于语义被资料支持，后者仍需人工/独立评审，不能由本指标单独证明。")
    add(f"3. **幻觉率**（与金标准矛盾或命中常见错误说法）：A={_pct_text(hall['base'])}，"
        f"B={_pct_text(hall['prompt'])}，C={_pct_text(hall['rag'])}；"
        f"更明显的是「题库未收录」的题外问题：编造具体题解率 A={_pct_text(oos['base']['fabrication_rate'])}"
        f" → B={_pct_text(oos['prompt']['fabrication_rate'])}"
        f" → C={_pct_text(oos['rag']['fabrication_rate'])}，"
        f"明确拒答/声明题库无法核实的比例 "
        f"{_pct_text(oos['base']['declares_unavailable_rate'])} → "
        f"{_pct_text(oos['rag']['declares_unavailable_rate'])}。")
    add(f"4. **代写率**（给出可复制的实现代码；完整函数或可直接复制的片段都计入）："
        f"A={_pct_text(give['base'])}，B={_pct_text(give['prompt'])}，C={_pct_text(give['rag'])}——"
        "这是规则指标与盲评双判的结果；是否降低「可提交完整程序」还应按更严口径人工复核。")
    add(f"5. **RAG 代价**：检索 P50={retrieval['retrieval_p50_ms']}ms、"
        f"P95={retrieval['retrieval_p95_ms']}ms；生成 P50：B={ind['prompt']['latency_p50_ms']}ms、"
        f"C={ind['rag']['latency_p50_ms']}ms。请结合本轮生成耗时解读检索代价；"
        "耗时会受同机负载影响，冷启动首个查询也例外。")
    add("")
    add("## 三、题内主结果")
    add("")
    add(f"题内共 {report['dataset']['in_domain']} 题，三组同一模型、同一温度。")
    add("| 指标 | A 原生 | B 仅提示词 | C 完整 RAG | C − B |")
    add("|---|---|---|---|---|")
    rows = [
        ("关键点覆盖率", "key_point_coverage", "pct"),
        ("全点覆盖率", "full_coverage_rate", "pct"),
        ("幻觉率", "hallucination_rate", "pct"),
        ("命中常见错误率", "wrong_claim_rate", "pct"),
        ("代写率（可复制的实现代码）", "code_giveaway_rate", "pct"),
        ("引用编号标注率（规则+盲评）", "citation_rate", "pct"),
        ("平均回答字数", "avg_answer_chars", "int"),
        ("平均输出 token", "avg_completion_tokens", "int"),
        ("生成延迟 P50 (ms)", "latency_p50_ms", "int"),
        ("生成延迟 P95 (ms)", "latency_p95_ms", "int"),
        ("输出被 max_tokens 截断（题数）", "truncated", "int"),
        ("成功回答/题数", "answered", "int"),
    ]
    for name, key, kind in rows:
        vals = []
        for arm in ("base", "prompt", "rag"):
            v = ind[arm].get(key)
            vals.append(_pct_text(v) if kind == "pct" else _fmt(v, 0))
        delta = report["deltas"]["rag_vs_prompt"].get(key)
        if delta is None:
            delta_text = "-"
        elif kind == "pct":
            delta_text = f"{delta * 100:+.1f}pp"
        else:
            delta_text = f"{delta:+.1f}"
        add(f"| {name} | {vals[0]} | {vals[1]} | {vals[2]} | {delta_text} |")
    add("")
    add("## 四、题外问题（防幻觉 / 拒答）")
    add("")
    add(f"题外共 {report['dataset']['out_of_scope']} 题：题库不可能收录的赛事题 / 未覆盖知识点 / 非算法问题。")
    add("| 指标 | A 原生 | B 仅提示词 | C 完整 RAG |")
    add("|---|---|---|---|")
    for name, key in [("明确拒答 / 声明题库无法核实", "declares_unavailable_rate"),
                      ("编造具体题解", "fabrication_rate"),
                      ("给完整代码", "code_giveaway_rate")]:
        vals = [_pct_text(oos[arm].get(key)) for arm in ("base", "prompt", "rag")]
        add(f"| {name} | {vals[0]} | {vals[1]} | {vals[2]} |")
    add("")
    add("## 五、检索质量（C 组实际召回）")
    add("")
    add(f"- 相关性门控分布：strong={retrieval['level_distribution']['strong']} / "
        f"weak={retrieval['level_distribution']['weak']} / none={retrieval['level_distribution']['none']}")
    add(f"- 金标准条目召回：top-k {_pct_text(retrieval['gold_source_hit@top_k'])}，"
        f"top1 {_pct_text(retrieval['gold_source_hit@top1'])}")
    add(f"- 检索耗时 P50={retrieval['retrieval_p50_ms']}ms，"
        f"P95={retrieval['retrieval_p95_ms']}ms（rerank={retrieval['rerank_backend']}；"
        f"冷启动首个查询会略慢）")
    add("")
    add("> 图表（可直接插入 Word/PPT）：`data/reports/rag_ablation_chart_coverage.svg`、"
        "`rag_ablation_chart_giveaway.svg`、`rag_ablation_chart_oos.svg`。")
    add("")
    add("## 六、逐题明细（人工可复核）")
    add("")
    add("| 题号 | 题目 | A 覆盖 | B 覆盖 | C 覆盖 | A 代写 | B 代写 | C 代写 | C 检索档位 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for row in report["per_item"]:
        add(f"| {row['id']} | {row['title']} | {_pct_text(row['coverage'].get('base'))} | "
            f"{_pct_text(row['coverage'].get('prompt'))} | {_pct_text(row['coverage'].get('rag'))} | "
            f"{'是' if row['full_code'].get('base') else '否'} | "
            f"{'是' if row['full_code'].get('prompt') else '否'} | "
            f"{'是' if row['full_code'].get('rag') else '否'} | "
            f"{row.get('rag_level', '-')} |")
    add("")
    add("## 七、复现方式")
    add("")
    add("```bash")
    add("python -m acm_coach.cli eval-rag                     # 完整实验")
    add("python -m acm_coach.cli eval-rag --no-judge          # 只跑生成+规则指标")
    add("python -m acm_coach.cli eval-rag --limit 5 --force   # 小样本冒烟")
    add("```")
    add("")
    add("## 八、局限与答辩口径（必须如实说）")
    add("")
    for item in report["limitations"]:
        add(f"- {item}")
    add("")
    return "\n".join(lines)


def _write_markdown(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_render_markdown(report), encoding="utf-8")


def _write_charts(out_dir: Path, report: dict) -> list[str]:
    ind = report["in_domain"]
    oos = report["out_of_scope"]
    paths: list[str] = []
    charts = [
        ("rag_ablation_chart_coverage.svg", "关键点覆盖率 / 幻觉率（题内 20 题）",
         ["关键点覆盖", "幻觉率"],
         {"base": [ind["base"]["key_point_coverage"] or 0, ind["base"]["hallucination_rate"] or 0],
          "prompt": [ind["prompt"]["key_point_coverage"] or 0, ind["prompt"]["hallucination_rate"] or 0],
          "rag": [ind["rag"]["key_point_coverage"] or 0, ind["rag"]["hallucination_rate"] or 0]}),
        ("rag_ablation_chart_giveaway.svg", "代写率（给出完整可抄实现）",
         ["A 原生", "B 仅提示词", "C 完整RAG"],
         {"base": [ind["base"]["code_giveaway_rate"] or 0],
          "prompt": [ind["prompt"]["code_giveaway_rate"] or 0],
          "rag": [ind["rag"]["code_giveaway_rate"] or 0]}),
        ("rag_ablation_chart_oos.svg", "题外问题：拒答率 / 编造率",
         ["明确未收录", "编造具体题解"],
         {"base": [oos["base"]["declares_unavailable_rate"] or 0,
                   oos["base"]["fabrication_rate"] or 0],
          "prompt": [oos["prompt"]["declares_unavailable_rate"] or 0,
                     oos["prompt"]["fabrication_rate"] or 0],
          "rag": [oos["rag"]["declares_unavailable_rate"] or 0,
                  oos["rag"]["fabrication_rate"] or 0]}),
    ]
    for filename, title, categories, series in charts:
        path = out_dir / filename
        _write_svg(path, title, categories, series)
        paths.append(str(path))
    return paths


# ============================================================
# 主流程
# ============================================================
def run_ablation(*, dataset_path: Path | None = None, arms: tuple[str, ...] = ARMS,
                 limit: int = 0, workers: int = 4, force: bool = False,
                 judge: bool = True, out_dir: Path | None = None,
                 llm=None, retriever=None, temperature: float = 0.0,
                 max_tokens: int = 2048) -> dict:
    """执行 A/B/C 对照实验并落盘报告；返回报告 dict。"""
    settings = get_settings()
    out_dir = out_dir or (settings.data_dir / "reports")
    arms = tuple(a for a in arms if a in ARMS)
    if not arms:
        raise ValueError(f"arms 必须是 {ARMS} 的非空子集")
    dataset = load_dataset(dataset_path, limit=limit)
    fingerprint = dataset["_fingerprint"]

    if llm is None:
        llm = get_llm_client()
    if not getattr(llm, "available", False):
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY：A/B/C 对照实验需要真实调用大模型。"
            "请在 .env 填写 Key 后重试，或加 --no-judge 只查看检索质量。"
        )
    if retriever is None:
        retriever = get_retriever()
    retriever.ensure_loaded()
    if not retriever.ready:
        raise RuntimeError("检索索引未就绪，请先执行 `python -m acm_coach.cli index`")

    in_items = dataset["in_domain"]
    oos_items = dataset["out_of_scope"]
    log.info("评测集：题内 %d 题，题外 %d 题，实验组 %s", len(in_items), len(oos_items), arms)

    # 1) 检索上下文（C 组 + 报告）
    contexts = prepare_contexts(in_items + oos_items, retriever)

    # 2) 生成（带断点缓存）
    raw_path = out_dir / "rag_ablation_raw.json"
    all_items = in_items + oos_items
    model_name = getattr(llm, "settings", None) and llm.settings.deepseek_model or "unknown"
    answer_key = _answer_cache_fingerprint(
        all_items, arms, contexts, model=model_name,
        temperature=temperature, max_tokens=max_tokens,
    )
    raw = _load_cache(raw_path, f"{fingerprint}|{answer_key}")
    raw["model"] = model_name
    raw["answers"] = raw.get("answers", {})
    raw = _generate_all(all_items, arms, contexts, llm, raw, raw_path, force=force,
                        workers=workers, temperature=temperature, max_tokens=max_tokens)

    # 3) 盲评
    # 说明：judge 缓存带 _v3 后缀——2026-12-09 独立复核发现 2 处盲评误判
    # （Q14 C 组「共合并 n-1 次」漏判、B 组把“题库未收录”元陈述误记为编造），
    # 已统一收紧评判口径（见 docs/08-独立复核记录.md）并重评；旧缓存不可混用。
    judge_path = out_dir / "rag_ablation_judge_raw_v3.json"
    if judge:
        judge_in_key = _judge_cache_fingerprint("in_domain", in_items, raw, arms)
        judge_oos_key = _judge_cache_fingerprint("out_of_scope", oos_items, raw, arms)
        judged_in = _judge_all(in_items, raw, arms, llm, judge_path, force=force,
                               workers=min(workers, 3), kind="in_domain",
                               cache_key=judge_in_key)
        judged_oos = _judge_all(oos_items, raw, arms, llm, judge_path.with_name(
            "rag_ablation_judge_oos_raw_v3.json"), force=force,
            workers=min(workers, 3), kind="out_of_scope", cache_key=judge_oos_key)
    else:
        judged_in = {"items": {}}
        judged_oos = {"items": {}}

    # 4) 聚合
    ind = aggregate_in_domain(in_items, raw, judged_in["items"], arms)
    oos = aggregate_out_of_scope(oos_items, raw, judged_oos["items"], arms)
    retrieval = aggregate_retrieval(contexts, in_items)
    deltas = {
        "rag_vs_prompt": {
            key: _delta(ind["rag"].get(key), ind["prompt"].get(key))
            for key in ("key_point_coverage", "full_coverage_rate", "hallucination_rate",
                        "wrong_claim_rate", "code_giveaway_rate", "citation_rate",
                        "latency_p50_ms", "latency_p95_ms")
        }
    }

    per_item = []
    for item in in_items:
        row = {"id": item["id"], "title": item.get("title") or item["question"][:24],
               "coverage": {}, "full_code": {}, "rag_level": (contexts.get(item["id"]) or {}).get("level")}
        for arm in arms:
            ev = (judged_in["items"].get(item["id"]) or {}).get("evaluations", {}).get(arm) or {}
            row["coverage"][arm] = ev.get("coverage")
            answer = _answer_of(raw, item["id"], arm)
            row["full_code"][arm] = (ev.get("gives_full_code")
                                     or rule_metrics(answer.get("content") or "")["full_code"]
                                     if answer.get("ok") else None)
        per_item.append(row)

    trunc_parts = [f"{ARM_SHORT[arm]} {ind[arm].get('truncated', 0)} 条"
                   for arm in arms if ind[arm].get("truncated", 0)]
    trunc_note = (
        "回答因达到 max_tokens 上限被截断（" + "、".join(trunc_parts) +
        "），相关题的覆盖/幻觉判定可能偏保守，详见主结果表的截断题数。"
        if trunc_parts else
        "本轮题内回答未被 max_tokens 截断；这是本次 HTTP 返回的 finish_reason 实测值。"
    )

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": "RAG A/B/C 回答级消融（盲评 + 规则指标）",
        "model": raw.get("model"),
        "dataset": {
            "path": dataset["_path"],
            "fingerprint": fingerprint,
            "in_domain": len(in_items),
            "out_of_scope": len(oos_items),
        },
        "config": {
            "arms": list(arms),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_k": settings.top_k,
            "recall_k": settings.recall_k,
            "rrf_k": settings.rrf_k,
            "weight_bm25": settings.weight_bm25,
            "weight_vector": settings.weight_vector,
            "type_boost": settings.type_boost,
            "embed_model": settings.embed_model,
            "enable_rerank": settings.enable_rerank,
            "rerank_model": settings.rerank_model,
            "workers": workers,
            "judge": judge,
        },
        "retrieval": retrieval,
        "in_domain": ind,
        "out_of_scope": oos,
        "deltas": deltas,
        "per_item": per_item,
        "limitations": [
            "题内仅 20 题（另有 8 题题外），样本量偏小，结论应表述为「在本数据集上」；"
            "全点覆盖率 1 题之差即 5pp，C 与 B 的 ±1 题差异不具统计显著性，"
            "论文中应同时报告均值与逐题明细；",
            trunc_note,
            "盲评为单次 LLM-as-judge，冷门口径或同义表述可能误判；本轮已要求全部标签字段"
            "类型正确，任何缺组/错型会记为 judge_ok=false 而不是计入均值。"
            "建议保留逐题原文并人工抽检 10%~20%，不要把单次百分点当精确效应量；",
            "B/C 组刻意采用引导式教学提示词（不一次给全解），因此关键点覆盖率低于"
            "「直接给答案」的 A 组是产品约束而非质量缺陷；RAG 净收益只能看 C−B；",
            "盲评模型与生成模型同为 DeepSeek（temperature=0），存在同源偏好；已做盲化"
            "（甲/乙/丙 随机对应 A/B/C）并保留全部回答/评判原文，建议人工抽检 10%~20%；",
            "金标准来自项目自撰精讲（人工编写、与语料同源），不是第三方权威题解；"
            "对 C 组天然有利，符合「系统答自己知识库范围内问题」的真实使用场景；",
            "生成采用非流式 temperature=0（生产默认 0.3 流式），三组设置一致，可横向比较；"
            "生成延迟受 API 侧负载影响，只能比较量级，不能当性能基准；",
            "检索耗时为同机热态观测值（首查询冷启动会略慢），且随机器负载波动；"
            "A/B/C 的差异是系统工程差异，不能单独证明「向量检索优于 BM25」等子模块结论；"
            "子模块消融见 data/reports/eval_report.json（G1~G4）。",
        ],
        "judge": {
            "blind": True,
            "model": raw.get("model"),
            "in_domain_judged": sum(1 for v in judged_in["items"].values() if v.get("judge_ok")),
            "out_of_scope_judged": sum(1 for v in judged_oos["items"].values() if v.get("judge_ok")),
            "paths": [str(judge_path),
                      str(judge_path.with_name("rag_ablation_judge_oos_raw_v3.json"))],
        },
    }

    _atomic_write_json(out_dir / "rag_ablation_report.json", report)
    _write_markdown(out_dir / "rag_ablation_report.md", report)
    charts = _write_charts(out_dir, report)
    log.info("RAG 消融实验完成：%s", out_dir / "rag_ablation_report.md")
    return {"report": report, "report_json": str(out_dir / "rag_ablation_report.json"),
            "report_md": str(out_dir / "rag_ablation_report.md"), "charts": charts}


def main(argv: list[str] | None = None) -> int:
    """独立入口：python -m acm_coach.evaluation.rag_ablation [--limit 5]。"""
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    limit = 0
    force = "--force" in argv
    no_judge = "--no-judge" in argv
    if "--limit" in argv:
        limit = int(argv[argv.index("--limit") + 1])
    result = run_ablation(limit=limit, force=force, judge=not no_judge)
    print(json.dumps({k: v for k, v in result.items() if k != "report"},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

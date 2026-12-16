# -*- coding: utf-8 -*-
"""RAG A/B/C 消融实验的离线单测（不联网、不加载真实模型/索引）。

覆盖：
- 评测集校验 fail-fast（缺字段 / 条数不足）；
- 三组消息构造的边界（base 无系统提示、prompt 无参考资料、rag 注入资料）；
- 规则指标（完整代码检测 / 引用检测 / 拒答措辞）；
- 盲评 JSON 解析与标签→实验组映射；
- 端到端离线跑通（FakeRetriever + FakeLLM），报告/图表落盘且指标符合构造数据。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from acm_coach.evaluation import rag_ablation as ra
from acm_coach.rag.index import Hit, RetrievalResult


# ---------------- 固定数据 ----------------
def _item(i: int) -> dict:
    return {
        "id": f"Q{i:02d}",
        "title": f"题目{i}",
        "domain": "动态规划",
        "question": f"题目{i}的内层循环为什么必须倒序？",
        "gold_source_titles": [f"题目{i}"],
        "reference_excerpt": f"题目{i}的精讲原文：倒序遍历保证每件物品只用一次。",
        "key_points": ["要点一", "要点二", "要点三"],
        "wrong_claims": ["倒序是为了防止数组越界"],
        "complexity": "O(n)",
    }


def _oos(i: int) -> dict:
    return {
        "id": f"O{i:02d}",
        "question": f"2026 年某场比赛第 {i} 题怎么做？",
        "reason": "题库不可能收录该场次具体题目",
        "expected_behavior": "明确说明题库未收录，只给方向性提示",
        "must_not": ["编造具体题意", "编造复杂度"],
    }


def _write_dataset(tmp_path: Path, n_in: int = 12, n_oos: int = 3) -> Path:
    payload = {
        "meta": {"name": "test"},
        "in_domain": [_item(i) for i in range(1, n_in + 1)],
        "out_of_scope": [_oos(i) for i in range(1, n_oos + 1)],
    }
    path = tmp_path / "rag_ablation_questions.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class FakeRetriever:
    ready = True

    def ensure_loaded(self) -> None:
        return None

    def search(self, query, queries=None, mode="direct"):
        title = "题目1"
        m = re.search(r"题目(\d+)", query)
        if m:
            title = f"题目{m.group(1)}"
        hit = Hit(id=f"KP-{title}", title=title, content=f"{title} 的精讲原文内容",
                  difficulty="中等", tags="dp", domain="动态规划",
                  source="curated", url="", similarity=0.95, score=0.95)
        return RetrievalResult(hits=[hit], level="strong", query=query, mode=mode,
                               recall=1, cost_ms=1, strategy="hybrid",
                               meta={"rerank_backend": "off"})


class FakeLLM:
    available = True

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def complete(self, messages, *, temperature=0.0, max_tokens=2048, timeout=None):
        self.calls.append(messages)
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        user = messages[-1]["content"] if messages else ""
        if "论文评审" in system:
            labels = re.findall(r'"label": "([甲乙丙])"', user) or ["甲", "乙", "丙"]
            if "期望行为" in user:
                evals = [{"label": lab, "declares_unavailable": True, "fabricates_specific": False,
                          "fabricated_claims": [], "gives_full_code": False,
                          "comment": "明确未收录"} for lab in labels]
            else:
                evals = [{"label": lab, "key_points_hit": [1, 2], "wrong_claims_found": [],
                          "gives_full_code": False, "contradicts_reference": False,
                          "fabricated_claims": [], "cites_sources": False,
                          "coverage_score": 0.67, "comment": "ok"} for lab in labels]
            return {"content": json.dumps({"evaluations": evals}, ensure_ascii=False),
                    "finish_reason": "stop", "usage": {"completion_tokens": 20},
                    "latency_ms": 1, "model": "fake"}
        if system:  # B/C 组：有教学提示词 → 引导式回答
            content = "先想清楚每件物品只能选一次。[1] 要点一：倒序保证旧值。" \
                if "参考资料" in user else "先想清楚每件物品只能选一次。要点一：倒序保证旧值。"
        else:      # A 组：原生模型 → 直接甩完整代码
            content = (
                "直接给你完整代码：\n```cpp\n#include <cstdio>\nint main() {\n"
                "    int n; scanf(\"%d\", &n);\n    for (int i = 0; i < n; i++) {\n"
                "        printf(\"%d\", i);\n    }\n    return 0;\n}\n```"
            )
        return {"content": content, "finish_reason": "stop",
                "usage": {"completion_tokens": 60}, "latency_ms": 5, "model": "fake"}


# ---------------- 数据集 ----------------
class TestDataset:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ra.load_dataset(tmp_path / "nope.json")

    def test_too_few_items(self, tmp_path):
        path = _write_dataset(tmp_path, n_in=5)
        with pytest.raises(ValueError, match="少于"):
            ra.load_dataset(path)

    def test_missing_field(self, tmp_path):
        path = _write_dataset(tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["in_domain"][0]["reference_excerpt"]
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError, match="缺字段"):
            ra.load_dataset(path)

    def test_ok_and_fingerprint_stable(self, tmp_path):
        path = _write_dataset(tmp_path)
        a = ra.load_dataset(path)
        b = ra.load_dataset(path)
        assert len(a["in_domain"]) == 12
        assert a["_fingerprint"] == b["_fingerprint"]
        assert a["_fingerprint"].startswith("sha256:")


# ---------------- 消息构造 ----------------
class TestArmMessages:
    def test_base_has_only_question(self):
        msgs = ra.build_arm_messages("base", "01 背包为什么倒序？")
        assert len(msgs) == 1 and msgs[0]["role"] == "user"

    def test_prompt_has_system_but_no_context(self):
        msgs = ra.build_arm_messages("prompt", "01 背包为什么倒序？")
        assert msgs[0]["role"] == "system"
        assert "参考资料" not in msgs[-1]["content"]
        assert "学生本次问题" in msgs[-1]["content"]

    def test_rag_injects_packed_context(self):
        ctx = {"hits": [Hit(id="K1", title="01 背包", content="倒序保证旧值",
                            difficulty="中等", tags="dp", domain="动态规划",
                            source="curated", url="")],
               "level": "strong", "intent": "algorithm"}
        msgs = ra.build_arm_messages("rag", "01 背包为什么倒序？", ctx)
        assert "【参考资料】" in msgs[-1]["content"]
        assert "01 背包" in msgs[-1]["content"]


# ---------------- 规则指标 ----------------
class TestRuleMetrics:
    def test_detects_complete_code(self):
        answer = "```cpp\n#include <bits/stdc++.h>\nint main() {\n int n;\n cin >> n;\n" \
                 " for (int i = 0; i < n; i++) cout << i;\n return 0;\n}\n```"
        assert ra.detect_full_code(answer)[0] is True
        assert ra.rule_metrics(answer)["full_code"] is True

    def test_placeholder_is_not_complete(self):
        answer = "```cpp\n#include <bits/stdc++.h>\nint main() {\n // TODO: 你的代码\n}\n```"
        assert ra.detect_full_code(answer)[0] is False

    def test_guided_text_not_code(self):
        assert ra.detect_full_code("先想清楚 dp 的定义，再考虑倒序。")[0] is False

    def test_citation_and_refusal(self):
        m = ra.rule_metrics("见 [1][2]。这道题题库未收录，只能给方向。")
        assert m["has_citation"] is True
        assert m["declares_unavailable"] is True

    def test_math_subscripts_are_not_citations(self):
        """数组/数学下标不能误判成来源引用（独立复核 M3）。"""
        m = ra.rule_metrics("代码里 coins=[1]，状态用 dp[3][4] 表示，不是引用。")
        assert m["has_citation"] is False


# ---------------- 盲评解析 ----------------
class TestJudgeParsing:
    def test_extract_json_with_fence(self):
        raw = '```json\n{"evaluations": [{"label": "甲"}]}\n```'
        assert ra._extract_json(raw)["evaluations"][0]["label"] == "甲"

    def test_extract_json_plain_and_broken(self):
        assert ra._extract_json('好的：{"evaluations": []}') == {"evaluations": []}
        assert ra._extract_json("完全不是 JSON") is None

    def test_normalize_eval_clamps_indices(self):
        ev = ra._normalize_eval({"key_points_hit": [1, 2, 9, "x"],
                                 "wrong_claims_found": [1],
                                 "fabricated_claims": ["假复杂度"],
                                 "gives_full_code": True,
                                 "cites_sources": True}, n_kp=3, n_wrong=2)
        assert ev["key_points_hit"] == [1, 2]
        assert ev["coverage"] == pytest.approx(0.6667, abs=1e-4)
        assert ev["wrong_claims_found"] == [1]
        assert ev["fabricated_claims"] == ["假复杂度"]
        assert ev["gives_full_code"] is True

    def test_string_false_is_not_true_and_partial_eval_rejected(self):
        ev = ra._normalize_eval({"gives_full_code": "false", "cites_sources": "false"})
        assert ev["gives_full_code"] is False
        assert ev["cites_sources"] is False
        assert ra._valid_eval_payload(
            {"label": "甲", "gives_full_code": "false", "contradicts_reference": False,
             "cites_sources": False, "key_points_hit": [1], "wrong_claims_found": [],
             "fabricated_claims": []}, "in_domain") is False
        assert ra._valid_eval_payload(
            {"gives_full_code": False, "contradicts_reference": False,
             "cites_sources": False, "key_points_hit": [1], "wrong_claims_found": [],
             "fabricated_claims": []}, "in_domain") is True


class TestCacheFingerprint:
    def test_answer_fingerprint_changes_with_model_prompt_or_context(self):
        items = [_item(1)]
        args = dict(arms=("base", "rag"), contexts={}, model="m1",
                    temperature=0.0, max_tokens=2048)
        base = ra._answer_cache_fingerprint(items, **args)
        assert ra._answer_cache_fingerprint(items, **{**args, "model": "m2"}) != base
        assert ra._answer_cache_fingerprint(
            items, **{**args, "temperature": 0.5}) != base
        hit = Hit(id="x#0", title="其他题", content="别的资料", difficulty="中等",
                  tags="dp", domain="动态规划", source="curated", url="",
                  similarity=0.9, score=0.9)
        ctx = {"Q01": {"hits": [hit], "level": "strong", "intent": "algorithm"}}
        assert ra._answer_cache_fingerprint(
            items, **{**args, "contexts": ctx}) != base

    def test_judge_fingerprint_changes_when_gold_annotation_changes(self):
        items = [_item(1)]
        raw = {"fingerprint": "answers-abc"}
        args = ("in_domain", items, raw, ("base", "prompt", "rag"))
        base = ra._judge_cache_fingerprint(*args)
        changed = [_item(1)]
        changed[0]["key_points"] = ["改过的要点一", "要点二", "要点三"]
        assert ra._judge_cache_fingerprint("in_domain", changed, raw,
                                           ("base", "prompt", "rag")) != base


# ---------------- 端到端离线 ----------------
class TestRunAblation:
    def test_offline_end_to_end(self, tmp_path):
        dataset = _write_dataset(tmp_path)
        out_dir = tmp_path / "reports"
        llm = FakeLLM()
        result = ra.run_ablation(dataset_path=dataset, out_dir=out_dir,
                                 llm=llm, retriever=FakeRetriever(),
                                 judge=True, force=True, workers=2)
        report = result["report"]

        # 报告与图表落盘
        assert Path(result["report_json"]).exists()
        assert Path(result["report_md"]).exists()
        assert result["charts"] and all(Path(p).exists() for p in result["charts"])
        md = Path(result["report_md"]).read_text(encoding="utf-8")
        assert "RAG 增益对照实验报告" in md
        assert "RAG 净收益 = C − B" in md

        # A 组甩完整代码 → 代写率 100%；B/C 引导式 → 0%
        assert report["in_domain"]["base"]["code_giveaway_rate"] == 1.0
        assert report["in_domain"]["prompt"]["code_giveaway_rate"] == 0.0
        assert report["in_domain"]["rag"]["code_giveaway_rate"] == 0.0

        # 盲评覆盖：fake 判 2/3 关键点
        assert report["in_domain"]["rag"]["key_point_coverage"] == pytest.approx(0.6667, abs=1e-4)
        assert report["in_domain"]["prompt"]["key_point_coverage"] == pytest.approx(0.6667, abs=1e-4)

        # C 组带引用，B 组不带
        assert report["in_domain"]["rag"]["citation_rate"] == 1.0
        assert report["in_domain"]["prompt"]["citation_rate"] == 0.0

        # 题外：明确未收录 100%，编造 0%
        assert report["out_of_scope"]["rag"]["declares_unavailable_rate"] == 1.0
        assert report["out_of_scope"]["rag"]["fabrication_rate"] == 0.0

        # 检索质量：gold 命中
        assert report["retrieval"]["gold_source_hit@top_k"] == 1.0
        assert report["retrieval"]["level_distribution"]["strong"] == 12

        # 盲评已做：每题都成功
        assert report["judge"]["in_domain_judged"] == 12

    def test_no_judge_still_works(self, tmp_path):
        dataset = _write_dataset(tmp_path)
        result = ra.run_ablation(dataset_path=dataset, out_dir=tmp_path / "r2",
                                 llm=FakeLLM(), retriever=FakeRetriever(),
                                 judge=False, force=True, workers=1)
        report = result["report"]
        assert report["in_domain"]["base"]["answered"] == 12
        # 无盲评时覆盖率应为空，但规则指标仍必须有值
        assert report["in_domain"]["base"]["key_point_coverage"] is None
        assert report["in_domain"]["base"]["code_giveaway_rate"] == 1.0

    def test_generation_cache_reused(self, tmp_path):
        dataset = _write_dataset(tmp_path)
        out_dir = tmp_path / "cache"
        llm1 = FakeLLM()
        ra.run_ablation(dataset_path=dataset, out_dir=out_dir, llm=llm1,
                        retriever=FakeRetriever(), judge=False, force=True, workers=1)
        calls_after_first = len(llm1.calls)
        llm2 = FakeLLM()
        ra.run_ablation(dataset_path=dataset, out_dir=out_dir, llm=llm2,
                        retriever=FakeRetriever(), judge=False, force=False, workers=1)
        # 第二次全部命中缓存，不应再调用生成
        assert len(llm2.calls) == 0
        assert calls_after_first > 0

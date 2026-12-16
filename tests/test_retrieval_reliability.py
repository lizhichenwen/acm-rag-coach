# -*- coding: utf-8 -*-
"""检索 2.0 与回答引用核验的回归测试（纯离线、毫秒级）。"""
from __future__ import annotations

import threading
from types import SimpleNamespace

from acm_coach.rag.bm25 import BM25Index
from acm_coach.rag.index import Document, HybridRetriever
from acm_coach.rag.packer import dedupe
from acm_coach.rag.query import build_query
from acm_coach.rag.text import expand_query
from acm_coach.services.citation import check_citations, extract_citation_markers
from acm_coach.services.intent import classify_intent


class TestSynonymBoundary:
    def test_ascii_abbreviation_does_not_match_inside_word(self):
        assert expand_query("reverse linked list") == "reverse linked list"
        assert expand_query("recursion 怎么优化") == "recursion 怎么优化"
        assert expand_query("swap 两个变量怎么写") == "swap 两个变量怎么写"
        assert "超时" not in expand_query("bottle 题")

    def test_standalone_abbreviation_still_expands(self):
        assert "超时" in expand_query("这题 TLE 了")
        assert "运行错误" in expand_query("RE 了怎么办")

    def test_cn_alias_and_lis(self):
        assert "最长递增子序列" in expand_query("最长上升子序列怎么做")
        assert "最长递增子序列" in expand_query("LIS 怎么写")


class TestQueryVariants:
    def test_expansion_is_a_separate_variant_and_primary_stays_clean(self):
        info = build_query("这题 TLE 了")
        assert info["query"] == "这题 TLE 了"
        assert info["queries"][0] == info["query"]
        assert len(info["queries"]) == 2
        assert "超时" in info["queries"][1]

    def test_no_false_variant_from_ascii_substring(self):
        info = build_query("swap 两个变量怎么写")
        assert info["queries"] == ["swap 两个变量怎么写"]

    def test_code_signal_adds_algorithm_variant(self):
        info = build_query("这段代码哪里错\n```cpp\ndp[i]=max(dp[i],dp[i-w]);\n```")
        assert any("动态规划" in q for q in info["queries"][1:])
        assert all("return" not in q for q in info["queries"])

    def test_new_topic_after_old_history_is_not_anchored(self):
        history = [{"role": "user", "content": "01背包内层循环为什么必须倒序"}]
        for prompt in ("线段树是什么", "并查集怎么写", "01背包为什么"):
            info = build_query(prompt, history)
            assert info["is_followup"] is False
            assert "为什么必须倒序" not in info["query"]


def _settings(**over):
    values = dict(
        top_k=6, recall_k=24, rrf_k=1, weight_bm25=1.0, weight_vector=1.0,
        type_boost=False, curated_weight=1.0, rerank_top_n=24,
        enable_rerank=False, weak_threshold=0.0, strong_threshold=0.0,
        rel_margin=1.0, gap_margin=1.0, curated_quota_ratio=0.6,
        bm25_score_scale=8.0, enable_multi_query=True, query_variant_weight=1.0,
    )
    values.update(over)
    return SimpleNamespace(**values)


def _retriever(settings=None, *, bm25=True, vector=None):
    docs = {
        "d1": Document(id="d1", title="apple", content="apple apple apple"),
        "d2": Document(id="d2", title="apple banana", content="apple banana"),
        "d3": Document(id="d3", title="banana", content="banana banana banana"),
    }
    if bm25:
        lexical = BM25Index.build({k: f"{v.title} {v.content}" for k, v in docs.items()})
    else:
        lexical = None
    r = HybridRetriever.__new__(HybridRetriever)
    r.settings = settings or _settings()
    r.index_path = None
    r._load_event = threading.Event()
    r.attach(docs, lexical, vector)
    return r


class TestMultiQueryFusion:
    def test_secondary_query_boosts_doc_ranked_by_both(self):
        r = _retriever()
        one = r.search("apple", queries=["apple"])
        fused = r.search("apple", queries=["apple", "banana"])
        assert one.hits[0].id == "d1"
        # 同时被两路查询命中的 d2 应该超过只命中主查询的 d1；旧实现只会并集取首次名次。
        assert fused.hits[0].id == "d2"
        assert fused.meta["queries"] == ["apple", "banana"]

    def test_multi_query_can_be_disabled(self):
        r = _retriever(_settings(enable_multi_query=False))
        res = r.search("apple", queries=["apple", "banana"])
        assert res.hits[0].id == "d1"
        assert res.meta["queries"] == ["apple"]

    def test_primary_weight_is_respected_and_query_deduped(self):
        r = _retriever(_settings(query_variant_weight=0.01))
        res = r.search("apple", queries=["apple", "banana", "apple"])
        assert res.hits[0].id == "d1"
        assert res.meta["queries"] == ["apple", "banana"]

    def test_auxiliary_query_cannot_raise_confidence_gate(self):
        class FakeVector:
            available = True

            def query(self, text, top_k):
                return [("d1", 0.60)] if text == "apple" else [("d1", 0.99)]

        r = _retriever(_settings(weak_threshold=0.5, strong_threshold=0.8),
                       bm25=False, vector=FakeVector())
        res = r.search("apple", queries=["apple", "banana"])
        assert res.hits and res.hits[0].id == "d1"
        assert res.level == "weak"
        assert res.best_similarity == 0.6


class TestRetrievalExitGuards:
    def test_keyword_search_hides_restricted_draft_and_deleted(self):
        docs = {
            "public": Document(id="public", title="公开题 alpha", content="alpha"),
            "restricted": Document(id="restricted", title="受限 alpha", content="alpha",
                                   visibility="restricted"),
            "draft": Document(id="draft", title="草稿 alpha", content="alpha", status="draft"),
            "deleted": Document(id="deleted", title="已删 alpha", content="alpha", is_deleted=True),
        }
        bm25 = BM25Index.build({k: f"{v.title} {v.content}" for k, v in docs.items()})
        r = _retriever()
        r.attach(docs, bm25, None)
        assert [h.id for h in r.keyword_search("alpha", 10)] == ["public"]

    def test_domain_filter_is_strict_not_fail_open(self):
        docs = {
            "a": Document(id="a", title="图论题", content="alpha", domain="图论"),
            "b": Document(id="b", title="动态规划题", content="alpha", domain="动态规划"),
        }
        bm25 = BM25Index.build({k: f"{v.title} {v.content}" for k, v in docs.items()})
        r = _retriever()
        r.attach(docs, bm25, None)
        assert r.search("alpha", domain="动态规划").hits
        assert r.search("alpha", domain="字符串").hits == []

    def test_pack_dedupes_by_problem_not_title(self):
        from acm_coach.rag.index import Hit

        def hit(pid, title):
            return Hit(id=f"{pid}#0", title=title, content="x", difficulty="", tags="",
                       domain="", source="cf", url="", problem_id=pid)

        hits = [hit("CF-1", "Card Game"), hit("CF-2", "Card Game"), hit("CF-1", "Card Game")]
        assert [h.problem_id for h in dedupe(hits)] == ["CF-1", "CF-2"]


class TestIntentGreeting:
    def test_pure_greeting(self):
        assert classify_intent("你好！") == "greeting"
        assert classify_intent("谢谢，在吗") == "greeting"

    def test_mixed_greeting_with_question_is_not_greeting(self):
        for prompt in ("谢谢，那KMP呢", "你好，这题怎么改", "在吗 这题为什么错"):
            assert classify_intent(prompt) == "algorithm", prompt


class TestCitationCheck:
    def _sources(self):
        return [{"title": "A"}, {"title": "B"}]

    def test_valid_repeated_and_compact_citations(self):
        check = check_citations("先看结论[1]，再看[2][1]，或合并写[1, 2]。", self._sources())
        assert check["status"] == "ok"
        assert check["markers_total"] == 5
        assert check["valid_markers"] == [1, 2]
        assert check["cited_sources"] == 2
        assert check["needs_attention"] is False

    def test_missing_when_sources_were_provided(self):
        check = check_citations("没有引用编号的回答", self._sources())
        assert check["status"] == "missing"
        assert check["needs_attention"] is True

    def test_out_of_range_marker_is_invalid(self):
        check = check_citations("资料[1]与不存在的[9]", self._sources())
        assert check["status"] == "invalid"
        assert check["invalid_markers"] == [9]
        assert check["valid_markers"] == [1]

    def test_code_indexes_and_math_are_not_citations(self):
        answer = (
            "代码写 `dp[1]`，块里：\n```cpp\nf[1]; a[2];\n```\n"
            "数学式 $a[2]$，真正的引用只有[1]。"
        )
        assert extract_citation_markers(answer) == [1]
        assert check_citations(answer, self._sources())["status"] == "ok"

    def test_no_sources(self):
        assert check_citations("你好", [])["status"] == "not_applicable"
        assert check_citations("凭空给个[1]", [])["status"] == "invalid"

    def test_plain_array_prose_not_marked(self):
        check = check_citations("例如 dp[1] 或 a[2] 这两个状态。", self._sources())
        assert check["status"] == "missing"
        assert check["markers_total"] == 0

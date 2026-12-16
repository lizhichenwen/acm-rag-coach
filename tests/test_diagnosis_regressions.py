# -*- coding: utf-8 -*-
"""代码诊断回归：函数体边界、语言语义与 AC 知识点归档。"""
from __future__ import annotations

from acm_coach.diagnosis.engine import diagnose, rule_candidates
from acm_coach.diagnosis.features import extract_features, recursion_used


class TestRecursionScope:
    def test_cpp_helper_called_by_main_is_not_recursive(self):
        code = (
            "int helper(int x) { return x + 1; }\n"
            "int main() { return helper(3); }\n"
        )
        found, name = recursion_used(code, "cpp")
        assert found is False

    def test_cpp_real_self_call_in_bounded_body_is_recursive(self):
        code = "int f(int n) { if (n <= 0) return 0; return n + f(n - 1); }"
        found, name = recursion_used(code, "cpp")
        assert found is True and name == "f"

    def test_python_helper_called_from_other_function_is_not_recursive(self):
        code = (
            "def helper(x):\n"
            "    return x + 1\n\n"
            "def main():\n"
            "    return helper(3)\n"
        )
        found, name = recursion_used(code, "python")
        assert found is False

    def test_python_real_self_call_is_recursive(self):
        code = "def f(n):\n    if n == 0:\n        return 1\n    return f(n - 1)\n"
        found, name = recursion_used(code, "python")
        assert found is True and name == "f"


class TestLanguageSpecificRules:
    def test_python_modulo_never_gets_cpp_long_long_overflow_cause(self):
        code = "MOD=1000000007\nx=(123456789*MOD)%MOD\nprint(x)\n"
        result = diagnose(code, "WA", "", llm=None, language="python")
        assert result["cause_code"] != "ET14"
        assert "long long" not in " ".join(result["evidence"])

    def test_python_range_is_not_static_array_for_RE(self):
        code = "n = 100000\nfor i in range(100000):\n    x = i * 2\n"
        f = extract_features(code, "RE", "python")
        assert f["large_array"] == []
        result = diagnose(code, "RE", "", llm=None, language="python")
        assert result["cause_code"] != "ET03"

    def test_java_math_abs_alone_is_not_confident_overflow(self):
        code = "class A { int f(int x) { return Math.abs(x); } }"
        f = extract_features(code, "WA", "java")
        assert f["abs_int"] is False
        assert "ET14" not in {r["cause_code"] for r in rule_candidates(f)}


class TestAcKnowledgeAttribution:
    def test_ac_with_topic_infers_points_for_positive_update(self):
        result = diagnose("int main(){return 0;}", "AC", "01背包一维数组")
        assert result["cause_code"] == "AC"
        assert "KP24" in result["points"]
        assert result["confidence"] == 1.0

    def test_ac_without_topic_still_has_no_invented_error(self):
        result = diagnose("int main(){return 0;}", "AC", "A+B")
        assert result["cause_code"] == "AC"
        assert result["points"] == []

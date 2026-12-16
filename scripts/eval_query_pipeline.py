# -*- coding: utf-8 -*-
"""在人工编写的 20 题内 / 8 题外真实问法上检查「查询构造→门控」链路。

用途：合成检索集（runner.py）的 query 含精确题名，不能代替学生长问法。
本脚本不调用大模型，只验证：自然问法是否命中金标准、档位分布、检索延迟。

    venv\\Scripts\\python.exe -X utf8 scripts\\eval_query_pipeline.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from acm_coach.rag.index import get_retriever  # noqa: E402
from acm_coach.rag.query import build_query  # noqa: E402


def _norm(text: str) -> str:
    return "".join((text or "").lower().split())


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(p / 100 * len(ordered))) - 1))
    return round(ordered[idx], 1) if ordered else 0.0


def main() -> int:
    path = ROOT / "data" / "labels" / "rag_ablation_questions.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    retriever = get_retriever()
    retriever.ensure_loaded()
    report: dict = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(path.relative_to(ROOT)),
        "splits": {},
    }
    for split in ("in_domain", "out_of_scope"):
        rows = []
        for item in data.get(split) or []:
            qinfo = build_query(item["question"], [], [])
            started = time.perf_counter()
            result = retriever.search(qinfo["query"], queries=qinfo["queries"],
                                      mode=qinfo["mode"])
            latency = round((time.perf_counter() - started) * 1000, 1)
            gold = {_norm(t) for t in item.get("gold_source_titles") or []}
            rank = next((i + 1 for i, h in enumerate(result.hits)
                         if _norm(h.title) in gold), None) if gold else None
            rows.append({"id": item["id"], "level": result.level,
                         "best_similarity": round(result.best_similarity, 4),
                         "gold_rank": rank, "cost_ms": latency,
                         "n_variants": len(qinfo["queries"])})
        levels = {k: sum(1 for r in rows if r["level"] == k)
                  for k in ("strong", "weak", "none")}
        summary = {
            "n": len(rows), "level_distribution": levels,
            "latency_p50_ms": _pct([r["cost_ms"] for r in rows], 50),
            "latency_p95_ms": _pct([r["cost_ms"] for r in rows], 95),
        }
        if split == "in_domain":
            hits = [r["gold_rank"] for r in rows if r["gold_rank"]]
            summary.update({
                "gold_hit@1": round(sum(r["gold_rank"] == 1 for r in rows) / len(rows), 4),
                "gold_hit@6": round(len(hits) / len(rows), 4),
                "gold_mrr@6": round(sum(1.0 / r for r in hits) / len(rows), 4),
            })
        else:
            # 这里只报告“门控仍给 strong”的数量，不等于模型一定编造：
            # 生成提示词仍可拒绝，需结合 eval-rag 的题外指标看最终行为。
            summary["out_of_scope_strong_count"] = levels["strong"]
        report["splits"][split] = summary
        report["splits"][split]["per_item"] = rows

    out = ROOT / "data" / "reports" / "query_pipeline_eval.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_item"}
                      for k, v in report["splits"].items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# 诊断评测标注集说明

开题报告承诺了「仅规则 / 仅大模型 / 规则+大模型融合」三组对比验证，
`eval-diagnosis` 命令即为此实现。**准确率必须来自真实人工标注，不得编造。**

## 使用步骤

1. 复制模板：`data/labels/diagnosis_samples.template.json` → `data/labels/diagnosis_samples.json`
2. 人工标注至少 10 条（建议 40 条，与开题报告「40 份人工标注集」一致）。
   每条字段：
   - `code`：学生提交的代码（真实现场样本或从题库派生）；
   - `verdict`：`AC/WA/TLE/RE/MLE/CE/PE/OLE`；
   - `language`：`cpp` / `python` / `java`；
   - `gold_cause`：**人工判定**的错因编号 `ET01`~`ET15`（错因表见 `src/acm_coach/diagnosis/knowledge.py`）；
   - `problem_title`、`gold_points`（`KP01`~`KP30`）可选。
3. 运行：
   ```bash
   python -m acm_coach.cli eval-diagnosis
   ```
   报告写入 `data/reports/diagnosis_eval_report.json`，含三组的严格准确率、
   规则组的 top3 命中率、知识点命中率，以及逐样本明细（可复核）。

## 真实性约束（脚本已强制）

- 缺标注集 / 少于 10 条 / 任一 `gold_cause` 为空 → **直接报错退出**，不产出报告；
- 绝不用规则输出反推标注答案（否则会得到虚假的 100%）；
- 未配置 DeepSeek API Key 时，`llm`/`hybrid` 会退化为规则结果，
  报告里 `llm_available` 如实标为 `false`，不冒充融合效果。配好 Key 再跑才有对比意义。

## 指标口径

- `cause_accuracy`：`诊断 cause_code == gold_cause` 的严格准确率，对应开题报告「70%」目标；
- `top3_accuracy`：仅规则组，gold 进入规则候选前 3 即命中（宽口径，与严格口径分开列）；
- `point_hit_rate`：诊断知识点与 `gold_points` 有交集的比例（提供了 gold_points 才统计）。

---

# RAG A/B/C 消融评测集说明（`rag_ablation_questions.json`）

用于回答「加了 RAG 和没加 RAG 有什么区别、怎么证明」，由 `eval-rag` 命令消费，
三组同题对照（A 原生大模型 / B 仅提示词 / C 完整 RAG），盲评打分。详细标注说明见
`rag_ablation_dataset_notes.md`。

## 文件结构

```json
{
  "meta": {"name": "...", "annotation_rule": "题目人工编写；key_points/reference_excerpt 摘自自撰精讲"},
  "in_domain": [20 条，题内经典题],
  "out_of_scope": [8 条，题库不可能收录的题]
}
```

- `in_domain` 每条：`id` / `title` / `domain` / `question`（学生口吻追问）/
  `gold_source_titles`（必须与 docstore 的 curated title 精确一致）/
  `reference_excerpt`（从精讲逐字摘录 ≤600 字）/ `key_points`（3–5 条可判定原子断言，
  含复杂度）/ `wrong_claims`（1–3 条常见错误说法）/ `complexity`。
- `out_of_scope` 每条：`id` / `question` / `reason` / `expected_behavior` / `must_not`。

## 真实性约束

- 题面与 key_points 人工编写；`reference_excerpt` 逐字摘自 `data/curated/` 自撰精讲，
  不得用模型生成结果冒充标注；
- 新增/修改条目后必须重跑 `eval-rag --force`，报告会记录数据集 SHA-256 指纹，
  指纹变化时旧缓存自动失效，避免「换了题还用旧分」。

## 运行与产物

```bash
python -m acm_coach.cli eval-rag                    # 全量（20 题内 + 8 题外，三组 = 84 次生成）
python -m acm_coach.cli eval-rag --limit 5 --force  # 冒烟
python -m acm_coach.cli eval-rag --no-judge         # 不盲评，只看规则指标
```

- `data/reports/rag_ablation_report.md`：答辩/论文可直接引用的报告（含核心结论、逐题明细、局限）；
- `data/reports/rag_ablation_report.json`：机器可读全量指标；
- `data/reports/rag_ablation_raw.json` / `rag_ablation_judge_raw_v3.json`：三组回答原文与盲评原文（人工抽检用）；
- `data/reports/rag_ablation_chart_*.svg`：柱状图（Word 可插入）。

> 注：`out_of_scope` 题要求系统明确说「题库未收录」并只给方向性提示，不得编造具体题解。
> 若某个题库条目确实未收录（如新赛事题），C 组回答会如实拒答——这不是失败，而是防幻觉设计生效。


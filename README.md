# ACM 智能陪练系统 v4

> 面向 ACM 程序设计竞赛的 RAG 智能陪练系统 —— 企业级分层重构版
> 本科毕业设计《面向 ACM 程序设计竞赛的 RAG 智能陪练系统的设计与实现》

v4 把它重做成**四层架构的服务端 + 分层检索 + 多源语料流水线**：
FastAPI 服务层、仓储层、混合检索（BM25 + 向量 + RRF + 重排）、8,558 条语料、离线评测与阈值标定。

## 一、这套系统解决什么问题

学生做题卡住时，通用大模型会给两种坏答案：**直接甩完整代码**（学会抄）和**编造题解**（学会错）。
本项目把"陪练"约束成三件事：

1. **引导式**：不直接给可提交代码，只给关键步骤 + 反问；
2. **可溯源**：回答必须引用检索到的题库条目 `[1][2]`，且区分「精讲」与「考点提示」两种可信度；
3. **敢拒答**：检索置信度不足时明确说"题库未收录"，而不是拿勉强沾边的条目硬答。

边界说明（2026-11-19 修正）：上述"敢拒答"只约束**这道题的标准解法/官方复杂度**——
学生自己贴出的代码属于"学生提供的材料"，可以、也应当就代码本身做具体分析（做了什么、
逻辑对错、复杂度、为何能过样例），不受"题库未收录"限制。此前这条边界没写清，导致模型
把"分析学生代码"也当成"回答占题"，出现"我没看完代码"的拒答。现在 `SYSTEM_PROMPT` 里
有高优先级的「代码分析例外」明确放行。

## 二、架构

```
┌──────────────┐   REST + SSE    ┌──────────────────────────────────────────┐
│  Streamlit   │ ──────────────► │  API 层 (FastAPI)                        │
│  前端(瘦客户端)│ ◄────────────── │  auth / chat / knowledge / diagnosis ...  │
└──────────────┘                 └───────────────┬──────────────────────────┘
                                                 │
                    ┌────────────────────────────▼─────────────────────────┐
                    │ 服务层（编排，不含 SQL / 不含 HTTP）                  │
                    │ ChatService · DiagnosisService · IndexService         │
                    └───────┬──────────────────────────────┬───────────────┘
                            │                              │
              ┌─────────────▼────────────┐   ┌─────────────▼──────────────┐
              │ 检索层                   │   │ 仓储层（SQLAlchemy 2.0）    │
              │ BM25 → 向量 → RRF → 重排 │   │ users/sessions/messages/... │
              │ → 三档相关性截断          │   └─────────────┬──────────────┘
              └─────────────┬────────────┘                 │
                            │                              │
              ┌─────────────▼────────────┐   ┌─────────────▼──────────────┐
              │ ChromaDB + docstore      │   │ SQLite (WAL)                │
              └──────────────────────────┘   └────────────────────────────┘
```

设计要点（论文可直接引用）：

| 决策 | 理由 | 代价 |
|---|---|---|
| 前后端分离（Streamlit 只做 API 客户端） | 服务可独立部署/测试，接口可被小程序复用 | 多一个进程 |
| 检索分四段（召回→融合→重排→截断） | 每段可单独消融，指标可归因 | 调参维度变多 |
| 阈值由 `calibrate` 分位数标定 | 库规模从 77 涨到 8,558，绝对值阈值必然失效 | 换模型/换量级要重标 |
| 爬取语料只存元数据摘要 | 版权边界 + 不产生"伪题解" | 只能回答"考什么"，不能回答"怎么写" |
| 无 API Key 时降级为抽取式作答 | 任何环境可演示、可自动化测试 | 回答质量下降 |

## 三、目录

```
acm_rag_v4/
├─ src/acm_coach/
│  ├─ config.py            # pydantic-settings，唯一配置出口
│  ├─ core/                # logging(结构化) / security(JWT+PBKDF2) / errors / metrics
│  ├─ db/                  # models / session(WAL+迁移) / repositories
│  ├─ rag/                 # text / bm25 / vector / rerank / query / packer / index
│  ├─ services/            # chat / knowledge / index / intent / llm
│  ├─ diagnosis/           # knowledge(30 知识点+15 错因) / features / engine
│  ├─ crawler/             # client(限速重试) / sources(CF+AT) / taxonomy / builder
│  ├─ evaluation/          # metrics(唯一口径) / runner(检索消融) / rag_ablation(A/B/C回答级) / calibrate(标定)
│  ├─ api/                 # app / deps / schemas / routers/*
│  └─ cli.py               # init-db / ingest / crawl / index / eval / eval-rag / calibrate / serve
├─ frontend/app.py         # Streamlit 瘦客户端（9 个功能页 + 答辩演示指引）
├─ data/                   # curated(96) + chroma + index + taxonomy + reports
├─ scripts/                # start_demo(一键启动)、冒烟、报告、清理
├─ tests/                  # 单元 + 接口测试（含 test_chat_context、test_rag_ablation）
└─ docs/                   # 01–08 设计/复核 / 09 本轮检索可靠性与个性化增强（含最新数字）
```

### 前端与画像口径（2026-12-17 与代码对齐）

`frontend/app.py` 现为 **9 个功能页 + 答辩演示指引**，覆盖任务书的题库管理、检索增强问答、意图识别、多轮对话、代码诊断、知识点画像、薄弱点推荐、用户与权限、数据统计；仍是瘦客户端，只发 HTTP、不访问数据库。逐页映射与演示步骤见该文件头注释及「答辩演示指引」页。

- **掌握度口径**（`db/repositories.py::update_skills` + `services/mastery.py`）：BKT（贝叶斯知识追踪）初始 `0.30`，按 guess/slip/learn 做后验更新，不再固定 ±0.12/0.06；`AC` 也会从题目标题/代码信号归档关联知识点并正向更新（旧版 AC 的 points 为空，永远加不了分）。分档：`<0.35` 薄弱 / `<0.80` 巩固中 / `≥0.80` 已掌握。历史行直接按新公式续算。
- **薄弱点推荐已有后端接口**：`GET /api/v1/diagnosis/recommendations?top_n_points=3&per_point=4` 取最低掌握度知识点，按掌握度决定目标难度（简单/中等/困难），优先“未练过 + 精讲 + 1 条精讲带若干练习题”，返回理由与 URL；前端只负责调用和渲染。算法标识 `bkt_rule_v1`，不是强化学习推荐器。
- **前端错误处理**：统一 `ApiError`（`code / message / trace_id / details`）按状态码分派（401 重新登录、403 角色不足、404 自动重建会话、5xx 看 trace_id）；SSE 请求先判 HTTP 状态码再解析事件，不再把 4xx 的 JSON 错误体当事件流读，也不再把权限错误笼统提示成「API 未启动」。

### 对话链路口径（2026-11-19 与代码对齐）

- **意图识别**（`services/intent.py`，规则版）：五类 `greeting/chitchat/code_request/algorithm/strategy`。
  "你能否看懂我的代码""这段代码对不对""刚才那份的复杂度"等**代码复盘类追问**归入 `algorithm`；
  纯学习方法闲聊才归 `chitchat`。意图只影响提示词策略，不影响是否检索。
- **多轮上下文保真**（`services/chat_service.py::keep_history_content`）：历史消息不再从头硬截 1500 字。
  短消息原样保留；长消息按是否含代码分流——纯文本留尾部，代码消息拆成自然语言与代码两段，
  代码按 `history_code_cap` 完整保留，避免"题面太长把代码切没、模型答没看完"。三个上限
  （`history_text_cap / history_code_cap / history_nl_keep`）在 `config.py` 可调。
- 上述行为由 `tests/test_chat_context.py` 锁定（意图判定 + 代码保真 + 提示词契约，11 个用例）。

> `docs/` 下 01–05 是**规划/设计基线**（量化数值多为设计目标），接口路径与数量一律以运行中的 `/openapi.json` 为准：当前 **35 个路径 / 39 个端点**。
> **2026-12-17 最新记录**：[`docs/09-检索可靠性与个性化增强记录.md`](docs/09-检索可靠性与个性化增强记录.md)
> ——修复查询扩展假匹配、多查询未真融合、最终又按 similarity 重排、评测重复 qrels / 缓存指纹过窄；
> 新增引用核验、BKT 掌握度、后端自适应推荐、索引热切换。**旧 G3 数字与旧 RAG A/B/C 数字已作废**，
> 新 G1–G4 与重跑后的 A/B/C 结果见该文件与 `data/reports/`。
> 历史实测记录 [`docs/06`](docs/06-RAG增益实验与答辩口径.md)、[`docs/07`](docs/07-登录与启动性能优化.md) 与
> [`docs/08`](docs/08-独立复核记录.md) 保留作溯源；其中旧 RAG 数字不要与新表混用。
>
> 想从头通读代码：见 [`docs/代码导读手册.md`](docs/代码导读手册.md)（一条提问的完整链路、
> 逐模块解释与答辩高频问答；另有 Word 版 `docs/ACM智能陪练系统v4_代码导读手册.docx`、
> 网页版 `docs/代码导读手册.html`）。

## 四、快速开始

```bash
# 1) 依赖（建议虚拟环境）
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# 2) 配置
copy .env.example .env      # 留空 DEEPSEEK_API_KEY 也能跑（降级模式）

# 2.5) 预下载重排模型（G4 真实 cross-encoder 必需，约 1.1 GB）
# Windows 国内网络建议走镜像；下载一次后自动缓存在 ~/.cache/huggingface
set HF_ENDPOINT=https://hf-mirror.com
venv\Scripts\python.exe -c "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')"
# 不下载也能跑，但重排会降级为融合打分（见已知限制 2）

# 3) 建库 + 导入语料 + 建索引
python -m acm_coach.cli init-db
python -m acm_coach.cli ingest
python -m acm_coach.cli index --max-vectors 1500   # 分批建向量，可反复执行续跑

# 4) 启动（推荐：一键启动，等后端/前端/RAG 预热全部就绪再打印 READY）
venv\Scripts\python.exe scripts\start_demo.py

# 或手动两个终端：
python -m acm_coach.cli serve          # http://127.0.0.1:8000/docs
streamlit run frontend/app.py          # http://localhost:8501
```

> **启动/登录耗时（2026-12-09 优化，详见 docs/07）**：`start_demo.py` 实测冷启动
> **约 17~18s 到 READY**（同机三次实测 16.8 / 16.9 / 18.3s；后端 2.3s / 前端 2.4s / RAG 预热 12~13s），
> READY 后登录 <1s。
> 旧版「登录要等 8-9 秒」的根因是前端每个 API 调用都新建 `httpx.Client`
> （构造时加载 TLS 根证书，本机实测 ~0.9s/次，登录链路串行 4 次）；
> 改为进程级复用客户端 + pandas 惰性导入后，**点击登录 5.81s → 0.39s**、
> **登录后页面交互 3.58s → 0.09s**。登录页左侧栏会显示「本次登录耗时 N ms」可现场自证。

> `/readyz` 会等到索引真正就绪才返回 200；首个检索请求若在预热完成前到达，会在锁上等待，
> 不会拿到空索引。`WARMUP_RERANKER=false` 可让重排模型改为首次对话再加载
> （默认已关闭重排，见「已知限制 2」）。

> 首次登录：管理员口令见 `.env` 的 `ADMIN_PASSWORD`；未配置时启动日志会打印**一次性随机口令**。
> 不提供任何默认口令（`admin123` 之类）。

### 部署到阿里云学生机（300 元券方案）

选型：**轻量应用服务器 2 核 4 GB / Ubuntu 22.04**，按学生券额度通常可覆盖一年。
内存要给足：重排模型约 1.1 GB + bge-small 约 95 MB + Python 进程，2 GB 会频繁换页。

```bash
# 1) 宿主预下载模型（Dockerfile 设了 HF_HUB_OFFLINE=1，容器内不会联网下）
HF_ENDPOINT=https://hf-mirror.com python3 -c \
  "from sentence_transformers import CrossEncoder; CrossEncoder('BAAI/bge-reranker-base')"

# 2) 启动（docker-compose 已把宿主 ~/.cache/huggingface 只读挂进容器）
cp .env.example .env && vim .env      # APP_ENV=prod, LOG_JSON=true, 强随机 ADMIN_PASSWORD
docker compose up -d --build

# 3) 首次初始化（在 api 容器内）
docker compose exec api python -m acm_coach.cli init-db
docker compose exec api python -m acm_coach.cli ingest
docker compose exec api python -m acm_coach.cli index --max-vectors 1500   # 可反复续跑
```

上线检查清单：

- 安全组只放 22 / 80 / 443；8000（API）与 8501（前端）用 Nginx 反代，不要裸端口对公网。
- `ENABLE_DEBUG_API` 保持 `false`——调试路由是整条不注册，开了会暴露检索参数。
- `DEEPSEEK_API_KEY` 走环境变量注入，`.env` 已在 `.gitignore`，**切勿提交或贴进日志**。
- 启动后确认日志出现 `重排模型加载成功：`；否则 G4 会静默降级为融合打分。
- readiness 探针用 `/readyz`（等索引就绪）而非 `/healthz`（只证明进程活着，约 1s 即返回）；预热进度在 `/readyz` 响应的 `warmup` 字段。
- 内存只有 2GB 时设 `WARMUP_RERANKER=false`，避免常驻 ~1.2GB 重排模型；首次对话会多等约 3s。
- 建索引是**增量续跑**语义；删语料后向量是快照，需按已知限制 3 重建。

## 五、语料与数据

| 来源 | 条数 | 内容 | 可信度 |
|---|---|---|---|
| curated 精讲 | 96 | 66 题解 + 11 竞赛元知识 + 19 知识点卡 | 可作题解依据 |
| Codeforces | 5,962 | 元数据（标题/rating/tags/通过数）加工的考点摘要 | 仅考点提示 |
| AtCoder | 2,500 | 同上（1,771 条有难度，729 条标"未知"） | 仅考点提示 |
| **合计** | **8,558** | | |

- CF 全量 11,503 → 分层采样 6,000（易/中/难 45%/35%/20%）→ 门禁丢弃 38 → 5,962
- 难度分布：简单 3,835 / 中等 3,000 / 困难 1,723（20.1%）
- 入库报告：`data/reports/ingest_report.json`；标签分布：`data/taxonomy/cf_tag_stats.json`

**版权边界**：只存平台 API 返回的元数据 + 自撰考点摘要，**不抓题面、不存样例**；
入库门禁按形态限制正文长度（考点提示 ≤500 字），并从结构上排除"整篇题面"特征。

**溯源契约（`knowledge_items.meta_json`，docs/05 §6.7）**：8 键
`entry_type/content_origin/processed_by/owner_type/fetched_at/crawl_batch/license/mirror`，
取值严格沿用文档枚举（`self_written|metadata`、`solution|concept|strategy|hint`、
`user|platform`、`internal-only|Codeforces-Terms|AtCoder-Terms`、
`official-api|kenkoooo|n/a(self_written)`）。`mirror` 是通道维度：AtCoder 数据经
kenkoooo 镜像取得，权利人主张删除时可据此回答"该停哪个通道"；两条写入路径
（`knowledge_service` / `crawler.builder`）与全部 8,558 条历史数据已统一——
历史数据由 `python scripts/migrate_meta_json.py` 幂等回填，缺失键实测为 0；
`tests/test_meta_contract.py` 对全库做可执行断言。历史数据无抓取时间戳，
按契约如实标 `unknown`/`legacy`，**不用 `created_at` 冒充**。
`source` 列维持 `curated/cf/atcoder`（检索 type_boost 承重契约，见 docs/05 §6.7 仲裁说明）。

## 六、检索与评测

```bash
python -m acm_coach.cli eval --configs g1,g2,g3,g4 --max-queries 150
python -m acm_coach.cli calibrate --sample 120
```

- `g1` BM25 / `g2` 向量 / `g3` 混合 / `g4` 混合+重排，四组消融
- 指标：Hit@1/3/5/10、MRR@10、NDCG@10、Recall@100、P50/P95 延迟、空结果率
- 相关性标注规则写在 `evaluation/runner.py`（目标条目 rel=2，标签 Jaccard≥0.5 的 rel=1，上限 8 条）
- 阈值标定输出 `data/reports/calibration.json`，含"库规模+模型+度量"指纹
- `--verify` 护栏：type_boost 开启但候选池 curated 条目为 0 时直接报错退出，防“精讲配额”静默失效

**实测结果**（数据源：`data/reports/eval_report.json`，2026-12-17 用**修复 RRF 最终排序之后**的代码重跑。按规范化查询合并重复概念问法：原 150 行 → **137 个唯一查询**；语料 8,558，门关闭口径。旧 2026-11-21 表与旧 2026-12-09 RAG 报告均作废，原因见 [`docs/09`](docs/09-检索可靠性与个性化增强记录.md)）：

| 配置 | Hit@1 | Hit@10 | MRR@10 | NDCG@10 | Recall@100 | P50 | P95 |
|---|---|---|---|---|---|---|---|
| g1 BM25 | 0.7226 | 0.8175 | 0.7599 | 0.6796 | 0.6559 | 2.4ms | 4.9ms |
| g2 向量 | 0.2701 | 0.3577 | 0.3012 | 0.2438 | 0.2224 | 12.5ms | 14.4ms |
| g3 混合（加权 RRF，无重排） | **0.7299** | **0.8175** | **0.7647** | **0.6818** | **0.6694** | 16.2ms | 20.6ms |
| g4 混合+真实 cross-encoder | 0.6861 | 0.7883 | 0.7226 | 0.6545 | 0.6676 | 5910.6ms | 6267.1ms |

读法（论文与答辩请如实呈现，不要只挑好看的）：
- **混合只有小幅正收益（新口径）**：g3 的 Hit@1/MRR/NDCG/Recall@100 比 g1 高约 +0.2~+1.4pp（MRR 仅 +0.5pp），Hit@10 持平；只能如实说“在本合成检索集上观察到小幅排序收益”。新表整体比旧表高，有相当部分来自**去掉重复概念问法的错误 qrels**，不是模型变强了；
- **g2 远低于 g1** 是"短文本标题 + bge-small"的固有上限，恰是引入混合架构的动机；
- **g4 仍是负结果**：相对 g3，Hit@1 −4.38pp、MRR@10 −4.21pp、NDCG@10 −2.73pp、Recall@100 −0.18pp，而 P50 从 16.2ms 涨到 5910.6ms；在含精确题名的合成查询上，cross-encoder 的语义重排没有带来头部收益。**不要把这组数字说成“重排有效”**；生产默认 `ENABLE_RERANK=false`。
- **重排延迟仍高**：生产 `top_n=24`、CPU 上单个新问约 3s（重复问命中 LRU 约 14ms），见 `docs/04 §3.2`。CPU 学生机默认 `ENABLE_RERANK=false`；g4 不是默认在线路径。

**三档门控口径**：`similarity = max(向量余弦, BM25 归一化)`，取两路置信度较强者——
只取向量分会把"BM25 第 1 但余弦一般"的正确条目挡在截断线外（实测误杀案例：「01背包内层循环
为什么必须倒序」的 01背包条目）。阈值由 `calibrate` 在**门关闭**状态测量裸分后回填
（2026-11-08：strong=0.9382 / weak=0.572，域内 p10=0.837 vs 域外 p90=0.552）。

### 回答级 RAG 增益实验（A/B/C，答辩用）

上面的 G1~G4 只评**检索排序**；评委更关心「加了 RAG 和没加 RAG 的回答有什么区别」。
`eval-rag` 用同一底座模型、同一批题做三组同题盲评：

| 组别 | 系统提示词 | RAG 检索 | 作用 |
|---|---|---|---|
| A 原生大模型 | 无 | 无 | 下界 |
| B 仅提示词约束 | 生产提示词 | 无 | 隔离提示词收益 |
| C 完整系统 | 同一提示词 | 有 | RAG 净收益 = C − B |

```bash
python -m acm_coach.cli eval-rag                  # 20 题内 + 8 题外，约 5~10 分钟（需 Key）
python -m acm_coach.cli eval-rag --limit 5 --force  # 冒烟
python -m acm_coach.cli eval-rag --no-judge       # 只跑生成 + 规则指标
```

**实测结论**（`data/reports/rag_ablation_report.md`，**2026-12-17 全量重跑**：因缓存指纹现在覆盖提示词/检索上下文等，旧缓存作废，84 条回答重新生成、28 题重新盲评）：
- 题内 20 题：关键点覆盖 A=90.2%、B=74.5%、C=82.0%，**C−B=+7.5pp**；全点覆盖 C−B=+25.0pp；代写率 A=40.0% → B/C=0%；三组幻觉率均为 0.0%；C 引用编号标注率 100%。
- 题外 8 题：编造具体题解率 A=25.0% → B/C=0.0%；明确拒答率 A=62.5% → B/C=100.0%。本轮所有组无 max_tokens 截断，judge 20/20+8/8 全部通过严格字段校验。
- 金标准检索 top-k 命中 20/20，top1 19/20；CPU 空闲时重渲染报告实测检索 P50=67.7ms、P95=95.4ms（热态；含冷启动/负载波动，量级可参考，不作性能基准）。
- **与旧 README/旧报告不同**：旧“A 代写 50%/编造 37.5%”等数字来自 12-09 另一次 API 输出，API 同模型不严格可复现且本轮检索上下文已变；只能引用本轮重跑值。C−B 的 +7.5pp 仍是 20 题、单次盲评的小样本结果（1 题=5pp），不要宣称统计显著。

完整实验设计、逐题明细与新口径见 [`docs/09`](docs/09-检索可靠性与个性化增强记录.md)；旧设计讨论见
[`docs/06-RAG增益实验与答辩口径.md`](docs/06-RAG增益实验与答辩口径.md)（**其数字已被本轮重跑取代**）。
数据集与标注说明见 `data/labels/rag_ablation_dataset_notes.md`。

## 七、安全基线

| 项 | 实现 |
|---|---|
| 口令 | PBKDF2-HMAC-SHA256，600k 次迭代，16 字节随机盐；哈希串自带迭代次数，校验时按该次数复算以兼容旧口令（**本版未做登录时 rehash 升级**） |
| 会话 | JWT HS256，claims 仅 `sub/role/ver/iat/nbf/exp/jti/iss`；`token_version` 支持改密即失效 |
| 越权 | 所有 `/{id}` 查询的 SQL 同时带 `user_id`；越权返回 404 而非 403（防枚举） |
| 爆破 | 同账号连续 5 次失败锁定 5 分钟 |
| 审计 | `audit_logs` append-only（SQLite 触发器拒绝 UPDATE/DELETE）；越权访问统一落 `access_denied` 审计 |
| 合规 | `knowledge_items` 具备 status/visibility/sensitivity/retention_days/meta_json；检索入口 fail-closed |
| 密钥 | 无硬编码；`.env` 不入库；`data/.secret` 自动生成 JWT 密钥 |
| 行为日志脱敏 | `retrieval_logs.query` 只存 `sha256 前 16 位 + 长度` 指纹（`core/security.fingerprint_query`），不落查询原文 |
| PIPL | 导出：`GET /api/v1/export/my-data`；删除权：`DELETE /api/v1/me` 按依赖顺序清除本人全部数据（含检索日志），注销动作留审计快照 |

## 八、已知限制（答辩请主动说明）

1. ~~向量索引未全量建完~~（已解决，2026-11-08 补齐至 8,558/8,558，覆盖率 100%）。若新增语料，执行 `python -m acm_coach.cli index --max-vectors 1500` 增量补建即可。
2. **重排默认关闭（2026-12-09 调整，与 PPT「CPU 部署默认关闭」口径一致）**：`bge-reranker-base` 已在
   本机缓存，但真实 cross-encoder 在 CPU 上单问检索 ≈3.0s（最大 7.5s），且 `eval_report.json`
   的 G4 相对 G3 为负结果（Hit@1 -2.0pp），故 `.env` 默认 `ENABLE_RERANK=false`；同一 20 题实测
   关闭重排后金标准命中 20/20、检索 P50 ≈40ms。需要复现 G4 消融时手动改回 `true`，启动日志出现
   `重排模型加载成功` 才是真重排；检索结果 `meta.rerank_backend` 会标
   `cross-encoder / fusion-fallback / off`（三种后端与隔离见 `docs/04 §3`）。
3. **编辑/删除需触发重建才进检索**：向量是快照；2026-12-17 起 `/knowledge/reindex` 完成后会在进程内热切换新索引，且重建会清理孤儿向量、重算同 id 已改正文的向量；但删除/修改本身仍不会在单次请求内即时生效，`scripts/purge_source.py` 提供按来源清除。
4. **未做真实判题**：诊断基于静态特征 + 大模型，不执行代码、不接 OJ 沙箱。
5. **单机部署形态**：登录限流与缓存是进程内实现，多实例需换 Redis。
6. **知识点画像是可解释 BKT，但不是 DKT/学习科学验证模型**（2026-12-17 更新）：参数取常用常值，未用真实学生数据拟合；AC 的知识点由标题/代码关键词保守归档，非语义理解，可能归档错。推荐 `bkt_rule_v1` 按掌握度选目标难度与精讲/练习，没有学习成效/提分的实验证明，也不是强化学习推荐器。
7. **前端流式渲染报红**（2026-11-19 已修）：此前逐 token 用 `markdown()` 重绘，回答里的 `<...>` 会被当 HTML 标签解析，偶发 `removeChild` 节点错乱（浏览器端报错，**与大模型底座无关，答案本身正确**）。现改为流式阶段用纯文本 `text()`、完成后一次性 `markdown()`，并新增 `safe_md()` 只转义代码块外的裸尖括号。由 `tests/test_frontend_render.py` 锁定。
8. **题外门控仍会误标 strong**：8 道题外长问法中 3 道被门控给 strong（新 RAG 生成实验 C 组仍 8/8 拒答，说明最终行为还靠生成提示词兜底）；引用核验只查 `[n]` 编号是否越界，不验证语义支持；`must_change_password` 未在管理 API 强制拦截。详见 [`docs/09 §5`](docs/09-检索可靠性与个性化增强记录.md)。

## 兜底排查：如果你仍看到红框
- 该红框是 Streamlit 前端的 DOM 报错，不是后端 500、也不是 DeepSeek 故障：答案已正常显示即可忽略。
- 多为浏览器扩展（截图/翻译/油猴脚本）注入 DOM 引起，可用无痕窗口复测；Streamlit 版本相关问题升级 `streamlit` 亦可。

## 九、v3 → v4 变化

| 维度 | v3 | v4 |
|---|---|---|       
| 架构 | Streamlit 单体（页面函数直连 DB/RAG） | API / service / repository / infra 四层 |
| 语料 | 77 条 | 8,558 条（三类来源，含合规字段） |
| 检索 | 单路向量 + 同 query 多路 + 自实现 RRF | BM25 + 向量双路 + 加权 RRF + 重排 + 按题聚合 |
| 评测 | 25 问，指标散落在脚本里 | 150 行去重为 137 个唯一查询，指标单模块，四组消融，阈值标定 |
| 安全 | PBKDF2 200k，无令牌，无审计 | JWT + RBAC + 审计触发器 + 限流 + 合规字段 |
| 运维 | 有日志 | 结构化日志 + trace_id + Prometheus 指标 + 健康检查 |
| 工程 | 38 单测 | 单测 + 接口测试 + CI + Docker |

## 十、常用命令

```bash
venv\Scripts\python.exe scripts\start_demo.py   # 一键启动（推荐，等就绪后自动开浏览器）
python -m acm_coach.cli stats                 # 语料与运行态统计
python -m acm_coach.cli eval                  # 检索四组消融 G1~G4
python -m acm_coach.cli eval-rag              # 回答级 RAG 增益实验 A/B/C（答辩用）
python scripts\eval_query_pipeline.py         # 20 题内 + 8 题外自然问法：查询构造→门控（不调 LLM）
python -m acm_coach.cli eval-diagnosis        # 诊断三组对比（需人工标注集）
python -m acm_coach.cli crawl --dry-run       # 只看抓取统计，不写库
python -m acm_coach.cli crawl --cf-limit 6000 --at-limit 2500
python scripts/build_ingest_report.py         # 重新生成入库报告
python scripts/purge_source.py --source cf    # 按来源清除（需 --yes）
pytest -q                                     # 跑测试
```

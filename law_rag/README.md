# 法律咨询 RAG 系统

基于 **高频问答检索（BM25）+ 向量混合检索（BGE-M3 / Milvus）+ 大模型流式生成** 的法律智能问答系统。内置法律 FAQ 知识库（900 条、14 个律法分类）、领域问题分类器、四策略检索、重排序与 WebSocket 流式输出，并提供历史会话管理与 RAGAS 效果评估。

- 服务端口：`8002`
- 后端：Python 3.10 · FastAPI · WebSocket
- 前端：单页应用（原生 JavaScript + Markdown 渲染，亮色专业风格）
- 知识库：MySQL + Redis + Milvus + 本地 Embedding / Rerank 模型

> ⚠️ 本系统仅供学习、研究与技术演示，生成内容为一般性法律信息，**不构成正式法律意见**；个案问题请咨询执业律师或拨打公共法律服务热线 `12348`。

---

## 功能特性

- **双轨问答**：高频 FAQ 经 BM25 + 语义重排门控后毫秒级直答；未命中问题自动进入 RAG 生成链路。
- **语义门控**：BM25 候选经 bge-reranker 复核，过滤"词面相似、语义不相关"的误命中。
- **混合检索**：BGE-M3 同时生成 dense（1024 维语义）与 sparse（词法）向量，Milvus 双路融合后重排。
- **四种检索策略**：直接检索、HyDE 假设问题、回溯问题、子查询，由 LLM 按问题形态自动选择。
- **领域分类路由**：BERT 二分类器区分「专业咨询 / 通用知识」，不同类型走不同提示词与检索策略。
- **知识兜底**：知识库未召回内容时，由大模型基于自身知识作答并给出免责提示。
- **流式输出**：WebSocket 逐 token 推送，可即时渲染 Markdown，支持中途断开与生成器释放。
- **多格式文档入库**：支持 CSV / TXT / Markdown / PDF / Word / PPT / 图片（OCR），中文友好的父子块切分。
- **会话管理**：会话标题自动取首个问题，支持按日期展示、历史回看、删除与关键词搜索。
- **效果评估**：内置 RAGAS 四项指标评估脚本与人工黄金集，结果可追溯到每条样本。
- **可配置**：数据库、模型、阈值、延迟、提示词均通过 `.env` 或配置类调整。

---

## 系统架构

```
浏览器 (static/index.html)
   │  HTTP / WebSocket
   ▼
FastAPI (routes.py)
   │
   ├─ 问候语规则 → 固定话术
   ├─ BM25Search ── Redis 缓存 ── MySQL FAQ（问题 + 标准答案）
   │      └─ bge-reranker 语义门控
   │             ├─ 通过：直返标准答案（is_streaming=false）
   │             └─ 不通过：降级 RAG
   │
   └─ WebSocket /api/stream
          └─ RAGSystem
               ├─ BERT 分类：专业咨询 / 通用知识
               ├─ 策略选择（直接 / HyDE / 回溯 / 子查询）
               ├─ Milvus 混合检索 + 父块还原 + reranker 精排
               └─ 大模型流式生成（OpenAI 兼容接口，可关闭思考模式）
   │
   ▼
MySQL 会话表（每轮问答落库，按 session_id 分组）
```

### 外部服务依赖

| 服务 | 用途 | 配置项 |
|---|---|---|
| MySQL 8.x | FAQ 知识库、会话历史 | `MYSQL_*` |
| Redis | BM25 分词结果、问题列表、答案缓存 | `REDIS_*` |
| Milvus 2.x | 向量存储与混合检索 | `MILVUS_*` |
| 大模型服务 | 策略选择、答案生成（OpenAI 兼容协议） | `OPENAI_*`、`LLM_MODEL` |
| 本地模型文件 | BGE-M3、bge-reranker-large、bert-base-chinese | `SHARED_MODELS_DIR` |

> 所有主机、端口、账号、密码、API Key 均在 `.env` 中配置，仓库不包含任何真实凭据。

---

## 目录结构

```
law_rag/
├── app.py                         # 服务入口（端口 8002）
├── routes.py                      # HTTP / WebSocket 路由
├── main_plus.py                   # 问答编排与会话历史
├── helper.py                      # 大模型客户端封装（普通 / 流式）
├── .env                           # 环境配置（自行创建，勿提交）
├── data/
│   └── law_faq.csv                # FAQ 数据源（律法分类,问题,答案）
├── base/
│   ├── config.py                  # 配置加载（.env + 默认值）
│   └── logger.py                  # 日志
├── mysql_qa/
│   ├── db/mysql_client.py         # MySQL 建表与数据访问
│   ├── cache/redis_client.py      # Redis 封装
│   ├── retrieval/bm25_search.py    # BM25 检索 + 语义门控
│   ├── utils/preprocess.py       # jieba 分词 + 停用词
│   └── data/cn_stopwords.txt
├── rag_qa/
│   ├── core/
│   │   ├── query_classifier.py        # BERT 二分类推理
│   │   ├── train_query_classifier.py   # 分类器训练
│   │   ├── strategy_selector.py        # 检索策略选择
│   │   ├── rag_system.py              # RAG 编排与流式生成
│   │   ├── vector_store.py             # BGE-M3 + Milvus + rerank
│   │   ├── ingest_law_faq.py           # FAQ 向量化入库
│   │   ├── document_processor.py       # 通用文档父子块处理
│   │   └── prompts.py                  # 提示词模板
│   ├── document_loaders/              # CSV/TXT/PDF/Word/PPT/图片加载器
│   └── ragas/                          # RAGAS 评估脚本、黄金集与结果
├── models/
│   └── bert_query_classifier/    # 训练产物（随项目提供）
├── static/index.html              # 单页前端
└── 技术文档.md                     # 架构、数据契约与模块细节
```

---

## 快速开始

### 1. 准备基础设施

启动 MySQL、Redis、Milvus 三个服务，并确保运行本项目的机器可以访问其主机与端口。

### 2. 准备 Python 环境

建议 Python 3.10，安装依赖（核心依赖如下，完整版本可按实际环境锁定）：

```bash
pip install fastapi uvicorn pydantic python-dotenv openai \
            pymysql pandas redis rank_bm25 jieba numpy \
            pymilvus milvus_model langchain-core \
            sentence-transformers torch transformers scikit-learn datasets \
            python-docx python-pptx PyMuPDF Pillow
# 可选：文档 OCR
pip install rapidocr_onnxruntime
# 可选：RAGAS 评估
pip install ragas
```

### 3. 放置本地模型

将以下三个模型目录放到同一文件夹，并把路径写入 `SHARED_MODELS_DIR`：

```
<模型目录>/
├── bge-m3/
├── bge-reranker-large/
└── bert-base-chinese/
```

> **Windows 中文路径提示**：若模型所在路径包含中文目录，sentencepiece 底层可能无法加载词表（报 `OSError: ... Error #2`）。建议使用纯英文路径，或创建目录联接：

```cmd
mklink /J "%USERPROFILE%\rag_models" "<模型源目录>"
```

### 4. 配置 `.env`

在项目根目录创建 `.env`（可参考下方模板）：

```env
# MySQL
MYSQL_HOST=<主机>
MYSQL_PORT=<端口>
MYSQL_USER=<用户>
MYSQL_PASSWORD=<密码>
MYSQL_DATABASE=<数据库名>
FAQ_TABLE=law_faq
CONVERSATION_TABLE=conversations_law

# Redis
REDIS_HOST=<主机>
REDIS_PORT=<端口>
REDIS_PASSWORD=<密码>
REDIS_DB=0
REDIS_KEY_PREFIX=law_

# Milvus
MILVUS_HOST=<主机>
MILVUS_PORT=<端口>
MILVUS_DATABASE_NAME=<数据库名>
MILVUS_COLLECTION_NAME=law_rag_collection

# 模型
SHARED_MODELS_DIR=<模型目录，纯英文路径>

# 大模型（OpenAI 兼容接口）
OPENAI_API_KEY=<API Key>
OPENAI_BASE_URL=<接口地址>
LLM_MODEL=<模型名称>
```

> `.env` 含凭据，请加入 `.gitignore`，不要提交到公开仓库。

### 5. 初始化数据库

```bash
python mysql_qa/db/mysql_client.py
```

自动创建 `law_faq` 表并导入 `data/law_faq.csv`（表非空时跳过，可重复执行）；会话表在服务首次启动时自动创建。

### 6. 构建向量知识库

```bash
python rag_qa/core/ingest_law_faq.py
```

将 900 条 FAQ 向量化写入 Milvus（主键为内容 MD5，采用 upsert，可安全重复执行）。

### 7. 启动服务

```bash
python app.py
```

打开 <http://localhost:8002>。启动阶段需加载模型与连接数据库，约需 10–30 秒。

---

## 配置说明

| 配置键 | 默认值 | 说明 |
|---|---|---|
| `SHARED_MODELS_DIR` | `%USERPROFILE%\edu_rag_models` | BGE-M3 / reranker / BERT 基座目录 |
| `FAQ_TABLE` | `law_faq` | FAQ 表名 |
| `CONVERSATION_TABLE` | `conversations_law` | 会话历史表名 |
| `REDIS_KEY_PREFIX` | `law_` | Redis 键前缀，用于多项目隔离 |
| `MILVUS_COLLECTION_NAME` | `law_rag_collection` | Milvus 集合名 |
| `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` / `CHUNK_OVERLAP` | 1200 / 300 / 50 | 文档父子块切分参数 |
| `RETRIEVAL_K` / `CANDIDATE_M` | 10 / 3 | 每路召回数 / 重排后保留父块数 |
| `BM25_SOFTMAX_THRESHOLD` | 0.85 | BM25 归一化分数门槛 |
| `BM25_RERANK_THRESHOLD` | 0.65 | 语义门控阈值（sigmoid 分数） |
| `BM25_RERANK_TOP_K` | 5 | 参与语义复核的候选数量 |
| `FAQ_HIT_DELAY` | 3 | FAQ/缓存命中后的响应节奏延迟（秒），设为 `0` 可关闭 |
| `LEGAL_SERVICE_PHONE` | 12348 | 兜底提示中的法律服务热线 |
| `LLM_MODEL` | 见 `.env` | 大模型名称，可按速度/质量权衡选择不同档位 |
| `LOG_FILE` | `logs/law_app.log` | 日志文件路径 |

完整配置见 [base/config.py](base/config.py)。

---

## API 文档

### 非流式接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面 |
| GET | `/health` | 健康检查 |
| POST | `/api/create_session` | 创建会话，返回 `session_id` |
| GET | `/api/sessions` | 会话列表（标题 + 日期） |
| GET | `/api/history/{session_id}` | 指定会话的问答历史 |
| DELETE | `/api/history/{session_id}` | 删除指定会话 |
| POST | `/api/query` | 非流式查询（问候 / FAQ 直答） |
| GET | `/api/sources` | 律法分类列表 |

`POST /api/query` 请求：

```json
{ "query": "什么是正当防卫？", "session_id": "可选，缺省时自动生成", "source_filter": null }
```

响应：

```json
{ "answer": "回答文本", "is_streaming": false, "session_id": "uuid" }
```

当 `is_streaming` 为 `true` 时，表示该问题需要走 RAG，请改用 WebSocket。

### WebSocket 流式接口

连接 `ws://<host>:8002/api/stream`，发送：

```json
{ "query": "问题", "session_id": "uuid", "source_filter": null }
```

服务端消息协议：

```jsonc
{"type": "start", "session_id": "uuid"}
{"type": "token", "token": "增量文本"}   // 可出现多次
{"type": "end"}
{"type": "error", "error": "错误信息"}
```

---

## 知识库与数据格式

FAQ 数据文件 `data/law_faq.csv` 使用 UTF-8（带 BOM）编码，三列：

```csv
律法分类,问题,答案
刑事犯罪,什么是正当防卫？,……
劳动社保,试用期被辞退有赔偿吗？,……
```

替换为自己的知识库时：

1. 按相同列格式准备 CSV；
2. 重新执行 `python mysql_qa/db/mysql_client.py`（如表已非空，可先清空 `law_faq` 表再导入）；
3. 重新执行 `python rag_qa/core/ingest_law_faq.py` 重建向量集合；
4. 分类器可使用自己的标注数据重新训练（见下节）。

`source_filter` 对应「律法分类」列，可用于按分类限定检索范围。

### 训练领域分类器（可选）

分类训练数据为两列 `text,label`（`1` = 专业咨询，`0` = 通用知识）：

```bash
python rag_qa/core/train_query_classifier.py
```

脚本基于 bert-base-chinese 微调，产物保存到 `models/bert_query_classifier/`（模型体积较大，不纳入 Git 仓库，需自行训练获取）。该模型在 10% 分层验证集上准确率约 99.4%。

---

## 效果评估

项目提供 RAGAS 评估脚本：

```bash
python rag_qa/ragas/eval_ragas.py
```

- 黄金集：`rag_qa/ragas/data/ragas_eval.json`（问题、标准答案、分类）
- 指标：`context_recall`、`context_precision`、`faithfulness`、`answer_relevancy`
- 评估结果（最近一次，10 条样本）：

| 指标 | 分数 |
|---|---|
| context_recall | 1.000 |
| context_precision | 0.983 |
| faithfulness | 1.000 |
| answer_relevancy | 0.909 |

每条样本的分项分数与结果 JSON 保存在 `rag_qa/ragas/output/`。

---

## 前端使用

- 左侧栏：新建会话、搜索历史、点击会话查看完整问答、删除会话；会话项显示首问标题与日期。
- 右侧对话区：用户消息靠右，助手回复靠左；回答支持 Markdown（标题、列表、代码块、表格等）；每条消息末尾显示发送时间。
- 输入框支持 Enter 发送、Shift+Enter 换行；发送后助手区域显示检索加载动画，首个流式 token 到达后切换为正文。
- 页面适配桌面与移动端窄屏。

---

## 常见问题

**1. 启动报端口占用 `[Errno 10048]`**

端口被其他进程占用。Windows 下查询并结束占用进程：

```cmd
netstat -ano | findstr :8002
taskkill /F /PID <PID>
```

**2. 模型加载报 `sentencepiece ... Error #2`**

通常是模型路径包含中文或特殊字符导致，改用纯英文路径或目录联接（见「准备本地模型」）。

**3. 服务启动正常但问答失败**

依次检查 `.env` 中 MySQL / Redis / Milvus 主机是否可达、对应服务与端口是否正常、大模型 API Key 与接口地址是否有效。

**4. 页面更新后仍是旧样式**

静态文件由后端实时读取，浏览器请使用 Ctrl+F5 强制刷新；修改 Python 代码后需要重启服务（默认未开启热重载）。

**5. 启动时出现 numpy / onnxruntime 版本警告**

部分旧版 onnxruntime 基于 NumPy 1.x 编译，与 NumPy 2.x 共存时可能打印导入警告；多数情况下不影响主流程。如遇功能异常，可将环境调整为 `numpy<2` 或升级 onnxruntime。

**6. 高频问答为什么有几秒等待**

`FAQ_HIT_DELAY` 用于控制直答响应节奏、让加载状态可见，默认 3 秒；设置为 `0` 即为即时返回。

**7. BM25 命中的答案看起来不够准确**

BM25 是词法匹配，系统已通过 reranker 语义门控过滤明显不相关的候选；如需更严格的语义判断，可调高 `BM25_RERANK_THRESHOLD`，或扩大 `BM25_RERANK_TOP_K` 候选数。

---

## 生产部署建议

- **数据库连接池**：当前 MySQL 客户端为单连接，适合单进程低并发演示；多线程或多实例部署前建议替换为连接池（如 DBUtils / SQLAlchemy）。
- **访问安全**：默认监听 `0.0.0.0` 且无鉴权，公网部署请置于反向代理之后并启用 HTTPS、访问控制与用户体系；会话历史应按用户做归属校验。
- **模型服务化**：BGE-M3 与 reranker 在 CPU 上运行，建议高并发场景使用 GPU 或将 embedding / rerank 独立为推理服务。
- **限流与重试**：大模型调用建议增加超时、重试与并发信号量，避免触发供应商限流。
- **缓存策略**：Redis 中 `law_*` 缓存可随时删除并自动重建；更新 FAQ 后建议清理 `law_answer:*` 答案缓存。

更多架构细节、数据契约与模块说明见 [技术文档.md](./技术文档.md)。

---

## 许可与声明

本项目仅用于学习与研究。知识库数据与模型权重的使用请遵守其各自来源的许可条款；系统输出不构成法律意见。

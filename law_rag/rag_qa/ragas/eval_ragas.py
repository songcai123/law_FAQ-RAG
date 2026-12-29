import json
import math
import sys
import types
from datetime import datetime
from pathlib import Path

RAGAS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RAGAS_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ragas / langchain 可能间接导入 vertexai，缺包时用空壳占位避免 ImportError
_VERTEXAI = "langchain_community.chat_models.vertexai"
if _VERTEXAI not in sys.modules:
    _stub = types.ModuleType(_VERTEXAI)
    _stub.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules[_VERTEXAI] = _stub

from datasets import Dataset
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from base.config import config
from base.logger import logger
from rag_qa.core.rag_system import RAGSystem
from rag_qa.core.prompts import (
    RAG_PROMPT,
    RAG_PROMPT_COMMON,
    LEGAL_GENERAL_PROMPT,
)
from helper import call_llm
from rag_qa.core.vector_store import VectorStore

DATA_PATH = RAGAS_DIR / "data" / "ragas_eval.json"
OUT_DIR = RAGAS_DIR / "output"


class _BGEEmbeddings:
    """用项目已有的 BGE-M3 提供 RAGAS 需要的 embed_query / embed_documents。"""

    def __init__(self, embedding_function):
        self.embedding_function = embedding_function

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []
        all_vectors = []
        step = 16
        for i in range(0, len(texts), step):
            batch = texts[i : i + step]
            dense = self.embedding_function(batch)["dense"]
            all_vectors.extend([list(vec) for vec in dense])
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _judge_llm():
    # ragas 0.2.x 的 llm_factory 不支持 client=；直接包一层 Langchain ChatOpenAI
    chat = ChatOpenAI(
        model=config.LLM_MODEL,
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        temperature=0.1,
        extra_body={"enable_thinking": False},
    )
    return LangchainLLMWrapper(chat)


def _fill_row(rag: RAGSystem, item: dict) -> dict:
    """对单条样本：与线上一致地分类、检索父块，再用同一批上下文生成答案。"""
    question = item["question"]
    history_text = ""

    query_type = rag.query_classifier.predict_category(question)
    if query_type == "通用知识":
        prompt_input = RAG_PROMPT_COMMON.format(
            query=question, history_text=history_text
        )
        docs = []
    else:
        docs = rag.retrieve_and_merge(question)
        if docs:
            context = "\n\n".join([d.page_content for d in docs])
            prompt_input = RAG_PROMPT.format(
                context=context,
                query=question,
                history_text=history_text,
                phone=config.LEGAL_SERVICE_PHONE,
            )
        else:
            # 与 rag_system 线上行为保持一致：检索为空时交模型自身知识作答
            prompt_input = LEGAL_GENERAL_PROMPT.format(
                query=question,
                history_text=history_text,
                phone=config.LEGAL_SERVICE_PHONE,
            )

    contexts = [d.page_content for d in docs] if docs else []
    answer = call_llm(prompt_input)

    return {
        "category": item.get("category", ""),
        "question": question,
        "ground_truth": item["ground_truth"],
        "contexts": contexts,
        "answer": answer,
    }


def _scores_dict(result) -> dict:
    """RAGAS EvaluationResult 不支持 dict(result)，需读聚合分数字典。"""
    raw = getattr(result, "_repr_dict", None) or {}
    return {
        k: (None if (isinstance(v, float) and math.isnan(v)) else float(v))
        for k, v in raw.items()
    }


def main():
    if not DATA_PATH.exists():
        raise SystemExit(f"评测数据不存在: {DATA_PATH}")

    items = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    logger.info(f"开始 RAGAS 评估，样本数={len(items)}")

    vector_store = VectorStore()
    rag = RAGSystem(vector_store)
    rows = []
    for idx, it in enumerate(items, 1):
        logger.info(f"生成评测答案 {idx}/{len(items)}: {it['question']}")
        rows.append(_fill_row(rag, it))

    dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in rows],
            "answer": [r["answer"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "ground_truth": [r["ground_truth"] for r in rows],
        }
    )

    answer_relevancy.strictness = 1
    result = evaluate(
        dataset=dataset,
        metrics=[context_recall, context_precision, faithfulness, answer_relevancy],
        llm=_judge_llm(),
        embeddings=_BGEEmbeddings(vector_store.embedding_model),
    )
    scores = _scores_dict(result)
    # 逐条指标分（与 dataset 顺序一致），用于定位是哪条样本拉低总分
    per_row_scores = [
        {k: (None if (isinstance(v, float) and math.isnan(v)) else float(v))
         for k, v in row_scores.items()}
        for row_scores in (getattr(result, "scores", []) or [])
    ]
    logger.info(f"RAGAS 结果: {scores}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"ragas_result_{stamp}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "project": "law_rag",
        "scores": scores,
        "n_samples": len(rows),
        "metrics": [
            "context_recall",
            "context_precision",
            "faithfulness",
            "answer_relevancy",
        ],
        "rows": [
            {
                "category": r["category"],
                "question": r["question"],
                "n_contexts": len(r["contexts"]),
                "answer": r["answer"],
                "ground_truth": r["ground_truth"],
                "metric_scores": per_row_scores[i] if i < len(per_row_scores) else {},
            }
            for i, r in enumerate(rows)
        ],
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"已写出评估结果: {out_path}")
    print(json.dumps(scores, ensure_ascii=False, indent=2))
    print(f"result -> {out_path}")


if __name__ == "__main__":
    main()

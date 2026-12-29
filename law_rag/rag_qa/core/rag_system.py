import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

import time
from helper import call_llm, call_llm_stream
from base.config import config
from base.logger import logger
from rag_qa.core.prompts import RAG_PROMPT, RAG_PROMPT_COMMON, LEGAL_GENERAL_PROMPT
from rag_qa.core.query_classifier import QueryClassifier
from rag_qa.core.strategy_selector import select_strategy
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.prompts import HYDE_PROMPT, BACKTRACKING_PROMPT, SUBQUERY_PROMPT


class RAGSystem:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.query_classifier = QueryClassifier()

    def _retrieve_with_hyde(self, query, source_filter=None):
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")
        try:
            hyde_answer = call_llm(HYDE_PROMPT.format(query=query)).strip()
            logger.info(f"HyDE 生成的假设答案: '{hyde_answer}'")
            query_text = f"问题：{query} 假设答案：{hyde_answer}"
            return self.vector_store.hybrid_search_with_rerank(
                query_text, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []

    def _retrieve_with_backtracking(self, query, source_filter=None):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query}')")
        try:
            simplified_query = call_llm(BACKTRACKING_PROMPT.format(query=query)).strip()
            logger.info(f"生成的回溯问题: '{simplified_query}'")
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, source_filter=source_filter
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

    def _retrieve_with_subqueries(self, query, source_filter=None):
        logger.info(f"使用子问题策略进行检索 (查询: '{query}')")
        subqueries = call_llm(SUBQUERY_PROMPT.format(query=query)).strip().split("\n")
        logger.info(f"生成的子问题: {subqueries}")

        all_docs = []
        for subquery in subqueries:
            subquery = subquery.strip()
            if not subquery:
                continue
            docs = self.vector_store.hybrid_search_with_rerank(
                subquery, source_filter=source_filter
            )
            logger.info(f"子查询 '{subquery}' 召回结果: (len={len(docs)})")
            all_docs.extend(docs)

        all_docs_dct = {doc.metadata['parent_id']: doc for doc in all_docs}
        return list(all_docs_dct.values())

    def retrieve_and_merge(self, query, source_filter=None):
        strategy = select_strategy(query)
        logger.info(f"选择的策略: {strategy}")
        if strategy == "假设问题检索":
            return self._retrieve_with_hyde(query, source_filter)
        elif strategy == "回溯问题检索":
            return self._retrieve_with_backtracking(query, source_filter)
        elif strategy == "子查询检索":
            return self._retrieve_with_subqueries(query, source_filter)
        else:
            return self.vector_store.hybrid_search_with_rerank(
                query, source_filter=source_filter
            )

    def _build_prompt(self, query, history_text, source_filter):
        query_type = self.query_classifier.predict_category(query)
        logger.info(f"问题类型: {query_type}")
        if query_type == "通用知识":
            return RAG_PROMPT_COMMON.format(query=query, history_text=history_text)
        else:
            docs = self.retrieve_and_merge(query, source_filter)
            logger.info(f"检索到 {len(docs)} 个父块，开始生成答案")
            # 检索不到内容：不拒答，交给大模型用自身法律知识回答
            if not docs:
                return LEGAL_GENERAL_PROMPT.format(
                    query=query,
                    history_text=history_text,
                    phone=config.LEGAL_SERVICE_PHONE,
                )
            context = '\n\n'.join([doc.page_content for doc in docs])
            return RAG_PROMPT.format(
                query=query,
                context=context,
                history_text=history_text,
                phone=config.LEGAL_SERVICE_PHONE,
            )

    # 非流式生成
    def generate_answer(self, query, history_text="", source_filter=None):
        start_time = time.time()
        prompt_text = self._build_prompt(query, history_text, source_filter)
        answer = call_llm(prompt_text)
        logger.info(f"生成答案耗时: {time.time() - start_time} 秒")
        return answer

    # 流式生成：逐 token yield 增量文本
    def generate_answer_stream(self, query, history_text="", source_filter=None):
        start_time = time.time()
        prompt_text = self._build_prompt(query, history_text, source_filter)
        for token in call_llm_stream(prompt_text):
            yield token
        logger.info(f"流式生成完成，耗时: {time.time() - start_time} 秒")


if __name__ == "__main__":
    vector_store = VectorStore()
    rag_system = RAGSystem(vector_store)
    print(rag_system.generate_answer("正当防卫的构成要件有哪些？"))

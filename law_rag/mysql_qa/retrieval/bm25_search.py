import os, sys
import time
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.insert(0, project_root)

from rank_bm25 import BM25Okapi
import numpy as np
from mysql_qa.utils.preprocess import preprocess_text
from base import logger
from base.config import config


class BM25Search:
    def __init__(self, mysql_client, redis_client, reranker=None):
        self.mysql_client = mysql_client
        self.redis_client = redis_client
        # 可选的 CrossEncoder（bge-reranker-large），用于对 BM25 候选做语义门控
        self.reranker = reranker
        self.bm25 = None
        self.original_questions = []
        self._load_data()

    def _load_data(self):
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"

        self.original_questions = self.redis_client.get_data(original_key)
        tokenized_questions = self.redis_client.get_data(tokenized_key)

        if not self.original_questions or not tokenized_questions:
            logger.info("缓存不存在，从数据库中获取所有法律问题")
            self.original_questions = self.mysql_client.fetch_questions()
            tokenized_questions = [preprocess_text(q) for q in self.original_questions]
            self.redis_client.set_data(original_key, self.original_questions)
            self.redis_client.set_data(tokenized_key, tokenized_questions)

        self.bm25 = BM25Okapi(tokenized_questions)
        logger.info(f"bm25索引构建完成，共 {len(self.original_questions)} 条")

    def _softmax(self, scores):
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / exp_scores.sum()

    def _rerank_gate(self, query, top_indices):
        """对 BM25 top-K 候选做语义复核。

        返回 (是否通过, 最佳候选问题, rerank分数)。
        passage 使用「问题 + 标准答案」，避免只比对问题导致的误判。
        reranker 未注入时直接放行，保持向后兼容。
        """
        if self.reranker is None:
            best_idx = int(top_indices[0])
            return True, self.original_questions[best_idx], None

        candidates = [self.original_questions[i] for i in top_indices]
        passages = []
        for question in candidates:
            answer = self.mysql_client.fetch_answer(question) or ""
            passages.append(f"问题：{question}\n答案：{answer[:300]}")

        pairs = [[query, passage] for passage in passages]
        raw_scores = np.asarray(self.reranker.predict(pairs), dtype=float)
        # CrossEncoder 输出原始 logits，sigmoid 归一化到 0~1
        probs = 1.0 / (1.0 + np.exp(-raw_scores))
        best_local = int(np.argmax(probs))
        best_score = float(probs[best_local])
        logger.info(
            f"rerank语义分数: {best_score:.4f}（阈值 {config.BM25_RERANK_THRESHOLD}），"
            f"候选: {candidates[best_local]}"
        )
        passed = best_score >= config.BM25_RERANK_THRESHOLD
        return passed, candidates[best_local], best_score

    # 返回 (答案, 是否需要走RAG)
    def search(self, query, threshold=None):
        if not query:
            return None, False
        threshold = threshold if threshold is not None else config.BM25_SOFTMAX_THRESHOLD

        # 1) Redis 答案缓存命中：模拟等待后直接返回
        answer = self.redis_client.get_answer(query)
        if answer:
            logger.info(f"缓存中存在重复问题: {query}")
            time.sleep(config.FAQ_HIT_DELAY)
            return answer, False

        try:
            # 2) BM25 词法检索
            query_tokens = preprocess_text(query)
            query_scores = self.bm25.get_scores(query_tokens)
            softmax_scores = self._softmax(query_scores)
            order = np.argsort(query_scores)[::-1]
            best_idx = int(order[0])
            best_score = float(softmax_scores[best_idx])
            logger.info(f"bm25分数: {best_score:.4f}")

            if best_score < threshold:
                return None, True

            # 3) 语义门控：softmax 高只代表“在本库中相对最像”，
            #    不代表语义相关；交 reranker 复核 top-K，不通过则降级 RAG
            k = min(config.BM25_RERANK_TOP_K, len(self.original_questions))
            top_indices = order[:k]
            passed, best_question, rr_score = self._rerank_gate(query, top_indices)
            if not passed:
                logger.info(
                    f"BM25词法命中但语义分 {rr_score:.4f} 低于阈值，降级到RAG检索"
                )
                return None, True

            # 4) MySQL 取标准答案
            answer = self.mysql_client.fetch_answer(best_question)
            if not answer:
                return None, True

            # 5) 命中 BM25 + SQL：模拟等待，让前端加载动画可见，并写答案缓存
            time.sleep(config.FAQ_HIT_DELAY)
            self.redis_client.set_answer(query, answer)
            return answer, False
        except Exception as e:
            logger.error(f"bm25搜索时出错: {e}")
            return None, True


if __name__ == '__main__':
    from mysql_qa.db.mysql_client import MySQLClient
    from mysql_qa.cache.redis_client import RedisClient

    mysql_client = MySQLClient()
    redis_client = RedisClient()
    bm25_search = BM25Search(mysql_client, redis_client)
    ans, need_rag = bm25_search.search("什么是正当防卫？")
    print(ans, need_rag)

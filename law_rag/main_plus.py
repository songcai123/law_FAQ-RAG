import os, sys
project_root = os.path.dirname(__file__)
sys.path.insert(0, project_root)

from mysql_qa.db.mysql_client import MySQLClient
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.retrieval.bm25_search import BM25Search
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
from base import logger
import uuid



class QASystem:
    def __init__(self):
        self.mysql_client = MySQLClient()
        self.redis_client = RedisClient()
        # 先加载向量库（含 bge-reranker），BM25 语义门控复用同一个 reranker 实例
        self.vector_store = VectorStore()
        self.bm25_search = BM25Search(
            mysql_client=self.mysql_client,
            redis_client=self.redis_client,
            reranker=self.vector_store.reranker,
        )
        self.rag_system = RAGSystem(vector_store=self.vector_store)
        self.init_conversation_table()

    def init_conversation_table(self):
        self.mysql_client.create_conversation_table()

    def get_sessions(self):
        """返回会话列表：session_id + 该会话第一个问题作为标题（按最近对话倒序）"""
        table = self.mysql_client.conversation_table
        # 用极少见的分隔符 0x1F 把每个会话的问题按时间正序拼接，取第一段即首问
        select_sql = f"""
        SELECT session_id,
               SUBSTRING_INDEX(
                   GROUP_CONCAT(question ORDER BY timestamp ASC, id ASC SEPARATOR 0x1F),
                   CHAR(31), 1
               ) AS title,
               MAX(timestamp) AS latest
        FROM {table}
        GROUP BY session_id
        ORDER BY latest DESC
        """
        self.mysql_client.cursor.execute(select_sql)
        rows = self.mysql_client.cursor.fetchall()
        sessions = []
        for session_id, title, latest in rows:
            title = (title or "").strip().replace("\n", " ")
            if len(title) > 30:
                title = title[:30] + "…"
            # 侧栏只显示年月日，月日不补零（如 2026-6-12）
            date_text = ""
            if latest:
                date_text = f"{latest.year}-{latest.month}-{latest.day}"
            sessions.append({
                "session_id": session_id,
                "title": title,
                "date": date_text,
            })
        return sessions

    def get_session_history(self, session_id, limit=5):
        if not session_id:
            return []
        table = self.mysql_client.conversation_table
        select_sql = f"""
        SELECT question, answer, timestamp FROM {table}
        WHERE session_id = %s
        ORDER BY timestamp DESC
        LIMIT %s
        """
        self.mysql_client.cursor.execute(select_sql, (session_id, limit,))
        rows = self.mysql_client.cursor.fetchall()
        history = []
        for question, answer, ts in rows:
            # 统一格式化为字符串，避免前端时区/序列化差异
            ts_text = ts.strftime("%Y-%m-%d %H:%M:%S") if ts else ""
            history.append({
                "question": question,
                "answer": answer,
                "timestamp": ts_text,
            })
        return history[::-1]

    def add_session_history(self, session_id, question, answer):
        if not session_id:
            logger.warning("session_id 为空，跳过会话历史写入")
            return
        table = self.mysql_client.conversation_table
        insert_sql = f"""
        INSERT INTO {table} (session_id, question, answer)
        VALUES (%s, %s, %s)
        """
        self.mysql_client.cursor.execute(insert_sql, (session_id, question, answer))
        self.mysql_client.conn.commit()
        logger.info(f"成功添加会话 {session_id} 的对话.")

    def delete_session_history(self, session_id):
        if not session_id:
            return
        table = self.mysql_client.conversation_table
        delete_sql = f"DELETE FROM {table} WHERE session_id = %s"
        self.mysql_client.cursor.execute(delete_sql, (session_id,))
        self.mysql_client.conn.commit()
        logger.info(f"成功删除会话 {session_id} 的所有对话.")

    def get_categories(self):
        return self.mysql_client.fetch_categories()

    def search(self, query, session_id=None, source_filter=None):
        # 先 BM25 命中高频法律问答
        answer, need_rag = self.bm25_search.search(query)
        if answer:
            self.add_session_history(session_id, query, answer)
            # 等待延迟已在 BM25Search.search 内统一处理
            return answer
        elif need_rag:
            history = self.get_session_history(session_id)
            history_text = "\n".join([
                f"Human:{item['question']} \nAI:{item['answer']}"
                for item in history
            ])
            answer = self.rag_system.generate_answer(
                query, history_text=history_text, source_filter=source_filter
            )
            self.add_session_history(session_id, query, answer)
            return answer
        else:
            return "系统维护中，请稍后重试."

    # 流式回答，逐段产出增量文本，结束后写库
    def query_stream(self, query, session_id=None, source_filter=None):
        history = self.get_session_history(session_id)
        history_text = "\n".join([
            f"Human:{item['question']} \nAI:{item['answer']}"
            for item in history
        ])
        answer = ""
        for token in self.rag_system.generate_answer_stream(
            query, history_text=history_text, source_filter=source_filter
        ):
            answer += token
            yield token
        if answer:
            self.add_session_history(session_id, query, answer)


if __name__ == "__main__":
    qa_system = QASystem()
    session_id = str(uuid.uuid4())
    while True:
        query = input("Human: ")
        if query == "exit":
            break
        print("AI:", qa_system.search(query, session_id=session_id))

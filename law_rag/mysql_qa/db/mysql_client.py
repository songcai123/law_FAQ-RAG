import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.insert(0, project_root)

from base import config
from base import logger
import pymysql
import pandas as pd


class MySQLClient:
    def __init__(self):
        self.faq_table = config.FAQ_TABLE
        self.conversation_table = config.CONVERSATION_TABLE
        self.conn = pymysql.connect(
            host=config.MYSQL_HOST,
            port=config.MYSQL_PORT,
            user=config.MYSQL_USER,
            password=config.MYSQL_PASSWORD,
            database=config.MYSQL_DATABASE,
            charset='utf8mb4'
        )
        self.cursor = self.conn.cursor()
        logger.info(f"数据库连接成功，FAQ表: {self.faq_table}，会话表: {self.conversation_table}")

    # ---------------- 法律问答表 ----------------
    def create_faq_table(self):
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.faq_table} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            category VARCHAR(50) NOT NULL COMMENT '律法分类',
            question VARCHAR(1000) NOT NULL,
            answer TEXT NOT NULL
        ) DEFAULT CHARSET=utf8mb4
        """
        self.cursor.execute(create_table_sql)
        self.conn.commit()
        logger.info(f"创建数据表 {self.faq_table} 成功")

    def insert_faq_data(self, csv_path, batch_size=200):
        """从 law_faq.csv 导入法律问答，重复执行不会重复导入（表非空则跳过）"""
        self.create_faq_table()
        self.cursor.execute(f"SELECT COUNT(*) FROM {self.faq_table}")
        count = self.cursor.fetchone()[0]
        if count > 0:
            logger.info(f"{self.faq_table} 已有 {count} 条数据，跳过导入")
            return count

        df = pd.read_csv(csv_path, encoding='utf-8-sig', dtype=str).fillna("")
        rows = []
        for _, row in df.iterrows():
            category = str(row['律法分类']).strip()
            question = str(row['问题']).strip()
            answer = str(row['答案']).strip()
            if not question or not answer:
                continue
            rows.append((category, question, answer))

        insert_sql = f"""
        INSERT INTO {self.faq_table} (category, question, answer)
        VALUES (%s, %s, %s)
        """
        for i in range(0, len(rows), batch_size):
            self.cursor.executemany(insert_sql, rows[i:i + batch_size])
            self.conn.commit()
        logger.info(f"成功导入 {len(rows)} 条法律问答到 {self.faq_table}")
        return len(rows)

    def fetch_questions(self):
        self.cursor.execute(f"SELECT question FROM {self.faq_table}")
        return [row[0] for row in self.cursor.fetchall()]

    def fetch_answer(self, question):
        self.cursor.execute(
            f"SELECT answer FROM {self.faq_table} WHERE question = %s",
            (question,)
        )
        answer = self.cursor.fetchone()
        return answer[0] if answer else None

    def fetch_categories(self):
        self.cursor.execute(
            f"SELECT DISTINCT category FROM {self.faq_table} ORDER BY category"
        )
        return [row[0] for row in self.cursor.fetchall()]

    # ---------------- 会话历史表 ----------------
    def create_conversation_table(self):
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {self.conversation_table} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            session_id VARCHAR(255) NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_session_id (session_id)
        ) DEFAULT CHARSET=utf8mb4
        """
        self.cursor.execute(create_table_sql)
        self.conn.commit()
        logger.info(f"创建数据表 {self.conversation_table} 成功")

    def close(self):
        self.cursor.close()
        self.conn.close()
        logger.info('数据库连接已关闭')


if __name__ == '__main__':
    # 建表并导入 law_faq.csv（已导入则自动跳过）
    csv_path = os.path.join(config.DATA_DIR, "law_faq.csv")
    client = MySQLClient()
    n = client.insert_faq_data(csv_path)
    print(f"导入/已有条数: {n}")
    print("分类:", client.fetch_categories())
    client.close()

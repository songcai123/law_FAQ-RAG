# -*- coding: utf-8 -*-
"""
将 law_faq.csv 的 900 条法律问答写入 Milvus 新集合。
每行问答既当父块也当子块，source 保存「律法分类」，支持按分类过滤。
用法：python rag_qa/core/ingest_law_faq.py
"""
import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

import pandas as pd
from datetime import datetime
from langchain_core.documents import Document

from base.config import config
from base.logger import logger
from rag_qa.core.vector_store import VectorStore

BATCH_SIZE = 32


def build_documents(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str).fillna("")
    docs = []
    now = datetime.now().isoformat()
    for i, row in df.iterrows():
        category = str(row['律法分类']).strip()
        question = str(row['问题']).strip()
        answer = str(row['答案']).strip()
        if not question or not answer:
            continue
        content = f"问题：{question}\n答案：{answer}"
        parent_id = f"law_faq_{i}_parent_0"
        docs.append(Document(
            page_content=content,
            metadata={
                "parent_id": parent_id,
                "parent_content": content,
                "source": category,
                "timestamp": now,
                "file_extension": ".csv",
                "row": int(i) + 1,
            },
        ))
    return docs


def main():
    csv_path = os.path.join(config.DATA_DIR, "law_faq.csv")
    logger.info(f"读取法律 FAQ: {csv_path}")
    docs = build_documents(csv_path)
    logger.info(f"共 {len(docs)} 条问答待入库")

    vector_store = VectorStore()

    # 分批向量化与 upsert，避免一次性占用过多内存
    for start in range(0, len(docs), BATCH_SIZE):
        batch = docs[start:start + BATCH_SIZE]
        vector_store.add_documents(batch)
        logger.info(f"已入库 {min(start + BATCH_SIZE, len(docs))}/{len(docs)}")

    logger.info("全部法律问答入库完成")


if __name__ == "__main__":
    main()

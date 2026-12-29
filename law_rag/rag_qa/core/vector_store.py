import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

from milvus_model.hybrid import BGEM3EmbeddingFunction
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
import hashlib

from base.config import config
from base.logger import logger


class VectorStore:
    def __init__(self,
                 collection_name=config.MILVUS_COLLECTION_NAME,
                 host=config.MILVUS_HOST,
                 port=config.MILVUS_PORT,
                 database_name=config.MILVUS_DATABASE_NAME):
        self.collection_name = collection_name

        # 重排模型（与 edu_rag 共享同一套模型目录）
        model_path = os.path.join(config.MODELS_DIR, 'bge-reranker-large')
        self.reranker = CrossEncoder(model_path)

        # bge-m3 模型
        model_path = os.path.join(config.MODELS_DIR, 'bge-m3')
        self.embedding_model = BGEM3EmbeddingFunction(model_name_or_path=model_path)
        self.dense_dim = self.embedding_model.dim['dense']

        self.client = MilvusClient(uri=f"http://{host}:{port}", db_name=database_name)
        self._create_or_load_collection()

    def _create_or_load_collection(self):
        if not self.client.has_collection(self.collection_name):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=100)
            schema.add_field("text", DataType.VARCHAR, max_length=65535)
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dense_dim)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("parent_id", DataType.VARCHAR, max_length=100)
            schema.add_field("parent_content", DataType.VARCHAR, max_length=65535)
            schema.add_field("source", DataType.VARCHAR, max_length=50)
            schema.add_field("timestamp", DataType.VARCHAR, max_length=50)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector", index_name="dense_index",
                index_type="IVF_FLAT", metric_type="IP", params={"nlist": 128},
            )
            index_params.add_index(
                field_name="sparse_vector", index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX", metric_type="IP",
                params={"drop_ratio_build": 0.2},
            )
            self.client.create_collection(
                collection_name=self.collection_name, schema=schema, index_params=index_params,
            )
            logger.info(f"已创建集合 {self.collection_name}")
        else:
            logger.info(f"已加载集合 {self.collection_name}")
        self.client.load_collection(self.collection_name)

    def add_documents(self, documents):
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model(texts)

        data = []
        for i, doc in enumerate(documents):
            text_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()
            row = embeddings['sparse'][[i], :]
            sparse_vector = {int(k): float(v) for k, v in zip(row.indices, row.data)}
            data.append({
                "id": text_hash,
                "text": doc.page_content,
                "dense_vector": embeddings['dense'][i].tolist(),
                "sparse_vector": sparse_vector,
                "parent_id": doc.metadata.get("parent_id", ""),
                "parent_content": doc.metadata.get("parent_content", ""),
                "source": doc.metadata.get("source", ""),
                "timestamp": doc.metadata.get("timestamp", ""),
            })
        if data:
            self.client.upsert(collection_name=self.collection_name, data=data)
            logger.info(f"已添加 {len(data)} 条文档到集合 {self.collection_name}")

    def _hits_to_parent_docs(self, hits):
        parent_content_dict = {}
        for hit in hits:
            entity = hit.get('entity')
            parent_id = entity['parent_id']
            parent_content = entity['parent_content']
            if parent_id not in parent_content_dict:
                parent_content_dict[parent_id] = Document(
                    page_content=parent_content,
                    metadata={
                        "parent_id": parent_id,
                        "source": entity['source'],
                        "timestamp": entity['timestamp'],
                    })
        return parent_content_dict.values()

    def hybrid_search_with_rerank(self, query, k=config.RETRIEVAL_K, source_filter=None):
        query_embeddings = self.embedding_model([query])
        dense_query_vector = query_embeddings['dense'][0].tolist()
        row = query_embeddings['sparse'][[0], :]
        sparse_query_vector = {int(k): float(v) for k, v in zip(row.indices, row.data)}

        source_expr = f"source == '{source_filter}'" if source_filter else ""

        dense_request = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            expr=source_expr,
        )
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=k,
            expr=source_expr,
        )

        hits = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_request, sparse_request],
            ranker=WeightedRanker(0.7, 1.0),
            limit=k,
            output_fields=["id", "text", "parent_id", "parent_content", "source", "timestamp"],
        )[0]
        parent_docs = self._hits_to_parent_docs(hits)

        if len(parent_docs) <= config.CANDIDATE_M:
            return list(parent_docs)
        pairs = [[query, doc.page_content] for doc in parent_docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(scores, parent_docs), reverse=True)
        return [doc for score, doc in ranked[:config.CANDIDATE_M]]


if __name__ == '__main__':
    vs = VectorStore()
    results = vs.hybrid_search_with_rerank("正当防卫需要满足什么条件？")
    for d in results:
        print(d.metadata.get("source"), d.page_content[:120])

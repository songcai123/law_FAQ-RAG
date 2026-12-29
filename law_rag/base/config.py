import os
from dotenv import load_dotenv

# 显式加载本项目根目录下的 .env，避免依赖启动时的工作目录
project_root = os.path.dirname(os.path.dirname(__file__))
load_dotenv(os.path.join(project_root, ".env"))


class Config:
    def __init__(self):
        self.PROJECT_ROOT = project_root

        # 数据目录
        self.DATA_DIR = os.path.join(project_root, "data")
        self.DOCUMENT_LOADERS_DIR = os.path.join(project_root, "rag_qa/document_loaders")

        # 共享模型目录：bge-m3 / bge-reranker-large / bert-base-chinese 复用 edu_rag 的英文联接
        self.MODELS_DIR = os.getenv("SHARED_MODELS_DIR", r"C:\Users\LEGION\edu_rag_models")
        # 法律二分类模型（用本项目训练数据微调后的产物，保存在 law_rag/models 下）
        self.CLASSIFIER_DIR = os.path.join(project_root, "models", "bert_query_classifier")
        # 训练用的基座模型
        self.BASE_BERT_DIR = os.path.join(self.MODELS_DIR, "bert-base-chinese")
        self.TRAIN_CSV = os.path.join(project_root, "bert_query_classifier_train.csv")

        # mysql配置（与 edu_rag 同一实例，独立新表）
        self.MYSQL_HOST = os.getenv("MYSQL_HOST", "192.168.88.100")
        self.MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3310))
        self.MYSQL_USER = os.getenv("MYSQL_USER", "edu_rag")
        self.MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "123456")
        self.MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "edu_rag")
        self.FAQ_TABLE = os.getenv("FAQ_TABLE", "law_faq")
        self.CONVERSATION_TABLE = os.getenv("CONVERSATION_TABLE", "conversations_law")

        # redis配置（同一实例，key 统一加前缀隔离）
        self.REDIS_HOST = os.getenv("REDIS_HOST", "192.168.88.100")
        self.REDIS_PORT = int(os.getenv("REDIS_PORT", 6380))
        self.REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", "123456")
        self.REDIS_DB = int(os.getenv("REDIS_DB", 0))
        self.REDIS_KEY_PREFIX = os.getenv("REDIS_KEY_PREFIX", "law_")

        # milvus配置（同一个库，独立集合）
        self.MILVUS_HOST = os.getenv("MILVUS_HOST", "192.168.88.100")
        self.MILVUS_PORT = int(os.getenv("MILVUS_PORT", 19530))
        self.MILVUS_DATABASE_NAME = os.getenv("MILVUS_DATABASE_NAME", "edu_rag")
        self.MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "law_rag_collection")

        # 检索配置
        self.PARENT_CHUNK_SIZE = int(os.getenv("PARENT_CHUNK_SIZE", 1200))
        self.CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", 300))
        self.CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
        self.RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 10))
        self.CANDIDATE_M = int(os.getenv("CANDIDATE_M", 3))

        # BM25 高频问答的语义门控：BM25 词法命中后交 reranker 复核
        self.BM25_SOFTMAX_THRESHOLD = float(os.getenv("BM25_SOFTMAX_THRESHOLD", 0.85))
        self.BM25_RERANK_THRESHOLD = float(os.getenv("BM25_RERANK_THRESHOLD", 0.65))
        self.BM25_RERANK_TOP_K = int(os.getenv("BM25_RERANK_TOP_K", 5))
        # FAQ/Redis 命中后的模拟等待秒数（让前端等待动画可见）
        self.FAQ_HIT_DELAY = float(os.getenv("FAQ_HIT_DELAY", 3))

        # 应用 / 大模型
        self.LEGAL_SERVICE_PHONE = os.getenv("LEGAL_SERVICE_PHONE", "12348")
        self.LLM_MODEL = os.getenv("LLM_MODEL", "qwen4-max")
        self.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "key-xxxx")
        self.OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://maas.qianwenaiapi.com/compatible-mode/v1")

        # 日志
        log_file = os.getenv("LOG_FILE", "logs/law_app.log")
        self.LOG_FILE = os.path.join(self.PROJECT_ROOT, log_file)
        os.makedirs(os.path.dirname(self.LOG_FILE), exist_ok=True)


config = Config()

if __name__ == "__main__":
    print(config.LOG_FILE)
    print(config.CLASSIFIER_DIR)
    print(config.BASE_BERT_DIR)

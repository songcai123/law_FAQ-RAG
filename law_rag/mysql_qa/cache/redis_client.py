import os, sys, json
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.insert(0, project_root)

from base import config
from base import logger
import redis


class RedisClient:
    def __init__(self):
        self.prefix = config.REDIS_KEY_PREFIX
        self.client = redis.Redis(
            host=config.REDIS_HOST,
            port=config.REDIS_PORT,
            db=config.REDIS_DB,
            password=config.REDIS_PASSWORD,
            decode_responses=True
        )
        logger.info("Redis 客户端初始化完成")

    def _k(self, key):
        # 所有 key 统一加项目前缀，避免与 edu_rag 的缓存冲突
        return f"{self.prefix}{key}"

    def set_data(self, key, value):
        value_json = json.dumps(value, ensure_ascii=False)
        self.client.set(self._k(key), value_json)
        logger.info(f"设置数据成功，key: {self._k(key)}")

    def get_data(self, key):
        value_json = self.client.get(self._k(key))
        if value_json is None:
            return None
        logger.info(f"获取数据成功，key: {self._k(key)}")
        return json.loads(value_json)

    def delete_data(self, key):
        self.client.delete(self._k(key))
        logger.info(f"redis delete {self._k(key)} success.")

    def set_answer(self, question, answer):
        self.set_data(f"answer:{question}", answer)

    def get_answer(self, question):
        answer = self.get_data(f"answer:{question}")
        if answer:
            logger.info(f"redis get answer:{question} success.")
            return answer
        logger.error(f"redis get answer:{question} failed.")
        return None

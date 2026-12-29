# 导入标准库
import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

import torch
from base.logger import logger
from base.config import config
from transformers import BertTokenizer, BertForSequenceClassification


class QueryClassifier:
    def __init__(self, model_path=None):
        # 法律项目自己训练的二分类模型目录
        self.model_path = model_path or config.CLASSIFIER_DIR
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
        self.model = None
        self.tokenizer = None
        self.load_model()

    def load_model(self):
        if not os.path.exists(self.model_path):
            logger.error(f"模型目录不存在: {self.model_path}，请先运行 train_query_classifier.py")
            raise FileNotFoundError(
                f"模型目录不存在: {self.model_path}，请先运行 "
                f"python rag_qa/core/train_query_classifier.py"
            )

        self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
        self.model = BertForSequenceClassification.from_pretrained(self.model_path)
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"加载模型: {self.model_path}")

    def predict_category(self, query):
        """1 -> 专业咨询，0 -> 通用知识"""
        if self.model is None or self.tokenizer is None:
            logger.error("模型未加载")
            return "通用知识"

        # 训练数据中的问句普遍带句末标点，模型对“？”存在明显依赖
        # （同一问题无问号时可能被误判为通用知识）。对缺少句末标点的问题补齐问号，
        # 不改变通用问题的判定（实测加问号后仍为通用知识）。
        normalized = query.strip()
        if normalized and normalized[-1] not in "？?！!。.，,；;：:":
            normalized += "？"
            logger.info(f"分类前补齐句末标点: {query!r} -> {normalized!r}")

        encoding = self.tokenizer(
            normalized,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**encoding)
            prediction = torch.argmax(outputs.logits, dim=1).item()

        return "专业咨询" if prediction == 1 else "通用知识"


if __name__ == "__main__":
    classifier = QueryClassifier()
    for q in ["什么是正当防卫？", "试用期被辞退有赔偿吗？", "今天天气怎么样"]:
        print(q, "->", classifier.predict_category(q))

# -*- coding: utf-8 -*-
"""
使用 law_rag/bert_query_classifier_train.csv 微调 bert-base-chinese，
训练「专业咨询(1) / 通用知识(0)」二分类器，产物保存到 models/bert_query_classifier。
用法：python rag_qa/core/train_query_classifier.py
"""
import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EvalPrediction,
)

from base.config import config
from base.logger import logger

LABEL_NAMES = {0: "通用知识", 1: "专业咨询"}


def load_data():
    df = pd.read_csv(config.TRAIN_CSV, encoding="utf-8-sig")
    df = df[["text", "label"]].dropna()
    df["label"] = df["label"].astype(int)
    # 分层抽样，保证两个类别在训练/验证集中比例一致
    train_df, eval_df = train_test_split(
        df, test_size=0.1, random_state=42, stratify=df["label"]
    )
    logger.info(f"训练集 {len(train_df)} 条，验证集 {len(eval_df)} 条")
    logger.info(f"训练集标签分布: {train_df['label'].value_counts().to_dict()}")
    return train_df, eval_df


def tokenize(tokenizer, examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )


def compute_metrics(p: EvalPrediction):
    preds = np.argmax(p.predictions, axis=1)
    labels = p.label_ids
    accuracy = (preds == labels).mean()
    # 类别 1（专业咨询）的准确率/召回率
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def main():
    output_dir = config.CLASSIFIER_DIR
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"训练设备: {device}")
    logger.info(f"基座模型: {config.BASE_BERT_DIR}")

    tokenizer = BertTokenizer.from_pretrained(config.BASE_BERT_DIR)
    train_df, eval_df = load_data()

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    eval_ds = Dataset.from_pandas(eval_df.reset_index(drop=True))
    train_ds = train_ds.map(lambda x: tokenize(tokenizer, x), batched=True)
    eval_ds = eval_ds.map(lambda x: tokenize(tokenizer, x), batched=True)

    model = BertForSequenceClassification.from_pretrained(
        config.BASE_BERT_DIR, num_labels=2
    )
    model.to(device)

    training_args = TrainingArguments(
        output_dir=os.path.join(project_root, "models", "train_tmp"),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=20,
        save_total_limit=1,
        report_to=[],
        dataloader_num_workers=0,
        no_cuda=not torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    logger.info(f"验证集指标: {metrics}")

    # 保存最佳模型与分词器到固定目录，供 QueryClassifier 加载
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"分类模型已保存到: {output_dir}")

    # 简单抽样验证
    samples = [
        "什么是正当防卫？",
        "试用期被公司辞退有赔偿吗？",
        "怎么清除缓存",
        "借条怎么写才有法律效力？",
    ]
    model.eval()
    for text in samples:
        enc = tokenizer(text, truncation=True, padding=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        pred = int(torch.argmax(logits, dim=1).item())
        print(f"{text} -> {LABEL_NAMES[pred]} ({pred})")


if __name__ == "__main__":
    main()

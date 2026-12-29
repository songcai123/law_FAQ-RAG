# 找到项目的根路径，并加到环境路径当中
import os, sys
project_root = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, project_root)

import logging
from base.config import config


def setup_logger(name, log_file=config.LOG_FILE):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s")
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # 避免重复添加 handler
    if not logger.handlers:
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger


logger = setup_logger("LawRAG")

if __name__ == "__main__":
    logger.info("这是一条信息日志")
    logger.error("这是一条错误日志")

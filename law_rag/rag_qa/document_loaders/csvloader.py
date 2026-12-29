from typing import Iterator
import pandas as pd
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader

class CSVLoader(BaseLoader):
    def __init__(self, file_path, encoding="utf-8-sig"):
        # utf-8-sig 能去掉 Excel 另存 CSV 开头的 BOM
        self.file_path = file_path
        self.encoding = encoding

    def lazy_load(self):
        # 全部按字符串读，空单元格补成空串
        df = pd.read_csv(self.file_path, encoding=self.encoding, dtype=str).fillna("")
        for row_idx, row in df.iterrows():
            # 拼成「表头: 值」，空表头和空单元格跳过
            lines = []
            for col_name in df.columns:
                header = str(col_name).strip()
                value = str(row[col_name]).strip()
                if header == "" or value == "":
                    continue
                lines.append(f"{header}: {value}")
            # 这一行没有有效内容，跳过
            if not lines:
                continue
            # 一行一个 Document，行号从 1 开始
            yield Document(
                page_content="\n".join(lines),
                metadata={"source": self.file_path, "row": int(row_idx) + 1, "file_type": "csv"},
            )
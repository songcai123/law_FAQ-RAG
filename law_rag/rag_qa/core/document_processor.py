import os, sys
project_root = os.path.join(os.path.dirname(__file__), "../..")
sys.path.append(project_root)

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime

from rag_qa.document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader, CSVLoader
from base.config import config
from base.logger import logger

document_loaders = {
    ".txt": TextLoader,
    ".pdf": OCRPDFLoader,
    ".docx": OCRDOCLoader,
    ".ppt": OCRPPTLoader,
    ".pptx": OCRPPTLoader,
    ".jpg": OCRIMGLoader,
    ".png": OCRIMGLoader,
    ".md": TextLoader,
    ".csv": CSVLoader,
}


def load_documents_from_directory(directory_path):
    documents = []
    source = os.path.basename(directory_path).replace("_data", "").lower()

    for root, dirs, files in os.walk(directory_path):
        for file_name in files:
            file_path = os.path.join(root, file_name)
            file_extension = os.path.splitext(file_name)[1].lower()
            if file_extension not in document_loaders:
                logger.warning(f"该文件后缀不在加载器中: {file_name}")
                continue

            try:
                loader_class = document_loaders[file_extension]
                if file_extension in [".md", ".txt"]:
                    loader = loader_class(file_path, encoding="utf-8")
                elif file_extension == ".csv":
                    loader = loader_class(file_path, encoding="utf-8-sig")
                else:
                    loader = loader_class(file_path)

                docs = loader.load()
                for doc in docs:
                    doc.metadata = {
                        "source": source,
                        "file_name": file_name,
                        "file_path": file_path,
                        "file_extension": file_extension,
                        "timestamp": datetime.now().isoformat(),
                    }
                    documents.append(doc)
                logger.info(f"从 {file_path} 中加载了 {len(docs)} 个文档元素")
            except Exception as e:
                logger.error(f"加载文件 {file_path} 时出错: {e}")
                continue
    return documents


def process_documents(
    directory_path,
    parent_chunk_size=config.PARENT_CHUNK_SIZE,
    child_chunk_size=config.CHILD_CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
):
    documents = load_documents_from_directory(directory_path)
    logger.info(f"成功加载了 {len(documents)} 个文档.")

    separators = ["\n\n", "\n", "。", "！", "？", "，", " ", ""]
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        keep_separator="end",
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        keep_separator="end",
    )

    child_documents = []
    for i, doc in enumerate(documents):
        file_extension = doc.metadata["file_extension"]
        if file_extension == ".csv":
            parent_id = f"doc_{i}_parent_0"
            doc.metadata["parent_id"] = parent_id
            doc.metadata["parent_content"] = doc.page_content
            doc.metadata["id"] = f"{parent_id}_child_0"
            child_documents.append(doc)
            continue

        parent_docs = parent_splitter.split_documents([doc])
        for j, parent_doc in enumerate(parent_docs):
            parent_id = f"doc_{i}_parent_{j}"
            child_docs = child_splitter.split_documents([parent_doc])
            for k, child_doc in enumerate(child_docs):
                child_id = f"{parent_id}_child_{k}"
                child_doc.metadata["id"] = child_id
                child_doc.metadata["parent_id"] = parent_id
                child_doc.metadata["parent_content"] = parent_doc.page_content
                child_documents.append(child_doc)

    logger.info(f"成功分割为 {len(child_documents)} 个子块.")
    return child_documents


if __name__ == "__main__":
    directory_path = os.path.join(config.DATA_DIR, "law_data")
    child_documents = process_documents(directory_path)
    print(child_documents[0] if child_documents else "无文档")

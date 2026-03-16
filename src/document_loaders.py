import os
import logging
from pathlib import Path
from typing import List

#from langchain_core import Document
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyMuPDFLoader, CSVLoader, UnstructuredExcelLoader,
    TextLoader, JSONLoader, DirectoryLoader)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".xlsx", ".txt", ".json"}

def is_supported(file_path: Path) -> bool:
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS

def load_single_file(file_path: Path) -> List[Document]:
    ext = file_path.suffix.lower()

    try:
        if ext == ".pdf":
            loader = PyMuPDFLoader(str(file_path))
            raw_docs = loader.load()
        elif ext == ".csv":
            try:
                loader = CSVLoader(str(file_path), encoding="utf-8")
                raw_docs = loader.load()
            except UnicodeDecodeError:
                logger.warning(
                    f"UTF-8 failed for {file_path.name}, using latin-1")
                loader = CSVLoader(str(file_path), encoding="latin-1")
                raw_docs = loader.load()
        elif ext == ".xlsx":
            loader = UnstructuredExcelLoader(str(file_path))
            raw_docs = loader.load()
        elif ext == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            raw_docs = loader.load()
        elif ext == ".json":
            loader = JSONLoader(
                file_path=str(file_path),
                jq_schema=".",
                text_content=False)
            raw_docs = loader.load()
        else:
            raise ValueError(f"Unsupported file type: {ext}")

    except Exception as e:
        logger.error(f"Failed to load {file_path.name}: {e}")
        return []   # skip bad file, don't crash

    cleaned_docs = []

    for i, doc in enumerate(raw_docs):
        text = doc.page_content.strip()
    
        doc.page_content = text
        doc.metadata = {
            "source": str(file_path),
            "file_name": file_path.name,
            "document_type": ext.replace(".", "").upper(),
            "page_number": doc.metadata.get("page", i + 1)}

        cleaned_docs.append(doc)
        
    logger.info(f"Loaded {len(cleaned_docs)} cleaned pages from {file_path.name}")
    return cleaned_docs

def load_documents(sources: List[str], data_dir: str = "data") -> List[Document]:
    base_path = Path(data_dir)
    documents: List[Document] = []

    for source in sources:
        path = base_path / source
        logger.info(f"Loading: {path}")

        if path.is_dir():
            for file in path.rglob("*"):
                if is_supported(file):
                    documents.extend(load_single_file(file))

        elif path.is_file() and is_supported(path):
            documents.extend(load_single_file(path))

        else:
            logger.warning(f"Skipped invalid source: {path}")

    logger.info(f"Total documents loaded: {len(documents)}")
    return documents
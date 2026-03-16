from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import re

# Combined configuration for better maintenance
DOCUMENT_SETTINGS = {
    "PDF":  {"size": 800, "overlap": 90, "separators": ["\n\n", "\n", ".", " "]},
    "TXT":  {"size": 900, "overlap": 100, "separators": ["\n\n", "\n", ".", " "]},
    "CSV":  {"size": 380, "overlap": 100, "separators": ["\n", ",", " "]},
    "XLSX": {"size": 200, "overlap": 100, "separators": ["\n", " ", ""]},
    "JSON": {"size": 400, "overlap": 50,  "separators": ["\n\n", "\n", ',"', " ", ""]}}

def get_splitter(doc_type: str) -> RecursiveCharacterTextSplitter:
    # Default to PDF settings if type is unknown
    settings = DOCUMENT_SETTINGS.get(doc_type, DOCUMENT_SETTINGS["PDF"])

    return RecursiveCharacterTextSplitter(
        chunk_size=settings["size"],
        chunk_overlap=settings["overlap"],
        length_function=len,
        add_start_index=True,
        separators=settings["separators"])

def split_documents(documents: List[Document]) -> List[Document]:
    all_chunks: List[Document] = []
    splitter_cache: Dict[str, RecursiveCharacterTextSplitter] = {}

    for doc in documents:
        # Identify document type from metadata
        doc_type = doc.metadata.get("document_type", "PDF")

        # Reuse or create splitter for this type
        if doc_type not in splitter_cache:
            splitter_cache[doc_type] = get_splitter(doc_type)

        splitter = splitter_cache[doc_type]
        chunks = splitter.split_documents([doc])

        # Process and filter chunks
        for chunk in chunks:
            content = chunk.page_content.strip()
            
            # Noise filtering: Must contain at least one alphanumeric character
            if not re.search(r"[A-Za-z0-9]", content):
                continue
            # 4. Enhance metadata (From Code 2)
            chunk.metadata.update({
                "document_type": doc_type,
                "chunk_length": len(content)})

            all_chunks.append(chunk)

    print(f"Created {len(all_chunks)} unique chunks")
    return all_chunks
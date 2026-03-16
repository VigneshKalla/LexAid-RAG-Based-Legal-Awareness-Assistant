from typing import List
import os
import shutil # delete the entire vector DB folder when resetting
from langchain_chroma import Chroma

COLLECTION_NAME = "lexaid_legal_docs"

def create_vectorstore(chunks: List, embeddings, 
                       persist_dir: str = "chroma_storage",
                       reset: bool = False # Whether to delete old DB
                       ): 
    
    if reset and os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        print("Old vector store removed")

    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=COLLECTION_NAME)

    print(f"Vector DB created with {vectorstore._collection.count()} chunks")
    return vectorstore

def load_vectorstore(embeddings, persist_dir: str = "chroma_storage"):
    if not os.path.exists(persist_dir):
        raise FileNotFoundError("Run ingest.py first")

    return Chroma(persist_directory=persist_dir,
                  embedding_function=embeddings,
                collection_name=COLLECTION_NAME)

# help to the add new data into same vector store
# def add_new_data_to_vectorstore(
#     new_chunks: List, embeddings, 
#     persist_dir: str = "chroma_storage",):

#     if not new_chunks:
#         raise ValueError("No new chunks provided")

#     # Load existing DB
#     vectorstore = load_vectorstore(embeddings, persist_dir)
#     vectorstore.add_documents(new_chunks)  # Add new vectors
#     vectorstore.persist()  # Persist changes

#     print(f"Added {len(new_chunks)} new chunks to existing vector store")
#     return vectorstore
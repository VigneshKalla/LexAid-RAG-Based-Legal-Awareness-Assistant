import sys
import torch
torch.set_num_threads(4) # cpu optimization

from document_loaders import load_documents
from text_splitter import split_documents
from embeddings import get_embeddings
from vectorstore import create_vectorstore
from langchain_core.documents import Document

def main():
    print("LexAid Ingestion Pipeline Starting...")

    SOURCES = ["."] # loads everything inside data/
    #SOURCES = ["POCSO ACT.pdf"]
 
    print("Step 1: Loading documents...")
    docs = load_documents(SOURCES)

    if not docs:
        print("No documents loaded. Check file paths and formats.")
        sys.exit(1)

    print(f"Loaded {len(docs)} documents")

    # #  Step 2: Split into chunks 
    # print("Step 2: Splitting into chunks...")
    # chunks = split_documents(docs)

    # if not chunks:
    #     print("No chunks created. Check text splitter configuration.")
    #     sys.exit(1)

    # print(f"Created {len(chunks)} chunks")

    # # Step 3: Load embeddings model 
    # print("Step 3: Loading embeddings model...")
    # embeddings = get_embeddings()

    # # Step 4: Create vector store
    # print("Step 4: Creating vector store (reset=True)...")
    # create_vectorstore(
    #     chunks=chunks,
    #     embeddings=embeddings,
    #     reset=True) # IMPORTANT: clean re-ingestion

    # print("\nINGESTION COMPLETE!")
    # print("Vector store ready at chroma_storage/")

if __name__ == "__main__":
    main()
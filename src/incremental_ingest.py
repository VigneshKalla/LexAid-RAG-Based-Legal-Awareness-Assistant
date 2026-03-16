# Use to add new data into vector store
# from src.document_loaders import load_documents
# from src.text_splitter import split_documents
# from src.embeddings import get_embeddings
# from src.vectorstore import add_new_data_to_vectorstore

# NEW_SOURCES = ["new_rules.pdf"]
               
# def main():
#     print("Incremental ingestion started...")

#     docs = load_documents(NEW_SOURCES)  
#     if not docs:
#         raise ValueError("No documents loaded")

#     chunks = split_documents(docs)   
#     if not chunks:
#         raise ValueError("No chunks created")
    
#     embeddings = get_embeddings()

#     # Add to existing vector DB
#     add_new_data_to_vectorstore( new_chunks=chunks, embeddings=embeddings)
#     print("Incremental ingestion complete")

# if __name__ == "__main__":
#     main()
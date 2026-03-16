from langchain_chroma import Chroma

def get_retriever(vectorstore: Chroma, source_file: str = None):

    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
    
    if source_file:
        search_kwargs["filter"] = {"source": source_file}
        print(f"Retriever restricted to file: {source_file}")
    else:
        print("Retriever configured for global search (all documents)")

    retriever = vectorstore.as_retriever(
        search_type="mmr", # Maximal Marginal Relevance
        search_kwargs=search_kwargs)
    
    print("MMR diversity enabled (k=5, fetch_k=20)")
    return retriever


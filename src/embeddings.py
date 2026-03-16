from langchain_huggingface import HuggingFaceEmbeddings
import torch
import psutil

def get_embeddings():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Auto-tune batch size for CPU
    if device == "cpu":
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        batch_size = 16 if ram_gb >= 16 else 8
    else: #Batch size is the number of text chunks sent to the model at the same time to generate embeddings.
        batch_size = 32

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True,
                        "batch_size": batch_size,})
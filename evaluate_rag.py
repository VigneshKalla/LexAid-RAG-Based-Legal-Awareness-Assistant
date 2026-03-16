import os
import warnings
import logging
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from loguru import logger
from langchain_google_genai import ChatGoogleGenerativeAI

# Suppress warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=ResourceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["MPLBACKEND"] = "Agg"
logging.getLogger("multiprocess").setLevel(logging.ERROR)
logging.getLogger("PIL").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)

from src.embeddings import get_embeddings
from src.vectorstore import load_vectorstore
from src.retriever import get_retriever
from src.prompts import get_prompt
from src.memory import get_memory
from src.chains import create_rag_chain

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

# Configuration
EVALUATION_DATASET = "lexaid_eval.csv"
RESULT_PATH = "evaluation_results/ragas_results.csv"

def build_rag():
    logger.info("🔄 Loading LexAid RAG system")
    embeddings = get_embeddings()
    vectorstore = load_vectorstore(embeddings)
    retriever = get_retriever(vectorstore)
    prompt = get_prompt()

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",  
        temperature=0.1,
        google_api_key=GOOGLE_API_KEY,
    )
    rag_chain = create_rag_chain(
        llm=llm,
        retriever=retriever,
        prompt=prompt,
        get_memory=get_memory,
    )
    return rag_chain, retriever

def run_evaluation():
    rag_chain, retriever = build_rag()
    logger.info("Loading evaluation dataset")

    df = pd.read_csv(EVALUATION_DATASET)
    logger.info(f"Loaded {len(df)} questions")

    questions,ground_truths = [], []

    # Rate‑limited question loop (to avoid 429)
    for idx, row in df.iterrows():
        question = row["question"]
        ground_truth = row["ground_truth"]
        logger.info(f"Q{idx+1}/{len(df)}: {question[:60]}")

        try:
            # Retrieve top 4 docs
            docs = retriever.invoke(question)
            context_text = "\n\n".join(doc.page_content for doc in docs[:4])

            # Generate answer
            response = rag_chain.invoke(
                {"query": question},
                config={"configurable": {"session_id": f"eval_{idx}"}},
            )
            answer = response["answer"] if isinstance(response, dict) else str(response)

        except Exception as e:
            logger.warning(f" Q{idx+1} failed: {e}")
            answer = "Generation failed"
            context_text = ""

        questions.append(question)
        ground_truths.append(ground_truth)

        # Pause to avoid quota (you can skip this if you turn off quota checks temporarily)
        import time
        if (idx + 1) % 5 == 0:
            logger.info("Pausing 60 seconds to avoid quota (free tier)")
            time.sleep(60)

    dataset = Dataset.from_dict({
        "question": questions,
        "ground_truth": ground_truths,
    })

    logger.info("Running RAGAS evaluation...")

    result = evaluate(
        dataset,
        metrics=[  
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        max_workers=2,
    )

    # Pretty print scores
    print("\n" + "="*60)
    print("LEXAID RAG PRODUCTION EVALUATION")
    print("="*60)
    print(f"Context Precision:  {result.to_pandas()['context_precision'].mean():.3f}")
    print(f"Context Recall:     {result.to_pandas()['context_recall'].mean():.3f}")
    print(f"Faithfulness:       {result.to_pandas()['faithfulness'].mean():.3f}")
    print(f"Answer Relevancy:   {result.to_pandas()['answer_relevancy'].mean():.3f}")
    print(f"Overall Score:      {result.to_pandas().mean(numeric_only=True, axis=1).mean():.3f}")
    print("="*60)

    # Save results
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    result.to_pandas().to_csv(RESULT_PATH, index=False)
    logger.info(f"Saved: {RESULT_PATH}")

    return result

if __name__ == "__main__":
    run_evaluation()

# LexAid — RAG-Based Legal Awareness Assistant

---

## 1. Project Overview

LexAid is a Retrieval-Augmented Generation (RAG) system that provides citizens with clear, citation-backed answers to legal questions. It combines a document ingestion pipeline, a Chroma vector store, an embedding model, and a safeguarded prompt-template to produce answers grounded in official documents. The system exposes a Streamlit UI for chat with session-scoped memory.

---

## 2. Problem Statement

Legal information is often inaccessible to non-specialists and search tools commonly hallucinate when asked about law. LexAid addresses these issues by:

* Returning answers strictly grounded in supplied legal documents.
* Enforcing source citation for every factual statement.
* Presenting legal text in simple, user-friendly language while preserving legal references.

---

## 3. Features

* Ingestion pipeline supporting multi-format legal documents (PDF, CSV, XLSX, TXT, JSON).
* Document-aware chunking to preserve legal clause integrity.
* Embeddings via HuggingFace sentence-transformers for semantic search.
* Persistent Chroma vector store for fast retrieval.
* Vector retriever (MMR) 
* Per-user in-memory chat history (RunnableWithMessageHistory).
* Strict, hallucination-resistant prompt with required source citations.
* Streamlit-based chat UI.

---

## 4. Technologies Used

* Python 3.10+ (tested with 3.12)
* Streamlit (UI)
* LangChain / langchain-core (or compatible variants)
* Chroma (vector DB)
* HuggingFace sentence-transformers (embeddings)
* Google Gemini (ChatGoogleGenerativeAI) or other LLMs
* RAGAS (evaluation)
* pandas, datasets, loguru, python-dotenv, pypdf, pymupdf, unstructured

---

## 5. Project Architecture / Workflow

Two-stage architecture:

**Offline (Ingestion)**

1. Load documents from `data/`.
2. Clean and split text into legal-aware chunks.
3. Create embeddings.
4. Persist vectors into `chroma_storage/`.

**Online (Query)**

1. User submits query via Streamlit UI.
2. Retriever fetches top-k chunks (MMR or hybrid).
3. Context + chat history are injected into the system prompt.
4. LLM (Gemini or configured model) generates a response.
5. Response is returned with required citations and chat memory updated.

---

## 6. Dataset Information

Place your source documents in the `data/` folder. Recommended file types:

* `*.pdf` (court judgments, statutes)
* `*.csv` (citizen services, lookup tables)
* `*.xlsx` (structured legal data)
* `*.txt`, `*.json`

Each loaded document is normalized with metadata (`source`, `file_name`, `document_type`, `page_number`) and split into chunks tuned by document type.


# Dataset Information

The LexAid system is trained and indexed using a curated collection of Indian legal documents and datasets. These files are stored inside the `data/` directory and are used during the ingestion process to build the vector database.

During ingestion, all documents are loaded, processed, split into semantic chunks, embedded using a transformer-based embedding model, and stored in a Chroma vector database. The system retrieves relevant chunks from these sources when answering user queries.

## Data Sources Used

The following datasets are used to train and build the LexAid retrieval system:

```
data/
├── ipc_sections.xlsx
├── FIR_DATASET.xlsx
├── IndicLegalQA_Dataset_10K.json
├── POCSO_ACT.pdf
├── protection_of_women_from_domestic_violence_act.pdf
├── The_Constitution_of_India.pdf
├── Law_of_Crimes-I_BNS_2024.pdf
└── Indian_Law_For_A_Common_Man.pdf
```

### Description of Each Dataset

**ipc sections**
Contains structured information about sections of the Indian Penal Code (IPC), including section numbers and descriptions.

**FIR DATASET**
A dataset containing FIR-related legal records used to improve retrieval accuracy for crime-related legal queries.

**IndicLegalQA Dataset 10K**
A large legal question–answer dataset containing thousands of Indian legal questions and reference answers.

**POCSO ACT**
The official legal document describing the Protection of Children from Sexual Offences (POCSO) Act.

**protection of women from domestic violence act**
Legal documentation explaining the Protection of Women from Domestic Violence Act.

**The Constitution of India**
The official Constitution of India containing fundamental rights, duties, and constitutional provisions.

**Law of Crimes I_BNS 2024**
Legal documentation covering the Bharatiya Nyaya Sanhita (BNS) 2024, which replaces parts of the Indian Penal Code.

**Indian Law For A Common Man**
A simplified guide explaining important Indian laws for general citizens.

## How the Data Is Used

During the ingestion pipeline:

1. Documents are loaded using specialized loaders for PDF, CSV, Excel, and JSON formats.
2. The text is cleaned and split into smaller semantic chunks.
3. Each chunk is converted into vector embeddings using a transformer-based embedding model.
4. The embeddings are stored in a Chroma vector database.
5. During user queries, the system retrieves relevant chunks from these datasets to generate accurate answers.

## Important Note

The LexAid system **does not generate answers from general internet knowledge**. All responses are grounded strictly in the provided legal documents listed above. Each answer includes citations referencing the source document and page number to ensure transparency and reliability.

---

## 7. Installation Instructions

1. Clone the repository to your machine.

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. Clone Repository
  
  ```bash
git clone [https://github.com/VigneshKalla/LexAid-RAG-Based-Legal-Awareness-Assistant.git)
cd <your-repository-name>
```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   *Note:* LangChain and related packages evolve frequently. Use the provided `requirements.txt`. If you encounter import errors (e.g., `ModelProfile` or langchain-core incompatibilities), see **Troubleshooting** below.

4. Add environment variables (create `.env` from `.env.example`):

   ```
   GOOGLE_API_KEY="your_google_api_key_or_gemini_key"
   ```

---

## 8. How to Run the Project

Perform these steps from the **project root** (important — do not run commands from inside `src/` unless noted):

1. Build the vector database (ingestion):

   ```bash
   python -m src.ingest
   ```

   This command:

   * Loads documents from `data/`
   * Splits into chunks
   * Generates embeddings
   * Stores vectors into `chroma_storage/`

2. Start the Streamlit app:

   ```bash
   streamlit run app.py
   ```

   Open `http://localhost:8501` in your browser.

3. (Optional) Run evaluation:

   ```bash
   python evaluate_rag.py
   ```

   Evaluation outputs are saved to `evaluation_results/`.

---

## 9. Project Structure

```
lexaid/
├── app.py
├── evaluate_rag.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── evaluation_results/
|    ├── ragas_results.csv
├── data/                      # Put source legal files here
├── chroma_storage/            # Generated by ingestion
└── src/
    ├── document_loader.py
    ├── text_splitter.py
    ├── embeddings.py
    ├── vectorstore.py
    ├── retriever.py
    ├── prompts.py
    ├── memory.py
    ├── chains.py
    ├── ingest.py
    └── incremental_ingest.py
```

---

## 10. Usage Example

**User input (Streamlit chat):**

```
What is IPC Section 420?
```

**Internal flow:**

* Query rewriter (optional) normalizes the question.
* Retriever fetches relevant chunks: `(POCSO_ACT.pdf:page 12)`, `(ipc_sections.pdf:page 3)` etc.
* Prompt combines context and history; LLM generates the answer.

**Expected assistant output (example):**

```
LAW TEXT:
Section 420 IPC deals with cheating and dishonestly inducing delivery of property.

SIMPLE MEANING:
This law punishes people who trick others to take their money or property.
Punishment may include imprisonment and fines.

Source:
(ipc_sections.pdf:page 3)
```

Note: LexAid enforces citation for every factual claim.

---

## 11. Results / Output

* `chroma_storage/` — persistent vector database (generated by `ingest.py`).
* `evaluation_results/ragas_results.csv` — RAGAS evaluation metrics (context precision/recall, faithfulness, answer relevancy).

---

## 12. Future Improvements

* Add Redis-backed or persistent chat memory for multi-instance scaling.
* Implement embedding caching and incremental ingestion with file-hash deduplication.
* Add fine-grained metadata indexing (sections, statutes, year).
* Improve UI with thread search, saved sessions, and export of citation-backed answers.
* Add role-based access and audit logging for production deployments.
* Provide model-agnostic adapters to switch LLM providers easily.

---

## 13. Troubleshooting & Notes

### Common issues

* **`ModuleNotFoundError: No module named 'src'`**

  * Run commands from the project root (not inside `src/`), e.g. `python -m src.ingest`.

* **`FileNotFoundError: Data directory not found: data`**

  * Ensure a `data/` folder exists at the project root and contains source documents.

* **LangChain / version compatibility errors (e.g., `ImportError: cannot import name 'ModelProfile'`)**

  * These happen when LangChain-related packages are mismatched. Remedies:

    1. Recreate a fresh virtual environment.
    2. Install using the provided `requirements.txt`.
    3. If issues persist, uninstall conflicting packages and reinstall compatible versions:

       ```bash
       pip uninstall langchain langchain-core langchain-community langchain-huggingface -y
       pip install langchain==0.2.16 langchain-core==0.2.39 langchain-community==0.2.16 langchain-huggingface==0.0.3
       ```

       *Note:* package names and versions change rapidly; prefer using the `requirements.txt` from the repo.

### Best practices

* Run `python -m src.ingest` from the project root to create `chroma_storage`.
* Keep your `.env` secret and do not commit it.
* If ingestion is interrupted, you can remove `chroma_storage/` and re-run ingestion for a clean build.

---

## 14. Author / Credits

Project author: Vignesh Kalla

---

## Appendix / References

* Technical project document (design & architecture) from Google. 

---

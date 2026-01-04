# RAG-Powered Complaint Chatbot (CrediTrust)

This repository contains the code and notebooks for the "Intelligent Complaint Analysis for Financial Services" challenge (10 Academy, Week 7).

Structure:

- `data/` – raw and processed data
- `vector_store/` – persisted FAISS/ChromaDB indices
- `notebooks/` – EDA and evaluation notebooks
- `src/` – reusable modules for chunking, embeddings, RAG pipeline
- `app.py` – Gradio demo app
- `tests/` – unit tests

See `notebooks/README.md` for running notebooks and `requirements.txt` for dependencies.

## Running the demo app (Task 4)

1. Create or place a vector store at `vector_store/sample/` (see Task 2 notebook). If you have the prebuilt FAISS index and metadata, place `faiss.index` and `metadata.parquet` there.
2. Install dependencies: `pip install -r requirements.txt`.
3. Run the Gradio app: `python app.py`.

The app will use the FAISS retriever when available and will display retrieved source chunks below the generated answer (for verification).
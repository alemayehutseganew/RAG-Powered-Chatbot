# Interim Report — Tasks 1 & 2

## Overview
This interim report summarizes the work completed for Task 1 (EDA & preprocessing) and Task 2 (text chunking, embedding pipeline) of the RAG-Powered Complaint Chatbot challenge.

## Task 1 — EDA & Preprocessing
- Implemented `src/preprocess.py` with functions to load raw data, filter for the five product categories, clean complaint narratives (`clean_narratives`) and save to `data/processed/filtered_complaints.csv`.
- Added `notebooks/task1_eda.ipynb` with EDA code: product distribution, narrative length histograms, and a summary placeholder to capture findings after running on full data.
- Key data decisions (to be filled after running EDA on the full dataset): distribution across products, typical narrative lengths, fraction of missing narratives.

## Task 2 — Chunking & Embeddings
- Implemented `src/chunk_and_embed.py` with:
  - `stratified_sample` for proportional sampling across product categories.
  - `create_chunks_dataframe` to split narratives into overlapping character chunks (default chunk_size=500, overlap=50).
  - `Embedder` class (lazy imports) to compute embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
  - `embed_and_persist_faiss` to compute embeddings and persist FAISS index + metadata.
- Added a CLI `src/run_task2.py` to run sampling, chunking, embedding, and persist a sample vector store to `vector_store/sample/`.
- Created `notebooks/task2_chunking.ipynb` demonstrating sampling and chunking steps, `notebooks/task2_notes.md` documenting sampling and chunk choices, and unit tests that validate chunking and index persistence logic (using small test doubles to avoid heavy dependencies during CI).

Sampling & chunking decisions (summary):
- Sample size: default 12,000 (10k-15k recommended range) using proportional stratified sampling across the five target products.
- Chunk_size: 500 char, overlap: 50 char — chosen as a balance between context size and retrieval specificity.
- Embedding model: `all-MiniLM-L6-v2` for efficient CPU-friendly embeddings (384-dim); good baseline for semantic search.

How to run (quick):
- Ensure `data/processed/filtered_complaints.csv` exists (created in Task 1).
- Run: `python -m src.run_task2 --input data/processed/filtered_complaints.csv --sample-size 12000 --chunk-size 500 --overlap 50 --out-dir vector_store/sample`

## How to reproduce locally
1. Place the raw CFPB CSV in `data/raw/cfpb_consumer_complaints.csv` (or a path you prefer).
2. Create a virtualenv and install dependencies: `pip install -r requirements.txt`.
3. Run preprocessing: `python -m src.preprocess --input data/raw/cfpb_consumer_complaints.csv --output data/processed/filtered_complaints.csv`.
4. Run the Task 2 notebook or: create a sample and chunks using `notebooks/task2_chunking.ipynb`.
5. (Optional) Compute embeddings and FAISS index by uncommenting the embedding steps in the notebook.

## Tests
- Added unit tests under `tests/` for cleaning, chunking, and small utility functions. Run `pytest` to execute tests.

## Next steps
- Load the provided pre-built embeddings and full vector store (if available) into `vector_store/` for Task 3.
- Implement retrieval & generation pipeline (RAG) using `src/rag.py`.
- Create qualitative evaluation (5-10 questions) and run the evaluation notebook.



---

*This interim report is a draft — finalize with actual EDA findings and evaluation outputs before submission.*
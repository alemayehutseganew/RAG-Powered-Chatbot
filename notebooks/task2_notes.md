# Task 2 Notes — Sampling & Chunking

Sampling strategy:
- Use a stratified sampling approach to ensure proportional representation across the five product categories: Credit Card, Personal Loan, Buy Now Pay Later (BNPL), Savings Account, and Money Transfers.
- Target sample size: 10k-15k complaints (default 12k) to be enough for experimentation while being computationally feasible.

Chunking approach:
- Character-based chunking with chunk_size=500 and overlap=50 characters.
- Rationale: 500 characters (roughly 80-100 words depending on text) is large enough to contain meaningful context but small enough to avoid mixing unrelated complaint points. 50-char overlap preserves continuity for context spanning chunk boundaries.

Embedding model:
- Default: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional vectors). Rationale: compact, efficient, and good semantic performance for short texts; widely used and fast on CPU. Choose this for Task 2 sample experiments; for production consider larger models if higher semantic fidelity is required.

Persistence:
- Sample vector store saved under `vector_store/sample/` as `embeddings.npy` (numpy array), `metadata.parquet`, and `faiss.index` for retrieval experiments.

Sampling strategy:
- Use stratified sampling proportional to the distribution of the five target product categories to create a representative sample of 10,000-15,000 complaints (default 12,000).
- This maintains product balance while keeping resource requirements moderate for embedding experiments.

Chunking choices:
- Default character-based chunking with `chunk_size=500` and `overlap=50`. Rationale: 500 characters (~80-100 words) captures contextual sentences while overlap preserves context across chunk boundaries. Adjust chunk size based on evaluation: larger for longer narratives, smaller for short concise complaints.

How to run:
- From command line: `python -m src.run_task2 --input data/processed/filtered_complaints.csv --sample-size 12000 --chunk-size 500 --overlap 50 --out-dir vector_store/sample`
- From notebook: run the sampling and chunking steps and either call `embed_and_persist_faiss` or use the CLI above.

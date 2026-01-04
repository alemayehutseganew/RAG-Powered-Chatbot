# Notebooks

- `task1_eda.ipynb` — EDA and preprocessing pipeline; outputs `data/processed/filtered_complaints.csv`.
- `task2_chunking.ipynb` — Sampling, chunking experiments, embedding generation for sample dataset.
- `evaluation.ipynb` — RAG pipeline qualitative evaluation and analysis.

Run notebooks using `jupyter lab` or `nbconvert`.

Notes:
- Large dataset files are not checked into source control. Place `complaint_embeddings.parquet` in `data/raw/` if available.
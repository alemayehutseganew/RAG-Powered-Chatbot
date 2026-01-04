"""Chunking and embedding utilities (Task 2)

This script provides functions to:
- build a stratified sample
- chunk narratives
- compute embeddings (using sentence-transformers)
- persist a sample vector store using FAISS
"""
from typing import List
import pandas as pd
import numpy as np


def stratified_sample(df: pd.DataFrame, product_col: str = "product_category", n: int = 12000) -> pd.DataFrame:
    """Take a stratified sample proportional to product categories."""
    # Proportions
    counts = df[product_col].value_counts(normalize=True)
    samples = []
    for cat, prop in counts.items():
        k = max(1, int(round(prop * n)))
        part = df[df[product_col] == cat].sample(n=min(k, len(df[df[product_col] == cat])), random_state=42)
        samples.append(part)
    return pd.concat(samples).reset_index(drop=True)


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        # Lazy import to avoid heavy dependency during test collection
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True))


def create_chunks_dataframe(df: pd.DataFrame, narrative_col: str = "narrative_clean", chunk_size: int = 500, overlap: int = 50) -> pd.DataFrame:
    """Convert filtered complaints into text chunks with metadata."""
    records = []
    for _, row in df.iterrows():
        text = row.get(narrative_col, "")
        complaint_id = row.get("complaint_id", None)
        product = row.get("product_normalized", row.get("product", None))
        chunks = []
        # Use a simple character-based chunker
        start = 0
        length = len(text)
        idx = 0
        while start < length:
            end = min(start + chunk_size, length)
            chunk_text = text[start:end].strip()
            if chunk_text:
                records.append({
                    "complaint_id": complaint_id,
                    "product_category": product,
                    "chunk_text": chunk_text,
                    "chunk_index": idx,
                })
                idx += 1
            if end == length:
                break
            start = end - overlap
    chunks_df = pd.DataFrame.from_records(records)
    # compute total_chunks per complaint_id
    chunks_df["total_chunks"] = chunks_df.groupby("complaint_id")['chunk_index'].transform('max') + 1
    return chunks_df


def embed_and_persist_faiss(chunks_df: pd.DataFrame, embedder: Embedder, out_dir: str = "vector_store/sample/") -> None:
    """Compute embeddings for chunks and persist a FAISS index + metadata.

    Saves:
    - {out_dir}/embeddings.npy
    - {out_dir}/metadata.parquet
    - {out_dir}/faiss.index
    """
    import os
    import faiss

    os.makedirs(out_dir, exist_ok=True)
    texts = chunks_df['chunk_text'].fillna("").tolist()
    embeddings = embedder.embed_texts(texts)
    dim = embeddings.shape[1]

    # Build FAISS index
    index = faiss.IndexFlatIP(dim)
    # normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # Persist
    np.save(os.path.join(out_dir, "embeddings.npy"), embeddings)
    chunks_df.to_parquet(os.path.join(out_dir, "metadata.parquet"), index=False)
    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))


if __name__ == "__main__":
    print("Run functions from notebooks or import as module.")
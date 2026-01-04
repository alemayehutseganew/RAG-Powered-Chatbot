"""Utilities to load provided embeddings (parquet) and persist a FAISS index + metadata.

Expect the parquet to contain per-chunk embedding vector (array-like) and metadata fields as described in the challenge.
"""
import os
import numpy as np
import pandas as pd


def load_parquet_to_faiss(parquet_path: str, out_dir: str = "vector_store/full/") -> None:
    df = pd.read_parquet(parquet_path)
    if 'embedding' not in df.columns:
        raise ValueError('Expected column `embedding` in parquet')

    # Import faiss lazily after verifying the parquet schema
    import faiss

    embeddings = np.vstack(df['embedding'].values).astype('float32')
    dim = embeddings.shape[1]
    # Build index
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    os.makedirs(out_dir, exist_ok=True)
    faiss.write_index(index, os.path.join(out_dir, 'faiss.index'))
    df.to_parquet(os.path.join(out_dir, 'metadata.parquet'), index=False)
    np.save(os.path.join(out_dir, 'embeddings.npy'), embeddings)
    print(f'Persisted FAISS index and metadata under {out_dir}: {len(df)} vectors')

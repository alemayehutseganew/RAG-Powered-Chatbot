import pandas as pd
import os
from src.vector_store_loader import load_parquet_to_faiss


def test_load_parquet_to_faiss_raises(tmp_path, monkeypatch):
    df = pd.DataFrame({'chunk_text': ['a', 'b']})
    p = tmp_path / "no_embedding.parquet"
    df.to_parquet(p)
    try:
        load_parquet_to_faiss(str(p), out_dir=str(tmp_path / 'out'))
        assert False, "Expected ValueError when embedding column missing"
    except ValueError:
        pass

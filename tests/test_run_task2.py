import pandas as pd
import numpy as np
import os
from src.chunk_and_embed import create_chunks_dataframe, embed_and_persist_faiss


class FakeEmbedder:
    def __init__(self, dim=8):
        self.dim = dim

    def embed_texts(self, texts):
        # deterministic pseudo-embeddings for tests
        rng = np.random.RandomState(0)
        return rng.rand(len(texts), self.dim).astype('float32')


def test_embed_and_persist_faiss(tmp_path, monkeypatch):
    # create a small chunks dataframe
    df = pd.DataFrame({
        'complaint_id': [1, 1, 2],
        'product_category': ['credit card', 'credit card', 'bnpl'],
        'chunk_text': ['a' * 200, 'b' * 200, 'c' * 200],
        'chunk_index': [0, 1, 0],
        'total_chunks': [2, 2, 1]
    })

    # Provide a fake faiss module to avoid heavy dependency in CI
    class FakeIndex:
        def __init__(self, dim):
            self.dim = dim
            self.added = False

        def add(self, emb):
            self.added = True

    class FakeFaissModule:
        def IndexFlatIP(self, dim):
            return FakeIndex(dim)

        def normalize_L2(self, arr):
            return

        def write_index(self, idx, path):
            # write a tiny file to simulate persistence
            with open(path, 'wb') as f:
                f.write(b'FAKE_FAISS')

    monkeypatch.setitem(__import__('sys').modules, 'faiss', FakeFaissModule())

    out_dir = str(tmp_path / 'sample')
    embedder = FakeEmbedder(dim=8)
    embed_and_persist_faiss(df, embedder, out_dir=out_dir)

    assert os.path.exists(os.path.join(out_dir, 'faiss.index'))
    assert os.path.exists(os.path.join(out_dir, 'metadata.parquet'))
    assert os.path.exists(os.path.join(out_dir, 'embeddings.npy'))

    meta = pd.read_parquet(os.path.join(out_dir, 'metadata.parquet'))
    assert len(meta) == 3
    emb = np.load(os.path.join(out_dir, 'embeddings.npy'))
    assert emb.shape[0] == 3

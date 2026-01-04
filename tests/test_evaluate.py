import pandas as pd
import os
import numpy as np
from src.evaluate import run_evaluation


def test_run_evaluation_raises_when_no_store(tmp_path):
    # Ensure no vector_store present
    d = tmp_path / 'nowhere'
    try:
        run_evaluation(questions=["q1"], index_dir=str(d), out_path=str(tmp_path / 'out.csv'))
        assert False, "Expected FileNotFoundError when no vector store exists"
    except FileNotFoundError:
        pass


def test_run_evaluation_with_fake_index(tmp_path, monkeypatch):
    # Create a fake vector_store/sample with a fake faiss index and metadata
    sample_dir = tmp_path / 'vector_store' / 'sample'
    sample_dir.mkdir(parents=True)
    meta = pd.DataFrame({'chunk_text': ['a','b'], 'complaint_id': [1,2], 'product_category': ['bnpl','credit card']})
    meta.to_parquet(sample_dir / 'metadata.parquet', index=False)

    # Create fake faiss module with minimal API used by load_faiss_index
    class FakeIndex:
        pass

    class FakeFaiss:
        def read_index(self, path):
            return FakeIndex()
        def normalize_L2(self, arr):
            return

    # Fake index must have a search method used by retrieve
    class FakeIndex:
        def search(self, q_emb, top_k):
            import numpy as np
            # return dummy distances and indices (closest are 0..)
            D = np.array([[1.0] + [0.0]*(top_k-1)])
            I = np.array([[0] + [-1]*(top_k-1)])
            return D, I

    monkeypatch.setitem(__import__('sys').modules, 'faiss', FakeFaiss())

    # Fake load_faiss_index to return our FakeIndex and metadata
    from src.rag import load_faiss_index as real_load

    def fake_load(idx_path, meta_path):
        import pandas as pd
        return FakeIndex(), pd.read_parquet(meta_path)

    monkeypatch.setattr('src.rag.load_faiss_index', fake_load)

    # Also fake Embedder to avoid heavy model loads
    class FakeEmbedder:
        def embed_texts(self, texts):
            return np.random.rand(len(texts), 8).astype('float32')

    monkeypatch.setattr('src.evaluate.Embedder', lambda: FakeEmbedder())

    out = run_evaluation(index_dir=str(sample_dir), out_path=str(tmp_path / 'res.csv'))
    assert 'question' in out.columns
    assert len(out) == 5  # default questions length

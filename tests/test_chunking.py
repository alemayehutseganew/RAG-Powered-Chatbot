import pandas as pd
from src.chunk_and_embed import create_chunks_dataframe


def test_create_chunks_dataframe():
    df = pd.DataFrame({
        'complaint_id': [1],
        'product': ['credit card'],
        'product_normalized': ['credit card'],
        'narrative_clean': ['a'*1200]
    })
    chunks = create_chunks_dataframe(df, chunk_size=500, overlap=50)
    assert len(chunks) >= 2
    assert 'chunk_text' in chunks.columns
    assert 'total_chunks' in chunks.columns

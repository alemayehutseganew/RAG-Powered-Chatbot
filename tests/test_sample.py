import pandas as pd
from src.utils import clean_text, chunk_text


def test_clean_text():
    s = "I am writing to file a complaint about my credit card!!"
    out = clean_text(s)
    assert "complaint" in out


def test_chunk_text():
    t = "a" * 1200
    chunks = chunk_text(t, chunk_size=500, overlap=50)
    assert len(chunks) >= 2

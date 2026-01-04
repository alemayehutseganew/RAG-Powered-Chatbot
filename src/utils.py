import re
from typing import List


def clean_text(text: str) -> str:
    """Basic text cleaning for complaint narratives.

    - Lowercase
    - Remove common boilerplate phrases
    - Remove non-printable chars
    - Collapse whitespace
    """
    if not isinstance(text, str):
        return ""
    s = text.lower()
    # Remove common boilerplate (remove only leading procedural phrases, keep 'complaint' if present)
    s = re.sub(r"i am writing to file\s*(a\s*)?", " ", s)
    s = re.sub(r"this is to register my\s*(complaint\s*)?", " ", s)
    # Remove non-printable
    s = re.sub(r"[^\x00-\x7f]", " ", s)
    # Remove special characters except basic punctuation
    s = re.sub(r"[^a-z0-9\.,;:\-\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Chunk text into overlapping character chunks."""
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end].strip())
        if end == length:
            break
        start = end - overlap
    return chunks

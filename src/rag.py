"""RAG pipeline core (Task 3)

Contains:
- a retriever that queries a vector store (Chroma/FAISS)
- a prompt template and generator interface
"""
from typing import List, Dict, Tuple

PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust. Use only the provided context to answer the question. If the context doesn't contain enough information, say you don't have enough information.

Context:
{context}

Question: {question}

Answer:
"""


def build_prompt(context_chunks: List[str], question: str) -> str:
    context = "\n\n".join(context_chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


def generate_answer(prompt: str, llm_callable=None) -> str:
    """Generate answer using provided LLM callable.

    If `llm_callable` is None, the function will attempt a simple OpenAI completion if an OPENAI_API_KEY
    environment variable is provided and the `openai` package is available. Otherwise it returns a placeholder.
    """
    import os

    if llm_callable is not None:
        return llm_callable(prompt)

    # Try OpenAI if configured
    if os.getenv('OPENAI_API_KEY'):
        try:
            import openai

            model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
            resp = openai.ChatCompletion.create(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=512)
            return resp['choices'][0]['message']['content'].strip()
        except Exception as e:
            return f"[LLM ERROR] {e}"

    # Fallback: Local Hugging Face model (flan-t5-small)
    try:
        from transformers import pipeline
        # Use a small model for CPU compatibility
        generator = pipeline("text2text-generation", model="google/flan-t5-small")
        # flan-t5 expects a specific format, but we'll just feed the prompt
        output = generator(prompt, max_length=512, do_sample=False)
        return output[0]['generated_text']
    except Exception as e:
        return f"[LLM ERROR] Could not load local model: {e}. Please set OPENAI_API_KEY or install transformers/torch."

    return "[LLM OUTPUT PLACEHOLDER] Based on provided context, answer goes here."


# --- Simple FAISS retriever utilities ---

def load_faiss_index(index_path: str, metadata_path: str) -> Tuple[object, 'pd.DataFrame']:
    """Load a FAISS index and metadata parquet. Returns (index, metadata_df)."""
    import faiss
    import pandas as pd

    idx = faiss.read_index(index_path)
    meta = pd.read_parquet(metadata_path)
    return idx, meta


def retrieve(query: str, embedder, index, metadata_df, top_k: int = 5) -> List[Dict]:
    """Retrieve top_k relevant chunks for the query.

    Returns a list of dicts with keys: chunk_text, complaint_id, product_category, score
    """
    import numpy as np
    import faiss

    q_emb = embedder.embed_texts([query])
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        row = metadata_df.iloc[idx]
        results.append({
            "chunk_text": row["chunk_text"],
            "complaint_id": row.get("complaint_id"),
            "product_category": row.get("product_category"),
            "score": float(score),
        })
    return results


def answer_question(query: str, embedder, index, metadata_df, llm_callable=None, k: int = 5) -> Dict:
    """Retrieves context, builds prompt, and returns generated answer and sources."""
    hits = retrieve(query, embedder, index, metadata_df, top_k=k)
    context_chunks = [h["chunk_text"] for h in hits]
    prompt = build_prompt(context_chunks, query)
    answer = generate_answer(prompt, llm_callable)
    return {"answer": answer, "sources": hits}

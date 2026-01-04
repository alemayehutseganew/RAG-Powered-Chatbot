"""Evaluation harness for RAG pipeline (Task 3)

Provides utilities to run a set of representative questions through the
RAG pipeline and save the results to disk for analysis.
"""
from typing import List, Dict, Callable, Optional
import pandas as pd
import os

from src.rag import load_faiss_index, answer_question
from src.chunk_and_embed import Embedder


DEFAULT_QUESTIONS = [
    "Why are people unhappy with BNPL?",
    "What are the most common billing disputes for credit card customers?",
    "Are customers reporting fraudulent money transfers? If so, what patterns appear?",
    "What problems do customers mention about savings accounts?",
    "For personal loans, are there frequent complaints about payment processing?",
]


def run_evaluation(
    questions: Optional[List[str]] = None,
    index_dir: str = "vector_store/full/",
    top_k: int = 5,
    llm_callable: Optional[Callable] = None,
    out_path: str = "notebooks/evaluation_results.csv",
) -> pd.DataFrame:
    """Run evaluation questions against a FAISS index and save results.

    - If `vector_store/full/` does not exist, falls back to `vector_store/sample/`.
    - Returns a DataFrame with columns: question, answer, sources, quality_score (empty), comments (empty)
    """
    if questions is None:
        questions = DEFAULT_QUESTIONS

    # choose index path
    if not os.path.exists(index_dir):
        fallback = "vector_store/sample/"
        if os.path.exists(fallback):
            index_dir = fallback
        else:
            raise FileNotFoundError("No vector store found. Place full store in vector_store/full/ or run Task 2 to create a sample store.")

    idx_path = os.path.join(index_dir, "faiss.index")
    meta_path = os.path.join(index_dir, "metadata.parquet")

    index, meta = load_faiss_index(idx_path, meta_path)
    embedder = Embedder()

    rows = []
    for q in questions:
        out = answer_question(q, embedder, index, meta, llm_callable=llm_callable, k=top_k)
        # prepare sources summary (top 1-2)
        srcs = []
        for s in out.get("sources", [])[:2]:
            srcs.append(f"[{s.get('product_category')}] {s.get('chunk_text')[:200].replace('\n', ' ')}")
        rows.append({
            "question": q,
            "answer": out.get("answer"),
            "sources": " \n ".join(srcs),
            "quality_score": None,
            "comments": None,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--index-dir", default="vector_store/full/", help="Path to vector_store directory")
    parser.add_argument("--questions-file", default=None, help="Optional path to a newline-delimited file with questions")
    parser.add_argument("--out", default="notebooks/evaluation_results.csv")
    args = parser.parse_args()

    if args.questions_file:
        with open(args.questions_file) as f:
            qs = [l.strip() for l in f if l.strip()]
    else:
        qs = None

    df = run_evaluation(questions=qs, index_dir=args.index_dir, out_path=args.out)
    print(df)

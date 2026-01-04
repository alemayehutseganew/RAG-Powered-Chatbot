"""Simple CLI to query the RAG system against a FAISS index

Usage: python -m src.cli --query "Why are customers unhappy with BNPL?"
"""
import argparse
import os
from src.chunk_and_embed import Embedder
from src.rag import load_faiss_index, answer_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="vector_store/sample/faiss.index")
    parser.add_argument("--meta", default="vector_store/sample/metadata.parquet")
    parser.add_argument("--query", required=True)
    args = parser.parse_args()

    if not os.path.exists(args.index) or not os.path.exists(args.meta):
        print("Index or metadata not found. Run Task 2 to build sample index or place provided files in vector_store/sample/.")
        raise SystemExit(1)

    idx, meta = load_faiss_index(args.index, args.meta)
    embedder = Embedder()
    out = answer_question(args.query, embedder, idx, meta, llm_callable=None, k=5)
    print("Answer:\n", out['answer'])
    print('\nSources:')
    for s in out['sources']:
        print(f"- [{s['product_category']}] {s['chunk_text'][:200]}")


if __name__ == "__main__":
    main()
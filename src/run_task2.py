"""Run Task 2: sampling, chunking, embedding, and persisting a FAISS vector store.

Usage:
    python -m src.run_task2 --input data/processed/filtered_complaints.csv --sample-size 12000 --chunk-size 500 --overlap 50 --out-dir vector_store/sample

By default the script will compute embeddings using sentence-transformers and persist a FAISS index.
"""
import argparse
import os
import pandas as pd
from src.chunk_and_embed import stratified_sample, create_chunks_dataframe, Embedder, embed_and_persist_faiss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/filtered_complaints.csv")
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--out-dir", default="vector_store/sample")
    parser.add_argument("--no-embed", action="store_true", help="Skip embedding/indexing (only produce chunks metadata)")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model name")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} filtered complaints from {args.input}")

    sample = stratified_sample(df, product_col="product_normalized", n=args.sample_size)
    print(f"Stratified sample size: {len(sample)}")

    chunks_df = create_chunks_dataframe(sample, narrative_col="narrative_clean", chunk_size=args.chunk_size, overlap=args.overlap)
    print(f"Created {len(chunks_df)} chunks from sample")

    os.makedirs(args.out_dir, exist_ok=True)
    meta_path = os.path.join(args.out_dir, "metadata.parquet")
    chunks_df.to_parquet(meta_path, index=False)
    print(f"Saved chunk metadata to {meta_path}")

    if not args.no_embed:
        print("Computing embeddings and persisting FAISS index (this may take some time)...")
        embedder = Embedder(model_name=args.model)
        embed_and_persist_faiss(chunks_df, embedder, out_dir=args.out_dir)

    print("Task 2 completed.")


if __name__ == "__main__":
    main()

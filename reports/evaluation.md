# RAG Evaluation (Qualitative)

This document explains how to run the qualitative evaluation for the RAG pipeline and how to interpret the results.

How to run

1. Ensure you have a vector store available under either `vector_store/full/` (preferred) or `vector_store/sample/` (from Task 2). The directory must contain `faiss.index` and `metadata.parquet`.
2. Run the evaluation harness:

```bash
python -m src.evaluate --index-dir vector_store/full/ --out notebooks/evaluation_results.csv
```

3. The evaluation harness will run a set of representative questions and save the outputs (answer + top 1-2 sources) to `notebooks/evaluation_results.csv`.

Evaluation table

| Question | Generated Answer | Retrieved Sources (1-2) | Quality Score (1-5) | Comments/Analysis |
|---|---|---|---|---|

Guidance

- Use the `notebooks/evaluation.ipynb` notebook to run evaluation interactively and manually inspect retrieved chunks.
- Score each generated answer by whether it is (1) irrelevant, (2) partially relevant, (3) mostly correct but missing some nuance, (4) correct and well-supported, (5) excellent: concise, correct, and well-supported with clear sources.
- Note cases where the generator hallucinates or makes unsupported inferences (mark these in Comments).

Next steps

- After evaluation, iterate on the prompt template and retrieval size (k) to improve performance. Consider RAG strategies like reranking or adding provenance to outputs.

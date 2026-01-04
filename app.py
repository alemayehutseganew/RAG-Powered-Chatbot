"""Simple Gradio app for querying the RAG index.

By default loads the full vector store if present, otherwise the sample store.
Override with env var VECTOR_STORE_DIR, pointing to a directory containing
faiss.index and metadata.parquet.
"""
import gradio as gr
import os

from src.rag import build_prompt, generate_answer, load_faiss_index, answer_question
from src.chunk_and_embed import Embedder


_index = None
_metadata = None
_embedder = None
_store_dir = None


def _resolve_store_dir() -> str:
    """Pick a vector store directory: env override -> full -> sample."""
    env_dir = os.getenv("VECTOR_STORE_DIR")
    candidates = [env_dir] if env_dir else []
    candidates += ["vector_store/full", "vector_store/sample"]
    for d in candidates:
        if d and os.path.exists(os.path.join(d, "faiss.index")) and os.path.exists(os.path.join(d, "metadata.parquet")):
            return d
    return ""


def _lazy_load():
    global _index, _metadata, _embedder, _store_dir
    if _index is not None:
        return
    store_dir = _resolve_store_dir()
    if not store_dir:
        return
    _store_dir = store_dir
    idx_path = os.path.join(store_dir, "faiss.index")
    meta_path = os.path.join(store_dir, "metadata.parquet")
    _index, _metadata = load_faiss_index(idx_path, meta_path)
    _embedder = Embedder()


def ask(question: str):
    _lazy_load()
    if _index is not None:
        result = answer_question(question, _embedder, _index, _metadata, llm_callable=None, k=5)
        answer = result['answer']
        sources = '\n---\n'.join([f"[{s['product_category']}] {s['chunk_text'][:800]}" for s in result['sources']])
        return answer, sources

    # fallback: no index available
    context_chunks = ["Sample context chunk explaining a complaint about BNPL."]
    prompt = build_prompt(context_chunks, question)
    answer = generate_answer(prompt)
    sources = "(No index available; place faiss.index + metadata.parquet under vector_store/full or vector_store/sample, or set VECTOR_STORE_DIR)"
    return answer, sources


def main():
    with gr.Blocks() as demo:
        gr.Markdown("# CrediTrust Complaint RAG Chatbot")
        gr.Markdown(
            "Selects vector store from VECTOR_STORE_DIR env var, else uses full then sample if found."
        )
        inp = gr.Textbox(label="Ask a question about complaints")
        out = gr.Textbox(label="Answer")
        src = gr.Textbox(label="Sources (retrieved chunks)")
        btn = gr.Button("Ask")
        btn.click(ask, inputs=inp, outputs=[out, src])
        gr.Button("Clear").click(lambda: ("", ""), None, [inp, out])
    demo.launch()


if __name__ == "__main__":
    main()

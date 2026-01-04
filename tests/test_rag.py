from src.rag import build_prompt


def test_build_prompt():
    context = ["a chunk of text", "another chunk"]
    q = "Why are customers unhappy with BNPL?"
    p = build_prompt(context, q)
    assert "Why are customers unhappy with BNPL" in p
    assert "a chunk of text" in p

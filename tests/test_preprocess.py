import pandas as pd
from src.preprocess import filter_products, clean_narratives


def test_filter_products():
    df = pd.DataFrame({
        'product': ['Credit Card', 'Personal Loan', 'Mortgage', 'Savings Account'],
        'consumer_complaint_narrative': ['a', 'b', 'c', 'd']
    })
    out = filter_products(df)
    assert 'credit card' in out['product_normalized'].values
    assert 'mortgage' not in out['product_normalized'].values


def test_clean_narratives():
    df = pd.DataFrame({
        'product': ['credit card'],
        'consumer_complaint_narrative': ['I am writing to file a complaint about charges.']
    })
    out = clean_narratives(df)
    assert 'complaint' in out['narrative_clean'].iloc[0]
    assert out['narrative_word_count'].iloc[0] > 0

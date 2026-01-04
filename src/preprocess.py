"""Preprocessing utilities for Task 1

Functions:
- load_raw_data(path)
- filter_products(df, products)
- clean_narratives(df, narrative_col)
- save_filtered(df, out_path)

Run as script to process a CSV placed in data/raw/.
"""
from typing import List
import pandas as pd
import os
from src.utils import clean_text

DEFAULT_PRODUCTS = [
    "credit card",
    "personal loan",
    "buy now pay later",
    "savings account",
    "money transfer",
]


def load_raw_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw data file not found: {path}")
    return pd.read_csv(path)


def normalize_product(prod: str) -> str:
    if not isinstance(prod, str):
        return prod
    return prod.strip().lower()


def filter_products(df: pd.DataFrame, products: List[str] = None) -> pd.DataFrame:
    if products is None:
        products = DEFAULT_PRODUCTS
    df = df.copy()
    df["product_normalized"] = df["product"].map(normalize_product)
    mask = df["product_normalized"].isin(products)
    return df.loc[mask].reset_index(drop=True)


def clean_narratives(df: pd.DataFrame, narrative_col: str = "consumer_complaint_narrative") -> pd.DataFrame:
    df = df.copy()
    df["narrative_clean"] = df[narrative_col].fillna("").astype(str).map(clean_text)
    # Drop empty narratives
    df = df[df["narrative_clean"].str.strip() != ""].reset_index(drop=True)
    df["narrative_word_count"] = df["narrative_clean"].str.split().map(lambda x: len(x))
    return df


def save_filtered(df: pd.DataFrame, out_path: str = "data/processed/filtered_complaints.csv") -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/cfpb_consumer_complaints.csv")
    parser.add_argument("--output", default="data/processed/filtered_complaints.csv")
    args = parser.parse_args()

    try:
        df = load_raw_data(args.input)
    except FileNotFoundError as e:
        print(e)
        print("Place the CFPB dataset at data/raw/cfpb_consumer_complaints.csv and re-run.")
        raise SystemExit(1)

    df_filt = filter_products(df)
    df_clean = clean_narratives(df_filt)
    save_filtered(df_clean, args.output)
    print(f"Filtered dataset saved to {args.output} — {len(df_clean)} records")
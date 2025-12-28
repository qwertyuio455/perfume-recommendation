import sys
import os

sys.path.append(os.getcwd())

import pandas as pd
from src.models.embeddings import build_embeddings


def main():
    df = pd.read_csv("data/processed/perfumes_clean.csv")
    print("Number of perfumes:", len(df))

    build_embeddings(df["text_feature"].tolist())


if __name__ == "__main__":
    main()

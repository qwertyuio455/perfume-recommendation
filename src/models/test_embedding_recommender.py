import sys
import os
sys.path.append(os.getcwd())

import pandas as pd
from src.models.similarity_embedding import load_embeddings, build_embedding_similarity
from src.models.recommender_embedding import recommend_embedding


def main():
    df = pd.read_csv("data/processed/perfumes_clean.csv")

    embeddings = load_embeddings()
    sim_matrix = build_embedding_similarity(embeddings)

    print("Seed perfume:", df.iloc[0]["perfume"])
    recs = recommend_embedding(0, df, sim_matrix)

    print("\nTop recommendations:")
    for r in recs:
        print(r)


if __name__ == "__main__":
    main()

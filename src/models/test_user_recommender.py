import sys
import os
sys.path.append(os.getcwd())

import pandas as pd
from src.models.similarity_embedding import load_embeddings
from src.models.user_profile import build_user_embedding
from src.models.recommender_user import recommend_for_user


def main():
    df = pd.read_csv("data/processed/perfumes_clean.csv")
    embeddings = load_embeddings()

    # Giả lập user đã thích 3 perfume đầu
    user_history = [0, 1, 2]

    user_embedding = build_user_embedding(
        user_history, embeddings
    )

    recs = recommend_for_user(
        user_embedding,
        df,
        embeddings,
        exclude_indices=user_history
    )

    print("User history perfumes:")
    for i in user_history:
        print("-", df.iloc[i]["perfume"])

    print("\nPersonalized recommendations:")
    for r in recs:
        print(r)


if __name__ == "__main__":
    main()

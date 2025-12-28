import sys, os
sys.path.append(os.getcwd())

import pandas as pd
from src.models.similarity_embedding import load_embeddings
from src.models.user_profile import build_user_embedding
from src.models.recommender_context import recommend_user_with_context


def main():
    df = pd.read_csv("data/processed/perfumes_clean.csv")
    embeddings = load_embeddings()

    # user đã thích 3 perfume đầu
    history = [0, 1, 2]
    user_embedding = build_user_embedding(history, embeddings)

    context = {
        "gender": "men",
        "vibe": "fresh",
        "season": "summer"
    }

    recs = recommend_user_with_context(
        user_embedding,
        df,
        embeddings,
        context,
        exclude_indices=history
    )

    print("Context:", context)
    print("\nRecommendations:")
    for r in recs:
        print(r)


if __name__ == "__main__":
    main()

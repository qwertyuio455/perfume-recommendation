
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def recommend_for_user(
    user_embedding,
    df,
    item_embeddings,
    top_k=10,
    exclude_indices=None
):
    if user_embedding is None:
        return []

    sims = cosine_similarity(
        user_embedding.reshape(1, -1),
        item_embeddings
    )[0]

    scores = list(enumerate(sims))

    if exclude_indices:
        scores = [
            (i, s) for i, s in scores if i not in exclude_indices
        ]

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in scores[:top_k]:
        results.append({
            "perfume": df.iloc[idx]["perfume"],
            "brand": df.iloc[idx]["brand"],
            "similarity": round(score, 3)
        })

    return results

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.models.context_filter import apply_context_filter
from src.models.context_ranking import apply_season_bonus


def recommend_user_with_context(
    user_embedding,
    df,
    item_embeddings,
    context,
    top_k=10,
    exclude_indices=None
):
    if user_embedding is None:
        return []

    # similarity user → item
    sims = cosine_similarity(
        user_embedding.reshape(1, -1),
        item_embeddings
    )[0]

    scores = list(enumerate(sims))

    if exclude_indices:
        scores = [
            (i, s) for i, s in scores if i not in exclude_indices
        ]

    # lấy candidate indices
    candidate_indices = [i for i, _ in scores]

    # context filter
    filtered_indices = apply_context_filter(
        df, candidate_indices, context
    )

    # context re-ranking
    final_scores = []
    for idx in filtered_indices:
        base_score = sims[idx]
        adjusted = apply_season_bonus(
            base_score,
            df.iloc[idx]["text_feature"],
            context.get("season")
        )
        final_scores.append((idx, adjusted))

    final_scores = sorted(
        final_scores, key=lambda x: x[1], reverse=True
    )

    # trả kết quả
    results = []
    for idx, score in final_scores[:top_k]:
        results.append({
            "perfume": df.iloc[idx]["perfume"],
            "brand": df.iloc[idx]["brand"],
            "score": round(score, 3)
        })

    return results

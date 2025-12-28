import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.models.context_filter import apply_context_filter
from src.models.context_ranking import apply_season_bonus
from src.models.final_ranking import compute_final_score


def recommend_user_with_context_and_ranking(
    user_embedding,
    df,
    item_embeddings,
    context,
    top_k=10,
    exclude_indices=None,
    min_score=0.05   
):
    if user_embedding is None:
        return []

    # ===============================
    # STATISTICS FOR NORMALIZATION
    # ===============================
    max_rating_count = df["rating_count"].max()
    min_year = df["year"].min()
    max_year = df["year"].max()

    # ===============================
    # COSINE SIMILARITY
    # ===============================
    sims = cosine_similarity(
        user_embedding.reshape(1, -1),
        item_embeddings
    )[0]

    scores = list(enumerate(sims))

    if exclude_indices:
        scores = [(i, s) for i, s in scores if i not in exclude_indices]

    # ===============================
    # CONTEXT FILTER
    # ===============================
    candidate_indices = [i for i, _ in scores]
    filtered_indices = apply_context_filter(
        df, candidate_indices, context
    )

    # ===============================
    # RANKING
    # ===============================
    ranked = []

    for idx in filtered_indices:
        base_sim = sims[idx]

        season_sim = apply_season_bonus(
            base_sim,
            df.iloc[idx]["text_feature"],
            context.get("season")
        )

        final_score = compute_final_score(
            similarity=season_sim,
            rating_count=df.iloc[idx]["rating_count"],
            year=df.iloc[idx]["year"],
            max_rating_count=max_rating_count,
            min_year=min_year,
            max_year=max_year
        )

        ranked.append((idx, final_score))

    # sort giảm dần theo score
    ranked = sorted(ranked, key=lambda x: x[1], reverse=True)

    # ===============================
    # SCORE THRESHOLD 
    # ===============================
    filtered_ranked = [
        (idx, score) for idx, score in ranked
        if score >= min_score
    ]

    # ===============================
    # FALLBACK: USER MỚI / QUÁ ÍT DATA
    # ===============================
    if not filtered_ranked:
        filtered_ranked = ranked[:top_k]

    # ===============================
    # OUTPUT
    # ===============================
    results = []

    for idx, score in filtered_ranked[:top_k]:
        row = df.iloc[idx]

        results.append({
            "idx": idx,
            "perfume": row["perfume"],
            "brand": row["brand"],
            "final_score": round(score, 3),
            "rating_count": int(row["rating_count"])
                if not pd.isna(row["rating_count"]) else 0,
            "year": int(row["year"])
                if not pd.isna(row["year"]) else None
        })

    return results

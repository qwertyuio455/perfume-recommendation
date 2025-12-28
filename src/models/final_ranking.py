from src.models.ranking_features import (
    normalize_popularity,
    normalize_recency
)


def compute_final_score(
    similarity,
    rating_count,
    year,
    max_rating_count,
    min_year,
    max_year,
    w_sim=0.6,
    w_pop=0.3,
    w_rec=0.1
):
    pop = normalize_popularity(rating_count, max_rating_count)
    rec = normalize_recency(year, min_year, max_year)

    return (
        w_sim * similarity +
        w_pop * pop +
        w_rec * rec
    )

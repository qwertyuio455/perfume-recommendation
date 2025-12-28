def recommend_embedding(
    perfume_idx,
    df,
    sim_matrix,
    top_k=10
):
    scores = list(enumerate(sim_matrix[perfume_idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in scores[1:top_k+1]:
        results.append({
            "perfume": df.iloc[idx]["perfume"],
            "brand": df.iloc[idx]["brand"],
            "similarity": round(score, 3)
        })

    return results

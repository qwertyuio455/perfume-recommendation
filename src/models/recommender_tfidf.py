def recommend_tfidf(idx, df, sim_matrix, top_k=10):
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return [
        {
            "perfume": df.iloc[i]["perfume"],
            "brand": df.iloc[i]["brand"],
            "score": round(s, 3)
        }
        for i, s in scores[1:top_k+1]
    ]

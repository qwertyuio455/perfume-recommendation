def recommend_wrapper(
    idx,
    df,
    sim_matrix,
    k
):
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return [
        {"idx": i, "score": s}
        for i, s in scores[1:k+1]
    ]

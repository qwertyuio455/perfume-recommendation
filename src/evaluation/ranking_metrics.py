import numpy as np


def precision_recall_at_k(
    df,
    recommend_func,
    embeddings,
    k=10
):
    precisions = []
    recalls = []

    for idx in range(len(df)):
        # ground truth giả lập
        true_brand = df.iloc[idx]["brand"]
        true_vibe = df.iloc[idx]["mainaccord1"]

        relevant = set(
            df[
                (df["brand"] == true_brand) |
                (df["mainaccord1"] == true_vibe)
            ].index
        )

        if len(relevant) == 0:
            continue

        recs = recommend_func(idx, k)
        rec_indices = [r["idx"] for r in recs]

        hits = len(set(rec_indices) & relevant)

        precision = hits / k
        recall = hits / len(relevant)

        precisions.append(precision)
        recalls.append(recall)

    return np.mean(precisions), np.mean(recalls)

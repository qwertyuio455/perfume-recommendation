import sys, os
sys.path.append(os.getcwd())

import pandas as pd
from src.models.similarity_embedding import load_embeddings, build_embedding_similarity
from src.evaluation.rating_metrics import rmse_mae


df = pd.read_csv("data/processed/perfumes_clean.csv")
df = df.dropna(subset=["rating_value"])

embeddings = load_embeddings()
sim_matrix = build_embedding_similarity(embeddings)

y_true = []
y_pred = []

for i in range(len(df)):
    # dùng similarity cao nhất (trừ chính nó)
    sims = list(enumerate(sim_matrix[i]))
    sims = sorted(sims, key=lambda x: x[1], reverse=True)

    best_sim = sims[1][1]  # similarity cao nhất
    pred_rating = 1 + 4 * best_sim  # scale về [1,5]

    y_true.append(df.iloc[i]["rating_value"])
    y_pred.append(pred_rating)

rmse, mae = rmse_mae(y_true, y_pred)

print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))

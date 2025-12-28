import sys, os
sys.path.append(os.getcwd())

import pandas as pd
from src.models.similarity_embedding import load_embeddings, build_embedding_similarity
from src.evaluation.ranking_metrics import precision_recall_at_k
from src.evaluation.eval_wrapper import recommend_wrapper


df = pd.read_csv("data/processed/perfumes_clean.csv")
embeddings = load_embeddings()
sim_matrix = build_embedding_similarity(embeddings)

precision, recall = precision_recall_at_k(
    df,
    lambda idx, k: recommend_wrapper(idx, df, sim_matrix, k),
    embeddings,
    k=10
)

print("Precision@10:", round(precision, 4))
print("Recall@10:", round(recall, 4))

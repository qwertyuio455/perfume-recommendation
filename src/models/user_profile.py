import numpy as np


def build_user_embedding(history_indices, item_embeddings):
    if len(history_indices) == 0:
        return None

    return np.mean(item_embeddings[history_indices], axis=0)

import pickle
from sklearn.metrics.pairwise import cosine_similarity


def load_embeddings(path="data/processed/perfume_embeddings.pkl"):
    with open(path, "rb") as f:
        embeddings = pickle.load(f)
    return embeddings


def build_embedding_similarity(embeddings):
    sim_matrix = cosine_similarity(embeddings)
    return sim_matrix

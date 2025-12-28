import pickle
from sklearn.metrics.pairwise import cosine_similarity

def load_tfidf(path="data/processed/perfumes_tfidf.pkl"):
    with open(path, "rb") as f:
        tfidf_matrix, vectorizer = pickle.load(f)
    return tfidf_matrix

def build_tfidf_similarity(tfidf_matrix):
    return cosine_similarity(tfidf_matrix)

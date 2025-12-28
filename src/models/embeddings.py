from sentence_transformers import SentenceTransformer
import pickle


def build_embeddings(
    texts,
    save_path="data/processed/perfume_embeddings.pkl"
):
    print("Loading Sentence-BERT model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Encoding texts to embeddings...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True
    )

    print("Saving embeddings...")
    with open(save_path, "wb") as f:
        pickle.dump(embeddings, f)

    print(f"Saved embeddings to {save_path}")
    return embeddings

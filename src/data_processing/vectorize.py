from sklearn.feature_extraction.text import TfidfVectorizer
import pickle


def build_text_feature(df):
    df["text_feature"] = (
        df["brand"] + " " +
        df["top"] + " " +
        df["middle"] + " " +
        df["base"] + " " +
        df["mainaccord1"] + " " +
        df["mainaccord2"] + " " +
        df["mainaccord3"] + " " +
        df["mainaccord4"] + " " +
        df["mainaccord5"]
    )
    return df


def tfidf_vectorize(
    df,
    save_path="data/processed/perfumes_tfidf.pkl"
):
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    tfidf_matrix = vectorizer.fit_transform(df["text_feature"])

    with open(save_path, "wb") as f:
        pickle.dump((tfidf_matrix, vectorizer), f)

    return tfidf_matrix

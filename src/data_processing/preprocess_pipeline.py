from load_data import load_raw_data
from clean_data import clean_data
from outlier import remove_rating_count_outliers
from vectorize import build_text_feature, tfidf_vectorize


def run_pipeline():
    df = load_raw_data()
    print("Loaded:", df.shape)

    df = clean_data(df)
    print("After cleaning:", df.shape)

    df = remove_rating_count_outliers(df)
    print("After outlier removal:", df.shape)

    df = build_text_feature(df)

    df.to_csv(
        "data/processed/perfumes_clean.csv",
        index=False
    )

    tfidf_vectorize(df)

    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    run_pipeline()

import pandas as pd

def handle_missing_values(df):
    # Bắt buộc phải có tên nước hoa & brand
    df = df.dropna(subset=["perfume", "brand"])

    # Gender
    df["gender"] = df["gender"].fillna("unisex")

    # Notes
    note_cols = ["top", "middle", "base"]
    for col in note_cols:
        df[col] = df[col].fillna("")

    # Main accords
    accord_cols = [
        "mainaccord1", "mainaccord2", "mainaccord3",
        "mainaccord4", "mainaccord5"
    ]
    for col in accord_cols:
        df[col] = df[col].fillna("")

    # Perfumer
    df["perfumer1"] = df["perfumer1"].fillna("unknown")
    df["perfumer2"] = df["perfumer2"].fillna("")

    return df


def remove_duplicates(df):
    # Trùng theo perfume + brand
    df = df.drop_duplicates(subset=["perfume", "brand"])
    return df


def normalize_text(df):
    text_cols = [
        "perfume", "brand", "country", "gender",
        "top", "middle", "base",
        "perfumer1", "perfumer2",
        "mainaccord1", "mainaccord2", "mainaccord3",
        "mainaccord4", "mainaccord5"
    ]

    for col in text_cols:
        df[col] = (
            df[col]
            .astype(str)
            .str.lower()
            .str.strip()
        )

    return df

def clean_rating_value(df):
    """
    Convert rating_value from European format '1,42' to float 1.42
    """
    if "rating_value" in df.columns:
        df["rating_value"] = (
            df["rating_value"]
            .astype(str)
            .str.replace(",", ".", regex=False)
        )

        df["rating_value"] = pd.to_numeric(
            df["rating_value"],
            errors="coerce"
        )

    return df

def clean_data(df):
    df = handle_missing_values(df)
    df = clean_rating_value(df)   
    df = remove_duplicates(df)
    df = normalize_text(df)
    return df

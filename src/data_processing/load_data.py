import pandas as pd

def load_raw_data(path="data/raw/perfumes_raw.csv"):
    df = pd.read_csv(
        path,
        sep=";",              # dataset dùng ;
        encoding="latin1"     # dataset có tiếng Pháp (é, è, ê…)
    )

    # Chuẩn hóa tên cột: Perfume -> perfume, Rating Value -> rating_value
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    return df

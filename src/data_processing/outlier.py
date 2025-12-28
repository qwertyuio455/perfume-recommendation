def remove_rating_count_outliers(df):
    if "rating_count" not in df.columns:
        return df

    q1 = df["rating_count"].quantile(0.25)
    q3 = df["rating_count"].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    df = df[
        (df["rating_count"] >= lower) &
        (df["rating_count"] <= upper)
    ]

    return df

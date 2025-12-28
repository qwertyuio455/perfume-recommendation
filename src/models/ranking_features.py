import numpy as np


def normalize_popularity(rating_count, max_count):
    if max_count == 0:
        return 0.0
    return rating_count / max_count


def normalize_recency(year, min_year, max_year):
    if max_year == min_year:
        return 0.0
    return (year - min_year) / (max_year - min_year)

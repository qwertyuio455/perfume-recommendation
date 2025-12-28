def apply_season_bonus(score, text_feature, season):
    """
    Adjust recommendation score based on seasonal context.
    """

    season_keywords = {
        "spring": ["floral", "green", "fresh", "rose", "jasmine"],
        "summer": ["fresh", "citrus", "aquatic", "ozonic"],
        "autumn": ["woody", "spicy", "amber", "warm spicy"],
        "winter": ["vanilla", "amber", "gourmand", "sweet"]
    }

    if season not in season_keywords:
        return score

    for kw in season_keywords[season]:
        if kw in text_feature:
            return score * 1.1 

    return score

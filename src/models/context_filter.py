def apply_context_filter(df, candidate_indices, context):
    filtered = candidate_indices

    # 1️⃣ Gender filter
    if "gender" in context and context["gender"]:
        filtered = [
            i for i in filtered
            if df.iloc[i]["gender"] in [context["gender"], "unisex"]
        ]

    # 2️⃣ Vibe filter (main accords)
    if "vibe" in context and context["vibe"]:
        filtered = [
            i for i in filtered
            if context["vibe"] in df.iloc[i]["text_feature"]
        ]

    return filtered

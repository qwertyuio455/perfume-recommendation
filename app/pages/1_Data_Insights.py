import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ===============================
# PERFUME APP THEME (FINAL)
# ===============================
APP_COLORS = {
    "primary": "#c08457",
    "secondary": "#d4a373",
    "accent": "#f6d365",
    "text": "#2d2a26",
    "grid": "#e6e1dc"
}

sns.set_theme(
    style="whitegrid",
    font_scale=1.05,
    rc={
        "axes.facecolor": "#fdfcfb",
        "figure.facecolor": "#fdfcfb",
        "axes.edgecolor": APP_COLORS["grid"],
        "axes.labelcolor": APP_COLORS["text"],
        "xtick.color": APP_COLORS["text"],
        "ytick.color": APP_COLORS["text"],
        "grid.color": APP_COLORS["grid"],
        "text.color": APP_COLORS["text"],
        "font.family": "serif",
    }
)

sns.set_palette([
    APP_COLORS["primary"],
    APP_COLORS["secondary"],
    "#e6ccb2",
    "#b08968",
    APP_COLORS["accent"]
])

CHART_COLORS = {
    "rating": "#c08457",        # histogram / kde
    "scatter": "#b08968",       # scatter
    "gender": "#d4a373",        # gender bar
    "brand": "#c08457",         # brand bar
    "heatmap": "#c08457",       # heatmap base
}

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Perfume Data Insights",
    page_icon="📊",
    layout="wide"
)

# ===============================
# GLOBAL STYLE (MATCH APP THEME)
# ===============================
st.markdown("""
<style>
html, body, .stApp {
    background: linear-gradient(180deg, #fdfcfb, #f7f3ef);
    color: #2d2a26;
    font-family: Georgia, serif;
}
header {visibility:hidden;}

.insight-hero {
    background: linear-gradient(135deg, #ffecd2, #fcb69f);
    padding: 2.8rem;
    border-radius: 30px;
    margin-bottom: 3rem;
    text-align: center;
}
.insight-hero h1 {
    font-size: 2.2rem;
    font-weight: 700;
}
.insight-hero p {
    font-size: 1.05rem;
    color: #6d5f55;
}

.insight-note {
    background: #fffaf4;
    border-left: 6px solid #f6d365;
    padding: 1.2rem 1.4rem;
    border-radius: 14px;
    margin-top: 1rem;
    color: #5c5047;
}
</style>
""", unsafe_allow_html=True)

sns.set(font_scale=1.05)

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/perfumes_clean.csv")

    df["rating_value"] = (
        df["rating_value"]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )
    return df

df = load_data()

# ===============================
# HERO
# ===============================
st.markdown("""
<div class="insight-hero">
  <h1>Perfume Dataset Insights</h1>
  <p>
    From raw fragrance data to analytical insights and design decisions
    for a perfume recommendation system.
  </p>
</div>
""", unsafe_allow_html=True)

# ===============================
# TABS (STORYTELLING FLOW)
# ===============================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Dataset Overview",
    "User Rating Behavior",
    "Popularity & Bias",
    "Gender Distribution",
    "Gender × Accord",
    "Brand Bias",
    "Design Implications"
])

# ===============================
# TAB 1 — DATASET OVERVIEW
# ===============================
with tab1:
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Perfumes", len(df))
    col2.metric("Unique Brands", df["brand"].nunique())
    col3.metric("Average Rating", f"{df['rating_value'].mean():.2f}")

    st.markdown("""
    <div class="insight-note">
    This dataset is collected from Fragrantica and represents aggregated user opinions,
    brand imbalance, and diverse fragrance compositions.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Descriptive Statistics")

    stats_df = df[["rating_value", "rating_count"]].describe().T
    stats_df = stats_df.rename(columns={
        "count": "Count",
        "mean": "Mean",
        "std": "Std",
        "min": "Min",
        "50%": "Median",
        "max": "Max"
    })

    st.dataframe(stats_df, use_container_width=True)

# ===============================
# TAB 2 — USER RATING BEHAVIOR
# ===============================
with tab2:
    st.subheader("Distribution of Perfume Ratings")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.histplot(
        df["rating_value"],
        bins=20,
        kde=True,
        color=CHART_COLORS["rating"],
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Distribution of Perfume Ratings")
    ax.set_xlabel("Average Rating")
    ax.set_ylabel("Number of Perfumes")

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    legend_elements = [
        Patch(
            facecolor=APP_COLORS["primary"],
            alpha=0.6,
            label="Histogram: Number of perfumes per rating range"
        ),
        Line2D(
            [0], [0],
            color=APP_COLORS["primary"],
            lw=2,
            label="KDE curve: Estimated rating density"
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        frameon=False
    )

    st.pyplot(fig)

    st.markdown("""
    <div class="insight-note">
    <b>Analysis:</b>
    <ul>
        <li>Ratings are mainly concentrated in the range <b>2.0 – 3.0</b></li>
        <li>Very few perfumes achieve ratings higher than <b>3.5</b></li>
        <li>Fragrantica users tend to be relatively strict in their evaluations</li>
    </ul>

    <b>Implications for the recommender:</b>
    <ul>
        <li>Recommendations should not rely solely on ratings</li>
        <li>Ratings should be combined with scent similarity, popularity, and content-based signals</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ===============================
# TAB 3 — POPULARITY & BIAS
# ===============================
with tab3:
    st.subheader("Rating Value vs Rating Count")

    fig, ax = plt.subplots(figsize=(8,6))

    sns.scatterplot(
        data=df,
        x="rating_count",
        y="rating_value",
        color=CHART_COLORS["scatter"],
        alpha=0.6,
        ax=ax
    )

    ax.set_xscale("log")
    ax.set_xlabel("Rating Count (log scale)")
    ax.set_ylabel("Average Rating")
    ax.set_title("Rating Value vs Rating Count")

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D(
            [0], [0],
            marker='o',
            color='w',
            markerfacecolor=APP_COLORS["primary"],
            markersize=8,
            alpha=0.6,
            label="Each circle represents one perfume"
        )
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        frameon=False
    )

    st.pyplot(fig)

    st.markdown("""
    <div class="insight-note">
    <b>Analysis:</b>
    <ul>
        <li>Many perfumes have average ratings (~2.5) but extremely high rating counts</li>
        <li>Some perfumes achieve high ratings but are evaluated by very few users</li>
    </ul>

    <b>Implications for the recommender:</b>
    <ul>
        <li>A popularity-weighted scoring mechanism is necessary</li>
        <li>Cold-start items should rely more on content-based similarity</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ===============================
# TAB 4 — PHÂN BỐ GENDER
# ===============================
with tab4:
    st.subheader("Distribution of Perfumes by Gender")

    fig, ax = plt.subplots(figsize=(6,4))

    sns.countplot(
        data=df,
        x="gender",
        color=CHART_COLORS["gender"],
        ax=ax
    )

    ax.set_title("Distribution of Perfumes by Gender")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Number of Perfumes")

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(
                facecolor=APP_COLORS["primary"],
                label="Each bar represents number of perfumes per gender"
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        frameon=False
    )

    st.pyplot(fig)

    st.markdown("""
    <div class="insight-note">
    <b>Analysis:</b>
    <ul>
        <li>Women fragrances account for the largest proportion</li>
        <li>Followed by unisex fragrances, then men fragrances</li>
    </ul>

    <b>Implications:</b>
    <ul>
        <li>Gender can be used as a filtering option</li>
        <li>Unisex perfumes are preferred when user data is limited</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ===============================
# TAB 5 — GENDER × ACCORD
# ===============================
accord_cols = [
    "mainaccord1",
    "mainaccord2",
    "mainaccord3",
    "mainaccord4",
    "mainaccord5"
]

accords = (
    df[accord_cols]
    .melt(value_name="accord")["accord"]
    .dropna()
)

with tab5:
    st.subheader("Fragrance Accords by Gender")

    heatmap_df = pd.crosstab(
        df["gender"],
        accords
    )

    fig, ax = plt.subplots(figsize=(12,4))

    sns.heatmap(
        heatmap_df,
        cmap="YlGnBu",
        cbar_kws={"label": "Number of Perfumes"},
        ax=ax
    )

    ax.set_xlabel("Fragrance Accord")
    ax.set_ylabel("Gender")

    st.pyplot(fig)

    st.markdown("""
    <div class="insight-note">
    <b>Analysis:</b>
    <ul>
        <li>Men: woody, spicy, and aromatic accords dominate</li>
        <li>Women: floral, sweet, and fruity accords are more prevalent</li>
        <li>Unisex: citrus, musky, and woody accords appear evenly</li>
    </ul>

    <b>Implications for the recommender:</b>
    <ul>
        <li>A gender-aware recommendation strategy can be applied</li>
        <li>Similarity weights can be adjusted based on gender</li>
        <li>Unisex perfumes should be prioritized when user information is missing</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ===============================
# TAB 6 — TOP BRANDS
# ===============================
with tab6:
    st.subheader("Top 10 Brands by Number of Perfumes")

    top_brands = df["brand"].value_counts().head(10)

    fig, ax = plt.subplots(figsize=(10,5))

    sns.barplot(
        x=top_brands.values,
        y=top_brands.index,
        color=CHART_COLORS["brand"], 
        ax=ax
    )

    ax.set_xlabel("Number of Perfumes")
    ax.set_ylabel("Brand")
    ax.set_title("Top 10 Brands by Number of Perfumes")

    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(
                facecolor=APP_COLORS["primary"],
                label="Each bar represents number of perfumes by a brand"
            )
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        frameon=False
    )

    st.pyplot(fig)

    st.markdown("""
    <div class="insight-note">
    <b>Analysis:</b>
    <ul>
        <li>Several brands appear very frequently (e.g., Jean Paul Gaultier, Xerjoff)</li>
        <li>The dataset is highly imbalanced across brands</li>
    </ul>

    <b>Implications:</b>
    <ul>
        <li>Brand bias should be mitigated during recommendation</li>
        <li>Diversity-aware recommendation strategies can be applied</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ===============================
# TAB 7 — DESIGN IMPLICATIONS
# ===============================
with tab7:
    st.subheader("Design Implications for Recommendation System")

    st.markdown("""
    <div class="insight-note">
    <b>Summary of insights from Exploratory Data Analysis (EDA):</b>
    <br><br>

    <b>Ratings do not fully reflect perfume quality</b>
    <ul>
        <li>Most perfumes are rated between 2.0 and 3.0</li>
        <li>Very few perfumes achieve exceptionally high ratings</li>
        <li>Fragrantica users tend to evaluate perfumes strictly</li>
    </ul>

     <b>Design decision:</b>
    <ul>
        <li>Do not use rating_value as the sole recommendation criterion</li>
        <li>Ratings are treated as a secondary signal</li>
    </ul>
    <hr>

    <b>Popularity is crucial for “safe recommendations”</b>
    <ul>
        <li>Many perfumes with average ratings receive a large number of reviews</li>
        <li>These perfumes are usually more familiar and broadly acceptable</li>
    </ul>

     <b>Design decision:</b>
    <ul>
        <li>Apply popularity-weighted scoring</li>
        <li>Especially useful for:
            <ul>
                <li>Homepage recommendations</li>
                <li>Cold-start users</li>
            </ul>
        </li>
    </ul>
    <hr>

    <b>Fragrance accords are the strongest content-based features</b>
    <ul>
        <li>Accords such as citrus, woody, floral, and sweet appear frequently</li>
        <li>Accords are easy to vectorize and explain to users</li>
    </ul>

     <b>Design decision:</b>
    <ul>
        <li>Use fragrance accords as the primary content-based features</li>
        <li>Enable explanations such as:
            <i>“You seem to like citrus – fresh – musky scents”</i>
        </li>
    </ul>
    <hr>

    <b>Gender strongly influences fragrance profiles</b>
    <ul>
        <li>Men: woody, spicy, aromatic</li>
        <li>Women: floral, sweet, fruity</li>
        <li>Unisex: citrus, musky, woody</li>
    </ul>
     <b>Design decision:</b>
    <ul>
        <li>Apply gender-aware recommendations when data is available</li>
        <li>Prioritize unisex perfumes when:
            <ul>
                <li>User information is missing</li>
                <li>The user is newly registered</li>
            </ul>
        </li>
    </ul>
    <hr>

    <b>Brand imbalance exists in the dataset</b>
    <ul>
        <li>Some brands dominate the dataset</li>
        <li>This may introduce bias if not controlled</li>
    </ul>

     <b>Design decision:</b>
    <ul>
        <li>Apply diversity constraints during recommendation</li>
        <li>Avoid recommending too many perfumes from the same brand</li>
    </ul>

    <hr>
    <b>Final takeaway:</b><br>
    The recommendation system is designed as a <b>hybrid model</b> combining:
    <ul>
        <li>Content-based similarity (fragrance accords)</li>
        <li>Popularity-aware scoring</li>
        <li>Gender-aware adjustment</li>
        <li>Diversity control</li>
    </ul>
    This approach ensures recommendations are <b>accurate</b>, <b>stable</b>, and <b>interpretable</b>.
    </div>
    """, unsafe_allow_html=True)

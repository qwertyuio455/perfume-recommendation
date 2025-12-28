import sys, os, uuid

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(ROOT_DIR, ".."))

sys.path.append(PROJECT_ROOT)

from textwrap import dedent
import streamlit as st
import pandas as pd
import time

def project_path(*paths):
    return os.path.join(PROJECT_ROOT, *paths)

# ===============================
# IMPORT CORE MODULES
# ===============================
from src.models.similarity_embedding import load_embeddings
from src.models.user_profile import build_user_embedding
from src.models.user_history import (
    add_interaction,
    get_user_history,
    get_global_recent_history
)
from src.models.recommender_context_ranked import (
    recommend_user_with_context_and_ranking
)

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Perfume Recommender",
    page_icon="🧴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===============================
# GLOBAL CSS (FIX SIDEBAR)
# ===============================
st.markdown(dedent("""
<style>

/* ===== FORCE SIDEBAR ALWAYS OPEN ===== */
section[data-testid="stSidebar"] {
    min-width: 280px !important;
    max-width: 280px !important;
    transform: none !important;
}

button[data-testid="collapsedControl"] {
    display: none !important;
}

/* ===== BASE STYLE ===== */
html, body, .stApp {
    background: linear-gradient(180deg, #fdfcfb, #f7f3ef);
    color: #2d2a26;
    font-family: Georgia, serif;
}

header {visibility:hidden;}
.block-container {
    padding-top:2.5rem;
    padding-bottom:4rem;
}

/* ---------- HERO ---------- */
.hero {
    background: linear-gradient(135deg, #ffecd2, #fcb69f);
    padding:3rem;
    border-radius:30px;
    margin-bottom:3rem;
    text-align:center;
}

.section-title {
    font-size:1.7rem;
    font-weight:600;
    margin:2.5rem 0 1.2rem;
}

/* ---------- DETAIL CARD ---------- */
.detail-card {
    position: relative;
    background: linear-gradient(135deg, #fff7ed, #ffffff);
    border-radius: 32px;
    padding: 2.4rem 2.6rem;
    box-shadow: 0 25px 55px rgba(0,0,0,.08);
    margin-bottom: 2.5rem;
}

.detail-accent {
    position: absolute;
    inset: 0;
    border-radius: 32px;
    background: linear-gradient(
        120deg,
        rgba(246, 211, 101, 0.35),
        rgba(253, 160, 133, 0.25),
        rgba(255,255,255,0.85)
    );
    pointer-events: none;
}

.detail-header {
    font-size: .7rem;
    text-transform: uppercase;
    letter-spacing: .14em;
    color: #c08457;
    margin-bottom: .8rem;
    font-weight: 600;
}

.detail-grid {
    display: grid;
    grid-template-columns: 1.1fr 1fr;
    gap: 2.2rem;
}

.detail-right {
    background: rgba(255,255,255,0.6);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
}

.detail-footer {
    margin-top: 1.4rem;
    font-size: .85rem;
    color: #9a8f87;
    font-style: italic;
}

/* ---------- CARD ---------- */
.card {
    background:#ffffff;
    border-radius:26px;
    padding:1.8rem;
    box-shadow:0 20px 45px rgba(0,0,0,.08);
    margin-bottom:2rem;
}

.card-title {
    font-size:1.45rem;
    font-weight:600;
}

.card-meta {
    font-size:.9rem;
    color:#7a6f68;
}

.badge {
    display:inline-block;
    padding:.4rem .9rem;
    border-radius:999px;
    font-size:.7rem;
    background:linear-gradient(135deg,#f6d365,#fda085);
    color:#4a2f1b;
    margin-right:.4rem;
    margin-top:.4rem;
}

.best-badge {
    display:inline-block;
    background:linear-gradient(135deg,#ffd700,#ffb347);
    color:#4a2f1b;
    font-size:.7rem;
    padding:.35rem .8rem;
    border-radius:999px;
    margin-left:.6rem;
    font-weight:600;
}

.score {
    margin-top:.8rem;
    font-weight:600;
    color:#c08457;
}

.progress-bar {
    width:100%;
    height:10px;
    background:#f1ece8;
    border-radius:999px;
    overflow:hidden;
    margin-top:.5rem;
}

.progress-fill {
    height:100%;
    background:linear-gradient(90deg,#f6d365,#fda085);
}

/* ---------- HISTORY ---------- */
.history-item {
    font-size:.9rem;
    padding:.4rem 0;
    border-bottom:1px dashed #eee;
}
/* ---------- RECENT CHOICES ---------- */
.history-wrapper {
    display: flex;
    gap: 1.2rem;
    overflow-x: auto;
    padding-bottom: .5rem;
}

.history-card {
    min-width: 220px;
    background: linear-gradient(135deg, #fffaf4, #ffffff);
    border-radius: 20px;
    padding: 1.1rem 1.3rem;
    box-shadow: 0 12px 30px rgba(0,0,0,.06);
    position: relative;
}

.history-card::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 20px;
    background: linear-gradient(
        120deg,
        rgba(246,211,101,.18),
        rgba(253,160,133,.15),
        transparent
    );
    pointer-events: none;
}

.history-title {
    font-size: .9rem;
    font-weight: 600;
}

.history-brand {
    font-size: .75rem;
    color: #9a8f87;
    margin-top: .15rem;
}

.history-tags {
    margin-top: .6rem;
}

.history-tag {
    display: inline-block;
    font-size: .65rem;
    padding: .25rem .6rem;
    border-radius: 999px;
    background: #f1ece8;
    margin-right: .3rem;
    color: #6d5f55;
}
</style>
"""), unsafe_allow_html=True)

# ===============================
# HERO
# ===============================
st.markdown("""
<div class="hero">
  <h1>🧴 Elegant Perfume Recommendation</h1>
</div>
""", unsafe_allow_html=True)

# ===============================
# LOAD DATA
# ===============================
@st.cache_data
def load_data():
    df = pd.read_csv(
        project_path("data", "processed", "perfumes_clean.csv")
    )
    embeddings = load_embeddings()
    return df, embeddings

df, embeddings = load_data()

# ===============================
# SESSION
# ===============================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

sid = st.session_state.session_id

# ===============================
# SIDEBAR (ALWAYS VISIBLE)
# ===============================
st.sidebar.title("🎀 Preferences")

gender = st.sidebar.radio("Gender", ["women", "unisex", "men"])
vibe = st.sidebar.selectbox("Scent style", ["floral", "sweet", "fresh", "woody", "spicy"])
season = st.sidebar.selectbox("Season", ["spring", "summer", "autumn", "winter"])

context = {
    "gender": gender,
    "vibe": vibe,
    "season": season
}

# ===============================
# SELECT PERFUME
# ===============================
st.markdown('<div class="section-title">🌸 Choose a perfume you adore</div>', unsafe_allow_html=True)

selected = st.selectbox("Perfume", df["perfume"])
idx = int(df[df["perfume"] == selected].index[0])

add_interaction(sid, idx)
row = df.iloc[idx]

# ===============================
# DETAIL CARD
# ===============================
st.markdown(dedent(f"""
<div class="detail-card">
<div class="detail-accent"></div>

<div class="detail-header">Selected perfume</div>

<div class="detail-grid">

<div>
<div class="card-title">{row["perfume"].replace("-", " ").title()}</div>
<div class="card-meta">
{row["brand"].title()} · {int(row["year"]) if pd.notna(row["year"]) else "Unknown"}
</div>

<div style="margin-top:.8rem;">
<span class="badge">{row["mainaccord1"]}</span>
<span class="badge">{row["mainaccord2"]}</span>
<span class="badge">{row["mainaccord3"]}</span>
</div>
</div>

<div class="detail-right">
<p><b>Top:</b> {row["top"]}</p>
<p><b>Middle:</b> {row["middle"]}</p>
<p><b>Base:</b> {row["base"]}</p>
</div>

</div>

<div class="detail-footer">
This perfume is used as the reference profile for generating recommendations.
</div>
</div>
"""), unsafe_allow_html=True)

from textwrap import dedent

# ===============================
# USER HISTORY 
# ===============================
session_history = get_user_history(sid)
global_history = get_global_recent_history(limit=5)

if global_history:
    st.markdown(
        '<div class="section-title">🕒 Your recent choices</div>',
        unsafe_allow_html=True
    )

    cards_html = '<div class="history-wrapper">'

    for idx_h in reversed(global_history):
        h = df.iloc[idx_h]

        cards_html += dedent(f"""
        <div class="history-card">
            <div class="history-title">
                {h["perfume"].replace("-", " ").title()}
            </div>
            <div class="history-brand">
                {h["brand"].title()}
            </div>
            <div class="history-tags">
                <span class="history-tag">{h["mainaccord1"]}</span>
                <span class="history-tag">{h["mainaccord2"]}</span>
            </div>
        </div>
        """)

    cards_html += "</div>"

    st.markdown(cards_html, unsafe_allow_html=True)

# ===============================
# RECOMMENDATIONS
# ===============================
st.markdown(
    '<div class="section-title">🌸 Recommended for you</div>',
    unsafe_allow_html=True
)

with st.spinner("🧴 Matching scents to your soul..."):
    # tạo cảm giác loading mượt (tránh UI giật)
    time.sleep(0.6)

    user_emb = build_user_embedding(session_history, embeddings)

    if user_emb is not None:
        recs = recommend_user_with_context_and_ranking(
            user_emb,
            df,
            embeddings,
            context,
            exclude_indices=session_history,
            top_k=10
        )

        recs = sorted(
            recs,
            key=lambda x: x.get("final_score", 0),
            reverse=True
        )
    else:
        recs = []

    for i in range(0, len(recs), 2):
        cols = st.columns(2)

        for j in range(2):
            if i + j >= len(recs):
                break

            r = recs[i + j]
            row_r = df.iloc[r["idx"]]

            score_pct = max(0.0, r.get("final_score", 0.0)) * 100
            badge = '<span class="best-badge">🥇 Best Match</span>' if i + j == 0 else ""

            with cols[j]:
                st.markdown(dedent(f"""
<div class="card">
<div class="card-title">
{row_r["perfume"].replace("-", " ").title()} {badge}
</div>

<div class="card-meta">
{row_r["brand"].title()} · {int(row_r["year"]) if pd.notna(row_r["year"]) else "Unknown"}
</div>

<div>
<span class="badge">{row_r["mainaccord1"]}</span>
<span class="badge">{row_r["mainaccord2"]}</span>
<span class="badge">{row_r["mainaccord3"]}</span>
</div>

<p>
<b>Top:</b> {row_r["top"]}<br/>
<b>Middle:</b> {row_r["middle"]}<br/>
<b>Base:</b> {row_r["base"]}
</p>

<div class="score">Match score: {score_pct:.1f}%</div>
<div class="progress-bar">
<div class="progress-fill" style="width:{score_pct:.1f}%"></div>
</div>
</div>
"""), unsafe_allow_html=True)

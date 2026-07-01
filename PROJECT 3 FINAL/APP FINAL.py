import streamlit as st
import pickle
import requests
import os
from recommender import hybrid_recommend, content_recommend

# ── CONFIG ────────────────────────────────────────────────────────────────────
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")   # optional: for live posters
POSTER_BASE  = "https://image.tmdb.org/t/p/w300"

st.set_page_config(page_title=" Movie Recommender", layout="wide")

# ── LOAD MODELS ───────────────────────────────────────────────────────────────
@st.cache_resource
def load():
    df      = pickle.load(open("models/movies_df.pkl",   "rb"))
    sim     = pickle.load(open("models/content_sim.pkl", "rb"))
    pred_df = pickle.load(open("models/collab_pred.pkl", "rb"))
    return df, sim, pred_df

df, sim, pred_df = load()

# ── UI ────────────────────────────────────────────────────────────────────────
st.title(" Hybrid Movie Recommender")
st.caption("Content-based + Collaborative Filtering (TF-IDF · SVD · Cosine Similarity)")

col1, col2 = st.columns([3, 1])
with col1:
    movie_input = st.selectbox(
        "Search a movie:",
        options=sorted(df["title"].tolist()),
        index=0
    )
with col2:
    mode = st.radio("Mode", ["Hybrid", "Content Only"], horizontal=True)

n = st.slider("Number of recommendations", 5, 20, 10)

if st.button("Recommend", use_container_width=True):
    with st.spinner("Finding best matches..."):
        if mode == "Hybrid":
            results = hybrid_recommend(movie_input, df, sim, pred_df, n=n)
        else:
            results = content_recommend(movie_input, df, sim, n=n)

    if results.empty:
        st.warning("Movie not found. Try another title.")
    else:
        st.subheader(f"Top {n} recommendations for **{movie_input}**")
        cols = st.columns(5)
        for i, row in results.iterrows():
            with cols[i % 5]:
                # poster
                if row["poster_path"] and str(row["poster_path"]) != "nan":
                    st.image(POSTER_BASE + str(row["poster_path"]), use_column_width=True)
                else:
                    st.image("https://via.placeholder.com/300x450?text=No+Poster", use_column_width=True)
                st.markdown(f"**{row['title']}**")
                st.caption(f" {round(row['vote_average'], 1)}")
                if "hybrid_score" in row:
                    st.caption(f"Match: {round(row['hybrid_score']*100, 1)}%")

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("About")
    st.markdown("""
    **Dataset:** TMDB 5000 + MovieLens 100K  
    **Content Model:** TF-IDF on genres, keywords, cast, director, overview  
    **Collab Model:** SVD matrix factorization on 100K ratings  
    **Hybrid:** 60% content + 40% collaborative score  
    """)
    st.header("Dataset Stats")
    st.metric("Movies", len(df))
    st.metric("Features", "Genres · Cast · Keywords · Director · Overview")

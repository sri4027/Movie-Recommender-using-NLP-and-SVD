import pandas as pd
import numpy as np
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse.linalg import svds
import pickle
import os

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
def load_data():
    movies   = pd.read_csv("data/tmdb_5000_movies.csv")
    credits  = pd.read_csv("data/tmdb_5000_credits.csv")
    ratings  = pd.read_csv("data/ratings.csv")          # MovieLens 100K
    links    = pd.read_csv("data/links.csv")             # maps movieId → tmdbId
    return movies, credits, ratings, links

# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
def parse_list(text, key="name", limit=3):
    try:
        items = ast.literal_eval(text)
        return " ".join([i[key].replace(" ", "") for i in items[:limit]])
    except:
        return ""

def get_director(crew_text):
    try:
        crew = ast.literal_eval(crew_text)
        for c in crew:
            if c["job"] == "Director":
                return c["name"].replace(" ", "")
    except:
        pass
    return ""

def build_content_features(movies, credits):
    df = movies.merge(credits, on="title")
    df["genres"]   = df["genres"].apply(lambda x: parse_list(x))
    df["keywords"] = df["keywords"].apply(lambda x: parse_list(x))
    df["cast"]     = df["cast"].apply(lambda x: parse_list(x, limit=4))
    df["director"] = df["crew"].apply(get_director)
    df["overview"] = df["overview"].fillna("")
    df["soup"] = (
        df["genres"] + " " +
        df["keywords"] + " " +
        df["cast"] + " " +
        df["director"] + " " +
        df["overview"]
    )
    df = df[["id", "title", "soup", "vote_average", "vote_count", "poster_path"]].dropna()
    df = df[df["vote_count"] > 50].reset_index(drop=True)
    return df

# ── 3. CONTENT-BASED MODEL ────────────────────────────────────────────────────
def build_content_model(df):
    tfidf = TfidfVectorizer(stop_words="english", max_features=10000)
    matrix = tfidf.fit_transform(df["soup"])
    sim = cosine_similarity(matrix, matrix)
    return sim

def content_recommend(title, df, sim, n=10):
    title = title.lower().strip()
    matches = df[df["title"].str.lower() == title]
    if matches.empty:
        # fuzzy fallback
        matches = df[df["title"].str.lower().str.contains(title)]
    if matches.empty:
        return pd.DataFrame()
    idx = matches.index[0]
    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
    indices = [i[0] for i in scores]
    result = df.iloc[indices][["title", "vote_average", "poster_path"]].copy()
    result["content_score"] = [s[1] for s in scores]
    return result.reset_index(drop=True)

# ── 4. COLLABORATIVE FILTERING (SVD) ─────────────────────────────────────────
def build_collab_model(ratings, links, df):
    # map tmdbId
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce").dropna().astype(int)
    merged = ratings.merge(links[["movieId", "tmdbId"]], on="movieId")
    merged = merged[merged["tmdbId"].isin(df["id"].values)]

    # pivot
    user_movie = merged.pivot_table(index="userId", columns="tmdbId", values="rating").fillna(0)
    matrix = user_movie.values
    user_ratings_mean = matrix.mean(axis=1, keepdims=True)
    R_demeaned = matrix - user_ratings_mean

    # SVD
    U, sigma, Vt = svds(R_demeaned, k=50)
    sigma = np.diag(sigma)
    predicted = np.dot(np.dot(U, sigma), Vt) + user_ratings_mean
    pred_df = pd.DataFrame(predicted, columns=user_movie.columns, index=user_movie.index)
    return pred_df, user_movie

def collab_recommend(tmdb_id, pred_df, n=10):
    if tmdb_id not in pred_df.columns:
        return pd.Series(dtype=float)
    movie_preds = pred_df[tmdb_id].sort_values(ascending=False)
    return movie_preds.head(n)

# ── 5. HYBRID ─────────────────────────────────────────────────────────────────
def hybrid_recommend(title, df, sim, pred_df, n=10):
    content = content_recommend(title, df, sim, n=20)
    if content.empty:
        return content

    tmdb_id = df[df["title"].str.lower() == title.lower()]
    if tmdb_id.empty:
        return content.head(n)
    tmdb_id = int(tmdb_id.iloc[0]["id"])

    collab = collab_recommend(tmdb_id, pred_df, n=20)

    # normalize content score
    content["content_score"] = (content["content_score"] - content["content_score"].min()) / \
                                (content["content_score"].max() - content["content_score"].min() + 1e-9)

    # merge collab scores
    content["tmdb_id"] = content["title"].map(df.set_index("title")["id"])
    content["collab_score"] = content["tmdb_id"].map(collab)
    content["collab_score"] = content["collab_score"].fillna(0)
    content["collab_score"] = (content["collab_score"] - content["collab_score"].min()) / \
                               (content["collab_score"].max() - content["collab_score"].min() + 1e-9)

    # hybrid score: 60% content + 40% collab
    content["hybrid_score"] = 0.6 * content["content_score"] + 0.4 * content["collab_score"]
    result = content.sort_values("hybrid_score", ascending=False).head(n)
    return result[["title", "vote_average", "hybrid_score", "poster_path"]].reset_index(drop=True)

# ── 6. SAVE / LOAD ────────────────────────────────────────────────────────────
def save_models(df, sim, pred_df):
    os.makedirs("models", exist_ok=True)
    pickle.dump(df,      open("models/movies_df.pkl",  "wb"))
    pickle.dump(sim,     open("models/content_sim.pkl","wb"))
    pickle.dump(pred_df, open("models/collab_pred.pkl","wb"))
    print("Models saved.")

def load_models():
    df      = pickle.load(open("models/movies_df.pkl",  "rb"))
    sim     = pickle.load(open("models/content_sim.pkl","rb"))
    pred_df = pickle.load(open("models/collab_pred.pkl","rb"))
    return df, sim, pred_df

# ── 7. TRAIN ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data...")
    movies, credits, ratings, links = load_data()
    print("Building features...")
    df = build_content_features(movies, credits)
    print("Building content model...")
    sim = build_content_model(df)
    print("Building collaborative model...")
    pred_df, _ = build_collab_model(ratings, links, df)
    print("Saving models...")
    save_models(df, sim, pred_df)
    print("Done! Run: streamlit run app.py")

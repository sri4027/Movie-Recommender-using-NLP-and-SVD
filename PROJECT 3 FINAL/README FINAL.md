# Movie Recommender System

Content-based + Collaborative Filtering on TMDB 5000 + MovieLens 100K

## Setup

### 1. Download datasets from Kaggle
- [TMDB 5000 Movies](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
  - `tmdb_5000_movies.csv`
  - `tmdb_5000_credits.csv`
- [MovieLens 100K](https://www.kaggle.com/datasets/prajitdatta/movielens-100k-dataset)
  - `ratings.csv`
  - `links.csv`

Place all 4 files inside a `data/` folder.

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train models
```bash
python recommender.py
```
This saves models to `models/` folder.

### 4. Run the app
```bash
streamlit run app.py
```

## Architecture

```
TMDB 5000 + Credits
        │
        ▼
Feature Engineering (genres, cast, keywords, director, overview)
        │
        ▼
TF-IDF Vectorization → Cosine Similarity Matrix (Content Model)
        
MovieLens 100K Ratings
        │
        ▼
User-Movie Matrix → SVD (k=50) → Predicted Ratings (Collab Model)
        │
        ▼
Hybrid Score = 0.6 × Content + 0.4 × Collaborative
        │
        ▼
Streamlit App → Top-N Recommendations with Posters
```



# build_similarity.py
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load your dataset from the same folder
movies_data = pd.read_csv("movies.csv")

# Ensure there's an index column that matches DataFrame row positions
movies_data = movies_data.dropna(subset=["title"]).reset_index(drop=True)
movies_data["index"] = movies_data.index

# Build a text corpus; adjust columns to match your CSV
text_cols = []
if "overview" in movies_data.columns:
    text_cols.append("overview")
if "genres" in movies_data.columns:
    text_cols.append("genres")
if "keywords" in movies_data.columns:
    text_cols.append("keywords")

if text_cols:
    movies_data["corpus"] = movies_data[text_cols].fillna("").agg(" ".join, axis=1)
else:
    movies_data["corpus"] = movies_data["title"].fillna("")

# TF-IDF and cosine similarity
vectorizer = TfidfVectorizer(stop_words="english", min_df=2)
tfidf = vectorizer.fit_transform(movies_data["corpus"])
similarity = cosine_similarity(tfidf)

# Save artifacts in the same folder as main.py
movies_data.to_csv("movies.csv", index=False)   # keep index consistent
np.save("similarity.npy", similarity)

print("Saved similarity.npy")

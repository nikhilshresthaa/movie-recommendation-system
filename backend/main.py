from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import difflib
import pandas as pd
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow React frontend to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load dataset and similarity matrix
movies_data = pd.read_csv("movies.csv")   # your dataset
similarity = np.load("similarity.npy")    # precomputed similarity matrix
list_of_all_titles = movies_data['title'].tolist()

class MovieRequest(BaseModel):
    movie_name: str

@app.post("/recommend")
def recommend_movies(request: MovieRequest):
    # Same variables as your script
    movie_name = request.movie_name
    find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)
    if not find_close_match:
        raise HTTPException(status_code=404, detail="Movie not found")

    close_match = find_close_match[0]
    index_of_the_movie = movies_data[movies_data.title == close_match]['index'].values[0]
    similarity_score = list(enumerate(similarity[index_of_the_movie]))
    sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

    # Collect top 10 recommendations
    recommendations = []
    i = 1
    for movie in sorted_similar_movies:
        index = movie[0]
        title_from_index = movies_data[movies_data.index == index]['title'].values[0]
        if i <= 10:
            recommendations.append(title_from_index)
            i += 1

    return {
        "query": close_match,
        "recommendations": recommendations
    }

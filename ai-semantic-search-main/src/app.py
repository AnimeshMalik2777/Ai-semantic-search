from fastapi import FastAPI
import json
import numpy as np
from src.embed import generate_embedding

app = FastAPI()

print("Loading index...")

with open("data/index.json", "r", encoding="utf-8") as f:
    articles = json.load(f)

print("Articles loaded:", len(articles))


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


@app.get("/")
def home():
    return {"message": "AI Semantic Search API is running"}


@app.get("/search")
def search(query: str, top_k: int = 5):

    query_embedding = generate_embedding(query)

    scores = []

    for article in articles:

        article_embedding = np.array(article["embedding"])

        score = cosine_similarity(query_embedding, article_embedding)

        scores.append((score, article))

    scores.sort(reverse=True, key=lambda x: x[0])

    results = []

    for score, article in scores[:top_k]:

       results.append({
    "title": article["title"],
    "text": article["text"],
    "url": article.get("url", ""),
    "similarity": float(score)
})

    return {"results": results}
import json
import numpy as np
from src.embed import generate_embedding

INDEX_PATH = "data/index.json"

print("Loading index...")

with open(INDEX_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Articles in index:", len(data))


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def search(query, top_k=5):

    query_embedding = generate_embedding(query)

    scores = []

    for article in data:

        article_embedding = np.array(article["embedding"])

        score = cosine_similarity(query_embedding, article_embedding)

        scores.append((score, article))

    scores.sort(reverse=True, key=lambda x: x[0])

    return [item[1] for item in scores[:top_k]]


if __name__ == "__main__":

    while True:

        query = input("\nAsk something: ")

        results = search(query)

        for i, r in enumerate(results):

            print("\nResult", i+1)
            print("Title:", r["title"])
            print("Text:", r["text"])
            print("URL:", r["url"])
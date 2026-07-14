from sentence_transformers import SentenceTransformer
import numpy as np

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded!")


def generate_embedding(text: str):

    if text is None or text.strip() == "":
        return np.zeros(384)

    embedding = model.encode(text)

    return np.array(embedding)
import os
import pandas as pd
import json
from embed import generate_embedding
import kagglehub

# ----------------------------
# Download dataset
# ----------------------------
print("Downloading dataset...")

dataset_path = kagglehub.dataset_download(
    "banuprakashv/news-articles-classification-dataset-for-nlp-and-ml"
)

print("Dataset path:", dataset_path)


# ----------------------------
# Find CSV file
# ----------------------------
csv_file = None

for file in os.listdir(dataset_path):
    if file.endswith(".csv"):
        csv_file = os.path.join(dataset_path, file)

if csv_file is None:
    raise Exception("CSV file not found in dataset")

print("CSV file:", csv_file)


# ----------------------------
# Load dataset
# ----------------------------
print("Loading dataset...")

df = pd.read_csv(csv_file)

print("Total articles:", len(df))


# ----------------------------
# Index settings
# ----------------------------
OUTPUT_PATH = "data/index.json"
MAX_ARTICLES = 3000

index = []


# ----------------------------
# Process article
# ----------------------------
def process_article(row):

    title = str(row.get("headlines", "") or "")
    description = str(row.get("description", "") or "")
    content = str(row.get("content", "") or "")
    url = str(row.get("url", "") or "")

    combined = title + " " + description + " " + content

    if combined.strip() == "":
        return None

    embedding = generate_embedding(combined[:800])

    return {
        "title": title,
        "text": description,
        "url": url,
        "embedding": embedding.tolist()
    }


# ----------------------------
# Index loop
# ----------------------------
print("Indexing articles...")

for i, row in df.iterrows():

    if i >= MAX_ARTICLES:
        break

    try:
        result = process_article(row)

        if result:
            index.append(result)

    except Exception as e:
        print("Skipping row:", e)

    if i % 100 == 0:
        print("Processed:", i)


# ----------------------------
# Save index
# ----------------------------
print("Saving index...")

os.makedirs("data", exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(index, f)

print("✅ Index created successfully!")
print("Indexed articles:", len(index))
import os
import re
import json
import time

import pandas as pd

from embeddings import (
    build_vectorizer,
    load_vectorizer,
    get_embedding,
    save_embeddings,
    load_embeddings
)

from retrieval import retrieve_similar_posts
from classifier import classify_post, RateLimitHit

PROGRESS_FILE = "progress.json"


def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as file:
            return json.load(file)

    return {}


def save_progress(progress):
    with open(PROGRESS_FILE, "w") as file:
        json.dump(progress, file)


def parse_wait_seconds(error_message):
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", error_message)

    if not match:
        return 60

    minutes = int(match.group(1)) if match.group(1) else 0
    seconds = float(match.group(2))

    return minutes * 60 + seconds + 5


training = pd.read_excel("data/Training.xlsx")
process = pd.read_excel("data/Process.xlsx")

training_examples = {}

for _, row in training.iterrows():
    post = row["Post"]
    mapping = (row["Level 1"], row["Level 2"])
    training_examples.setdefault(post, []).append(mapping)

valid_level1 = sorted(training["Level 1"].dropna().unique())
valid_level2 = sorted(training["Level 2"].dropna().unique())

vectorizer = load_vectorizer()
training_vectors = load_embeddings()

if vectorizer is None or training_vectors is None:
    print("Building TF-IDF vectorizer and embeddings...")

    all_posts = list(training_examples.keys()) + process["Post"].dropna().tolist()
    vectorizer = build_vectorizer(all_posts)

    training_vectors = {}

    for post in training_examples:
        training_vectors[post] = get_embedding(vectorizer, post)

    save_embeddings(training_vectors)

    print("Embeddings saved.")

else:
    print("Loaded cached vectorizer and embeddings.")

progress = load_progress()

for index, row in process.iterrows():
    key = str(index)

    if key in progress:
        continue

    post = row["Post"]
    print(f"Processing {index + 1}/{len(process)}")

    query_vector = get_embedding(vectorizer, post)

    similar_posts = retrieve_similar_posts(
        query_vector,
        training_vectors,
        training_examples,
        top_k=2
    )

    while True:
        try:
            prediction = classify_post(
                post,
                similar_posts,
                valid_level1,
                valid_level2
            )

            progress[key] = {"post": post, "mappings": prediction}
            save_progress(progress)
            break

        except RateLimitHit as e:
            wait_seconds = parse_wait_seconds(str(e))
            print(f"Rate limit hit, waiting {wait_seconds:.0f}s before retrying...")
            time.sleep(wait_seconds)

        except Exception as e:
            print(f"Error on row {index + 1}: {e}")
            progress[key] = {"post": post, "mappings": []}
            save_progress(progress)
            break

results = []

for key in sorted(progress.keys(), key=int):
    item = progress[key]

    for mapping in item["mappings"]:
        results.append({
            "Post": item["post"],
            "Level 1": mapping["level1"],
            "Level 2": mapping["level2"]
        })

output = pd.DataFrame(results)
output.to_excel("Output.xlsx", index=False)

print("=" * 50)
print("Total process rows:", len(process))
print("Total predictions (rows to save):", len(results))
print("Output.xlsx generated successfully!")
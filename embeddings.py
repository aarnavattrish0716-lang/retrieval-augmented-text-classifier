import os
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer

VECTORIZER_PATH = "vectorizer.pkl"
EMBEDDINGS_PATH = "embeddings.pkl"


def build_vectorizer(posts):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectorizer.fit(posts)

    with open(VECTORIZER_PATH, "wb") as file:
        pickle.dump(vectorizer, file)

    return vectorizer


def load_vectorizer():
    if os.path.exists(VECTORIZER_PATH):
        with open(VECTORIZER_PATH, "rb") as file:
            return pickle.load(file)

    return None


def get_embedding(vectorizer, text):
    return vectorizer.transform([text]).toarray()[0]


def save_embeddings(training_vectors):
    with open(EMBEDDINGS_PATH, "wb") as file:
        pickle.dump(training_vectors, file)


def load_embeddings():
    if os.path.exists(EMBEDDINGS_PATH):
        with open(EMBEDDINGS_PATH, "rb") as file:
            return pickle.load(file)

    return None
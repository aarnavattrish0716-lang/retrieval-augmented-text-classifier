import numpy as np 
def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
 
    denominator = np.linalg.norm(vec1) * np.linalg.norm(vec2)
 
    if denominator == 0:
        return 0.0
 
    return np.dot(vec1, vec2) / denominator
 
 
def retrieve_similar_posts(query_vector, training_vectors, training_examples, top_k=2):
    scores = []
 
    for post, vector in training_vectors.items():
        score = cosine_similarity(query_vector, vector)
        scores.append((post, score))
 
    scores.sort(key=lambda x: x[1], reverse=True)
 
    results = []
 
    for post, score in scores[:top_k]:
        results.append({
            "post": post,
            "score": score,
            "mappings": training_examples[post]
        })
 
    return results
 

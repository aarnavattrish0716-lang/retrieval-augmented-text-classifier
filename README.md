# Retrieval-Augmented Review Classifier

A Retrieval-Augmented Generation (RAG) based multi-label customer review classification system that combines **TF-IDF retrieval** with **Llama-3.1-8B-Instant** (Groq Cloud) to classify customer reviews into predefined Level 1 and Level 2 categories.

---

## Overview

This project automatically classifies customer reviews into one or more predefined categories.

Instead of directly sending the review to the Large Language Model (LLM), the system first retrieves the most relevant labeled reviews using **TF-IDF vectors** and **cosine similarity**. These retrieved examples are then provided to the LLM as context, improving classification accuracy.

---

## Features

- Multi-label text classification
- Retrieval-Augmented Generation (RAG)
- TF-IDF based document retrieval
- Cosine similarity search
- Few-shot prompting with retrieved examples
- Automatic progress checkpointing
- Automatic Groq API rate-limit handling
- Excel output generation

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Groq Cloud API
- Llama-3.1-8B-Instant
- OpenPyXL
- python-dotenv

---

## Project Structure

```
retrieval-augmented-review-classifier/
│
├── data/
│   ├── Training.xlsx
│   └── Process.xlsx
│
├── classifier.py
├── embeddings.py
├── retrieval.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Workflow

```
Training Dataset
        │
        ▼
Build TF-IDF Vectorizer
        │
        ▼
Generate TF-IDF Vectors
        │
        ▼
Store Feature Vectors
        │
        ▼
Input Review
        │
        ▼
Generate TF-IDF Vector
        │
        ▼
Cosine Similarity
        │
        ▼
Retrieve Top-2 Similar Reviews
        │
        ▼
Build Prompt
        │
        ▼
Llama-3.1-8B-Instant (Groq)
        │
        ▼
Predict Level 1 & Level 2 Labels
        │
        ▼
Validate Predictions
        │
        ▼
Output.xlsx
```

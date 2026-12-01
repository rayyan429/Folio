"""Step 3 of the pipeline: turn each document into one vector.

How it works:
  embed_documents() embeds every chunk (slide text and figure descriptions)
  with all-MiniLM-L6-v2, a small sentence-transformer that runs locally, then
  averages a document's chunk vectors into one vector. Documents about the same
  topic end up pointing in similar directions, which cluster.py uses.
"""
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from folio.extract import extract_chunks

model = SentenceTransformer("all-MiniLM-L6-v2")
DIM = model.get_embedding_dimension()  # 384


def embed_documents(docs: list[dict]) -> np.ndarray:  # one row per document, same order as docs
    doc_vectors = []
    for doc in docs:
        if not doc["chunks"]:  # a zero vector keeps rows lined up with docs and is similar to nothing
            doc_vectors.append(np.zeros(DIM))
            continue
        vectors = model.encode(doc["chunks"], normalize_embeddings=True)
        doc_vector = vectors.mean(axis=0)
        doc_vectors.append(doc_vector / np.linalg.norm(doc_vector))  # unit length, so cosine similarity is a dot product
    return np.array(doc_vectors)


if __name__ == "__main__":  # similarity matrix between the sample decks
    paths = sorted(Path("data/sample").glob("*.pdf"))
    docs = [{"file": p.name, "chunks": extract_chunks(p)} for p in paths]
    similarity = cosine_similarity(embed_documents(docs))
    for doc, row in zip(docs, similarity):
        print(f"{doc['file']:<24}", " ".join(f"{s:.2f}" for s in row))

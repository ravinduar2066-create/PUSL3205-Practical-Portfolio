import json
import numpy as np

from pathlib import Path
from langchain_ollama import OllamaEmbeddings

BASE_DIR = Path(__file__).resolve().parent
VECTOR_DIR = BASE_DIR / "vector_store"

embedding_model = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Load saved document chunks
with open(
    VECTOR_DIR / "chunks.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)

# Load document embeddings
vectors = np.load(
    VECTOR_DIR / "embeddings.npy"
)

print("RAG vector store loaded successfully!")
print("Available chunks:", len(chunks))


def retrieve_documents(query, top_k=4):

    # Generate query embedding
    query_vector = np.array(
        embedding_model.embed_query(query),
        dtype=np.float32
    )

    query_vector = query_vector / max(
        np.linalg.norm(query_vector),
        1e-12
    )

    # Calculate cosine similarity
    scores = vectors @ query_vector

    # Select most relevant chunks
    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:

        results.append({
            "text": chunks[index]["text"],
            "page": chunks[index]["page"],
            "source": chunks[index]["source"],
            "score": float(scores[index])
        })

    return results


def search_university(query):

    results = retrieve_documents(query)

    context = []

    for result in results:

        context.append(
            f"Source: {result['source']}\n"
            f"Page: {result['page']}\n"
            f"Similarity: {result['score']:.4f}\n"
            f"Content: {result['text']}"
        )

    return "\n\n".join(context)


if __name__ == "__main__":

    query = input("Enter university question: ")

    results = search_university(query)

    print("\nRETRIEVED DOCUMENTS")
    print("=" * 50)
    print(results)
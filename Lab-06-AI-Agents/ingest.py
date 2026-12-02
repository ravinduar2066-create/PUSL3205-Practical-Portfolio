import json
import numpy as np
import pymupdf

from pathlib import Path
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "data" / "handbook.pdf"
VECTOR_DIR = BASE_DIR / "vector_store"

VECTOR_DIR.mkdir(exist_ok=True)

# Step 1: Load PDF
print("Loading university handbook...")

if not PDF_PATH.exists():
    raise FileNotFoundError(PDF_PATH)

pages = []

with pymupdf.open(str(PDF_PATH)) as pdf:

    for page_number, page in enumerate(pdf, start=1):

        pages.append({
            "page": page_number,
            "text": page.get_text()
        })

print("PDF loaded successfully!")
print("Total pages:", len(pages))

# Step 2: Split document
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = []

for page in pages:

    texts = splitter.split_text(page["text"])

    for text in texts:

        if text.strip():

            chunks.append({
                "text": text,
                "page": page["page"],
                "source": "handbook.pdf"
            })

print("Total chunks:", len(chunks))

if not chunks:
    raise ValueError("No text extracted from PDF.")

# Step 3: Initialize embedding model
print("Initializing embedding model...")

embedding_model = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Step 4: Generate embeddings
print("Generating document embeddings...")

vectors = []

for start in range(0, len(chunks), 8):

    batch = chunks[start:start + 8]

    batch_vectors = embedding_model.embed_documents(
        [chunk["text"] for chunk in batch]
    )

    vectors.extend(batch_vectors)

    print(
        f"Processed {len(vectors)}/{len(chunks)} chunks"
    )

vectors = np.array(vectors, dtype=np.float32)

# Step 5: Normalize embeddings
norms = np.linalg.norm(
    vectors,
    axis=1,
    keepdims=True
)

vectors = vectors / np.maximum(norms, 1e-12)

# Step 6: Save vector store
np.save(
    VECTOR_DIR / "embeddings.npy",
    vectors
)

with open(
    VECTOR_DIR / "chunks.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        chunks,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\n" + "=" * 50)
print("INGESTION COMPLETED SUCCESSFULLY")
print("=" * 50)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))
print("Embedding shape:", vectors.shape)
print("Vector store:", VECTOR_DIR)
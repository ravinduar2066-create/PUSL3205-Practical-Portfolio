from pathlib import Path
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

print("Checking ChromaDB...")

DB_DIR = Path(__file__).resolve().parent / "chroma_db"

if not (DB_DIR / "chroma.sqlite3").exists():
    raise FileNotFoundError("ChromaDB not found. Run ingest.py first.")

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

db = Chroma(
    persist_directory=str(DB_DIR),
    collection_name="university",
    embedding_function=embeddings
)

count = db._collection.count()
print("Total stored chunks:", count)

if count == 0:
    raise ValueError("The university collection is empty.")

print("Searching university documents...")

results = db.similarity_search(
    "What is the dean's message?",
    k=3
)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}:")
    print("Source:", doc.metadata.get("source", "Unknown"))
    print(doc.page_content)

print("\nChromaDB retrieval successful!")

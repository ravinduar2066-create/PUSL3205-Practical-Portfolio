import faulthandler
faulthandler.enable()

import sys
from pathlib import Path

print("Step 1: Python started", flush=True)
print(sys.executable, flush=True)

print("Step 2: Importing ChromaDB", flush=True)
import chromadb

print("Step 3: ChromaDB imported", flush=True)
print("Version:", chromadb.__version__, flush=True)

DB_DIR = Path(__file__).resolve().parent / "chroma_db"

print("Step 4: Checking database folder", flush=True)
print("Database exists:", DB_DIR.exists(), flush=True)

if not (DB_DIR / "chroma.sqlite3").exists():
    raise FileNotFoundError("Database file not found")

print("Step 5: Connecting to database", flush=True)
client = chromadb.PersistentClient(path=str(DB_DIR))

print("Step 6: Database connected", flush=True)

print("Step 7: Listing collections", flush=True)
print(client.list_collections(), flush=True)

print("Step 8: Loading university collection", flush=True)
collection = client.get_collection("university")

print("Total chunks:", collection.count(), flush=True)

print("ALL TESTS PASSED", flush=True)

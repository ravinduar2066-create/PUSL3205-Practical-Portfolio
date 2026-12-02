from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_PATH = Path("data")
DB_PATH = "chroma_db"

documents = []

# Load all PDF documents
for pdf in DATA_PATH.glob("*.pdf"):

    print("Loading:", pdf.name)

    loader = PyMuPDFLoader(str(pdf))
    documents.extend(loader.load())

if not documents:
    raise ValueError("No PDF documents found in data folder.")

print("Total pages:", len(documents))

# Split documents into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# Load embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Create vector database
db = Chroma(
    collection_name="university",
    embedding_function=embeddings,
    persist_directory=DB_PATH
)

# Remove previously indexed documents
existing_ids = db.get()["ids"]

if existing_ids:
    db.delete(ids=existing_ids)

# Store document chunks
db.add_documents(chunks)

print("Documents stored successfully!")
from langchain_ollama import OllamaEmbeddings

print("Loading embedding model...")

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vector = embeddings.embed_query("What is the dean's message?")

print("Embedding successful!")
print("Vector dimensions:", len(vector))

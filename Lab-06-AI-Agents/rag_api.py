from fastapi import FastAPI, Query
from rag_pipeline import retrieve_documents

app = FastAPI(
    title="University RAG API",
    version="1.0.0"
)


@app.get("/")
def home():

    return {
        "status": "running",
        "service": "University RAG API"
    }


@app.get("/search")
def search(
    query: str = Query(min_length=1, max_length=1000)
):

    results = retrieve_documents(
        query,
        top_k=4
    )

    return {
        "query": query,
        "total_results": len(results),
        "results": results
    }
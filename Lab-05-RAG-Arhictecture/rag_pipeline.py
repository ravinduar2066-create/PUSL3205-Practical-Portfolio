from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

# Load embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# Load vector database
db = Chroma(
    collection_name="university",
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Load LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


def ask_question(question):

    # Retrieve relevant documents
    docs = db.similarity_search(question, k=5)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    prompt = f"""
    You are a university AI assistant.

    Answer the question using only the provided context.

    If the answer is not available in the context,
    say "I could not find the answer in the documents."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    return response.content


if __name__ == "__main__":

    while True:

        question = input(
            "\nAsk a university question (or exit): "
        )

        if question.lower() == "exit":
            break

        answer = ask_question(question)

        print("\nAnswer:", answer)
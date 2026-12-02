import sqlite3
import re

from pathlib import Path
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from calculator_agent import calculator

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "memory.db"

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)
def initialize_database():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT UNIQUE NOT NULL,
                value TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        conn.commit()

    print("Memory database initialized successfully!")


initialize_database()
def save_memory(key, value):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO memory (key, value, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                created_at = excluded.created_at
        """, (
            key.lower(),
            value,
            datetime.now().isoformat()
        ))

        conn.commit()

    print(f"[MEMORY SAVED] {key}: {value}")
def extract_memory(query):

    patterns = {
        "name": r"my name is (.+)",
        "age": r"i am (\d+) years old",
        "university": r"i study at (.+)",
        "course": r"my course is (.+)",
        "favorite_color": r"my favorite color is (.+)",
        "location": r"i live in (.+)"
    }

    for key, pattern in patterns.items():

        match = re.fullmatch(
            pattern,
            query.strip().rstrip(".!"),
            re.IGNORECASE
        )

        if match:
            value = match.group(1).strip()
            save_memory(key, value)
@tool
def memory_search(query: str) -> str:
    """Search stored user information such as name,
    age, university, course, location or favorite color.
    """

    query = query.lower().strip()

    with sqlite3.connect(DB_PATH) as conn:

        records = conn.execute("""
            SELECT key, value
            FROM memory
            ORDER BY id
        """).fetchall()

    if not records:
        return "No information stored in memory."

    matches = []

    for key, value in records:

        readable_key = key.replace("_", " ")

        if (
            readable_key in query
            or query in readable_key
            or query in value.lower()
            or query == "all"
        ):
            matches.append(f"{key}: {value}")

    if not matches:
        return "No matching information found."

    return "\n".join(matches)
tools = [
    calculator,
    memory_search
]

llm_with_tools = llm.bind_tools(tools)

tool_map = {
    t.name: t for t in tools
}

conversation_history = []
def run_agent(query):

    # Save recognizable user information
    extract_memory(query)

    messages = [
        SystemMessage(
            content=(
                "You are an intelligent AI assistant "
                "with persistent memory. "
                "Use memory_search when asked about "
                "previously provided user information. "
                "Use the calculator tool for mathematics. "
                "Never invent personal information. "
                "If memory is unavailable, say you do not know."
            )
        )
    ]

    messages.extend(conversation_history[-10:])
    messages.append(HumanMessage(content=query))

    for _ in range(5):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:

            conversation_history.append(
                HumanMessage(content=query)
            )

            conversation_history.append(response)

            return response.content

        for call in response.tool_calls:

            name = call["name"]
            args = call["args"]

            print("\n[TOOL SELECTED]", name)
            print("[TOOL ARGUMENTS]", args)

            try:

                if name in tool_map:
                    result = tool_map[name].invoke(args)
                else:
                    result = "Unknown tool."

            except Exception as error:

                result = f"Tool error: {error}"

            print("[TOOL RESULT]", result)

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    return "Maximum tool calls reached."
if __name__ == "__main__":

    print("=" * 55)
    print("INTELLIGENT AI AGENT WITH MEMORY")
    print("Model: Llama 3.2 3B")
    print("Database: SQLite")
    print("Available Tools: 2")
    print("Type exit to stop")
    print("=" * 55)

    while True:

        query = input("\nYou: ")

        if query.lower().strip() == "exit":
            print("Agent stopped.")
            break

        try:

            answer = run_agent(query)

            print("\nAgent:", answer)

        except Exception as error:

            print("Error:", error)
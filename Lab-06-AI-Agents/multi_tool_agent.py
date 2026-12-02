
import subprocess
import platform
import psutil
import tempfile

from datetime import datetime
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.tools import tool, BaseTool
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage
)

from calculator_agent import calculator


BASE_DIR = Path(__file__).resolve().parent

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# TOOL 1: Calculator
# Imported from calculator_agent.py


# TOOL 2: Date and Time
@tool
def get_datetime() -> str:
    """Retrieve the current local date and time."""

    now = datetime.now()

    return (
        f"Date: {now.strftime('%Y-%m-%d')}\n"
        f"Day: {now.strftime('%A')}\n"
        f"Time: {now.strftime('%I:%M:%S %p')}"
    )


# TOOL 3: Open Notepad
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and display the provided text."""

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            encoding="utf-8",
            delete=False
        ) as file:
            file.write(text)
            filename = file.name

        subprocess.Popen(["notepad.exe", filename])

        return f"Opened Notepad with text: {text}"

    except Exception as error:
        return f"Error: {error}"


# TOOL 4: Search Files
@tool
def search_files(directory: str, pattern: str) -> str:
    """Search a directory recursively using a pattern such as *.pdf."""

    folder = Path(directory)

    if not folder.is_absolute():
        folder = BASE_DIR / folder

    if not folder.is_dir():
        return f"Directory not found: {folder}"

    try:
        files = sorted(
            str(file)
            for file in folder.rglob(pattern)
            if file.is_file()
        )

        if not files:
            return "No matching files found."

        result = (
            f"Found {len(files)} files:\n"
            + "\n".join(files[:50])
        )

        if len(files) > 50:
            result += "\nShowing only the first 50 files."

        return result

    except Exception as error:
        return f"Error: {error}"


# TOOL 5: Create File
@tool
def create_file(
    directory: str,
    filename: str,
    content: str
) -> str:
    """Create a new text file with the supplied content."""

    folder = Path(directory)

    if not folder.is_absolute():
        folder = BASE_DIR / folder

    if not folder.is_dir():
        return f"Directory does not exist: {folder}"

    if Path(filename).name != filename:
        return "Provide a filename without a directory."

    if not filename.lower().endswith(".txt"):
        return "Only text files are supported."

    file_path = folder / filename

    try:
        with file_path.open("x", encoding="utf-8") as file:
            file.write(content)

        return f"File created successfully: {file_path}"

    except FileExistsError:
        return "File already exists. No changes made."

    except Exception as error:
        return f"Error: {error}"


# TOOL 6: System Information
@tool
def get_system_info() -> str:
    """Retrieve computer operating system, CPU and memory information."""

    memory = psutil.virtual_memory()

    return (
        f"Operating System: {platform.system()}\n"
        f"OS Version: {platform.release()}\n"
        f"Processor: {platform.processor()}\n"
        f"Architecture: {platform.machine()}\n"
        f"Physical CPU Cores: {psutil.cpu_count(logical=False)}\n"
        f"Logical CPU Cores: {psutil.cpu_count(logical=True)}\n"
        f"Total RAM: {memory.total / (1024**3):.2f} GB\n"
        f"Available RAM: {memory.available / (1024**3):.2f} GB"
    )


# Register all six tools
raw_tools = [
    calculator,
    get_datetime,
    open_notepad,
    search_files,
    create_file,
    get_system_info
]

# Convert normal functions into LangChain tools
tools = [
    t if isinstance(t, BaseTool) else tool(t)
    for t in raw_tools
]

# Bind tools to Llama
llm_with_tools = llm.bind_tools(tools)

# Create tool mapping
tool_map = {
    t.name: t for t in tools
}


# Agent function
def run_agent(query):

    messages = [
        SystemMessage(
            content=(
                "You are an intelligent computer assistant. "
                "Use the appropriate registered tool. "
                "Never invent filenames or tool results. "
                "Use the requested directory and content. "
                "Do not perform unrequested actions. "
                "If a tool fails, report the actual error."
            )
        ),
        HumanMessage(content=query)
    ]

    for _ in range(5):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        if not response.tool_calls:
            return response.content

        results = []

        for call in response.tool_calls:

            name = call["name"]
            args = call["args"]

            print("\n[TOOL SELECTED]", name)
            print("[TOOL ARGUMENTS]", args)

            try:
                if name not in tool_map:
                    return f"Unknown tool: {name}"

                result = tool_map[name].invoke(args)

            except Exception as error:
                return f"Tool execution failed: {error}"

            print("[TOOL RESULT]", result)

            results.append(str(result))

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

        # Return actual tool results without hallucination
        if results:
            return "\n\n".join(results)

    return "Maximum tool calls reached."


# Main program
if __name__ == "__main__":

    print("=" * 55)
    print("INTELLIGENT MULTI-TOOL AI AGENT")
    print("Model: Llama 3.2 3B")
    print(f"Available Tools: {len(tools)}")

    print("\nRegistered Tools:")

    for i, t in enumerate(tools, start=1):
        print(f"  {i}. {t.name}")

    print("\nType exit to stop")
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

import sqlite3
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import create_agent

from rag_pipeline import ask_question


# ---------------- MEMORY DATABASE ----------------

MEMORY_DB = Path("../../Part_B/memory.db")


# ---------------- CALCULATOR TOOL ----------------

@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)

    except Exception as e:
        return f"Calculator error: {e}"


# ---------------- MEMORY SEARCH TOOL ----------------

@tool
def search_memory(query: str) -> str:
    """Search previously stored information from the SQLite memory database."""

    try:
        conn = sqlite3.connect(MEMORY_DB)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT information FROM memories WHERE information LIKE ?",
            (f"%{query}%",)
        )

        results = cursor.fetchall()
        conn.close()

        if results:
            return "\n".join(item[0] for item in results)

        return "No matching memories found."

    except Exception as e:
        return f"Memory search error: {e}"


# ---------------- RAG SEARCH TOOL ----------------

@tool
def university_knowledge_search(question: str) -> str:
    """Search the university knowledge base using the RAG pipeline."""

    try:
        answer, sources = ask_question(question)

        source_details = []

        for doc in sources:
            filename = doc.metadata.get("filename") or doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")

            source_details.append(
                f"Source: {filename}, Page: {page}"
            )

        source_text = "\n".join(source_details)

        return f"{answer}\n\n{source_text}"

    except Exception as e:
        return f"RAG search error: {e}"


# ---------------- AI AGENT ----------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [
    calculator,
    search_memory,
    university_knowledge_search
]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are a University AI Assistant.

    You have access to three tools:

    1. Calculator:
       Use this tool for mathematical calculations.

    2. Memory Search:
       Use this tool to retrieve previously stored user information.

    3. University Knowledge Search:
       Use this tool to answer questions about university information,
       courses, modules, academic details and university documents.

    Use the appropriate tool whenever necessary.

    Do not invent university information.
    Answer clearly and naturally.
    """
)


# ---------------- CHAT INTERFACE ----------------

print("=" * 50)
print("RAG POWERED AI AGENT")
print("=" * 50)
print("Available tools: Calculator, Memory Search, RAG Search")
print("Type 'exit' to stop.\n")


while True:

    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("Agent stopped.")
        break

    try:

        response = agent.invoke(
            {
                "messages": [
                    {"role": "user", "content": user_input}
                ]
            }
        )

        print("\nAgent:", response["messages"][-1].content)
        print()

    except Exception as e:

        print(f"\nAgent error: {e}\n")
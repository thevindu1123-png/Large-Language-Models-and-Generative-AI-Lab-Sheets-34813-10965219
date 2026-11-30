import sqlite3
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import create_agent

DATABASE_NAME = "memory.db"


# ---------------- DATABASE ----------------

def initialize_database():
    conn = sqlite3.connect(DATABASE_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            information TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


initialize_database()


# ---------------- MEMORY SAVE ----------------

@tool
def save_memory(information: str) -> str:
    """Save information into long-term memory."""

    conn = sqlite3.connect(DATABASE_NAME)

    conn.execute(
        "INSERT INTO memories (information, created_at) VALUES (?, ?)",
        (information, datetime.now().isoformat())
    )

    conn.commit()
    conn.close()

    return "Memory saved successfully."


# ---------------- MEMORY SEARCH ----------------

@tool
def search_memory(query: str) -> str:
    """Search information stored in long-term memory."""

    conn = sqlite3.connect(DATABASE_NAME)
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


# ---------------- CALCULATOR ----------------

@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)

    except Exception as e:
        return f"Calculator error: {e}"


# ---------------- AI AGENT ----------------

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

tools = [
    calculator,
    save_memory,
    search_memory
]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="""
    You are a helpful AI assistant with persistent memory.

    Rules:
    - Use save_memory to save useful user information.
    - Use search_memory to retrieve previously saved information.
    - Use calculator for mathematical calculations.
    - Do not claim to remember information unless it is retrieved.
    - Answer clearly and naturally.
    """
)


# ---------------- CHAT LOOP ----------------

print("=" * 50)
print("AI MEMORY AGENT")
print("=" * 50)
print("Available tools: Calculator, Memory Save, Memory Search")
print("Type 'exit' to stop.\n")


while True:

    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("Agent stopped.")
        break

    try:

        # SAVE NAME DIRECTLY
        if user_input.lower().startswith("my name is "):

            save_memory.invoke({
                "information": user_input
            })

            print("\nAgent: I've saved your name in my memory.\n")
            continue


        # SEARCH NAME DIRECTLY
        if "what is my name" in user_input.lower():

            memory_result = search_memory.invoke({
                "query": "My name is"
            })

            if memory_result != "No matching memories found.":

                # Display only the first matching record
                first_result = memory_result.splitlines()[0]

                if first_result.lower().startswith("my name is "):
                    name = first_result[11:].strip()

                else:
                    name = first_result.strip()

                print(f"\nAgent: Your name is {name}.\n")

            else:

                print("\nAgent: I don't know your name yet.\n")

            continue


        # NORMAL AI AGENT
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
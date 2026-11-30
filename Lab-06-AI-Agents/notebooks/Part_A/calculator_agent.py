
import subprocess
import time

import pyautogui
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import create_agent


@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression and display it in the Mac Calculator."""

    try:
        result = eval(expression, {"__builtins__": {}}, {})

        # Open macOS Calculator
        subprocess.Popen(["open", "-a", "Calculator"])
        time.sleep(2)

        # Type calculation into Calculator
        pyautogui.write(str(expression))
        pyautogui.press("enter")

        return f"Result: {result}"

    except Exception as e:
        return f"Calculation error: {e}"


# Initialize Ollama LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# Register calculator tool with the agent
tools = [calculator]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a helpful AI calculator assistant. "
        "Use the calculator tool whenever the user asks for a calculation. "
        "Give the final answer clearly."
    )
)

# Agent execution loop
print("Calculator Agent is ready!")
print("Type 'exit' to stop.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Agent stopped.")
        break

    response = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )

    print("\nAgent:", response["messages"][-1].content)
    print()

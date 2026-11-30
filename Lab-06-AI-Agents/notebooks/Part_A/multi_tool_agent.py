
import os
import platform
import subprocess
import time
from datetime import datetime

import pyautogui

from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import create_agent


# 1. Calculator Tool
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression."""

    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Calculation result: {result}"
    except Exception as e:
        return f"Calculator error: {e}"


# 2. Date and Time Tool
@tool
def get_datetime() -> str:
    """Get the current date and time."""

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# 3. TextEdit Tool
@tool
def open_textedit_and_write(text: str) -> str:
    """Open TextEdit and write the provided text."""

    try:
        subprocess.Popen(["open", "-a", "TextEdit"])
        time.sleep(3)
        pyautogui.write(text, interval=0.05)

        return "TextEdit opened and text written successfully."

    except Exception as e:
        return f"TextEdit error: {e}"


# 4. File Search Tool
@tool
def search_files(directory: str, extension: str) -> str:
    """Search for files with a specified extension in a directory."""

    try:
        directory = os.path.expanduser(directory)
        matches = []

        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.lower().endswith(extension.lower()):
                    matches.append(os.path.join(root, file))

        if matches:
            return "Files found:\n" + "\n".join(matches)

        return f"No {extension} files found in {directory}."

    except Exception as e:
        return f"File search error: {e}"


# 5. File Creation Tool
@tool
def create_text_file(directory: str, filename: str, content: str) -> str:
    """Create a text file with user-provided content."""

    try:
        directory = os.path.expanduser(directory)
        os.makedirs(directory, exist_ok=True)

        filepath = os.path.join(directory, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        return f"File created successfully: {filepath}"

    except Exception as e:
        return f"File creation error: {e}"


# 6. System Information Tool
@tool
def get_system_information() -> str:
    """Retrieve operating system, processor and memory information."""

    try:
        system = platform.system()
        version = platform.mac_ver()[0]
        processor = platform.processor()
        architecture = platform.machine()

        memory = subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"]
        ).decode().strip()

        memory_gb = round(int(memory) / (1024 ** 3), 2)

        return (
            f"Operating System: {system}\n"
            f"macOS Version: {version}\n"
            f"Processor: {processor}\n"
            f"Architecture: {architecture}\n"
            f"Memory: {memory_gb} GB"
        )

    except Exception as e:
        return f"System information error: {e}"


# Initialize LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# Register Tools
tools = [
    calculator,
    get_datetime,
    open_textedit_and_write,
    search_files,
    create_text_file,
    get_system_information
]


# Create Agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a helpful AI assistant with access to multiple tools. "
        "Use the appropriate tool to complete the user's request. "
        "Explain the results clearly."
    )
)


# Agent Execution Loop
print("=" * 40)
print("MULTI-TOOL AI AGENT")
print("=" * 40)
print("Available tools:")
print("Calculator, Date & Time, TextEdit,")
print("File Search, File Creation, System Information")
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

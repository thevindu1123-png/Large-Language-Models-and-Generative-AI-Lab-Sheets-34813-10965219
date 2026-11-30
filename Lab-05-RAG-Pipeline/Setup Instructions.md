# Setup Instructions – Advanced RAG
## University Knowledge Assistant

## 1. Requirements

- Python 3.10 or above
- Visual Studio Code
- Ollama
- Required Python packages

## 2. Install Ollama Models

Install Ollama and download the following models:

```bash
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Make sure Ollama is running before starting the application.

## 3. Set Up the Python Environment

Open the project folder in VS Code and open the terminal.

Create a virtual environment:

```bash
python3 -m venv rag_env
```

Activate it:

```bash
source rag_env/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## 4. Add the University Documents

Place the required university handbook PDF files inside the data folder.

## 5. Process the Documents

Run the ingestion script:

```bash
python ingest.py
```

This processes the PDF documents and stores the information in ChromaDB.

## 6. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to access the application.

## 7. Evaluate the System

To run the evaluation:

```bash
python evaluate.py
```

The evaluation results are saved in the generated evaluation files.

## 8. Notes

- Keep Ollama running while using the application.
- Ensure the required PDF documents are available in the data folder.
- The requirements.txt file contains the required Python dependencies.
- The chroma_db folder is used to store the vector database.
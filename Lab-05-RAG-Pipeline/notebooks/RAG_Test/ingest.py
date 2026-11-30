import os
import shutil
import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_FOLDER = "data/docs"
DB_FOLDER = "chroma_db"
BATCH_SIZE = 10


def ingest_documents():

    if not os.path.exists(DOCS_FOLDER):
        print("Documents folder not found.")
        return

    pdf_files = [
        file for file in os.listdir(DOCS_FOLDER)
        if file.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print("No PDF files found.")
        return

    documents = []

    for pdf_file in pdf_files:
        file_path = os.path.join(DOCS_FOLDER, pdf_file)
        print(f"Loading: {pdf_file}")

        with pymupdf.open(file_path) as pdf:
            for page_number, page in enumerate(pdf):
                page_text = page.get_text()

                if page_text.strip():
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": file_path,
                                "page": page_number
                            }
                        )
                    )

    if not documents:
        print("No readable text found in PDFs.")
        return

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    if os.path.exists(DB_FOLDER):
        shutil.rmtree(DB_FOLDER)

    vectorstore = Chroma(
        collection_name="university_documents",
        embedding_function=embeddings,
        persist_directory=DB_FOLDER
    )

    total_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        vectorstore.add_documents(batch)

        batch_number = (start // BATCH_SIZE) + 1
        print(f"Processed batch {batch_number}/{total_batches}")

    print("Documents successfully stored in ChromaDB!")


if __name__ == "__main__":
    ingest_documents()
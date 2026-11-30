
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

DB_FOLDER = "chroma_db"

def ask_question(question):

    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    vector_store = Chroma(
        collection_name="university_documents",
        persist_directory=DB_FOLDER,
        embedding_function=embeddings
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "No relevant information found.", []

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = ChatPromptTemplate.from_template("""
Answer using only the following context.

If the answer is not available in the context, say:
"I couldn't find the answer in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
""")

    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0
    )

    messages = prompt.format_messages(
        context=context,
        question=question
    )

    response = llm.invoke(messages)

    return response.content, retrieved_docs

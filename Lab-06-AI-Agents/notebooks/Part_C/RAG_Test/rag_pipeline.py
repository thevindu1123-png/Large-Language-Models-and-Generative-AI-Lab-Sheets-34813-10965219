
import os
import re
import math

from rank_bm25 import BM25Okapi
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# ---------------- CONFIGURATION ----------------

DB_FOLDER = "chroma_db"
COLLECTION_NAME = "university_documents"

RETRIEVAL_K = 5
RERANK_K = 5

LLM_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"


# ---------------- MODEL INITIALIZATION ----------------

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    model_kwargs={
        "num_predict": 180,
        "num_ctx": 4096
    }
)

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)


# ---------------- VECTOR DATABASE ----------------

def get_vector_store():
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=DB_FOLDER,
        embedding_function=embeddings
    )


# ---------------- QUERY EXPANSION ----------------

def expand_query(question):
    prompt = f"""
Generate two alternative search queries for this question.
Keep the original meaning, names and codes unchanged.
Do not answer the question.
Return only two queries, one per line.

Question: {question}
"""
    try:
        response = llm.invoke(prompt).content
        queries = [question]

        for line in response.splitlines():
            query = re.sub(
                r"^\s*(?:[-*]|\d+[.)])\s*", "", line
            ).strip().strip('"')

            if query and query.lower() not in [
                q.lower() for q in queries
            ]:
                queries.append(query)

        return queries[:3]

    except Exception as error:
        print("Query expansion error:", error)
        return [question]


# ---------------- CACHED BM25 DATA ----------------

_cached_documents = None
_cached_bm25 = None


def load_bm25_data():
    global _cached_documents, _cached_bm25

    if _cached_documents is not None and _cached_bm25 is not None:
        return _cached_documents, _cached_bm25

    vector_store = get_vector_store()

    data = vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for content, metadata in zip(
        data["documents"], data["metadatas"]
    ):
        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata=metadata or {}
                )
            )

    if not documents:
        return [], None

    tokenized_docs = [
        re.findall(r"\w+", doc.page_content.lower())
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_docs)

    _cached_documents = documents
    _cached_bm25 = bm25

    return documents, bm25


# ---------------- HYBRID RETRIEVAL ----------------

def hybrid_retrieval(question, k=RETRIEVAL_K):
    vector_store = get_vector_store()
    documents, bm25 = load_bm25_data()

    if not documents or bm25 is None:
        return []

    scores = {}
    doc_lookup = {}

    for query in expand_query(question):
        vector_docs = vector_store.similarity_search(
            query, k=k
        )

        for rank, doc in enumerate(vector_docs):
            key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", ""),
                doc.page_content
            )
            scores[key] = scores.get(key, 0) + (
                1 / (60 + rank + 1)
            )
            doc_lookup[key] = doc

        tokens = re.findall(r"\w+", query.lower())
        bm25_scores = bm25.get_scores(tokens)

        indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:k]

        for rank, index in enumerate(indices):
            doc = documents[index]
            key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", ""),
                doc.page_content
            )
            scores[key] = scores.get(key, 0) + (
                1 / (60 + rank + 1)
            )
            doc_lookup[key] = doc

    ranked_keys = sorted(
        scores, key=scores.get, reverse=True
    )

    return [
        doc_lookup[key]
        for key in ranked_keys[:10]
    ]


# ---------------- MULTI-HOP RETRIEVAL ----------------

def multi_hop_retrieval(question):
    first_results = hybrid_retrieval(question)

    if not first_results:
        return []

    evidence = "\n\n".join(
        doc.page_content[:700]
        for doc in first_results[:4]
    )

    prompt = f"""
Original question:
{question}

Retrieved evidence:
{evidence}

Generate one additional search query to find
related evidence needed to answer the original question.

Keep the original topic and names unchanged.
Do not answer the question.
Return only the search query.
"""

    try:
        followup_query = llm.invoke(prompt).content.strip()

        if followup_query:
            second_results = hybrid_retrieval(
                followup_query
            )
        else:
            second_results = []

    except Exception as error:
        print("Multi-hop retrieval error:", error)
        second_results = []

    combined = first_results + second_results

    unique = {}

    for doc in combined:
        key = (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", ""),
            doc.page_content
        )
        unique[key] = doc

    return list(unique.values())


# ---------------- RERANKING ----------------

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot / (norm_a * norm_b)


def rerank_documents(question, documents):
    if not documents:
        return []

    candidates = documents[:15]

    query_vector = embeddings.embed_query(question)

    document_vectors = embeddings.embed_documents(
        [doc.page_content for doc in candidates]
    )

    ranked = sorted(
        zip(candidates, document_vectors),
        key=lambda item: cosine_similarity(
            query_vector, item[1]
        ),
        reverse=True
    )

    return [
        doc for doc, vector in ranked[:RERANK_K]
    ]


# ---------------- CONTEXTUAL COMPRESSION ----------------

def compress_documents(question, documents):
    question_words = set(
        re.findall(r"\w+", question.lower())
    )

    stop_words = {
        "what", "which", "where", "when", "does",
        "the", "and", "are", "is", "for", "from",
        "with", "about", "show", "tell", "please",
        "how", "can", "you", "this", "that"
    }

    question_words -= stop_words
    compressed = []

    for doc in documents:
        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            doc.page_content
        )

        selected = []

        for sentence in sentences:
            sentence = sentence.strip()

            if len(sentence) < 15:
                continue

            words = set(
                re.findall(r"\w+", sentence.lower())
            )

            score = len(question_words.intersection(words))

            if score > 0:
                selected.append((score, sentence))

        selected.sort(
            key=lambda item: item[0],
            reverse=True
        )

        selected_text = "\n".join(
            sentence for score, sentence in selected[:8]
        )

        if selected_text:
            compressed.append((doc, selected_text))

    return compressed


# ---------------- SOURCE INFORMATION ----------------

def get_source_details(documents):
    sources = []
    seen = set()

    for doc in documents:
        filename = (
            doc.metadata.get("filename")
            or doc.metadata.get("source")
            or "Uploaded document"
        )

        page = doc.metadata.get("page")

        try:
            page = int(page) + 1 if page is not None else None
        except (ValueError, TypeError):
            page = None

        key = (filename, page)

        if key not in seen:
            seen.add(key)

            sources.append({
                "filename": filename,
                "page": page,
                "snippet": doc.page_content[:350]
            })

    return sources


# ---------------- ADVANCED RAG PIPELINE ----------------

def ask_question(question):
    global _cached_documents, _cached_bm25

    if not os.path.exists(DB_FOLDER):
        return (
            "Please upload and process a PDF first.",
            []
        )

    try:
        # Step 1: Multi-Hop and Hybrid Retrieval
        retrieved_docs = multi_hop_retrieval(question)

        if not retrieved_docs:
            return (
                "I couldn't find the answer in the uploaded documents.",
                []
            )

        # Step 2: Reranking
        reranked_docs = rerank_documents(
            question, retrieved_docs
        )

        # Step 3: Contextual Compression
        compressed_docs = compress_documents(
            question, reranked_docs
        )

        if not compressed_docs:
            return (
                "I couldn't find sufficient relevant information.",
                []
            )

        # Step 4: Prepare Context
        context = "\n\n".join(
            doc_text for doc, doc_text in compressed_docs
        )

        # Step 5: Generate Answer
        prompt = f"""
You are a University Knowledge Assistant.

Answer the question using ONLY the supplied document context.

Do not invent information.
Preserve exact names, module codes and details.
If the answer is unavailable, say:
"I couldn't find the answer in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""

        answer = llm.invoke(prompt).content.strip()

        source_docs = [
            doc for doc, text in compressed_docs
        ]

        return answer, source_docs

    except Exception as error:
        print("Advanced RAG Error:", error)

        return f"Error: {error}", []


# ---------------- TEST ----------------

if __name__ == "__main__":
    question = input("Enter your question: ")

    answer, sources = ask_question(question)

    print("\nANSWER:")
    print(answer)

    print("\nSOURCES:")

    for doc in sources:
        print(
            os.path.basename(
                doc.metadata.get("source", "Unknown")
            ),
            "- Page",
            doc.metadata.get("page", "Unknown")
        )

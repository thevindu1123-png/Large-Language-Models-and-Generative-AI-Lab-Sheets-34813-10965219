import os
import re
import json
import time
import csv
import pymupdf

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# ---------------- CONFIGURATION ----------------

DOCS_FOLDER = "data/docs"
DB_FOLDER = "chroma_db"

LLM_MODEL = "llama3.2:3b"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

QUESTIONS_PER_PDF = 5
TOP_K = 5


# ---------------- INITIALIZATION ----------------

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0
)

embeddings = OllamaEmbeddings(
    model=EMBEDDING_MODEL
)

vectorstore = Chroma(
    collection_name="university_documents",
    embedding_function=embeddings,
    persist_directory=DB_FOLDER
)


# ---------------- PDF LOADING ----------------

def load_pdf_pages():

    pdf_pages = {}

    if not os.path.exists(DOCS_FOLDER):
        raise FileNotFoundError("data/docs folder not found.")

    for filename in os.listdir(DOCS_FOLDER):

        if not filename.lower().endswith(".pdf"):
            continue

        filepath = os.path.join(DOCS_FOLDER, filename)

        pages = []

        print(f"Loading PDF: {filename}")

        with pymupdf.open(filepath) as pdf:

            for page_number, page in enumerate(pdf):

                text = page.get_text().strip()

                if len(text) > 100:

                    pages.append({
                        "page": page_number,
                        "text": text
                    })

        pdf_pages[filename] = pages

        print(f"Pages loaded: {len(pages)}")

    return pdf_pages


# ---------------- PAGE SELECTION ----------------

def select_pages(pages, limit=QUESTIONS_PER_PDF):

    if len(pages) <= limit:
        return pages

    indexes = [
        round(i * (len(pages) - 1) / (limit - 1))
        for i in range(limit)
    ]

    return [pages[i] for i in indexes]


# ---------------- QUESTION GENERATION ----------------

def parse_question_answer(response_text):

    question = ""
    answer = ""

    question_match = re.search(
        r"QUESTION\s*:\s*(.*?)(?=ANSWER\s*:|$)",
        response_text,
        re.IGNORECASE | re.DOTALL
    )

    answer_match = re.search(
        r"ANSWER\s*:\s*(.*)",
        response_text,
        re.IGNORECASE | re.DOTALL
    )

    if question_match:
        question = question_match.group(1).strip()

    if answer_match:
        answer = answer_match.group(1).strip()

    question = question.strip().strip('"').strip("'")
    answer = answer.strip().strip('"').strip("'")

    return question, answer


def generate_one_question(page_text):

    prompt = f"""
You are creating an evaluation question for a university RAG system.

Read the university handbook text below.

Create ONE clear question that can be answered directly
from the text.

Also provide its correct reference answer.

Do not create a general question.
Do not invent information.
Keep the question and answer concise.

Return exactly this format:

QUESTION: Write the question here

ANSWER: Write the correct answer here

HANDBOOK TEXT:
{page_text[:3500]}
"""

    for attempt in range(1, 4):

        try:

            response = llm.invoke(prompt)

            response_text = response.content

            if isinstance(response_text, list):
                response_text = " ".join(
                    str(item) for item in response_text
                )

            question, answer = parse_question_answer(
                str(response_text)
            )

            if question and answer:

                return question, answer

        except Exception as error:

            print(f"Generation attempt {attempt} failed: {error}")

    return None, None


def generate_questions():

    pdf_pages = load_pdf_pages()

    evaluation_questions = []

    for filename, pages in pdf_pages.items():

        print(f"\nGenerating questions from: {filename}")

        if not pages:
            print("No readable pages found.")
            continue

        selected_pages = select_pages(pages)

        generated_count = 0

        for page in selected_pages:

            if generated_count >= QUESTIONS_PER_PDF:
                break

            print(
                f"Generating question from page {page['page'] + 1}"
            )

            question, answer = generate_one_question(
                page["text"]
            )

            if not question or not answer:

                print("Question generation failed for this page.")
                continue

            evaluation_questions.append({

                "question": question,

                "reference_answer": answer,

                "relevant_pages": [page["page"]],

                "source_file": filename

            })

            generated_count += 1

            print(f"Question {generated_count} generated.")

        print(
            f"Completed {filename}: "
            f"{generated_count} questions"
        )

    if not evaluation_questions:

        raise ValueError(
            "No questions generated. Check Ollama and PDF files."
        )

    with open(
        "evaluation_questions.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation_questions,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"\nTotal questions generated: "
        f"{len(evaluation_questions)}"
    )

    return evaluation_questions


# ---------------- RETRIEVAL ----------------

def retrieve_documents(question, k=TOP_K):

    return vectorstore.similarity_search(
        question,
        k=k
    )


# ---------------- RECALL@5 ----------------

def calculate_recall_at_5(documents, question_data):

    relevant_pages = set(
        question_data["relevant_pages"]
    )

    source_file = question_data["source_file"]

    retrieved_pages = set()

    for document in documents:

        source = os.path.basename(
            document.metadata.get("source", "")
        )

        page = document.metadata.get("page")

        if source == source_file and page is not None:

            retrieved_pages.add(int(page))

    if not relevant_pages:
        return 0

    matched = relevant_pages.intersection(
        retrieved_pages
    )

    return len(matched) / len(relevant_pages)


# ---------------- MRR ----------------

def calculate_mrr(documents, question_data):

    relevant_pages = set(
        question_data["relevant_pages"]
    )

    source_file = question_data["source_file"]

    for rank, document in enumerate(documents, start=1):

        source = os.path.basename(
            document.metadata.get("source", "")
        )

        page = document.metadata.get("page")

        if (
            source == source_file
            and page is not None
            and int(page) in relevant_pages
        ):

            return 1 / rank

    return 0


# ---------------- ANSWER EVALUATION ----------------

def judge_answer(question, reference_answer, generated_answer):

    prompt = f"""
Evaluate the generated answer against the reference answer.

Question:
{question}

Reference answer:
{reference_answer}

Generated answer:
{generated_answer}

Scoring:
1 = Correct
0.5 = Partially correct
0 = Incorrect

The meaning must be correct.
Do not reward unrelated information.

Return only one number:
1, 0.5, or 0
"""

    try:

        response = llm.invoke(prompt)

        result = str(response.content).strip()

        match = re.search(
            r"(?<!\d)(0\.5|1(?:\.0)?|0)(?!\d)",
            result
        )

        if match:

            score = float(match.group(1))

            if score in [0, 0.5, 1]:
                return score

        return 0

    except Exception as error:

        print("Answer judging error:", error)

        return 0


# ---------------- BASELINE RAG ----------------

def run_baseline(question):

    documents = retrieve_documents(
        question,
        k=4
    )

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = f"""
Answer the question using ONLY the provided context.

If the answer is not available in the context,
say that the information is not available.

Context:
{context}

Question:
{question}

Answer:
"""

    start_time = time.time()

    response = llm.invoke(prompt)

    latency = time.time() - start_time

    return response.content, documents, latency


# ---------------- ADVANCED RAG ----------------

def run_advanced(question):

    from rag_pipeline import ask_question

    start_time = time.time()

    answer, documents = ask_question(question)

    latency = time.time() - start_time

    return answer, documents, latency


# ---------------- SYSTEM EVALUATION ----------------

def evaluate_system(questions):

    results = []

    for index, item in enumerate(questions, start=1):

        question = item["question"]

        reference_answer = item["reference_answer"]

        print(
            f"\nQuestion {index}/{len(questions)}"
        )

        print(question)

        # Baseline RAG

        baseline_answer, baseline_docs, baseline_latency = (
            run_baseline(question)
        )

        # Advanced RAG

        advanced_answer, advanced_docs, advanced_latency = (
            run_advanced(question)
        )

        # Recall

        baseline_recall = calculate_recall_at_5(
            baseline_docs,
            item
        )

        advanced_recall = calculate_recall_at_5(
            advanced_docs,
            item
        )

        # MRR

        baseline_mrr = calculate_mrr(
            baseline_docs,
            item
        )

        advanced_mrr = calculate_mrr(
            advanced_docs,
            item
        )

        # Correctness

        baseline_correctness = judge_answer(
            question,
            reference_answer,
            baseline_answer
        )

        advanced_correctness = judge_answer(
            question,
            reference_answer,
            advanced_answer
        )

        results.append({

            "Question": question,

            "Source": item["source_file"],

            "Reference Answer": reference_answer,

            "Baseline Answer": baseline_answer,

            "Advanced Answer": advanced_answer,

            "Baseline Recall@5": baseline_recall,

            "Advanced Recall@5": advanced_recall,

            "Baseline MRR": baseline_mrr,

            "Advanced MRR": advanced_mrr,

            "Baseline Correctness": baseline_correctness,

            "Advanced Correctness": advanced_correctness,

            "Baseline Latency": baseline_latency,

            "Advanced Latency": advanced_latency

        })

        print("Baseline evaluation completed.")
        print("Advanced evaluation completed.")

    return results


# ---------------- SAVE CSV RESULTS ----------------

def save_results(results):

    if not results:
        print("No results available.")
        return

    filename = "evaluation_results.csv"

    with open(
        filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    print(f"\nResults saved to {filename}")


# ---------------- SUMMARY ----------------

def print_summary(results):

    if not results:
        return

    metrics = [

        "Baseline Recall@5",

        "Advanced Recall@5",

        "Baseline MRR",

        "Advanced MRR",

        "Baseline Correctness",

        "Advanced Correctness",

        "Baseline Latency",

        "Advanced Latency"

    ]

    print("\n========== EVALUATION SUMMARY ==========")

    for metric in metrics:

        average = sum(
            row[metric] for row in results
        ) / len(results)

        print(f"{metric}: {average:.3f}")

    print("=========================================")


# ---------------- MAIN ----------------

def main():

    print("Starting RAG Evaluation...")

    questions = generate_questions()

    results = evaluate_system(questions)

    save_results(results)

    print_summary(results)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":

    main()
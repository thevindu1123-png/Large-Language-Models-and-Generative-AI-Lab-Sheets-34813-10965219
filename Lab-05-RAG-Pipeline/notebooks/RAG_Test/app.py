
import os
import streamlit as st
import rag_pipeline
from ingest import ingest_documents

DOCS_FOLDER = "data/docs"

os.makedirs(DOCS_FOLDER, exist_ok=True)

st.set_page_config(
    page_title="University AI Assistant",
    page_icon="🎓",
    layout="wide"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Main heading
st.markdown(
    """
    <h1 style="text-align:center;">🎓 University AI Assistant</h1>
    <p style="text-align:center; color:gray;">
        Ask questions based on university documents
    </p>
    """,
    unsafe_allow_html=True
)

# Sidebar - PDF upload
with st.sidebar:
    st.header("📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):
        if uploaded_files:
            try:
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(
                        DOCS_FOLDER,
                        uploaded_file.name
                    )

                    with open(file_path, "wb") as file:
                        file.write(uploaded_file.getbuffer())

                st.success("PDF uploaded successfully!")

                with st.spinner("Processing documents..."):
                    ingest_documents()

                    # Refresh BM25 cache after ingestion
                    rag_pipeline._cached_documents = None
                    rag_pipeline._cached_bm25 = None

                st.success("Documents processed successfully!")

            except Exception as e:
                st.error(f"Processing error: {e}")
        else:
            st.warning("Please upload PDF files first.")

    st.divider()

    st.subheader("Uploaded Documents")

    pdf_files = [
        file for file in os.listdir(DOCS_FOLDER)
        if file.lower().endswith(".pdf")
    ]

    if pdf_files:
        for pdf in pdf_files:
            st.write(f"📄 {pdf}")
    else:
        st.info("No documents uploaded yet.")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Display previous chat messages
st.markdown("---")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View Sources"):
                for source in message["sources"]:
                    page = source.metadata.get("page")

                    page_number = (
                        page + 1 if isinstance(page, int)
                        else "Unknown"
                    )

                    filename = os.path.basename(
                        source.metadata.get("source", "Unknown")
                    )

                    st.write(f"📄 {filename} — Page {page_number}")

# Chat input
question = st.chat_input("Ask your university question...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Finding your answer..."):
            try:
                answer, sources = rag_pipeline.ask_question(question)

                st.markdown(answer)

                if sources:
                    with st.expander("View Sources"):
                        for source in sources:
                            page = source.metadata.get("page")

                            page_number = (
                                page + 1 if isinstance(page, int)
                                else "Unknown"
                            )

                            filename = os.path.basename(
                                source.metadata.get("source", "Unknown")
                            )

                            st.write(
                                f"📄 {filename} — Page {page_number}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                error_message = f"Error: {e}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })

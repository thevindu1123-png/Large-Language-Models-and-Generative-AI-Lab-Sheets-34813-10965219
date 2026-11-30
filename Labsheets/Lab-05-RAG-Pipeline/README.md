# Lab Sheet 5 – Project Summary Report

**Project Title:** From Naive RAG to Intelligent University Knowledge Retrieval  
**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Group:** Group 1 – Hybrid Retrieval and Reranking

## 1. Introduction

This project aimed to further develop a simple Retrieval-Augmented Generation (RAG) application that can be used to answer queries about university handbook PDFs. Improvements were made to the retrieval and generation functions.

## 2. Implementation

Python, LangChain, ChromaDB, Ollama and Streamlit were used to create the improved RAG application.

The system includes the following techniques:

- Query Expansion
- BM25 Keyword Retrieval
- Vector Similarity Retrieval
- Reciprocal Rank Fusion (RRF)
- Multi-hop Retrieval
- Embedding-based Reranking
- Contextual Compression

Users can upload, analyse and query university PDFs via the web. Alongside this, the web interface can reference the name and page number of the source documents when providing answers to queries.

## 3. Evaluation

Evaluation was performed on 10 automatically produced queries relating to the university handbook PDFs. The base and advanced RAG applications were assessed using the metrics: Recall@5, Mean Reciprocal Rank (MRR), accuracy and mean response time.

## 4. Results

The evaluation produced the following average results:

| Metric | Baseline RAG | Advanced RAG |
|---|---:|---:|
| Recall@5 | 0.900 | 0.900 |
| MRR | 0.767 | 0.767 |
| Answer Correctness | 0.550 | 0.450 |
| Average Latency | 1.778s | 4.283s |

Both applications attained equivalent retrieval results. However, the advanced RAG application exhibited reduced accuracy and increased response time in the evaluation.

## 5. Conclusion

This project successfully designed and created an advanced RAG powered ‘University AI Assistant’. It can analyse university PDFs and then respond to queries, whilst referencing sources.

Whilst the advanced application failed to surpass the base application in the initial evaluation, valuable hands-on knowledge was gained regarding the design, implementation and evaluation of sophisticated RAG structures.
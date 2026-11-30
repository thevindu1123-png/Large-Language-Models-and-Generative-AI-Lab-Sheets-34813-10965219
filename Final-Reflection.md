# Laboratory Sheets 1–6 – Overall Summary Report

## Introduction

A series of lab sheets were undertaken to investigate several areas within Artificial Intelligence and Machine Learning including Natural Language Processing, Large Language Models and Transformer models and also Retrieval Augmented Generation (RAG) and AI agents. Within these, I was able to practically develop, train and assess various AI applications and systems.

## Lab Sheet 1 – Traditional Machine Learning – Sentiment Analysis

This Lab Sheet examined ways in which traditional machine learning could be used for sentiment analysis. The labelled ‘Sentiment’ dataset was utilised to determine whether statements were either positive or negative. Text was processed using lower casing, and by removing unimportant characters, punctuation and whitespace.

A Bag of Words model was produced using the CountVectorizer and a Logistic Regression model was then trained. This was assessed utilising metrics of accuracy, precision, recall and F1 score. Furthermore, the trained model could be used to ascertain the sentiment of previously unseen statements.

## Lab Sheet 2 – Student Budgeting Application – Pocket Path

This Lab Sheet involved designing a student budgeting application (Pocket Path). During this process, an LLM acted as a co-developer to aid in application design. The application was devised to allow students to effectively monitor, regulate and comprehend their expenditure.

Alongside the ability to design a student’s monthly budget, the application can track expenditure and manage subscriptions. Furthermore, it can determine how much a student is financially able to spend on a daily basis as well as what budget balance they have. Further functionality includes expenditure information, category-wise expenditure summation and budget notifications.

## Lab Sheet 3 – Designing a Small Character-based Transformer Model

Lab Sheet 3 investigated the design of a basic character-based Transformer model. The TinyStories dataset was accessed via Hugging Face and text was processed and a vocabulary was established.

Character level tokenisation and sequentialisation was then performed and a TinyTransformer model was designed incorporating token and positional embeddings alongside a causal attention mask. The model comprised of Transformer encoder blocks, normalisation layers and a linear final layer.

The model was then trained and assessed based on training and validation loss. It was further assessed based on both validation loss and perplexity. Prompt-based story generation was also completed. Training hyperparameters were further explored and then the trained model was stored. An optional task also included the design of a Gradio chat interface.

## Lab Sheet 4 – Low-Rank Adaptation (LoRA) – Language Model Refinement

Lab Sheet 4 investigated methods for fine-tuning a small instructed Large Language Model for a computer shop environment, with the aid of Low-Rank Adaptation (LoRA).

Appropriate libraries were first installed. Subsequently, access to a GPU was confirmed and the Qwen/Qwen2.5-0.5B-Instruct model together with its corresponding tokenizer were accessed. Finally, a dataset of thirty computer shop question and answer sets was established.

LoRA was set up using the PEFT library. Supervised fine-tuning was then executed using TRL’s SFTTrainer. Both the original and fine-tuned models were assessed by querying them in the same manner and so comparing their outputs.

## Lab Sheet 5 – From Basic RAG to Smart University Information Assistant

This Lab Sheet involved refining a university information assistant, utilising enhanced Retrieval-Augmented Generation (RAG) technology. Python, LangChain, ChromaDB, Ollama and Streamlit were used during application production.

Query expansion, BM25 keyword search, vector similarity search, Reciprocal Rank Fusion (RRF), multi hop search, embedding re-ranking and context compression were all embedded into the application.

PDF versions of university handbooks were analysed and then employed to provide users with answers to their queries, including relevant source identification. Both basic and enhanced RAG assistants were assessed in terms of Recall@5, Mean Reciprocal Rank (MRR), answer accuracy and average query response duration.

Whilst both assistants produced comparable results in relation to information retrieval, the enhanced assistant initially demonstrated reduced accuracy and increased query response duration.

## Lab Sheet 6 – Developing an AI Agent – Integrating Tools

Lab Sheet 6 concerned the design of AI agents which can utilise tools, memory and RAG. In addition, external integration was also explored.

### Part A

Part A explored the design of an AI agent; here Ollama and the llama3.2:3b model were utilised together with a calculator tool.

### Part B

Part B involved employing SQLite to enable an AI agent to have memory which enabled it to store and access user related information.

### Part C

Part C analysed the design of an AI agent with RAG functionality. Again, the pre-established RAG system was used. This agent could utilise calculator, memory and RAG search tools.

### Part D

Part D involved the design of a Google Calendar AI agent. Python and Ollama were used in this instance. Firstly, Google Calendar API authorisation was set up. The agent could then analyse a calendar and establish new events.

### Part E

Lastly, in Part E, n8n was installed using Docker. An automated workflow was then designed. This comprised of a manually activated node, an Edit Fields node and an AI Agent node. The agent was linked to an Ollama Chat Model, Simple Memory, Calculator and Wikipedia tool.

## Conclusion

I was able to practically engage with and investigate numerous Artificial Intelligence and Machine Learning areas through undertaking the lab sheets. These included traditional machine learning, sentiment analysis, LLM assisted application design, Transformer model design, LoRA facilitated model fine-tuning, enhanced RAG and AI agents capable of accessing tools.

Throughout the lab sheets, my understanding of data processing, model training and assessment, text generation, model refinement, information searching, memory, tool and API integration and automation was enhanced. Collectively, the labs enabled me to progressively comprehend how differing Artificial Intelligence technology can be both utilised and integrated to practically design Artificial Intelligence applications.
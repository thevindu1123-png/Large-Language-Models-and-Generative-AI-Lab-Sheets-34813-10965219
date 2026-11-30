# Lab Sheet 6 – Summary Report

## Building a Tool-Using AI Agent with Ollama

This laboratory sheet investigated the design of an AI agent which can utilise tools. In addition, methods of providing AI agents with memory along with techniques for obtaining knowledge via RAG were studied. Furthermore, an AI agent was designed to interact with Google Calendar and n8n was used to automate processes.

## Part A

An AI agent was designed and implemented using Ollama and the ‘llama3.2:3b’ model. A calculator tool was then utilised by the agent so that it could automatically conduct calculations. This highlighted the potential for AI agents to utilise tools.

## Part B

SQLite was used in order to enable an AI agent to have memory. In addition, a search function for an agent’s memory was designed so that user data could be obtained. Hence, an AI agent was able to recall past information and so respond to users in a more informed and context sensitive manner.

## Part C

A RAG-enabled AI agent was then designed. The previously designed Retrieval-Augmented Generation (RAG) system was utilised. The AI agent had access to a range of tools including a calculator, memory search and RAG search tool. Consequently, an AI agent was able to calculate data, search its memory and also query the university knowledge base to answer questions.

## Part D

A Google Calendar AI agent was then designed in Python and using Ollama. Firstly, authentication was set up with the Google Calendar API in order for the agent to be able to interact with Google Calendar. An AI agent was then designed so that it could analyse a user’s day and establish new calendar events according to user needs.

The AI agent was run and asked to analyse today’s diary and to then add an event to a user’s calendar. The agent was able to analyse a user’s diary and identify that there were no events planned for today. It was also successful in adding an event to a user’s calendar. This illustrated that AI agents can effectively utilise API authentication to interact with external platforms and subsequently automate processes associated with them.

## Part E

n8n was then installed and set up on a local machine using Docker. An automated process was designed comprising of a manually initiated node, an Edit Fields node and an AI Agent node. The AI Agent node was linked to an Ollama Chat Model, alongside Simple Memory and various tools including Calculator and Wikipedia.

The automated process was successfully run. This highlighted the capability of an AI agent to be combined with multiple tools and to be utilised in an automated process.

## Conclusion

Throughout this laboratory sheet, I was able to practically develop AI agents that utilise tools and Ollama. I learnt how to utilise tools, embed memory within an AI agent (using SQLite), link RAG systems, interface with Google Calendar and automate processes using n8n. Therefore, my comprehension of AI agents, tool utilisation, API authentication, memory and process automation was enhanced.
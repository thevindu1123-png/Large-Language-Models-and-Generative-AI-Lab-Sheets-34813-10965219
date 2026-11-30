# LAB SHEET 4 - Summary Report

## 1. Introduction

This lab sheet aims to fine-tune a small instruction-tuned Large Language Model (LLM) on a specific domain using Low-Rank Adaptation (LoRA). A question-and-answer dataset of computer shop was created and applied to a supervised fine-tuning workflow. The activity also entailed running the original model and the improved model on the common questions.

## 2. Objectives

- Install LLM Fine Tuning Libraries.
- Check the availability and specifications of the GPU.
- Load a small, causally-focused language model and its tokenizer.
- Make a set of at least 30 questions and answers specific to the topic.
- Use the PEFT library to set up LoRA.
- Fine-tune the model in the TRL SFTTrainer.
- Test the original and fine-tuned models using the same questions.

## 3. Tools and Technologies

This practical was done in Google Colab and Python. PyTorch, Transformers, Datasets, PEFT, TRL, Accelerate and BitsAndBytes are the primary libraries and tools used.

## 4. Summary of Activities

### Q1 – Installing Required Libraries

Installed python libraries to load models, prepare datasets, load LoRA, and Supervised Fine Tuning.

### Q2 – Checking GPU Availability

Tested for the availability of a GPU, its type and memory using used PyTorch. The GPU is used to accelerate training of models of the calculations.

### Q3 – Selecting and Loading the Model

Imported the Qwen/Qwen2.5-0.5B-Instruct model and populated its tokenizer with transformers library.

### Q4 – Preparing the Dataset

Produced a set of 30 question-answer pairs for a computer-shop. Questions included: products, laptop brands, repairs, technical assistance, accessories, and store information.

### Q5 – Configuring LoRA

Set up the Low-Rank Adaptation with the PEFT library, and deployed it to the pre-trained model. This way the number of parameters to be adjusted is reduced, rather than all the parameters of the model.

### Q6 – Fine-Tuning the Model

Created supervised fine-tuning process with TRL's SFTTrainer and fine-tuned the model with prepared computer-shop dataset.

### Q7 – Testing the Models

Examined the model responses to the same questions comparing the original model and the fine-tuned model to see how the model responses were fine-tuned.

## 5. Conclusion

In this lab, students will get hands-on experience with fine-tuning a pre-trained language model with LoRA. The activities encompassed the entire workflow, from setup of the necessary libraries, to creating a domain-specific dataset, setting up LoRA, training the model, and testing the responses. Overall, the practical helped develop the understanding of parameter-efficient fine-tuning and how to apply it to customize an LLM to a specific domain.
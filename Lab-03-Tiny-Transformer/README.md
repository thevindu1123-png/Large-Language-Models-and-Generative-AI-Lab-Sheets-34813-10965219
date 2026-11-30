# LAB SHEET 3 - Summary Report

## Creating a Tiny Transformer Language Model

This lab is a hands-on experience in building a small Transformer model with TinyStories. The primary task was to train the story generator model, build the model and evaluate it, and generate stories with it.

## Q1 – Load the Dataset

Load the dataset of roneneldan/tinyStories from Hugging Face. Navigated through the dataset and reviewed sample stories, story length and the structure of the dataset.

## Q2 – Preprocess the Text

Chose 5,000 stories and merged their text. Created a character-to-integer and integer-to-character dictionary, and unique characters to make the vocabulary.

## Q3 – Prepare Training Data

Transformed text to integer tokens and generated input sequences and the output sequences. The sequences were shifted one character to each of them and then the model was trained to predict the next character.

## Q4 – Build the Transformer Architecture

Created a TinyTransformer model using PyTorch. The model consists of token embeddings, positional embeddings, a causal attention mask, Transformer encoder layers, layer normalization, and a linear output layer.

## Q5 – Initialize the Model

Initializes and specifies the computing device (GPU or CPU) available. Set Loss function to be configured as CrossEntropyLoss and Optimizer to be AdamW.

## Q6 – Train the Model.

Created batches with TensorDataset and DataLoader. Trained the model using backpropagation and optimizer updates. The loss of training decreased from 2.3555 to 1.5629 in the first epoch to the second epoch.

## Q7 – Monitor Training

Constructed and plotted the loss curve of training and validation loss over epochs to see how the model was learning.

## Q8 – Evaluate the Model

Evaluated the trained model using validation data. Calculated validation loss and perplexity to assess next-character prediction performance.

## Q9 – Generate Stories

Applied the prompt 'Once upon a time' to create text. The model predictively generated the story by repeatedly predicting and sampling the next character.

## Q10 – Experience with Model Settings

Increased the number of epochs for training the model (one additional experiment epoch). Compared the training losses and generated text from the original and the experimental.

## Q11 – Save the Trained Model

Stored the trained model parameters in a .pth file, and saved the model configuration in a JSON file for future use.

## Optional Task – Build a Chat Window Using Gradio

Installed Gradio and made a ChatInterface for the trained TinyTransformer model. Users can type the story prompt in a chat window, and the interface can call the story generation function to get generated text. The interface was made available for testing with Gradio.

## Conclusion

This lab focuses on building a small character-level Transformer language model, using PyTorch and TinyStories. The hands-on tasks included loading the datasets, preprocessing data, preparing training data, building the model, training it, monitoring and evaluating it, creating the story, experimenting with training options, and saving the trained model. A Gradio chat interface was also developed for the easy entry of prompt and generation of story. This lab was overall an introduction to the process of creating and utilizing a small language model.
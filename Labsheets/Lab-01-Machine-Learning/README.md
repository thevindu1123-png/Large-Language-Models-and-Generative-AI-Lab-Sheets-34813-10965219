# Lab Sheet 1 – Summary

- **Topic:** Sentiment Analysis Using Traditional Machine Learning
- **Objective:** To practice basic Natural Language Processing (NLP) tasks with text preprocessing, Bag of Words (BOW), and a machine learning model.

## Summary

The Sentiment Labelled Sentences dataset was downloaded and loaded in Python in this lab. The data comprises sentences classified as positive (1) or negative (0). Text was lowercased, unnecessary characters and punctuation were removed, and extra spaces were removed using basic text preprocessing methods. A clean-text column was created and compared with the original sentences.

Then, positive and negative examples were explored, and common words were identified. The dataset was split into training and testing sets. CountVectorizer was used to create a Bag of Words (BOW) representation, and Logistic Regression was trained using the training data.

Finally, accuracy, precision, recall, and F1-score were used to evaluate the model. The trained model was also evaluated with new sentences to determine whether they were positive or negative.

## Main Tasks Completed

1. Download and load the sentiment dataset.
2. Preprocess the text and create a clean-text column.
3. Explore positive and negative sentences and frequent words.
4. Split the dataset into training and testing sets.
5. Create a Bag of Words (BOW) representation.
6. Train a Logistic Regression machine learning model.
7. Evaluate model performance using standard classification metrics.
8. Test the model with new sentences.

## Conclusion

This lab illustrated a simple sentiment analysis process using classic machine learning. It also provided hands-on experience and understanding of text preprocessing, feature extraction, model training, model evaluation, and sentiment prediction from new text.
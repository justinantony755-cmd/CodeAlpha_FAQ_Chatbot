
# FAQ Chatbot Using Python and NLP

## Project Overview

This project is a Frequently Asked Questions (FAQ)
Chatbot developed using Python and Natural Language
Processing (NLP).

The chatbot accepts user questions and identifies
the most similar question from a predefined FAQ dataset.
It then displays the corresponding answer.

## Technologies Used

- Python
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- JSON

## Features

- Text preprocessing
- Tokenization
- Stopword removal
- FAQ dataset
- Similarity matching
- Automatic chatbot responses
- Interactive command-line interface

## Project Structure

CodeAlpha_FAQ_Chatbot/
|
|-- chatbot.py
|-- faqs.json
|-- requirements.txt
|-- README.md
|-- .gitignore

## Installation

Install the required libraries:

python -m pip install -r requirements.txt

## Run the Project

python chatbot.py

## How It Works

1. User enters a question.
2. NLP preprocessing cleans the question.
3. TF-IDF converts text into numerical vectors.
4. Cosine similarity compares the question
   with stored FAQ questions.
5. The chatbot returns the most relevant answer.

## Author

Justin Antony

## Internship

CodeAlpha Python Development Internship

## Project Task

 FAQ Chatbot

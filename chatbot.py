
import json
import re
import math
from pathlib import Path
from collections import Counter


# Common words to remove
STOP_WORDS = {
    "is", "am", "are", "the", "a", "an",
    "what", "how", "can", "i", "my", "do",
    "does", "for", "to", "of", "in", "on",
    "and", "me", "please", "you", "your",
    "when", "where", "will", "be"
}


# Text preprocessing
def preprocess(text):
    text = text.lower()

    tokens = re.findall(r"[a-z0-9]+", text)

    cleaned_tokens = [
        word for word in tokens
        if word not in STOP_WORDS
    ]

    return cleaned_tokens


# Load FAQ data
def load_faqs():
    file_path = Path(__file__).parent / "faqs.json"

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Calculate TF-IDF
def calculate_tfidf(documents):

    total_documents = len(documents)

    document_frequency = Counter()

    for document in documents:
        document_frequency.update(set(document))

    vectors = []

    for document in documents:

        word_counts = Counter(document)
        vector = {}

        for word, count in word_counts.items():

            tf = count / len(document) if document else 0

            idf = math.log(
                (1 + total_documents) /
                (1 + document_frequency[word])
            ) + 1

            vector[word] = tf * idf

        vectors.append(vector)

    return vectors


# Calculate cosine similarity
def cosine_similarity(vector1, vector2):

    common_words = set(vector1) | set(vector2)

    dot_product = sum(
        vector1.get(word, 0) * vector2.get(word, 0)
        for word in common_words
    )

    magnitude1 = math.sqrt(
        sum(value ** 2 for value in vector1.values())
    )

    magnitude2 = math.sqrt(
        sum(value ** 2 for value in vector2.values())
    )

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / (magnitude1 * magnitude2)


# Prepare chatbot
def create_chatbot(faqs):

    questions = [
        preprocess(faq["question"])
        for faq in faqs
    ]

    faq_vectors = calculate_tfidf(questions)

    return faq_vectors


# Find the best answer
def get_response(question, faqs, faq_vectors):

    tokens = preprocess(question)

    if not tokens:
        return "Please enter a valid question."

    user_vector = calculate_tfidf([tokens])[0]

    scores = [
        cosine_similarity(user_vector, faq_vector)
        for faq_vector in faq_vectors
    ]

    best_index = scores.index(max(scores))
    best_score = scores[best_index]

    if best_score < 0.15:
        return "Sorry, I couldn't understand. Please try another question."

    return (
    f"Match Score: {best_score:.2f}\n"
    f"Answer: {faqs[best_index]['answer']}"
)


# Main chatbot
def main():

    print("=" * 45)
    print("       COLLEGE FAQ CHATBOT")
    print("=" * 45)

    faqs = load_faqs()

    if not faqs:
        print("No FAQs found.")
        return

    faq_vectors = create_chatbot(faqs)

    print("\nWelcome to College FAQ Chatbot!")
    print("Ask your college-related questions.")
    print("Type exit to close the chatbot.")

    while True:

        question = input("\nYou: ")

        if question.lower().strip() in ["exit", "quit", "bye"]:
            print("Bot: Thank you for using the chatbot!")
            break

        answer = get_response(
            question,
            faqs,
            faq_vectors
        )

        print("Bot:", answer)


if __name__ == "__main__":
    main()

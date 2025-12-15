import pandas as pd
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Download required NLP data
nltk.download('punkt')

# Training data
data = {
    "text": [
        "I love this product",
        "This is amazing",
        "I am very happy",
        "I hate this",
        "This is terrible",
        "I am very sad",
        "It is okay",
        "Nothing special",
        "Average experience"
    ],
    "sentiment": [
        "Positive",
        "Positive",
        "Positive",
        "Negative",
        "Negative",
        "Negative",
        "Neutral",
        "Neutral",
        "Neutral"
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])

# Labels
y = df["sentiment"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# User input
while True:
    user_input = input("\nEnter a sentence (or type 'exit'): ")
    if user_input.lower() == "exit":
        print("Exiting program...")
        break

    input_vector = vectorizer.transform([user_input])
    prediction = model.predict(input_vector)

    print("Sentiment:", prediction[0])

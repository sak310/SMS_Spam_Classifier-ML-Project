from flask import Flask, render_template, request
import pickle
import string
import nltk
import os
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK resources (only first time)
nltk.download('punkt')
nltk.download('stopwords')

# Initialize Flask app
app = Flask(__name__)

# Get base directory (IMPORTANT FIX)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and vectorizer safely
model_path = os.path.join(BASE_DIR, "spam_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

# Initialize stemmer
ps = PorterStemmer()

# Text preprocessing function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    # Keep only alphanumeric words
    text = [word for word in text if word.isalnum()]

    # Remove stopwords
    text = [word for word in text if word not in stopwords.words('english')]

    # Apply stemming
    text = [ps.stem(word) for word in text]

    return " ".join(text)


# Home route
@app.route("/")
def home():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    message = request.form["message"]

    # Transform text
    transformed_message = transform_text(message)

    # Vectorize
    vector_input = vectorizer.transform([transformed_message])

    # Predict
    result = model.predict(vector_input)[0]

    if result == 1:
        prediction = "Spam 🚨"
    else:
        prediction = "Not Spam ✅"

    return render_template("index.html", prediction=prediction)


# Run app
if __name__ == "__main__":
    app.run(debug=True)
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import re

app = Flask(__name__)

# Sample training data for educational prototype
news_data = [
    "Government announces new education policy for schools",
    "Scientists publish research on climate change",
    "Central bank releases official financial report",
    "University announces admission dates for students",
    "Government launches new healthcare scheme",
    "Researchers discover new technology",
    "Official report confirms economic growth",

    "You will become rich overnight click here now",
    "Secret miracle cure doctors don't want you to know",
    "Celebrity secretly announces shocking fake news",
    "Earn millions instantly without doing anything",
    "Shocking secret hidden from the entire world",
    "Forward this message to everyone immediately",
    "Miracle medicine cures every disease instantly"
]

labels = [
    "REAL", "REAL", "REAL", "REAL",
    "REAL", "REAL", "REAL",
    "FAKE", "FAKE", "FAKE",
    "FAKE", "FAKE", "FAKE", "FAKE"
]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(news_data, labels)

history = []


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    data = request.get_json()

    text = data.get("news", "").strip()

    if len(text) < 20:
        return jsonify({
            "error": "Please enter at least 20 characters."
        }), 400

    prediction = model.predict([text])[0]

    probabilities = model.predict_proba([text])[0]

    confidence = round(max(probabilities) * 100, 2)

    suspicious_words = [
        "shocking", "miracle", "secret",
        "overnight", "instantly", "free",
        "guaranteed", "forward", "click here"
    ]

    found_words = [
        word for word in suspicious_words
        if re.search(r"\b" + re.escape(word) + r"\b", text, re.I)
    ]

    result = {
        "prediction": prediction,
        "confidence": confidence,
        "suspicious_words": found_words,
        "analysis": (
            "The model classified this text as likely real."
            if prediction == "REAL"
            else "The model classified this text as potentially misleading."
        )
    }

    history.insert(0, {
        "news": text[:100],
        "prediction": prediction
    })

    del history[20:]

    return jsonify(result)


@app.route("/history")
def get_history():
    return jsonify(history)


if __name__ == "__main__":
    app.run(debug=True)
from flask import Flask, render_template, request, jsonify
import pickle
import json
import random
import numpy as np
import os

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_FILE = "bingham_intent_model.pkl"
INTENTS_FILE = "intents.json"
CONFIDENCE_THRESHOLD = 0.2  # Adjusted as per your request

# --- LOAD RESOURCES ---
vectorizer = None
model = None
intents = {"intents": []}

# 1. Load the Scikit-Learn model and vectorizer
if os.path.exists(MODEL_FILE):
    try:
        with open(MODEL_FILE, "rb") as f:
            vectorizer, model = pickle.load(f)
        print(f"SUCCESS: Loaded {MODEL_FILE}")
    except Exception as e:
        print(f"ERROR: Failed to load model. {e}")
else:
    print(f"ERROR: {MODEL_FILE} not found. Chat features will not work.")

# 2. Load intents
if os.path.exists(INTENTS_FILE):
    try:
        with open(INTENTS_FILE, "r",encoding="utf-8") as f:
            intents = json.load(f)
        print(f"SUCCESS: Loaded {INTENTS_FILE}")
    except Exception as e:
        print(f"ERROR: Failed to load intents. {e}")
else:
    print(f"ERROR: {INTENTS_FILE} not found.")

# --- ROUTES ---

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    # safety check if model didn't load
    if not model or not vectorizer:
        return jsonify({"response": "System Error: Brain not loaded."})

    user_input = request.json.get("message", "")
    
    if not user_input:
        return jsonify({"response": "Please say something."})

    # 1. Transform input into numbers
    try:
        vec = vectorizer.transform([user_input])
    except Exception as e:
        print(f"Vectorization error: {e}")
        return jsonify({"response": "Error processing your message."})
    
    # 2. Predict the tag
    probs = model.predict_proba(vec)[0]
    max_prob = np.max(probs)
    prediction = model.predict(vec)[0]

    # Debug print to see what's happening in your terminal
    print(f"Input: '{user_input}' | Predicted: {prediction} | Confidence: {max_prob:.2f}")

    # 3. Confidence Threshold
    if max_prob < CONFIDENCE_THRESHOLD:
        return jsonify({"response": "I'm not sure I understand."})

    # 4. Get a random response for that tag
    for intent in intents.get('intents', []):
        if intent['tag'] == prediction:
            response = random.choice(intent['responses'])
            return jsonify({"response": response})
            
    return jsonify({"response": "I understood the category, but I have no response for it."})

if __name__ == "__main__":
    app.run(debug=True)
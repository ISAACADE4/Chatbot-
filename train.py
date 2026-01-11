import json
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load the updated intents.json
try:
    with open("intents.json", "r",encoding="utf-8") as f:
        intents = json.load(f)
    print("Loaded intents.json")
except FileNotFoundError:
    print("❌ ERROR: intents.json not found!")
    exit()

# 2. Prepare the data
patterns = []
tags = []

for intent in intents['intents']:
    for pattern in intent['patterns']:
        patterns.append(pattern)
        tags.append(intent['tag'])

# 3. Create the "Vocabulary" (Vectorization)
# This turns words into numbers the computer can understand
vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
X = vectorizer.fit_transform(patterns)

# 4. Train the Model (Logistic Regression)
# This learns to match patterns to tags
clf = LogisticRegression(random_state=0, max_iter=1000)
clf.fit(X, tags)

# 5. Save the trained brain (.pkl file)
model_filename = "bingham_intent_model.pkl"
with open(model_filename, "wb") as f:
    pickle.dump((vectorizer, clf), f)

print(f" Success! New model saved as '{model_filename}'")
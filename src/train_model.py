import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import os
import pandas as pd

# Get the project root (one level above src)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "spam.csv")

print("Looking for file at:", DATA_PATH)

# Read CSV safely (Windows Excel CSV)
data = pd.read_csv(DATA_PATH, encoding="latin-1")

print(data.head())

data = pd.read_csv(DATA_PATH, encoding="latin-1")

# Load dataset
data = pd.read_csv("data/spam.csv")
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

X = data['text']
y = data['label']

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=3000
)

X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# Models
nb_model = MultinomialNB()
lr_model = LogisticRegression(max_iter=1000)

nb_model.fit(X_train, y_train)
lr_model.fit(X_train, y_train)

# Accuracy
nb_acc = accuracy_score(y_test, nb_model.predict(X_test))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))

print(f"Naive Bayes Accuracy: {nb_acc:.2f}")
print(f"Logistic Regression Accuracy: {lr_acc:.2f}")

# Save models
joblib.dump(nb_model, "model/nb_model.pkl")
joblib.dump(lr_model, "model/lr_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")
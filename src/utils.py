from langdetect import detect, DetectorFactory
import joblib

DetectorFactory.seed = 0

def load_model():
    model = joblib.load("model/spam_model.pkl")
    vectorizer = joblib.load("model/vectorizer.pkl")
    return model, vectorizer

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"
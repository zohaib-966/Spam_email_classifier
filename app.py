import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---- Page config & theme ----
st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="✉️",
    layout="centered",
)

# Custom CSS for white + brownish theme with capsule buttons and emojis
st.markdown(
    """
    <style>
    /* Main background - white/cream */
    .stApp {
        background: linear-gradient(135deg, #fdfbf7 0%, #f5ebe0 100%);
    }
    
    /* Text colors */
    .stApp, .stMarkdown, p, span {
        color: #5c4033 !important;
    }
    
    h1, h2, h3 {
        color: #6b4423 !important;
        font-weight: 700 !important;
    }
    
    /* Capsule buttons with emojis */
    .stButton>button {
        background: linear-gradient(135deg, #a67c52 0%, #8b6f47 100%);
        color: white !important;
        border-radius: 50px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(139, 111, 71, 0.3);
        transition: all 0.3s ease;
        font-size: 1.05rem !important;
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #8b6f47 0%, #6b4423 100%);
        box-shadow: 0 6px 20px rgba(107, 68, 35, 0.4);
        transform: translateY(-2px);
    }
    
    /* Text input styling */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        border-radius: 15px !important;
        border: 2px solid #d4a574 !important;
        padding: 0.75rem !important;
        background-color: #ffffff !important;
        color: #5c4033 !important;
    }
    
    .stTextInput>div>div>input:focus, .stTextArea>div>div>textarea:focus {
        border-color: #a67c52 !important;
        box-shadow: 0 0 0 2px rgba(166, 124, 82, 0.2) !important;
    }
    
    /* Radio buttons */
    .stRadio>div {
        background-color: #faf7f2;
        padding: 1rem;
        border-radius: 15px;
        border: 2px solid #e6d5c3;
    }
    
    /* Success and warning messages */
    .stSuccess {
        background-color: #d4edda !important;
        border-radius: 15px !important;
        border-left: 5px solid #8b6f47 !important;
    }
    
    .stWarning {
        background-color: #fff3cd !important;
        border-radius: 15px !important;
        border-left: 5px solid #d4a574 !important;
    }
    
    /* Metrics container */
    .metrics-container {
        background: linear-gradient(135deg, #ffffff 0%, #f9f5f0 100%);
        padding: 1.5rem;
        border-radius: 20px;
        border: 2px solid #e6d5c3;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(92, 64, 51, 0.1);
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("📧 Email Spam Classifier")
st.markdown("✨ Enter an email text below to detect if it's **Spam** 🚫 or **Ham** ✅")

# ---- Load dataset ----
DATA_PATH = "data/spam.csv"
df = pd.read_csv(DATA_PATH, encoding="utf-8")

# ---- Split data ----
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# ---- Vectorize ----
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---- Train models ----
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)

# ---- Calculate accuracy ----
nb_acc = accuracy_score(y_test, nb_model.predict(X_test_vec))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test_vec))

st.subheader("🎯 Model Accuracy")
st.markdown(
    f"""
    <div class="metrics-container">
        <p style="font-size: 1.1rem; margin: 0.5rem 0;">
            🤖 <strong>Naive Bayes:</strong> {nb_acc*100:.2f}%
        </p>
        <p style="font-size: 1.1rem; margin: 0.5rem 0;">
            📊 <strong>Logistic Regression:</strong> {lr_acc*100:.2f}%
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---- User input ----
st.markdown("### 📝 Enter Your Email Text")
user_input = st.text_area("Type your email text here:", height=150)

st.markdown("### 🔧 Choose Classification Model")
model_choice = st.radio("Select model:", ["🤖 Naive Bayes", "📊 Logistic Regression"])

if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        user_vec = vectorizer.transform([user_input])
        if "Naive Bayes" in model_choice:
            prediction = nb_model.predict(user_vec)[0]
        else:
            prediction = lr_model.predict(user_vec)[0]
        
        if prediction.lower() == "spam":
            st.error(f"🚫 **Prediction: {prediction.upper()}** - This looks like spam!")
        else:
            st.success(f"✅ **Prediction: {prediction.upper()}** - This is legitimate!")
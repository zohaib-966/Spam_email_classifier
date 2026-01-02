# 📧 Spam Email Classifier

A **Machine Learning** project to classify emails as **Spam** or **Ham** using **Naive Bayes** and **Logistic Regression**, with a **Streamlit web app** for easy interaction.

---

## 🌟 Features

- Classifies email text into **Spam** or **Ham**.  
- Compares **Naive Bayes** and **Logistic Regression** models.  
- **Streamlit app** with interactive UI: enter email text and get predictions instantly.  
- Clean, **white + brownish theme** for a professional look.  
- Model accuracy displayed for comparison.  
- Ready for deployment on web or local machine.

---

## 🗂 Folder Structure

spam_email_classifier/
│
├── .streamlit/ # Streamlit configuration (theme, settings)
├── data/
│ └── spam.csv # Dataset for training
├── src/
│ └── train_model.py # Script to train ML models
├── app.py # Streamlit web app
├── venv/ # Python virtual environment
└── README.md # Project documentation

yaml
Copy code

---

## 📝 Dataset

- The dataset (`spam.csv`) contains two columns:  
  - `label` → "ham" or "spam"  
  - `text` → Email content  
- Cleaned for ML use: no extra commas or quotes.  
- Encoding: **UTF-8**  

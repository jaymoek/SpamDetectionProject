# 📩 AI Spam & Scam Detection System

A Machine Learning project that detects whether a message is **Spam** or **Not Spam** using Natural Language Processing (NLP) and multiple classification algorithms.

---

## 🚀 Project Overview

This project implements a complete **Machine Learning pipeline** for detecting spam and scam messages.

It includes:

- Text preprocessing and cleaning  
- TF-IDF feature extraction  
- Model comparison (3 ML algorithms)  
- Best model selection  
- Confusion matrix and ROC curve evaluation  
- Model saving (.pkl files)  
- Interactive command-line testing  

Users can input messages and instantly receive a prediction along with a probability score.

---

## 🧠 Machine Learning Pipeline

### 1️⃣ Data Preprocessing
- Lowercasing text  
- Removing URLs  
- Removing special characters  
- Cleaning and normalizing text  

### 2️⃣ Feature Engineering
- TF-IDF Vectorization  
- Unigrams + Bigrams  
- Stop-word removal  
- Max 10,000 features  

### 3️⃣ Models Compared
- Logistic Regression (balanced)  
- Multinomial Naive Bayes  
- Random Forest  

The best-performing model is automatically selected based on accuracy.

---

## 📊 Evaluation Metrics

- Accuracy  
- Confusion Matrix  
- Classification Report  
- ROC Curve (AUC Score)  

---

## 🔍 Key Insights

- The model learns patterns from common spam words like:
  - “win”, “free”, “click”, “offer”
- It can also detect modern scam-style messages such as:
  - “Tuma fare urgently”
  - “Send money I will refund”
- Class imbalance is handled using `class_weight='balanced'`

---

## 💻 How to Run the Project

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-username/spam-detection-project.git
cd spam-detection-project


---

## ⚙️ Installation

1️⃣ Clone the repository:

```bash
git clone https://github.com/your-username/spam-detection-project.git
cd spam-detection-project


2️⃣ Create virtual environment:

python -m venv venv

3️⃣ Activate environment:

Windows PowerShell:

.\venv\Scripts\activate

Windows CMD:

venv\Scripts\activate.bat

4️⃣ Install dependencies:

pip install -r requirements.txt
▶️ Run the Console Version
python main.py

Follow the interactive prompts to test messages.



📌 Example Spam Messages

“Tap the link to win iPhone 17!”

“Congratulations! You won $5000”

“Click here to claim your free prize”

📈 Future Improvements

Deep learning (LSTM / Neural Network)


SpamDetectionProject/
│
├── spam.csv
├── main.py
├── spam_model.pkl
├── vectorizer.pkl
├── requirements.txt
└── README.md

👨‍💻 Author
Jaymoe
Machine Learning Enthusiast 🚀
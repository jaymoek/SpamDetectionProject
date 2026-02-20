# 📩 AI Spam Detection System

A Machine Learning web application that detects whether a message is **Spam** or **Not Spam** using Natural Language Processing (NLP) and multiple classification algorithms.

Built with:  
- Python  
- Scikit-learn  
- TF-IDF Vectorization  
- Streamlit  
- Logistic Regression / Naive Bayes / Random Forest

---

## 🚀 Project Overview

This project implements a complete Machine Learning pipeline for spam detection:

- Text preprocessing and cleaning  
- TF-IDF feature extraction  
- Model comparison (3 ML algorithms)  
- Best model selection  
- Confusion matrix and ROC curve evaluation  
- Model saving (.pkl files)  
- Interactive web interface using Streamlit  

Users can enter any message and instantly receive a spam prediction with probability score.

---

## 🧠 Machine Learning Pipeline

### 1️⃣ Data Preprocessing
- Lowercasing text  
- Removing URLs  
- Removing special characters  
- Token cleaning  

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

## 💻 Web Application

The project includes a **Streamlit web app** where users can:

- Enter a message  
- See spam probability  
- Get instant classification  

---

## 📂 Project Structure

SpamDetectionProject/ │ ├── spam.csv ├── main.py ├── app.py ├── spam_model.pkl ├── vectorizer.pkl ├── requirements.txt └── README.md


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

🌐 Run the Web App
streamlit run app.py

Open in your browser at:

http://localhost:8501
🏆 Key Features

✔ End-to-end ML pipeline
✔ Model comparison and selection
✔ Data visualization
✔ Probability-based prediction
✔ Saved and deployable model
✔ Streamlit web interface

📌 Example Spam Messages

“Tap the link to win iPhone 17!”

“Congratulations! You won $5000”

“Click here to claim your free prize”

📈 Future Improvements

Deep learning (LSTM / Neural Network)

Word cloud visualization

Online deployment (Streamlit Cloud)

REST API integration

Mobile integration

👨‍💻 Author

Developed as a Machine Learning project for academic and event presentation purposes.


---


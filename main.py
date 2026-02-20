import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

# ==========================
# 1️⃣ Load Dataset
# ==========================
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

print("Dataset Loaded Successfully")
print("Total messages:", len(df))

# ==========================
# 2️⃣ Text Cleaning
# ==========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\W', ' ', text)
    return text

df['message'] = df['message'].apply(clean_text)

# Convert labels
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# ==========================
# 3️⃣ Data Visualization
# ==========================
plt.figure()
sns.countplot(x=df['label'])
plt.title("Spam vs Ham Distribution")
plt.show()

# ==========================
# 4️⃣ Train Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    df['message'],
    df['label'],
    test_size=0.2,
    random_state=42
)

# ==========================
# 5️⃣ TF-IDF Vectorization
# ==========================
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=10000,
    stop_words='english'
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==========================
# 6️⃣ Model Comparison
# ==========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight='balanced'),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier()
}

best_model = None
best_accuracy = 0

print("\nModel Comparison Results:")
for name, model in models.items():
    model.fit(X_train_tfidf, y_train)
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

print(f"\nBest Model Selected: {best_model}")
print("Best Accuracy:", best_accuracy)

# ==========================
# 7️⃣ Evaluation
# ==========================
predictions = best_model.predict(X_test_tfidf)

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

cm = confusion_matrix(y_test, predictions)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ==========================
# 8️⃣ ROC Curve
# ==========================
if hasattr(best_model, "predict_proba"):
    probs = best_model.predict_proba(X_test_tfidf)[:,1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (AUC = {roc_auc:.2f})")
    plt.show()

# ==========================
# 9️⃣ Save Model
# ==========================
pickle.dump(best_model, open("spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel and Vectorizer Saved Successfully!")

# ==========================
# 🔟 Interactive Prediction
# ==========================
def predict_spam(message):
    message = clean_text(message)
    message_tfidf = vectorizer.transform([message])

    if hasattr(best_model, "predict_proba"):
        probability = best_model.predict_proba(message_tfidf)[0][1]
        print(f"Spam Probability: {probability:.2f}")

        if probability > 0.40:
            return "Spam"
        else:
            return "Not Spam"
    else:
        prediction = best_model.predict(message_tfidf)[0]
        return "Spam" if prediction == 1 else "Not Spam"

print("\nType a message to check if it's Spam or Not Spam.")
print("Type 'exit' to stop.\n")

while True:
    user_input = input("Enter message: ")

    if user_input.lower() == "exit":
        print("Exiting program...")
        break

    result = predict_spam(user_input)
    print("Prediction:", result)
    print("-" * 40)
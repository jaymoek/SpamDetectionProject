import streamlit as st
import pickle
import re

# ==========================
# Load saved model
# ==========================
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ==========================
# Text cleaning function
# ==========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\W', ' ', text)
    return text

# ==========================
# Page UI
# ==========================
st.set_page_config(page_title="Spam Detection System", page_icon="📩")

st.title("📩 AI Spam Detection System")
st.write("Enter a message below to check if it is Spam or Not Spam.")

message = st.text_area("Enter your message here")

if st.button("Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(message)
        message_vector = vectorizer.transform([cleaned])

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(message_vector)[0][1]

            if probability > 0.40:
                st.error(f"🚨 Spam Detected! (Probability: {probability:.2f})")
            else:
                st.success(f"✅ Not Spam (Probability: {probability:.2f})")

        else:
            prediction = model.predict(message_vector)[0]
            if prediction == 1:
                st.error("🚨 Spam Detected!")
            else:
                st.success("✅ Not Spam")

st.markdown("---")
st.caption("Built with Machine Learning & Streamlit 🚀")
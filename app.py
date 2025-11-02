import streamlit as st
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# Load the trained LSTM model
model = tf.keras.models.load_model("sentiment_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as handle:
    tokenizer = pickle.load(handle)

# Config
max_length = 100
padding_type = 'post'
trunc_type = 'post'

# Label mapping for your dataset
label_map = {0: "Neutral 🟡", 1: "Negative 🔴", 2: "Positive 🟢"}

def predict_sentiment(text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=max_length, padding=padding_type, truncating=trunc_type)
    pred = model.predict(pad)
    return label_map[np.argmax(pred)]

# Streamlit UI
st.title("🇧🇩 Bangladesh Coup Sentiment Classifier (LSTM)")
st.write("Enter any text related to the situation to analyze its sentiment.")

user_input = st.text_area("Enter text:", height=150)

if st.button("Analyze Sentiment"):
    if not user_input.strip():
        st.warning("Please type some text.")
    else:
        result = predict_sentiment(user_input)
        
        if "Positive" in result:
            st.success(f"Sentiment: **{result}**")
        elif "Negative" in result:
            st.error(f"Sentiment: **{result}**")
        else:
            st.info(f"Sentiment: **{result}**")

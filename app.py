import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Hugging Face Model Tester", layout="centered")
st.title("Trained Hugging Face Model App")

# User input for the Hugging Face model repository
default_model = st.text_input(
    "Enter Hugging Face Model Repo ID (username/repo-name):",
    value=""
).strip()

user_text = st.text_area(
    "Enter text to test the model:",
    value="Patient reports chest pain and dizziness."
)

@st.cache_resource
def load_hf_model(repo_id):
    tok = AutoTokenizer.from_pretrained(repo_id)
    mdl = AutoModelForSequenceClassification.from_pretrained(repo_id)
    mdl.eval()
    return tok, mdl

if st.button("Run Prediction"):
    if not default_model:
        st.warning("Please enter a Hugging Face model repo ID first.")
    elif not user_text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Loading model from Hugging Face..."):
            tok, mdl = load_hf_model(default_model)
            inputs = tok(user_text, return_tensors="pt", truncation=True, max_length=128)
            with torch.no_grad():
                outputs = mdl(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]
                pred_class = int(torch.argmax(probs).item())
                confidence = float(probs[pred_class].item())

        st.success(f"Predicted Class: **{pred_class}** (Confidence: **{confidence:.2%}**)")

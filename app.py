import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import os

st.set_page_config(layout="wide")


IMG_SIZE = (224, 224)
MODEL_PATH = "models/model.h5"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)


def predict_uploaded_image(model, image: Image.Image):
    resized = image.resize(IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(resized)
    img_array = np.expand_dims(img_array, axis=0)
    # Do not normalize here because the model already includes Rescaling(1./255).
    prediction = float(model.predict(img_array, verbose=0)[0][0])
    diagnosis = "PNEUMONIA" if prediction >= 0.5 else "NORMAL"
    confidence = prediction if diagnosis == "PNEUMONIA" else 1.0 - prediction
    return diagnosis, confidence * 100.0, prediction * 100.0


def load_css():
    with open("static/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

st.markdown('<div class="main-title">🫁 Pneumonia Detection AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Chest X-ray Analysis Tool</div>', unsafe_allow_html=True)

st.markdown('<div class="main-card">', unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 1])

with col1:
    st.markdown('<div class="section-title">Upload Chest X-ray Image</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_container_width=True, output_format="PNG")

with col2:
    if uploaded_file:
        try:
            model = load_model()
            diagnosis, confidence, pneumonia_probability = predict_uploaded_image(model, image)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        risk_level = "🔴 High Risk" if diagnosis == "PNEUMONIA" else "🟢 Low Risk"
        diagnosis_color = "#e53935" if diagnosis == "PNEUMONIA" else "#2e7d32"
        risk_color = "#e53935" if diagnosis == "PNEUMONIA" else "#2e7d32"
        normal_probability = 100.0 - pneumonia_probability

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.markdown(
            f'<div class="diagnosis">Diagnosis: <span style="color:{diagnosis_color};">{diagnosis}</span></div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="confidence">Confidence: {confidence:.2f}%</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f'<div class="risk" style="color:{risk_color};">{risk_level}</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="prob-wrapper">Probability Bar:</div>', unsafe_allow_html=True)

        st.markdown(f"""
            <div class="prob-wrapper">
                <div class="prob-bar"></div>
                <div class="prob-labels">
                    <span>{normal_probability:.2f}% NORMAL</span>
                    <span>{pneumonia_probability:.2f}% PNEUMONIA</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="disclaimer">This tool is for educational purposes only. Not a medical diagnosis.</div>',
    unsafe_allow_html=True
)

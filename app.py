import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Set page tab details
st.set_page_config(
    page_title="Aerial Objects Classifier",
    page_icon="🛸",
    layout="centered"
)

# Cache model loading to avoid reloading it on every interaction
@st.cache_resource
def load_model():
    model_path = "aerial_bird_drone_mobilenet.keras"
    return tf.keras.models.load_model(model_path)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"Error loading the model file: {e}")
    st.info("Please ensure 'aerial_bird_drone_mobilenet.keras' is placed in the same folder as this app.py file.")
    model_loaded = False

# UI Headers
st.title(" Airspace Surveillance AI Classifier")
st.write("Upload an aerial image to classify it as a **Bird** or **Drone** with confidence scores.")

uploaded_file = st.file_uploader("Choose an aerial image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model_loaded:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Preprocess image to match training parameters
    st.write("🔄 Processing image...")
    resized_image = image.convert("RGB").resize((224, 224))
    image_array = np.array(resized_image) / 255.0
    image_batch = np.expand_dims(image_array, axis=0)
    
    # Inference
    prediction_prob = model.predict(image_batch)[0][0]
    
    # Class Mapping (assuming 0: bird, 1: drone based on standard alphanumeric order)
    # Adjust class threshold (0.5)
    if prediction_prob > 0.5:
        label = "Drone "
        confidence = prediction_prob * 100
    else:
        label = "Bird "
        confidence = (1 - prediction_prob) * 100
        
    st.subheader(f"Prediction: **{label}**")
    st.progress(int(confidence))
    st.write(f"💡 Confidence Score: **{confidence:.2f}%**")
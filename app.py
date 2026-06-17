import streamlit as st
from PIL import Image
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_my_model():
    return load_model(
        "model/traffic_sign_model.h5",
        compile=False
    )

model = load_my_model()

# ----------------------------
# Traffic Sign Labels
# ----------------------------
classes = {
    0: "Speed limit 20 km/h",
    1: "Speed limit 30 km/h",
    2: "Speed limit 50 km/h",
    3: "Speed limit 60 km/h",
    4: "Speed limit 70 km/h",
    5: "Speed limit 80 km/h",
    6: "End of speed limit 80 km/h",
    7: "Speed limit 100 km/h",
    8: "Speed limit 120 km/h",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.title("🚦 Traffic Sign Recognition")

st.sidebar.markdown("""
### About Project

This project uses a Convolutional Neural Network (CNN) trained on the GTSRB dataset to recognize traffic signs.

### Features

✅ Upload image

✅ Traffic sign classification

✅ Confidence score

✅ Top 3 predictions

✅ Probability chart

### Dataset

German Traffic Sign Recognition Benchmark (GTSRB)
""")

# ----------------------------
# Main Title
# ----------------------------
st.title("🚦 Traffic Sign Recognition System")

st.markdown(
    "Upload a traffic sign image and let the AI model identify it."
)

st.divider()

# ----------------------------
# Upload Image
# ----------------------------
uploaded_file = st.file_uploader(
    "📤 Upload Traffic Sign Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    # ----------------------------
    # Left Column - Image
    # ----------------------------
    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Input Image",
            width="stretch"
        )

    # ----------------------------
    # Image Preprocessing
    # ----------------------------
    img = np.array(image)

    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    img = cv2.resize(img, (32, 32))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    # ----------------------------
    # Prediction
    # ----------------------------
    prediction = model.predict(img)

    class_index = np.argmax(prediction)

    confidence = float(np.max(prediction) * 100)

    # ----------------------------
    # Right Column - Result
    # ----------------------------
    with col2:

        st.subheader("Prediction Result")

        st.success(
            f"🚦 {classes[class_index]}"
        )

        st.subheader("Confidence Score")

        st.progress(confidence / 100)

        st.info(f"{confidence:.2f}%")

    st.divider()

    # ----------------------------
    # Top 3 Predictions
    # ----------------------------
    st.subheader("🏆 Top 3 Predictions")

    top3 = np.argsort(prediction[0])[-3:][::-1]

    for idx in top3:
        st.write(
            f"**{classes[idx]}** : {prediction[0][idx] * 100:.2f}%"
        )

    # ----------------------------
    # Probability Chart
    # ----------------------------
    st.subheader("📊 Prediction Probability Chart")

    labels = []
    scores = []

    for idx in top3:
        labels.append(classes[idx])
        scores.append(prediction[0][idx] * 100)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.barh(
        labels[::-1],
        scores[::-1]
    )

    ax.set_xlabel("Probability (%)")
    ax.set_title("Top 3 Predictions")

    st.pyplot(fig)
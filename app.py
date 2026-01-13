import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# ----------------------------
# Load model
# ----------------------------
model = load_model("emotion_cnn.keras")

emotion_labels = [
    "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise", "Neutral"
]

# ----------------------------
# Load face detector
# ----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Live Emotion Detection", layout="centered")
st.title("🎭 Live Face Emotion Detection")

st.write("Use your webcam to detect facial emotions in real time.")

# ----------------------------
# Live Camera Input
# ----------------------------
camera_image = st.camera_input("📷 Capture Image")

if camera_image:
    # Convert to OpenCV format
    image = Image.open(camera_image).convert("RGB")
    img_array = np.array(image)

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    if len(faces) == 0:
        st.warning("❌ No face detected.")
    else:
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = face.reshape(1, 48, 48, 1)

            prediction = model.predict(face, verbose=0)
            emotion = emotion_labels[np.argmax(prediction)]
            confidence = np.max(prediction) * 100

            # Draw bounding box
            cv2.rectangle(
                img_array,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                img_array,
                f"{emotion} ({confidence:.1f}%)",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        st.image(
            img_array,
            caption="Live Emotion Detection",
            use_container_width=True
        )

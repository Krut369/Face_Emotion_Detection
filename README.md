# Live Face Emotion Detection

This project implements a real-time face emotion detection system using a Convolutional Neural Network (CNN) trained on the FER2013 dataset. It provides both a Streamlit web interface and a standalone OpenCV script for real-time detection via webcam.

## Features

- **Real-time Detection:** Detects faces and classifies emotions from a live webcam feed.
- **7 Emotions:** Classifies 7 distinct emotions: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
- **Multiple Interfaces:**
    - **Streamlit App:** A user-friendly web interface.
    - **Python Script:** A lightweight desktop window using OpenCV.
- **Custom Training:** Includes scripts to retrain the CNN model on the FER2013 dataset.

## Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Run the Streamlit Web App
Launch the interactive web interface:
```bash
streamlit run app.py
```
This will open a browser window where you can allow camera access and see real-time predictions.

### 2. Run the Desktop Script
For a simple desktop window without a browser:
```bash
python realtime_emotion.py
```
Press `q` to quit the application.

## Training

The model is trained on the **FER2013** dataset (`fer2013.csv`). To retrain the model:

1.  Ensure `fer2013.csv` is in the project directory.
2.  Run the training script:
    ```bash
    python train.py
    ```
    or for the improved version (if available):
    ```bash
    python train_cnn_improved.py
    ```
3.  The new model will be saved as `emotion_cnn.h5` (or `.keras`).

## Project Structure

- `app.py`: Streamlit application for the web interface.
- `realtime_emotion.py`: Script for real-time detection using OpenCV.
- `train.py`: Script to train the CNN model.
- `emotion_cnn.h5` / `emotion_cnn.keras`: Pre-trained model files.
- `fer2013.csv`: Dataset used for training.
- `requirements.txt`: List of Python dependencies.

## Technologies Used

- **TensorFlow/Keras:** For building and training the CNN model.
- **OpenCV:** For face detection (Haar Cascades) and image processing.
- **Streamlit:** For the web-based user interface.
- **Pandas & NumPy:** For data manipulation.

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout, Flatten
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# ---------------------------
# Load FER2013 Dataset
# ---------------------------
df = pd.read_csv("fer2013.csv")

# Convert pixel strings to images
pixels = df["pixels"].apply(lambda x: np.array(x.split(), dtype="float32"))
images = np.stack(pixels)
images = images.reshape(-1, 48, 48, 1) / 255.0

labels = to_categorical(df["emotion"], num_classes=7)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

# ---------------------------
# Handle Class Imbalance
# ---------------------------
y_integers = np.argmax(y_train, axis=1)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_integers),
    y=y_integers
)
class_weights = dict(enumerate(class_weights))

# ---------------------------
# Data Augmentation
# ---------------------------
datagen = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
datagen.fit(X_train)

# ---------------------------
# CNN Model
# ---------------------------
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(48,48,1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(7, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------------------
# Callbacks
# ---------------------------
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
]

# ---------------------------
# Train Model
# ---------------------------
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    validation_data=(X_test, y_test),
    epochs=30,
    class_weight=class_weights,
    callbacks=callbacks
)

# ---------------------------
# Save Model
# ---------------------------
model.save("emotion_cnn.h5")
print("Model saved as emotion_cnn.h5")

# ---------------------------
# Plot Accuracy
# ---------------------------
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.legend()
plt.title("Emotion Detection Accuracy")
plt.show()

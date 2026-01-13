import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    Flatten, BatchNormalization
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# =====================================================
# 1. Load FER2013 Dataset
# =====================================================
df = pd.read_csv("fer2013.csv")

pixels = df["pixels"].apply(lambda x: np.array(x.split(), dtype="float32"))
X = np.stack(pixels).reshape(-1, 48, 48, 1) / 255.0

y = to_categorical(df["emotion"], num_classes=7)

# =====================================================
# 2. Train / Val / Test Split
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=df["emotion"],
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.1,
    stratify=y_train.argmax(axis=1),
    random_state=42
)

# =====================================================
# 3. Class Weights (VERY IMPORTANT)
# =====================================================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(df["emotion"]),
    y=df["emotion"]
)
class_weights = dict(enumerate(class_weights))

# =====================================================
# 4. Data Augmentation
# =====================================================
datagen = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
datagen.fit(X_train)

# =====================================================
# 5. CNN Model (Optimized for FER2013)
# =====================================================
model = Sequential([
    Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(48,48,1)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(64, (3,3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Conv2D(128, (3,3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D(2,2),
    Dropout(0.25),

    Flatten(),
    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),
    Dense(7, activation="softmax")
])

# =====================================================
# 6. Compile Model (FIXED LOSS)
# =====================================================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================================
# 7. Callbacks
# =====================================================
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6
    )
]

# =====================================================
# 8. Train Model
# =====================================================
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=64),
    validation_data=(X_val, y_val),
    epochs=50,
    callbacks=callbacks,
    class_weight=class_weights
)

# =====================================================
# 9. Evaluate on Test Set
# =====================================================
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {test_acc:.4f}")

# =====================================================
# 10. Save Model (NEW FORMAT)
# =====================================================
model.save("emotion_cnn.keras")
print("✅ Model saved as emotion_cnn.keras")

# =====================================================
# 11. Save Training Curve
# =====================================================
plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("CNN Emotion Detection Training")
plt.savefig("training_curve.png")

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# -----------------------------
# 1. Configuration
# -----------------------------
DATA_DIR  = "data/raw/chest_xray"
MODEL_PATH = "models/chest_xray_mobilenet.keras"
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32


# -----------------------------
# 2. Load Test Data
# -----------------------------
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

test_data = test_datagen.flow_from_directory(
    directory=os.path.join(DATA_DIR, "test"),
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)


# -----------------------------
# 3. Load Model
# -----------------------------
model = tf.keras.models.load_model(MODEL_PATH)


# -----------------------------
# 4. Predict
# -----------------------------
pred_probs = model.predict(test_data)
preds = (pred_probs > 0.5).astype(int).ravel()

true_labels = test_data.classes
class_names = list(test_data.class_indices.keys())


# -----------------------------
# 5. Classification Report
# -----------------------------
print("Classification Report:")
print(classification_report(true_labels, preds, target_names=class_names))


# -----------------------------
# 6. Confusion Matrix
# -----------------------------
cm = confusion_matrix(true_labels, preds)
print("Confusion Matrix:")

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()
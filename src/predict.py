import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

MODEL_PATH = "models/chest_xray_mobilenet.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

# Load model once
model = tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(img_path):
    """
    Load and preprocess image for prediction.
    """
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_image(img_path):
    """
    Predict class and probability for a single X-ray image.
    """
    img_array = preprocess_image(img_path)

    prob = model.predict(img_array, verbose=0)[0][0]

    pred_class = 1 if prob >= 0.5 else 0
    pred_label = CLASS_NAMES[pred_class]

    print(f"\nPrediction: {pred_label}")
    print(f"PNEUMONIA Probability: {prob:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to X-ray image")
    args = parser.parse_args()

    predict_image(args.image)
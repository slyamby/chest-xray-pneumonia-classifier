import os
import tempfile
import numpy as np
import tensorflow as tf
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from tensorflow.keras.preprocessing import image

# --------------------------------
# Configuration
# --------------------------------
MODEL_PATH = "models/chest_xray_mobilenet.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
LAST_CONV_LAYER_NAME = "out_relu"

st.set_page_config(page_title="Chest X-Ray Pneumonia Classifier", layout="wide")
st.title("Chest X-Ray Pneumonia Classifier")
st.write("Upload a chest X-ray image to get a prediction and Grad-CAM explanation.")

# --------------------------------
# Load model
# --------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# --------------------------------
# Image preprocessing
# --------------------------------
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img, img_array

# --------------------------------
# Grad-CAM
# --------------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    base_model = model.layers[0]

    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    conv_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    classifier_input = tf.keras.Input(shape=base_model.output.shape[1:])
    x = classifier_input
    for layer in model.layers[1:]:
        x = layer(x)
    classifier_model = tf.keras.models.Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_outputs, base_predictions = conv_model(img_array, training=False)
        tape.watch(conv_outputs)
        predictions = classifier_model(base_predictions, training=False)
        pred_score = predictions[:, 0]

    grads = tape.gradient(pred_score, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_val = tf.reduce_max(heatmap)
    if max_val == 0:
        return np.zeros(heatmap.shape, dtype=np.float32)

    heatmap = heatmap / max_val
    return heatmap.numpy()

def overlay_heatmap(img, heatmap, alpha=0.4):
    img_array = image.img_to_array(img).astype("uint8")

    heatmap = np.uint8(255 * heatmap)
    heatmap = tf.image.resize(
        np.expand_dims(heatmap, axis=-1),
        (img_array.shape[0], img_array.shape[1])
    ).numpy().astype("uint8")
    heatmap = np.squeeze(heatmap)

    cmap = plt.get_cmap("jet")
    colored_heatmap = cmap(heatmap / 255.0)[:, :, :3]
    colored_heatmap = np.uint8(colored_heatmap * 255)

    superimposed_img = np.uint8(alpha * colored_heatmap + img_array)
    return img_array, colored_heatmap, superimposed_img

# --------------------------------
# Prediction
# --------------------------------
def predict_xray(img_path):
    original_img, img_array = preprocess_image(img_path)

    prob = model.predict(img_array, verbose=0)[0][0]
    pred_class = 1 if prob >= 0.5 else 0
    pred_label = CLASS_NAMES[pred_class]

    heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER_NAME)
    original_np, heatmap_np, overlay_np = overlay_heatmap(original_img, heatmap)

    return pred_label, prob, original_np, heatmap_np, overlay_np

# --------------------------------
# Streamlit UI
# --------------------------------
uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    pred_label, prob, original_np, heatmap_np, overlay_np = predict_xray(temp_path)

    st.subheader("Prediction Result")
    st.write(f"**Prediction:** {pred_label}")
    st.write(f"**PNEUMONIA Probability:** {prob:.4f}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(original_np, caption="Original Image", use_container_width=True)

    with col2:
        st.image(heatmap_np, caption="Grad-CAM Heatmap", use_container_width=True)

    with col3:
        st.image(overlay_np, caption=f"Overlay - {pred_label}", use_container_width=True)

    if os.path.exists(temp_path):
        os.remove(temp_path)
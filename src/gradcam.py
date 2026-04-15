import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model


# -----------------------------
# 1. Configuration
# -----------------------------
MODEL_PATH = "models/chest_xray_mobilenet.keras"
IMG_PATH = "data/raw/chest_xray/test/PNEUMONIA/person100_bacteria_482.jpeg"  # example image path
IMG_SIZE = (224, 224)
LAST_CONV_LAYER_NAME = "out_relu"  # last conv-related output in MobileNetV2
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# -----------------------------
# 2. Load trained Model
# -----------------------------
model = tf.keras.models.load_model(MODEL_PATH)
model.summary()


# -----------------------------
# 3. Load and Preprocess Image
# -----------------------------
def load_img_array(img_path, img_size):
    """
    Load an image from disk, resize it, convert it to array,
    scale pixel values to [0, 1], and add batch dimension.
    """
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img) 
    img_array = img_array / 255.0  # scale to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension
    return img, img_array

# -----------------------------
# 4. Build Grad-CAM model
# -----------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    """
    Create a Grad-CAM heatmap for the predicted class.
    Works with a Sequential model whose first layer is MobileNetV2.
    """
    # First layer is the pretrained MobileNetV2 base
    base_model = model.layers[0]

    # Model that maps image -> last conv layer activations + base model output
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    conv_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    # Build classifier head manually from the layers after base_model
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

    # Average gradients over spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Remove batch dimension
    conv_outputs = conv_outputs[0]

    # Weighted combination of channels
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Keep only positive contributions
    heatmap = tf.maximum(heatmap, 0)

    # Normalize to [0, 1]
    max_val = tf.reduce_max(heatmap)
    if max_val == 0:
        return np.zeros(heatmap.shape, dtype=np.float32)

    heatmap = heatmap / max_val
    return heatmap.numpy()

# -----------------------------
# 5. Overlay heatmap on image
# -----------------------------
def overlay_heatmap(img, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image.
    """
    img_array = image.img_to_array(img).astype("uint8")

    # Resize heatmap to original image size
    heatmap = np.uint8(255 * heatmap)
    heatmap = tf.image.resize(
        np.expand_dims(heatmap, axis=-1),
        (img_array.shape[0], img_array.shape[1])
    ).numpy().astype("uint8")
    heatmap = np.squeeze(heatmap)

    # Convert heatmap to color using matplotlib colormap
    cmap = plt.get_cmap("jet")
    colored_heatmap = cmap(heatmap / 255.0)[:, :, :3]
    colored_heatmap = np.uint8(colored_heatmap * 255)

    # Overlay
    superimposed_img = np.uint8(alpha * colored_heatmap + img_array)
    return img_array, colored_heatmap, superimposed_img

# -----------------------------
# 6. Run prediction + Grad-CAM
# -----------------------------
img, img_array = load_img_array(IMG_PATH, IMG_SIZE)

pred_prob = model.predict(img_array)[0][0]
pred_class = 1 if pred_prob >= 0.5 else 0
pred_label = CLASS_NAMES[pred_class]

print(f"Predicted probability of PNEUMONIA: {pred_prob:.4f}")
print(f"Predicted class: {pred_label}")

heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER_NAME)
original_img, colored_heatmap, overlay_img = overlay_heatmap(img, heatmap)

# -----------------------------
# 7. Display results
# -----------------------------
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(original_img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(colored_heatmap)
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay_img)
plt.title(f"Overlay - Predicted: {pred_label}")
plt.axis("off")

plt.tight_layout()
plt.show()

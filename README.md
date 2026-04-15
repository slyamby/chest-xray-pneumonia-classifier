# Chest X-Ray Pneumonia Classifier

An end-to-end deep learning computer vision project for detecting pneumonia from chest X-ray images using transfer learning and explainable AI.

---

## Project Overview

This project uses deep learning to classify chest X-ray images into two categories:

* **NORMAL**
* **PNEUMONIA**

The solution was developed as a complete machine learning pipeline, covering:

* image preprocessing and augmentation
* baseline CNN model development
* transfer learning with MobileNetV2
* model evaluation using confusion matrix and classification report
* Grad-CAM explainability
* single-image inference pipeline
* Streamlit web application deployment

The objective is to build a reliable medical imaging classifier that can support the identification of pneumonia from chest X-ray scans.

> **Disclaimer:** This project is for educational and portfolio purposes only and is not intended for clinical diagnosis or medical decision-making.

---

## Dataset

The dataset used is the **Chest X-Ray Pneumonia Dataset**, structured into:

```text
train/
    NORMAL/
    PNEUMONIA/
val/
    NORMAL/
    PNEUMONIA/
test/
    NORMAL/
    PNEUMONIA/
```

The dataset contains chest X-ray images categorized as either healthy lungs or lungs showing pneumonia.

### Dataset Statistics

* **Training Images:** 5,216
* **Validation Images:** 16
* **Test Images:** 624

### Classes

* `NORMAL`
* `PNEUMONIA`

![Image](https://images.openai.com/static-rsc-4/yGcCsPIKEiT4e-_NAs0bNtcdjFt6pRAWMFUBgZeyRtfeoSjmpWpHG0nYQ1efJmPisukEzRb49yY7XowsB2HMnRgZ2F1Laqgdr7WoxralCdq6D0LtXuC4bv3OrUulit4TB6EAu7C4XNDkPn9d7vlUtvoQY4hMqxVSCXhSJAOfVfLcjkTc6Cfo-LhQoGtbmqAa?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/xf-1qpVcJG0NSaaUxNoQfhdA6I0cO1QKNzyuV3nFfpcDcD6KJfq8BvWOMTG7PpMXF7u969wl7K_r-9sDDF1NHPLYjbhCQFtWjyI-65R3i0wgYSNfFtkm8fJQ27IMxknBZPhoFgG_makLhKl8YojscxqQ-pgQTAcI-yfbGqPLxti25wPy7dd1FGCrrl9stELy?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/5OupBLcy0bb85kV-qBjCtXnUcjzVq23Qe-nBqR9ASxQhFB5AQl5reL2BnL1fdDgdYl6V_Fi9CGxEjW8TgrEEN1memt6fKKigHoK34mhtlxwjsl-F02QbJmsrLpflIJJLZ3B0REfEU_CWQUV7L5OHyHtQCuOlt3AZ1maAe3SvQL21hQVAdA70mTEhxly8Tpws?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/ydzanqQg54C-TMIEB3Rn4cCkXm-3Uhcs6ERhBKouXW8jk9wZuHc4r6nDyskr5Ad9vz29Z8O0y64d9dutMTI5mz8VdKgAjNi3isUiUZnWgL3MOod24yHVutKWlmYMpEd29U3rmXSXF3w8NHv0a6ByQfYkLB5XvDFPU-YrHYXxXMUDqNs_aPkpu5VQhGIgC98v?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/HVcb-aewwomWdA19C935Lck6SJl32kzIjQPJLwEil0FAwAUw2Tg1yde_kM_CG0Y_MB8zp6NtG6PxIxvLkN-M4zKxN5mldQyzxeyvyC31OhtpDH4Bh7B64msdKaoXPE4HEY3qFRrkVh5E7EJwAYyRgZe3h6yXaDkps2LbFSk6OBUp1WcoFLYFYJsdBCPDVM5C?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/WTPtgHKbhnBUGY_FF1ZlyzKkmW07xZgCa2O_YnQW6tE2DVdGLJaJRkUT2uBVLBOM0C8HkCURuTIqoMaL_mnR8PEVQCvPz8dUjyclPpttYuH4ESppDG8BRQQsfWFVhVwdNl9ItSouZTlf3B0gcHDIgwWvalrVbjgmclFAkQ46fZ33K1kShXljGBaNkitJ2wkD?purpose=fullsize)

---

## Project Workflow

The project followed a progressive machine learning workflow:

```text
Data Loading → Preprocessing → Baseline CNN → Evaluation →
Transfer Learning → Explainability → Deployment
```

---

## Model Development

### 1. Baseline CNN

The first model was built from scratch using a custom Convolutional Neural Network architecture.

### Architecture

* Conv2D
* MaxPooling2D
* Conv2D
* MaxPooling2D
* Conv2D
* MaxPooling2D
* Dense Layer
* Dropout
* Output Layer (Sigmoid)

### Baseline Performance

* **Test Accuracy:** 80.45%

### Initial Observation

The baseline model showed strong recall for pneumonia cases but struggled with false positives for normal scans.

---

## 2. Transfer Learning Model

To improve performance, transfer learning was introduced using MobileNetV2.

### Why MobileNetV2?

MobileNetV2 was selected because it is:

* lightweight
* computationally efficient
* highly effective for image classification tasks
* suitable for deployment

The pretrained base layers were frozen and used as a feature extractor.

### Transfer Learning Performance

* **Test Accuracy:** 90.22%

This represented an improvement of:

**9.77 percentage points**

over the baseline CNN.

---

## Model Evaluation

### Classification Report

| Class     | Precision | Recall | F1-score |
| --------- | --------- | ------ | -------- |
| NORMAL    | 0.86      | 0.88   | 0.87     |
| PNEUMONIA | 0.93      | 0.92   | 0.92     |

### Overall Accuracy

**90%**

### Key Improvement

The transfer learning model significantly improved the model’s ability to correctly classify normal chest X-rays while maintaining excellent pneumonia detection performance.

---

## Confusion Matrix

The confusion matrix was used to analyze:

* True Positives
* True Negatives
* False Positives
* False Negatives

This provided class-level diagnostic performance insights beyond overall accuracy.

---

## Explainable AI — Grad-CAM

Grad-CAM was implemented to visualize which regions of the chest X-ray contributed most to the prediction.

This helps improve:

* interpretability
* trust
* model transparency

Especially important in medical AI applications.

The heatmap overlays highlight regions in the lung fields that influenced the pneumonia prediction.

![Image](https://images.openai.com/static-rsc-4/OM0DFYXasYMiBeHso3qvfum5eWOFsbOaI0xHUOiwQ3cdZ_LV2V6NjOXOaIl42YiEkhu9-DXT9H86gxkA3YlDNxEFMr8kD68MUoZ5ovEQLKJGtgR6m3uDa8zXd06WeMTpNe0bT9oikU2J4wqnTdlhpfchokrJ2LBI2W-Q-ExMZ5iwId076Bx4qnzC-0t-93WR?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/I-BRhmfc_t6N8E2Dgn1afUutMiTxkxEmLY1YkpT9O6pGec_5r0YWLYJ5dTbMOTkPXloWIvPtf10nFqVz7VJVOiQ6Haqv4VrG9zzQkNxs0lnJlZ-pKD0RNkk_bN9JKX2THueTn31XhFRiauyjjZXLrPCjBFCIvFDFaOjeSzGX7gjbBe1V_kuTpXHRuSE4KQEU?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/vK25Rv_45D8DimTEfn5405WirmLDsND6G1acPPeJ4pp2Trsozud65_rbaORMcYoI-TGGb3exa4fBr6yOH8axZu42NseBm9o6bdjXhnow7SvDu6VTUGocx93H5s3jsCcM3EyUVdz3MjTtma0jL27KBE7Hchve-gxmjMk1svXzsFc0FAgV1XCcIQJOOCmkKysW?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/NNqDomcPtYGfSHqWimxgoltHjUsaP4EierG-x5DCIwlM3vGIHaq_0EMhRRwAPZehPQVhmXGhsqJig0skzA0pnxGfTQsnpm6Gucz0mfmpjCY373fS5GVWjZ5a-_ADsF6YDS7zkkLrCoSxVxUsFpEjjdst3tad99iS6B4MejEM0tD9X-8_L7wmBv3R0PDWRu6A?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/qo9_aue4O2dRkGDoLs8gNA17gFQ6WV7QmklDzADeDd55nwUxQaPe2oO081FETpRWsbA8ULGcA574h5zoI7aHpRosRQ4eod3Xnbe-_bY0Ro-jQOIWkFIeIBs_ww4AxuR37tlR55a6nx3LnIL9jXKjqg1d9VCEKtiU-rZ_FQT2WdXoDkEgMu6MRXqLrF_xPfm9?purpose=fullsize)

![Image](https://images.openai.com/static-rsc-4/ja0v1gUZZfeKPsEt-Nhj685auSDJemjBClAZbsTsVjzq7pzHt0IEKeII0z7V0ZV7iOj6m-eBjY7nLjMOcHvOqd9WiHA12TEO9XO1w-7SsvCqkW3A3bEMYrOrt7LnAqC4OIN04yKP4Sp4d62hu8h_oweG3HNO9G0_ecRA05Qi0TYzlWSUqN0Fe6SsGPzQAH63?purpose=fullsize)

---

## Project Structure

```text
chest-xray-pneumonia-classifier/
│
├── data/
│   └── raw/
│       └── chest_xray/
│
├── models/
│   ├── chest_xray_baseline.keras
│   └── chest_xray_mobilenet.keras
│
├── src/
│   ├── train_baseline.py
│   ├── train_transfer_learning.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── predict.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## Streamlit Web Application

A fully functional web application was built using Streamlit.

### Features

* upload chest X-ray image
* get prediction result
* view probability score
* visualize Grad-CAM heatmap
* display prediction overlay

Run locally using:

```bash
streamlit run app.py
```

---

## Tech Stack

* Python
* TensorFlow / Keras
* MobileNetV2
* NumPy
* Matplotlib
* Streamlit
* PIL

---

## How to Run the Project

### Clone Repository

```bash
git clone https://github.com/your-username/chest-xray-pneumonia-classifier.git
cd chest-xray-pneumonia-classifier
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Training

```bash
python src/train_transfer_learning.py
```

### Run Evaluation

```bash
python src/evaluate.py
```

### Run Streamlit App

```bash
streamlit run app.py
```

---

## Key Learnings

This project demonstrates practical experience in:

* computer vision
* deep learning
* transfer learning
* model evaluation
* explainable AI
* ML deployment

---

## Future Improvements

Potential future enhancements include:

* fine-tuning upper MobileNetV2 layers
* Docker deployment
* FastAPI inference API
* cloud deployment
* improved validation split strategy
* model monitoring pipeline

---

## Author

**Sylvester Kyeremeh**
IT Project Manager | Aspiring Data Scientist | Machine Learning & AI Enthusiast


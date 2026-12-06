# 🎭 Human Emotion Recognition Engine

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green.svg)
![Gradio](https://img.shields.io/badge/Gradio-UI-red.svg)

[![🚀 Launch Live Gradio App](https://img.shields.io/badge/🚀_Launch_Live_Hugging_Face_Space-F59E0B?style=for-the-badge)](https://huggingface.co/spaces/samikazi/emotion-recognition)

A production-ready Deep Learning pipeline for classifying human facial emotions using a custom Convolutional Neural Network (CNN). 
Trained on the FER2013 dataset to recognize 7 different emotional states: **Angry, Disgust, Fear, Happy, Neutral, Sad, and Surprise**.

## 🚀 Features

- **Robust Face Detection**: Uses **MTCNN** to automatically locate and crop faces from webcams or uploaded images, ignoring complex backgrounds.
- **Custom CNN Architecture**: Lightweight but powerful network designed with BatchNormalization and Dropout layers for optimal training on consumer hardware.
- **Data Augmentation**: Real-time image augmentation (rotation, zoom, shifts) to prevent overfitting and handle severe class imbalances.
- **Interactive Web UI**: Built with a sleek Gradio Glass theme to support real-time image and webcam-based emotion recognition.

## 🧠 Model Architecture

The inference pipeline consists of two stages:
1. **Face Extraction (MTCNN)**: Scans the raw image/webcam feed to find the largest face bounding box.
2. **Emotion Classification (CNN)**: The cropped face is converted to grayscale, resized to 48x48, and passed through a VGG-inspired CNN architecture.

```mermaid
graph LR
    A[Raw Image / Webcam] -->|MTCNN| B(Face Detection & Crop)
    B --> C[Grayscale 48x48]
    C -->|CNN Model| D{Softmax Classifier}
    D --> E[7 Emotion Probabilities]
```

## 🏗️ Project Structure

```
Project3-Emotion-Recognition/
├── run_pipeline.py                     # One-command orchestrator (Download -> Train -> Eval)
├── requirements.txt
├── src/
│   ├── data_loader.py                  # Dataset loading & dynamic class weighting
│   ├── model_architecture.py           # CNN model definition
│   ├── train.py                        # Training loop with callbacks (EarlyStopping, ReduceLROnPlateau)
│   ├── evaluate.py                     # Metrics, confusion matrix
│   └── predict.py                      # Robust MTCNN + CNN Inference utilities
├── app/
│   └── gradio_app.py                   # Premium Gradio web interface
├── models/                             # Saved trained models (.keras) and class mappings (.json)
└── data/                               # FER2013 dataset storage
```

## 🛠️ Setup & Execution

### 1. Installation
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```
> [!WARNING]
> If you encounter a `ModuleNotFoundError: No module named 'tensorflow'` after installation on Windows, it is due to the 260-character path limit. Move the project to a shorter path (e.g., `C:\Projects\`).

### 2. Launch the Web Interface (Demo)
If the pre-trained model is available in the `models/` directory, you can instantly start the interactive dashboard:
```bash
python -m app.gradio_app
```
Then open `http://localhost:7860` in your browser.

### 3. Retrain the Model from Scratch
To download the data (requires Kaggle credentials) and train the model locally:
```bash
python run_pipeline.py
```
*(You can also run specific steps: `python run_pipeline.py --step train`)*

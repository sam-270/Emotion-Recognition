import os
import json
import logging
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def evaluate_model(data_dir="data/raw", models_dir="models", outputs_dir="outputs"):
    """Evaluates the trained model on the test dataset."""
    model_path = os.path.join(models_dir, "emotion_model.keras")
    if not os.path.exists(model_path):
        logging.error("Model not found. Please train first.")
        return
        
    logging.info("Loading model...")
    model = tf.keras.models.load_model(model_path)
    
    test_dir = os.path.join(data_dir, 'test')
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(48, 48),
        batch_size=64,
        color_mode="grayscale",
        class_mode='categorical',
        shuffle=False
    )
    
    logging.info("Running evaluation...")
    loss, accuracy = model.evaluate(test_generator)
    logging.info(f"Test Accuracy: {accuracy:.4f}")
    
    logging.info("Generating predictions...")
    y_pred = model.predict(test_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = test_generator.classes
    
    class_labels = list(test_generator.class_indices.keys())
    
    # Classification Report
    report = classification_report(y_true, y_pred_classes, target_names=class_labels)
    logging.info("\n" + report)
    
    # Save report
    with open(os.path.join(outputs_dir, "reports", "classification_report.txt"), "w") as f:
        f.write(report)
        
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Confusion Matrix - Emotion Recognition')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, "figures", "confusion_matrix.png"))
    logging.info("Confusion matrix saved.")

if __name__ == "__main__":
    evaluate_model()

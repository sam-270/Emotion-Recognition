import os
import json
import logging
import numpy as np
import tensorflow as tf
import cv2
from typing import Dict, Optional, Any

class EmotionPredictor:
    """
    Handles loading the trained CNN model and running inference on new images.
    Uses MTCNN to detect and crop faces before prediction to improve accuracy.
    """
    def __init__(self, models_dir: str = "models") -> None:
        """
        Initializes the predictor by loading the model and face detector.
        
        Args:
            models_dir (str): Directory where the trained model and indices are stored.
        """
        self.model_path = os.path.join(models_dir, "emotion_model.keras")
        self.indices_path = os.path.join(models_dir, "class_indices.json")
        self.model: Optional[tf.keras.Model] = None
        self.class_mapping: Optional[Dict[int, str]] = None
        self.face_detector: Optional[Any] = None
        self._load_model()
        
    def _load_model(self) -> None:
        """Loads the Keras model, class mapping, and MTCNN detector."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.indices_path):
            raise FileNotFoundError("Model or class indices not found. Train the model first.")
            
        self.model = tf.keras.models.load_model(self.model_path)
        with open(self.indices_path, 'r') as f:
            class_indices = json.load(f)
            self.class_mapping = {v: k for k, v in class_indices.items()}
            
        try:
            from mtcnn import MTCNN
            self.face_detector = MTCNN()
            logging.info("MTCNN face detector loaded successfully.")
        except ImportError:
            logging.warning("MTCNN not found. Falling back to basic resizing without face cropping.")
            self.face_detector = None
            
    def predict_image(self, image: np.ndarray) -> Optional[Dict[str, float]]:
        """
        Predicts the emotion of the primary face in the given image.
        
        Args:
            image (np.ndarray): The input image array (typically RGB from Gradio).
            
        Returns:
            Dict[str, float]: A dictionary mapping emotion names to probabilities.
        """
        if image is None or image.size == 0:
            return None

        # Detect and crop face if MTCNN is available
        if self.face_detector is not None:
            # MTCNN expects RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                faces = self.face_detector.detect_faces(image)
                if faces:
                    # Find the largest face by bounding box area
                    largest_face = max(faces, key=lambda f: f['box'][2] * f['box'][3])
                    x, y, w, h = largest_face['box']
                    # Ensure coordinates are within bounds
                    x, y = max(0, x), max(0, y)
                    image = image[y:y+h, x:x+w]

        # Convert to grayscale if it's RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            img_gray = image
            
        # Resize to 48x48 (expected by the FER2013 model)
        img_resized = cv2.resize(img_gray, (48, 48))
        
        # Normalize and reshape
        img_normalized = img_resized / 255.0
        img_input = np.expand_dims(img_normalized, axis=(0, -1))
        
        # Predict
        predictions = self.model.predict(img_input, verbose=0)[0]
        
        # Format results
        results = {self.class_mapping[i]: float(pred) for i, pred in enumerate(predictions)}
        return results

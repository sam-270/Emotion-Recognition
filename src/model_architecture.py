import tensorflow as tf
from tensorflow.keras import layers, models, Input

def build_emotion_model(input_shape=(48, 48, 1), num_classes=7) -> models.Sequential:
    """
    Builds a custom Convolutional Neural Network (CNN) for emotion recognition.
    
    The architecture is inspired by VGG-style networks but optimized to be lightweight.
    It uses progressive filter scaling (64 -> 128 -> 256), BatchNormalization to stabilize
    training, and Dropout layers to prevent overfitting on the FER2013 dataset.
    
    Args:
        input_shape (tuple): Shape of the input image tensors (default is 48x48x1 for grayscale).
        num_classes (int): Number of emotion categories to predict.
        
    Returns:
        tf.keras.models.Sequential: The uncompiled Keras CNN model.
    """
    model = models.Sequential([
        Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(256, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Dropout(0.25),
        
        # Fully Connected Layer
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        # Output Layer
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

if __name__ == "__main__":
    model = build_emotion_model()
    model.summary()

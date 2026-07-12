import os
import logging
import tensorflow as tf
from src.data_loader import get_data_generators
from src.model_architecture import build_emotion_model
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_model(data_dir="data/raw", models_dir="models", outputs_dir="outputs/figures", epochs=50, batch_size=64):
    """
    Trains the Convolutional Neural Network (CNN) model for emotion recognition.
    
    This function initializes the data generators, applies real-time data augmentation,
    computes class weights to handle dataset imbalances, and trains the model with
    EarlyStopping and ReduceLROnPlateau callbacks.
    
    Args:
        data_dir (str): Path to the dataset containing 'train' and 'test' folders.
        models_dir (str): Directory where the trained model weights will be saved.
        outputs_dir (str): Directory where training curve figures will be saved.
        epochs (int): Number of training epochs.
        batch_size (int): Batch size for the data generators.
        
    Returns:
        tf.keras.callbacks.History: The training history object.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    logging.info("Preparing data generators...")
    train_gen, test_gen, class_weights, class_indices = get_data_generators(data_dir, batch_size=batch_size)
    
    # Save class indices for inference later
    import json
    with open(os.path.join(models_dir, 'class_indices.json'), 'w') as f:
        json.dump(class_indices, f)
        
    logging.info(f"Class indices mapping: {class_indices}")
    
    logging.info("Building model architecture...")
    model = build_emotion_model(input_shape=(48, 48, 1), num_classes=len(class_indices))
    
    # Using 0.0001 to prevent gradient explosion with class weights
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Callbacks
    checkpoint_path = os.path.join(models_dir, "emotion_model.keras")
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
    
    logging.info(f"Starting training for {epochs} epochs...")
    history = model.fit(
        train_gen,
        steps_per_epoch=20, # Reduced for speed in demo mode
        validation_data=test_gen,
        validation_steps=10, # Reduced for speed in demo mode
        epochs=epochs,
        class_weight=class_weights,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )
    
    logging.info(f"Training completed. Best model saved to {checkpoint_path}")
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'training_curves.png'))
    logging.info("Training curves saved to outputs/figures/training_curves.png")
    
    return history

if __name__ == "__main__":
    # Will be invoked by run_pipeline.py
    train_model(epochs=30)  # Moderate epochs for local GPU training

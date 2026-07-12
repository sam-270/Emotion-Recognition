import os
import tensorflow as tf
from pathlib import Path
import numpy as np

def get_data_generators(data_dir, batch_size=64, img_size=(48, 48)):
    """
    Creates tf.data.Dataset pipelines or Keras ImageDataGenerators for train and test splits.
    FER2013 is assumed to be structured as:
    data_dir/
      train/
        angry/
        disgust/
        ...
      test/
        angry/
        ...
    """
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    # We will use ImageDataGenerator for real-time data augmentation
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode='categorical',
        shuffle=True
    )
    
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode='categorical',
        shuffle=False
    )
    
    # Compute class weights to handle imbalance (like 'disgust' having fewer samples)
    class_indices = train_generator.class_indices
    labels = train_generator.classes
    class_counts = np.bincount(labels)
    total = len(labels)
    
    class_weights = {}
    for i, count in enumerate(class_counts):
        # Weight formula: total / (num_classes * count)
        class_weights[i] = total / (len(class_counts) * count)
        
    return train_generator, test_generator, class_weights, class_indices

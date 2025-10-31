import os
import numpy as np
import tensorflow as tf
from model import create_simple_model
from checkpoint_manager import CheckpointManager

def load_data():
    """Load and preprocess MNIST data."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    return (x_train, y_train), (x_test, y_test)

def main(epochs=10, batch_size=32):  # Changed default to 10 epochs
    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager()
    
    # Load data
    (x_train, y_train), (x_test, y_test) = load_data()
    
    # Create model
    model = create_simple_model()
    
    # Try to load checkpoint
    start_epoch, history = checkpoint_manager.load_checkpoint(model)
    
    # Initialize history if not loaded from checkpoint
    if not history['loss']:
        history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    # Training loop - modified to continue from last epoch
    for epoch in range(start_epoch, start_epoch + epochs):
        print(f"\nEpoch {epoch + 1}/{start_epoch + epochs}")
        
        # Train for one epoch
        history_epoch = model.fit(
            x_train, y_train,
            batch_size=batch_size,
            validation_data=(x_test, y_test),
            verbose=1
        )
        
        # Update history with the latest epoch's metrics
        for key in history_epoch.history:
            if key in history:
                history[key].append(history_epoch.history[key][0])
        
        # Save checkpoint
        checkpoint_manager.save_checkpoint(model, epoch + 1, history)
        
        # Print metrics
        print(f"Loss: {history['loss'][-1]:.4f}, "
              f"Accuracy: {history['accuracy'][-1]:.4f}, "
              f"Val Loss: {history['val_loss'][-1]:.4f}, "
              f"Val Accuracy: {history['val_accuracy'][-1]:.4f}")
        
        # Print progress
        print(f"Progress: {epoch + 1}/{start_epoch + epochs} epochs completed")

if __name__ == "__main__":
    # Train for 10 epochs with a batch size of 128
    try:
        main(epochs=10, batch_size=128)
    except KeyboardInterrupt:
        print("\nTraining was interrupted. The latest checkpoint has been saved.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("The latest checkpoint has been saved and can be used to resume training.")
import os
import pickle

class CheckpointManager:
    def __init__(self, checkpoint_dir="checkpoints"):
        self.checkpoint_file = os.path.join(checkpoint_dir, 'checkpoint.pkl')
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_checkpoint(self, model, epoch, history):
        """Save model weights and training progress."""
        checkpoint = {
            'epoch': epoch,
            'history': history,
            'weights': model.get_weights()
        }
        with open(self.checkpoint_file, 'wb') as f:
            pickle.dump(checkpoint, f)
        print(f"✅ Saved checkpoint at epoch {epoch}")

    def load_checkpoint(self, model):
        """Load model weights and training progress."""
        if os.path.exists(self.checkpoint_file):
            try:
                with open(self.checkpoint_file, 'rb') as f:
                    checkpoint = pickle.load(f)
                
                # Verify the checkpoint structure
                required_keys = ['epoch', 'history', 'weights']
                if not all(key in checkpoint for key in required_keys):
                    print("⚠️  Checkpoint format is invalid. Starting new training.")
                    return 0, {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
                
                model.set_weights(checkpoint['weights'])
                print(f"🔁 Resuming from epoch {checkpoint['epoch']}")
                print(f"   Previous training stats:")
                if checkpoint['history'].get('loss'):
                    print(f"   - Final loss: {checkpoint['history']['loss'][-1]:.4f}")
                    print(f"   - Final accuracy: {checkpoint['history']['accuracy'][-1]:.4f}")
                    print(f"   - Final val_loss: {checkpoint['history']['val_loss'][-1]:.4f}")
                    print(f"   - Final val_accuracy: {checkpoint['history']['val_accuracy'][-1]:.4f}")
                return checkpoint['epoch'], checkpoint['history']
                
            except (pickle.PickleError, EOFError, AttributeError) as e:
                print(f"⚠️  Error loading checkpoint: {e}. Starting new training.")
                return 0, {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
        
        print("🚀 Starting new training")
        return 0, {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
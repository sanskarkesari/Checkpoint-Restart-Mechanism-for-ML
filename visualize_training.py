import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import style
import datetime

# Set better default styles
try:
    # Try to use seaborn if available
    import seaborn as sns
    sns.set_theme(style='whitegrid')
    sns.set_palette('colorblind')
    style_available = 'seaborn'
except ImportError:
    # Fall back to default matplotlib style
    style.use('default')
    style_available = 'default'

# Set common parameters
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

def load_training_history():
    """Load training history from checkpoint files."""
    checkpoint_dir = 'checkpoints'
    print(f"Looking for checkpoints in: {os.path.abspath(checkpoint_dir)}")
    print(f"Found checkpoint files: {os.listdir(checkpoint_dir) if os.path.exists(checkpoint_dir) else 'No directory found'}")
    history = {
        'loss': [],
        'accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'epochs_completed': []
    }
    
    # Find all checkpoint files
    if not os.path.exists(checkpoint_dir):
        print(f"No checkpoint directory found at {checkpoint_dir}")
        return None
        
    checkpoint_files = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pkl')])
    
    if not checkpoint_files:
        print(f"No checkpoint files found in {checkpoint_dir}")
        return None
    
    # Load data from each checkpoint
    for i, checkpoint_file in enumerate(checkpoint_files):
        try:
            with open(os.path.join(checkpoint_dir, checkpoint_file), 'rb') as f:
                checkpoint = pickle.load(f)
                
            # If it's the first checkpoint, get the full history
            if i == 0:
                history['loss'] = checkpoint['history'].get('loss', [])
                history['accuracy'] = checkpoint['history'].get('accuracy', [])
                history['val_loss'] = checkpoint['history'].get('val_loss', [])
                history['val_accuracy'] = checkpoint['history'].get('val_accuracy', [])
                history['epochs_completed'].append(len(history['loss']))
            else:
                # For subsequent checkpoints, only append new data
                new_epochs = len(checkpoint['history'].get('loss', [])) - len(history['loss'])
                if new_epochs > 0:
                    for key in ['loss', 'accuracy', 'val_loss', 'val_accuracy']:
                        history[key].extend(checkpoint['history'].get(key, [])[-new_epochs:])
                    history['epochs_completed'].append(len(history['loss']))
                    
        except Exception as e:
            print(f"Error loading checkpoint {checkpoint_file}: {e}")
    
    return history if history['loss'] else None

def plot_training_history(history):
    """Plot training and validation metrics with enhanced visualization."""
    if not history or not history['loss']:
        print("No training history to plot.")
        return
    
    epochs = range(1, len(history['loss']) + 1)
    
    # Print debug info
    print(f"\n📊 Plotting training history:")
    print(f"   - Epochs: {len(history['loss'])}")
    print(f"   - Style: {style_available}")
    print(f"   - Checkpoint epochs: {history.get('epochs_completed', [])}")
    
    # Create figure with two subplots
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Fault-Tolerant Training Progress', 
                fontsize=16, 
                fontweight='bold', 
                y=1.02,
                color='#2c3e50')
    
    # Colors - using colorblind-friendly palette
    if style_available == 'seaborn':
        # Use seaborn's color palette
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        train_color = colors[0]
        val_color = colors[1]
        interrupt_color = colors[2]
    else:
        # Fallback colors
        train_color = '#1f77b4'  # blue
        val_color = '#ff7f0e'    # orange
        interrupt_color = '#2ca02c'  # green
    
    # Plot training & validation accuracy
    ax1.plot(epochs, history['accuracy'], 'o-', color=train_color, 
             label='Training', linewidth=2, markersize=6, alpha=0.8)
    ax1.plot(epochs, history['val_accuracy'], 's-', color=val_color, 
             label='Validation', linewidth=2, markersize=6, alpha=0.8)
    
    # Mark where training was interrupted/resumed
    for i, epoch in enumerate(history.get('epochs_completed', [])[:-1]):
        if i == 0:
            label = 'Interruption/Resume'
        else:
            label = None
            
        # Add vertical line
        ax1.axvline(x=epoch + 0.5, color=interrupt_color, linestyle='--', 
                   linewidth=1.5, alpha=0.7, label=label)
        
        # Add annotation for the first interruption
        if i == 0 and epoch < len(history['loss']) - 1:
            ax1.annotate('Interrupted', xy=(epoch + 0.5, 0), xytext=(5, 5),
                        textcoords='offset points', ha='left', va='bottom',
                        color=interrupt_color, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.8))
    
    # Customize first subplot
    ax1.set_title('Model Accuracy', fontsize=14, pad=15)
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='lower right')
    
    # Plot training & validation loss
    ax2.plot(epochs, history['loss'], 'o-', color=train_color, 
             label='Training', linewidth=2, markersize=6, alpha=0.8)
    ax2.plot(epochs, history['val_loss'], 's-', color=val_color, 
             label='Validation', linewidth=2, markersize=6, alpha=0.8)
    
    # Mark where training was interrupted/resumed
    for i, epoch in enumerate(history.get('epochs_completed', [])[:-1]):
        # Add vertical line
        ax2.axvline(x=epoch + 0.5, color=interrupt_color, linestyle='--', 
                   linewidth=1.5, alpha=0.7)
        
        # Add annotation for the first interruption
        if i == 0 and epoch < len(history['loss']) - 1:
            max_loss = max(history['loss'] + history['val_loss'])
            ax2.annotate('Resumed', xy=(epoch + 0.5, max_loss), 
                        xytext=(5, 5), textcoords='offset points',
                        ha='left', va='bottom', color=interrupt_color, 
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.5', fc='white', alpha=0.8))
    
    # Customize second subplot
    ax2.set_title('Model Loss', fontsize=14, pad=15)
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(loc='upper right')
    
    # Add some space between subplots and adjust layout
    plt.tight_layout()
    
    # Add a footer with timestamp
    plt.figtext(0.5, 0.01, 
                f'Generated on {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | Fault-Tolerant ML Training System', 
                ha='center', 
                fontsize=9, 
                color='#7f8c8d',
                style='italic')
    
    # Adjust layout to make room for footer
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    # Create visualizations directory if it doesn't exist
    os.makedirs('visualizations', exist_ok=True)
    
    # Save high-quality PNG
    png_path = 'visualizations/training_history.png'
    plt.savefig(png_path, bbox_inches='tight', dpi=300, facecolor='white')
    
    # Also save as SVG for better quality in presentations
    svg_path = 'visualizations/training_history.svg'
    plt.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='white')
    
    plt.close()
    
    print("\n✨ Training visualization saved to:")
    print(f"   - {os.path.abspath(png_path)}")
    print(f"   - {os.path.abspath(svg_path)} (for presentations)")
    print("\nYou can now view the training progress visualization.")

if __name__ == "__main__":
    history = load_training_history()
    if history:
        plot_training_history(history)
    else:
        print("No valid training history found in checkpoints.")
        print("Please run the training script first to generate checkpoints.")

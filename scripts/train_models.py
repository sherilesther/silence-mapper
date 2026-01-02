"""
Train cognitive load and anomaly detection models.
"""
import numpy as np
import json
from pathlib import Path

# Add parent to path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.features.models.cognitive_load_model import CognitiveLoadPredictor
from src.features.models.anomaly_detector import SonicAnomalyDetector
from src.common.logger import setup_logger
from src.common.config import settings

logger = setup_logger(__name__)


def train_cognitive_load_model():
    """Train the cognitive load prediction model."""
    logger.info("=" * 60)
    logger.info("Training Cognitive Load Model")
    logger.info("=" * 60)
    
    # Load data
    data_dir = Path(settings.data_path) / 'datasets'
    features = np.load(data_dir / 'synthetic_features.npy')
    labels = np.load(data_dir / 'synthetic_labels.npy')
    
    with open(data_dir / 'feature_names.json', 'r') as f:
        feature_names = json.load(f)
    
    logger.info(f"Loaded {len(features)} samples")
    logger.info(f"Features shape: {features.shape}")
    logger.info(f"Labels shape: {labels.shape}")
    
    # Initialize model
    model = CognitiveLoadPredictor()
    
    # Train
    metrics = model.train(features, labels, feature_names, validation_split=0.2)
    
    # Print metrics
    print("\n--- Training Metrics ---")
    print(f"Train MAE: {metrics['train_mae']:.3f}")
    print(f"Val MAE:   {metrics['val_mae']:.3f}")
    print(f"Train R²:  {metrics['train_r2']:.3f}")
    print(f"Val R²:    {metrics['val_r2']:.3f}")
    
    # Save model
    model_dir = Path(settings.model_path)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / settings.cognitive_load_model
    model.save_model(model_path)
    
    logger.info(f"Model saved to {model_path}")
    
    # Check if meets target
    target_mae = 1.5  # MVP target
    if metrics['val_mae'] <= target_mae:
        logger.info(f"✓ Model meets target MAE (≤ {target_mae})")
    else:
        logger.warning(f"✗ Model does not meet target MAE (got {metrics['val_mae']:.3f}, target ≤ {target_mae})")
    
    return metrics


def train_anomaly_detector():
    """Train the anomaly detection model."""
    logger.info("\n" + "=" * 60)
    logger.info("Training Anomaly Detector")
    logger.info("=" * 60)
    
    # Load data
    data_dir = Path(settings.data_path) / 'datasets'
    features = np.load(data_dir / 'synthetic_features.npy')
    labels = np.load(data_dir / 'synthetic_labels.npy')
    
    # Use only audio features (first 47)
    audio_features = features[:, :47]
    
    # Define "normal" as cognitive load < 7
    normal_mask = labels < 7.0
    X_normal = audio_features[normal_mask]
    
    logger.info(f"Training on {len(X_normal)} normal samples (out of {len(features)} total)")
    
    # Initialize model
    model = SonicAnomalyDetector()
    model.build_model()
    
    # Train
    history = model.train(X_normal, epochs=30, batch_size=32, validation_split=0.2)
    
    # Print metrics
    print("\n--- Training Metrics ---")
    print(f"Final Loss:     {history['final_loss']:.4f}")
    print(f"Final Val Loss: {history['final_val_loss']:.4f}")
    print(f"Threshold:      {history['threshold']:.4f}")
    
    # Save model
    model_dir = Path(settings.model_path)
    model_path = model_dir / settings.anomaly_model
    model.save_model(model_path)
    
    logger.info(f"Model saved to {model_path}")
    
    # Test on some anomalies
    anomaly_mask = labels >= 8.0
    X_anomalies = audio_features[anomaly_mask][:10]
    
    if len(X_anomalies) > 0:
        print("\n--- Testing on High Cognitive Load Samples ---")
        for i, sample in enumerate(X_anomalies):
            result = model.detect(sample)
            print(f"Sample {i+1}: anomaly={result.is_anomaly}, error={result.reconstruction_error:.4f}, severity={result.severity}")
    
    return history


def main():
    """Train all models."""
    print("\n" + "=" * 60)
    print("SILENCE MAPPER - Model Training")
    print("=" * 60)
    
    # Check if data exists
    data_dir = Path(settings.data_path) / 'datasets'
    if not (data_dir / 'synthetic_features.npy').exists():
        logger.error("Training data not found. Run generate_synthetic_data.py first.")
        return
    
    # Train cognitive load model
    cognitive_metrics = train_cognitive_load_model()
    
    # Train anomaly detector
    anomaly_metrics = train_anomaly_detector()
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nCognitive Load Model: VAL_MAE = {cognitive_metrics['val_mae']:.3f}")
    print(f"Anomaly Detector: Threshold = {anomaly_metrics['threshold']:.4f}")
    print(f"\nModels saved to: {Path(settings.model_path).absolute()}")


if __name__ == "__main__":
    main()

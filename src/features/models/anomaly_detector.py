"""
Sonic Anomaly Detection using LSTM Autoencoder.

Detects unusual acoustic events via reconstruction error.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path
from typing import Optional, Tuple, Dict
from dataclasses import dataclass

from ...common.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class AnomalyResult:
    """Result of anomaly detection."""
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    severity: str  # 'low', 'medium', 'high'
    anomaly_type: Optional[str] = None


class SonicAnomalyDetector:
    """
    LSTM Autoencoder for detecting sonic disruptions.
    
    Architecture:
        Encoder: LSTM(128) → LSTM(64) → LSTM(32)
        Decoder: LSTM(32) → LSTM(64) → LSTM(128)
    
    Anomalies flagged when reconstruction error > 95th percentile.
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize the anomaly detector.
        
        Args:
            model_path: Path to trained model (optional)
        """
        self.model: Optional[keras.Model] = None
        self.threshold: float = 0.0
        self.feature_dim = 47
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def load_model(self, model_path: Path) -> None:
        """Load trained model from disk."""
        try:
            self.model = keras.models.load_model(model_path)
            
            # Load threshold from metadata
            metadata_path = model_path.parent / f"{model_path.stem}_metadata.txt"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.threshold = float(f.read().strip())
            
            logger.info(f"Loaded anomaly detector from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def save_model(self, model_path: Path) -> None:
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train model first.")
        
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.model.save(model_path)
        
        # Save threshold
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.txt"
        with open(metadata_path, 'w') as f:
            f.write(str(self.threshold))
        
        logger.info(f"Saved model to {model_path}")
    
    def build_model(self) -> None:
        """Build LSTM autoencoder architecture."""
        # Encoder
        encoder_inputs = keras.Input(shape=(1, self.feature_dim))
        
        x = keras.layers.LSTM(128, return_sequences=True)(encoder_inputs)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.LSTM(64, return_sequences=True)(x)
        x = keras.layers.Dropout(0.2)(x)
        encoded = keras.layers.LSTM(32, return_sequences=False)(x)
        
        # Decoder
        decoder_input = keras.layers.RepeatVector(1)(encoded)
        x = keras.layers.LSTM(32, return_sequences=True)(decoder_input)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.LSTM(64, return_sequences=True)(x)
        x = keras.layers.Dropout(0.2)(x)
        x = keras.layers.LSTM(128, return_sequences=True)(x)
        decoded = keras.layers.TimeDistributed(
            keras.layers.Dense(self.feature_dim)
        )(x)
        
        # Full autoencoder
        self.model = keras.Model(encoder_inputs, decoded)
        
        self.model.compile(
            optimizer='adam',
            loss='mse'
        )
        
        logger.info("Built LSTM autoencoder model")
    
    def train(
        self,
        X_normal: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
        validation_split: float = 0.2
    ) -> Dict[str, any]:
        """
        Train the autoencoder on normal audio samples.
        
        Args:
            X_normal: Normal audio features (n_samples, 47)
            epochs: Number of training epochs
            batch_size: Batch size
            validation_split: Validation fraction
            
        Returns:
            Training history
        """
        logger.info(f"Training anomaly detector on {len(X_normal)} normal samples")
        
        if self.model is None:
            self.build_model()
        
        # Reshape for LSTM (samples, timesteps, features)
        X_reshaped = X_normal.reshape(-1, 1, self.feature_dim)
        
        # Train
        history = self.model.fit(
            X_reshaped, X_reshaped,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True
                )
            ]
        )
        
        # Compute threshold (95th percentile of reconstruction error)
        X_reconstructed = self.model.predict(X_reshaped, verbose=0)
        reconstruction_errors = np.mean(np.abs(X_reshaped - X_reconstructed), axis=(1, 2))
        self.threshold = float(np.percentile(reconstruction_errors, 95))
        
        logger.info(f"Training complete. Threshold: {self.threshold:.4f}")
        
        return {
            'final_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'threshold': self.threshold
        }
    
    def detect(self, audio_features: np.ndarray) -> AnomalyResult:
        """
        Detect if audio features represent an anomaly.
        
        Args:
            audio_features: 47-dimensional feature vector
            
        Returns:
            AnomalyResult
        """
        if self.model is None:
            raise ValueError("Model not loaded. Load or train model first.")
        
        # Reshape for LSTM
        X_input = audio_features.reshape(1, 1, self.feature_dim)
        
        # Reconstruct
        X_reconstructed = self.model.predict(X_input, verbose=0)
        
        # Compute error
        reconstruction_error = float(np.mean(np.abs(X_input - X_reconstructed)))
        
        # Check threshold
        is_anomaly = reconstruction_error > self.threshold
        
        # Severity
        if reconstruction_error > self.threshold * 2:
            severity = 'high'
        elif reconstruction_error > self.threshold * 1.5:
            severity = 'medium'
        elif is_anomaly:
            severity = 'low'
        else:
            severity = 'none'
        
        # Type classification (heuristic based on feature analysis)
        anomaly_type = None
        if is_anomaly:
            anomaly_type = self._classify_anomaly_type(audio_features)
        
        return AnomalyResult(
            is_anomaly=is_anomaly,
            reconstruction_error=reconstruction_error,
            threshold=self.threshold,
            severity=severity,
            anomaly_type=anomaly_type
        )
    
    def _classify_anomaly_type(self, features: np.ndarray) -> str:
        """
        Classify type of anomaly based on features.
        
        Simplified heuristic based on semantic categories.
        """
        # Last 10 features are semantic categories
        categories = features[-10:]
        category_names = [
            'traffic', 'siren', 'construction', 'human_voice',
            'nature', 'music', 'mechanical', 'alarm', 'quiet', 'other'
        ]
        
        max_idx = np.argmax(categories)
        
        if categories[max_idx] > 0.5:
            return f"sudden_{category_names[max_idx]}"
        else:
            return "unknown_anomaly"

"""
Cognitive Load Prediction Model.

XGBoost regression model that predicts cognitive load (0-10 scale)
from audio features and context.
"""
import pickle
import numpy as np
import xgboost as xgb
import shap
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass

from ...common.logger import setup_logger
from ...common.config import settings

logger = setup_logger(__name__)


@dataclass
class PredictionResult:
    """Result of cognitive load prediction."""
    score: float
    confidence_interval: float
    feature_importance: Dict[str, float]
    model_version: str


class CognitiveLoadPredictor:
    """
    Predicts cognitive load score from audio features.
    
    The model takes 51 features total:
    - 47 audio features
    - 4 context features (hour, day_type, location_type, user_sensitivity)
    
    Target: MAE ≤ 1.2 on validation set
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model file (optional)
        """
        self.model: Optional[xgb.XGBRegressor] = None
        self.model_version = "1.0.0"
        self.feature_names: List[str] = []
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def load_model(self, model_path: Path) -> None:
        """Load a trained model from disk."""
        try:
            with open(model_path, 'rb') as f:
                saved_data = pickle.load(f)
            
            self.model = saved_data['model']
            self.feature_names = saved_data['feature_names']
            self.model_version = saved_data.get('version', '1.0.0')
            
            logger.info(f"Loaded model from {model_path} (version {self.model_version})")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def save_model(self, model_path: Path) -> None:
        """Save the trained model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train model first.")
        
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        saved_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'version': self.model_version
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(saved_data, f)
        
        logger.info(f"Saved model to {model_path}")
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        validation_split: float = 0.2
    ) -> Dict[str, float]:
        """
        Train the cognitive load prediction model.
        
        Args:
            X: Feature matrix (n_samples, 51)
            y: Target cognitive load scores (n_samples,)
            feature_names: List of feature names
            validation_split: Fraction of data for validation
            
        Returns:
            Dictionary of training metrics
        """
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error, r2_score
        
        logger.info(f"Training cognitive load model on {len(X)} samples")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42
        )
        
        # Initialize model
        self.model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective='reg:squarederror'
        )
        
        # Train
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        self.feature_names = feature_names
        
        # Evaluate
        y_pred_train = self.model.predict(X_train)
        y_pred_val = self.model.predict(X_val)
        
        metrics = {
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'val_mae': mean_absolute_error(y_val, y_pred_val),
            'train_r2': r2_score(y_train, y_pred_train),
            'val_r2': r2_score(y_val, y_pred_val)
        }
        
        logger.info(f"Training complete: val_MAE={metrics['val_mae']:.3f}, val_R2={metrics['val_r2']:.3f}")
        
        return metrics
    
    def predict(
        self,
        audio_features: np.ndarray,
        context: Optional[Dict] = None,
        explain: bool = True
    ) -> PredictionResult:
        """
        Predict cognitive load score.
        
        Args:
            audio_features: 47-dimensional audio feature vector
            context: Context dict with keys: hour, day_type, location_type, user_sensitivity
            explain: If True, compute SHAP values for explainability
            
        Returns:
            PredictionResult with score and explanation
        """
        if self.model is None:
            raise ValueError("Model not loaded. Load or train model first.")
        
        # Combine audio features with context
        features = self._prepare_features(audio_features, context)
        
        # Predict
        score = float(self.model.predict(features)[0])
        score = np.clip(score, 0.0, 10.0)  # Ensure valid range
        
        # Confidence interval (simple std-based estimate)
        confidence_interval = 1.2  # Default based on target MAE
        
        # Feature importance
        feature_importance = {}
        if explain:
            try:
                # Use SHAP for explainability
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(features)
                
                # Top features
                abs_shap = np.abs(shap_values[0])
                top_indices = np.argsort(abs_shap)[-5:][::-1]
                
                for idx in top_indices:
                    if idx < len(self.feature_names):
                        feature_importance[self.feature_names[idx]] = float(abs_shap[idx])
            except Exception as e:
                logger.warning(f"Failed to compute SHAP values: {e}")
        
        return PredictionResult(
            score=score,
            confidence_interval=confidence_interval,
            feature_importance=feature_importance,
            model_version=self.model_version
        )
    
    def _prepare_features(
        self,
        audio_features: np.ndarray,
        context: Optional[Dict] = None
    ) -> np.ndarray:
        """
        Combine audio features with context features.
        
        Context features:
        - hour (0-23)
        - day_type (0=weekday, 1=weekend)
        - location_type (0=indoor, 1=outdoor, 2=transit)
        - user_sensitivity (0=low, 1=medium, 2=high)
        """
        # Default context
        if context is None:
            context = {
                'hour': 12,
                'day_type': 'weekday',
                'location_type': 'outdoor',
                'user_sensitivity': 'medium'
            }
        
        # Encode context
        hour = context.get('hour', 12)
        day_type = 1 if context.get('day_type', 'weekday') == 'weekend' else 0
        
        location_map = {'indoor': 0, 'outdoor': 1, 'transit': 2}
        location_type = location_map.get(context.get('location_type', 'outdoor'), 1)
        
        sensitivity_map = {'low': 0, 'medium': 1, 'high': 2}
        user_sensitivity = sensitivity_map.get(context.get('user_sensitivity', 'medium'), 1)
        
        context_features = np.array([hour, day_type, location_type, user_sensitivity])
        
        # Combine
        combined = np.concatenate([audio_features, context_features])
        return combined.reshape(1, -1)
